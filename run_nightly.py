# ==================================================================================
# NIGHTLY CONVICTION ENGINE (GitHub Actions -> Google Sheet)
#   Dependencies: conviction_engine.py, fvg_lab.py (zero other local modules)
#   Writes tabs:
#     1. "Conviction Dashboard" (5d scores, 5d BU, 4 live cols, 3d Chg%, SMMA7, 3d Dist20, 3d Volx, FVG S1..3/R1..3)
#     2. "Conviction History"   (last 1 month of daily conviction scores for active F&O stocks)
#     3. "Run Info"             (Last run IST, Latest data date, Symbols)
#
#   Env: GCP_SA_JSON | SHEET_ID | CACHE_DIR | START_DATE | FULL_REBUILD
# ==================================================================================
import os
import re
import sys
import json
import math
import shutil
import numpy as np
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials

HERE      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.abspath(os.path.expanduser(os.environ.get("CACHE_DIR", "~/fno_cache")))
START     = os.environ.get("START_DATE", "2023-08-01")
FULL      = os.environ.get("FULL_REBUILD", "").lower() in ("1", "true", "yes")

DASH_TAB  = "Conviction Dashboard"
HIST_TAB  = "Conviction History"
INFO_TAB  = "Run Info"
HIST_MONTHS = 1
RESCAN_DAYS = 14
SMMA_N, MA_N = 7, 20

LIVE_COLS   = ["LTP", "Today %", "High %", "Low %"]
FIXED_TREND = [">SMMA7", "SMMA7 slope\u00b0", "Slope chg\u00b0"]

BU_MAP = {"lng_bld": "LB", "sht_cov": "SC", "sht_bld": "SB", "lng_unv": "LU"}
BU_COLORS = {
    "LB": ((20 / 255, 125 / 255, 111 / 255), (1.0, 1.0, 1.0)),   # #147d6f Long Buildup
    "SC": ((99 / 255, 201 / 255, 154 / 255), (0.1, 0.1, 0.1)),   # #63c99a Short Covering
    "SB": ((240 / 255, 87 / 255, 111 / 255), (1.0, 1.0, 1.0)),   # #f0576f Short Buildup
    "LU": ((246 / 255, 181 / 255, 69 / 255), (0.1, 0.1, 0.1)),   # #f6b545 Long Unwinding
}


# ─────────────────────────── 1. ENGINE LOADER & PATCHES ───────────────────────────
def load_engine():
    G = {}
    for f in ("conviction_engine.py", "fvg_lab.py"):
        exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
    os.makedirs(CACHE_DIR, exist_ok=True)
    G["CACHE"] = CACHE_DIR

    # Support special weekend sessions & self-heal missed sessions
    def _days(start, end):
        out = []
        d = pd.to_datetime(start)
        e = pd.to_datetime(end)
        while d <= e:
            ds = d.strftime("%Y-%m-%d")
            if G["get_cash_bhav"](ds) is not None:
                out.append(ds)
            d += pd.Timedelta(days=1)
        return out

    def _weekdays_after(last, end):
        have = set()
        try:
            raw = pd.read_parquet(os.path.join(G["CACHE"], "md_raw.parquet"), columns=["date"])
            have = {str(x)[:10] for x in raw["date"].unique()}
        except Exception:
            pass
        start = pd.to_datetime(last) - pd.Timedelta(days=RESCAN_DAYS)
        return [x for x in _days(start, end) if x not in have]

    # Coerce numeric columns before _finalize_md (prevents None - float TypeError on pcr.diff())
    orig_fin = G["_finalize_md"]
    def _safe_finalize_md(raw, start, *args, **kwargs):
        if not raw.empty:
            raw = raw.copy()
            for c in ("open", "high", "low", "close", "volume", "delivQty", "delivPct",
                      "oi", "oiChgAbs", "callOI", "putOI", "pcr"):
                if c in raw.columns:
                    raw[c] = pd.to_numeric(raw[c], errors="coerce")
        return orig_fin(raw, start, *args, **kwargs)

    G["trading_days"] = _days
    G["_weekdays_after"] = _weekdays_after
    G["_finalize_md"] = _safe_finalize_md
    return G


def seed_cache():
    for fn in ("md_raw.parquet", "md_members.json"):
        dst = os.path.join(CACHE_DIR, fn)
        src = os.path.join(HERE, "seed", fn)
        if not os.path.exists(dst) and os.path.exists(src):
            os.makedirs(CACHE_DIR, exist_ok=True)
            shutil.copy(src, dst)
            print("seeded", fn)


# ─────────────────────────── 2. FEATURE & TABLE BUILDERS ───────────────────────────
def _is_chg(c): return str(c).startswith("Chg% ")
def _is_dist(c): return str(c).startswith("Dist20 ")
def _is_vx(c): return str(c).startswith("Vol\u00d7 ")
def _is_bu(c): return str(c).startswith("BU ")


def _smma_arr(v, n):
    o = np.full(len(v), np.nan)
    if len(v) < n:
        return o
    o[n - 1] = v[:n].mean()
    for i in range(n, len(v)):
        o[i] = (o[i - 1] * (n - 1) + v[i]) / n
    return o


def trend_frame(md):
    px = (md.assign(date=pd.to_datetime(md["date"]))
            .pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
            .sort_index()
            .apply(pd.to_numeric, errors="coerce"))
    vol = (md.assign(date=pd.to_datetime(md["date"]))
             .pivot_table(index="date", columns="symbol", values="volume", aggfunc="last")
             .sort_index()
             .apply(pd.to_numeric, errors="coerce")
             .reindex(px.index))
    vsma = vol.rolling(20, min_periods=5).mean()
    vx = vol / vsma.replace(0, np.nan)

    days = list(px.index[-3:][::-1])
    lab = [d.strftime("%d-%b") for d in days]
    pf = px.ffill(limit=3)
    chg = (px / pf.shift(1) - 1) * 100
    ma = pf.rolling(MA_N, min_periods=MA_N).mean()
    dist = (px / ma - 1) * 100

    r = lambda x, k=2: None if x is None or not np.isfinite(x) else round(float(x), k)
    rec = []
    for sym in px.columns:
        c = px[sym].ffill(limit=3).dropna().to_numpy(float)
        row = {"symbol": sym}
        for d, l in zip(days, lab):
            row[f"Chg% {l}"] = r(chg.at[d, sym])
            row[f"Dist20 {l}"] = r(dist.at[d, sym])
            row[f"Vol\u00d7 {l}"] = r(vx.at[d, sym], 1)
        if len(c) >= SMMA_N + 4:
            sm = _smma_arr(c, SMMA_N)
            deg = lambda k: math.degrees(math.atan((sm[-1 - k] / sm[-3 - k] - 1) * 100 / 2))
            if np.isfinite(sm[-4]):
                d0, d1 = deg(0), deg(1)
                row.update({
                    ">SMMA7": "Yes" if c[-1] > sm[-1] else "No",
                    "SMMA7 slope\u00b0": r(d0, 1),
                    "Slope chg\u00b0": r(d0 - d1, 1),
                })
        rec.append(row)

    cols = (["symbol"]
            + [f"Chg% {l}" for l in lab]
            + FIXED_TREND
            + [f"Dist20 {l}" for l in lab]
            + [f"Vol\u00d7 {l}" for l in lab])
    return pd.DataFrame(rec, columns=cols)


def buildup_frame(feat, last_n=5):
    dates = sorted(feat["date"].unique())
    l5 = dates[-last_n:]
    sub = feat[feat["date"].isin(l5)][["symbol", "date", "buildup"]].copy()
    sub["bu_code"] = sub["buildup"].astype(str).str.strip().map(BU_MAP).fillna("")
    piv = sub.pivot_table(index="symbol", columns="date", values="bu_code", aggfunc="last").reindex(columns=l5).fillna("")
    piv.columns = [f"BU {str(c)[5:]}" for c in l5]
    return piv.reset_index()


def build_tables(G, md):
    feat = G["build_features"](md)
    rule_dash, rule_hist = G["build_rule_dashboard"](feat, months=HIST_MONTHS, last_n=5)
    ni = G["nearest_imbalances"](feat)
    tr = trend_frame(md)

    dash = (rule_dash
            .merge(buildup_frame(feat, last_n=5), on="symbol", how="left")
            .merge(tr, on="symbol", how="left")
            .merge(ni, on="symbol", how="left"))

    for c in LIVE_COLS:
        dash[c] = ""

    strip = [c for c in dash.columns if re.fullmatch(r"\d{2}-\d{2}", str(c))]
    bu    = [c for c in dash.columns if _is_bu(c)]
    chg_c = [c for c in dash.columns if _is_chg(c)]
    dst_c = [c for c in dash.columns if _is_dist(c)]
    vol_c = [c for c in dash.columns if _is_vx(c)]
    sup   = sorted([c for c in dash.columns if re.fullmatch(r"imb_sup\d+", c)], key=lambda x: int(x[7:]))
    res   = sorted([c for c in dash.columns if re.fullmatch(r"imb_res\d+", c)], key=lambda x: int(x[7:]))
    imb_tail = [c for c in ("in_imb",) if c in dash.columns]

    ordered_cols = (["symbol"] + strip + bu + LIVE_COLS
                    + chg_c + FIXED_TREND + dst_c + vol_c
                    + sup + res + imb_tail)
    return dash[ordered_cols], rule_hist


# ─────────────────────────── 3. GOOGLE SHEETS & FORMATTING ───────────────────────────
def open_sheet():
    creds = Credentials.from_service_account_info(
        json.loads(os.environ["GCP_SA_JSON"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    return gspread.authorize(creds).open_by_key(os.environ["SHEET_ID"])


def _write(sh, title, df):
    d = df.astype(object).where(pd.notna(df), "")
    rows, cols = len(d) + 10, len(d.columns) + 2
    try:
        ws = sh.worksheet(title)
        ws.clear()
        ws.resize(rows=rows, cols=cols)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=rows, cols=cols)
    ws.update(values=[list(d.columns)] + d.values.tolist(), range_name="A1", value_input_option="USER_ENTERED")
    try:
        ws.freeze(rows=1, cols=1)
    except Exception:
        pass
    return ws


def _heat(sh, ws, specs):
    wid = ws.id
    def rule(c0, c1, lo, hi):
        return {"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [{"sheetId": wid, "startRowIndex": 1, "startColumnIndex": c0, "endColumnIndex": c1}],
            "gradientRule": {
                "minpoint": {"color": {"red": 0.80, "green": 0.15, "blue": 0.15}, "type": "NUMBER", "value": str(lo)},
                "midpoint": {"color": {"red": 1.0,  "green": 1.0,  "blue": 1.0},  "type": "NUMBER", "value": "0"},
                "maxpoint": {"color": {"red": 0.13, "green": 0.55, "blue": 0.27}, "type": "NUMBER", "value": str(hi)},
            },
        }}}
    meta = sh.fetch_sheet_metadata()
    cnt = next((len(s.get("conditionalFormats", [])) for s in meta["sheets"] if s["properties"]["sheetId"] == wid), 0)
    sh.batch_update({"requests": [{"deleteConditionalFormatRule": {"sheetId": wid, "index": 0}} for _ in range(cnt)]
                                 + [rule(*s) for s in specs]})


def _flag_oversold(sh, ws, df, strip_only):
    if strip_only:
        sc = [i for i, c in enumerate(df.columns) if re.fullmatch(r"\d{2}-\d{2}", str(c))]
        if not sc:
            return
        c0, c1 = min(sc), max(sc) + 1
    else:
        c0, c1 = 1, len(df.columns)
    tl = gspread.utils.rowcol_to_a1(2, c0 + 1)
    sh.batch_update({"requests": [{"addConditionalFormatRule": {"index": 0, "rule": {
        "ranges": [{"sheetId": ws.id, "startRowIndex": 1, "startColumnIndex": c0, "endColumnIndex": c1}],
        "booleanRule": {
            "condition": {"type": "CUSTOM_FORMULA", "values": [{"userEnteredValue": f"=AND({tl}>-60,{tl}<=-40)"}]},
            "format": {"backgroundColor": {"red": 1.0, "green": 0.75, "blue": 0.0}, "textFormat": {"bold": True}},
        },
    }}}]})


def _color_buildup(sh, ws, dash):
    bu_idx = [i for i, c in enumerate(dash.columns) if _is_bu(c)]
    if not bu_idx:
        return
    c0, c1 = min(bu_idx), max(bu_idx) + 1
    rng = {"sheetId": ws.id, "startRowIndex": 1, "endRowIndex": len(dash) + 1, "startColumnIndex": c0, "endColumnIndex": c1}
    reqs = [
        {"addConditionalFormatRule": {"index": 0, "rule": {
            "ranges": [rng],
            "booleanRule": {
                "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": code}]},
                "format": {
                    "backgroundColor": {"red": bg[0], "green": bg[1], "blue": bg[2]},
                    "textFormat": {"bold": True, "foregroundColor": {"red": fg[0], "green": fg[1], "blue": fg[2]}},
                },
            },
        }}}
        for code, (bg, fg) in BU_COLORS.items()
    ]
    reqs.append({
        "repeatCell": {
            "range": rng,
            "cell": {"userEnteredFormat": {"horizontalAlignment": "CENTER"}},
            "fields": "userEnteredFormat.horizontalAlignment",
        }
    })
    sh.batch_update({"requests": reqs})


def _numfmt(sh, ws, df):
    cols = list(df.columns)
    pats = {"LTP": "0.00", "Today %": "0.00", "High %": "0.00", "Low %": "0.00",
            "SMMA7 slope\u00b0": "0.0", "Slope chg\u00b0": "0.0"}
    pats.update({c: "0.00" for c in cols if _is_chg(c) or _is_dist(c)})
    pats.update({c: "0.0" for c in cols if _is_vx(c)})
    reqs = [{
        "repeatCell": {
            "range": {"sheetId": ws.id, "startRowIndex": 1, "endRowIndex": len(df) + 1,
                      "startColumnIndex": cols.index(nm), "endColumnIndex": cols.index(nm) + 1},
            "cell": {"userEnteredFormat": {"numberFormat": {"type": "NUMBER", "pattern": pat}}},
            "fields": "userEnteredFormat.numberFormat",
        }
    } for nm, pat in pats.items() if nm in cols]
    if reqs:
        sh.batch_update({"requests": reqs})


def publish(dash, hist, latest):
    sh = open_sheet()
    ws = _write(sh, DASH_TAB, dash)
    cols = list(dash.columns)
    specs = []
    strip = [i for i, c in enumerate(cols) if re.fullmatch(r"\d{2}-\d{2}", str(c))]
    if strip:
        specs.append((min(strip), max(strip) + 1, -50, 50))
    for nm in ["Today %", "High %", "Low %"] + [c for c in cols if _is_chg(c)]:
        if nm in cols:
            i = cols.index(nm)
            specs.append((i, i + 1, -5, 5))
    for nm in [c for c in cols if _is_dist(c)]:
        i = cols.index(nm)
        specs.append((i, i + 1, -10, 10))
    for nm, lim in (("SMMA7 slope\u00b0", 60), ("Slope chg\u00b0", 20)):
        if nm in cols:
            i = cols.index(nm)
            specs.append((i, i + 1, -lim, lim))
    if specs:
        _heat(sh, ws, specs)
    _flag_oversold(sh, ws, dash, strip_only=True)
    _color_buildup(sh, ws, dash)
    _numfmt(sh, ws, dash)

    wh = _write(sh, HIST_TAB, hist)
    _heat(sh, wh, [(1, len(hist.columns), -50, 50)])
    _flag_oversold(sh, wh, hist, strip_only=False)

    now = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M")
    _write(sh, INFO_TAB, pd.DataFrame({
        "item": ["Last run (IST)", "Latest data date", "Symbols"],
        "value": [now, latest, len(dash)],
    }))
    print(f"Published '{DASH_TAB}' ({len(dash)} symbols) & '{HIST_TAB}' (1M) through {latest}")


def main():
    today = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
    G = load_engine()
    seed_cache()
    print(f"Building masterdata {START} -> {today} (full={FULL})")
    md = G["build_masterdata_pit_fast"](START, today, full=FULL)
    latest = str(md["date"].max())
    age = (pd.Timestamp(today) - pd.Timestamp(latest)).days
    if age > 4:
        sys.exit(f"STALE DATA: latest session {latest} is {age} days old — NSE download issue.")
    dash, hist = build_tables(G, md)
    publish(dash, hist, latest)


if __name__ == "__main__":
    main()
