# ==================================================================================
# NIGHTLY CONVICTION ENGINE v3 (NSE Bhavcopy + Dhan Order Flow -> Google Sheet)
#   Scoring Methodology (v3):
#     1. Volatility-Normalized Buildup Impulse (Z-scored Price/ATR, OI, Volume)
#     2. Regime Damping (Uptrend / Downtrend / Sideways via SMMA7 Slope & Kaufman ER10)
#     3. 5-day EWMA smoothing scaled to -100..+100
#     4. Dhan Order Flow Modifier (Delta %, Close vs POC %, Absorption Flag)
#
#   Writes tabs:
#     - "Conviction Dashboard" (5d v3 scores, 5d BU, 4 live cols, 3 OF cols, 3d Chg%, SMMA7, 3d Dist20, 3d Volx, FVGs)
#     - "Conviction History"   (last 1 month of daily v3 conviction scores)
#     - "Run Info"             (Last run IST, Latest data date, Symbols)
#     - "Backtest v3"          (only when run with --backtest: Rank IC, Q1..Q5 monotonicity, 3d flip rate)
#
#   Usage:
#     python run_nightly.py                # nightly dashboard build
#     python run_nightly.py --backtest     # validate v3 score on 2024-2026 history
# ==================================================================================
import os
import re
import sys
import json
import math
import shutil
import argparse
import numpy as np
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials
import dhan_orderflow as OF

HERE      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.abspath(os.path.expanduser(os.environ.get("CACHE_DIR", "~/fno_cache")))
START     = os.environ.get("START_DATE", "2023-08-01")
FULL      = os.environ.get("FULL_REBUILD", "").lower() in ("1", "true", "yes")

DASH_TAB  = "Conviction Dashboard"
HIST_TAB  = "Conviction History"
INFO_TAB  = "Run Info"
BT_TAB    = "Backtest v3"
HIST_MONTHS = 1
RESCAN_DAYS = 14
SMMA_N, MA_N = 7, 20

LIVE_COLS   = ["LTP", "Today %", "High %", "Low %"]
OF_COLS     = ["Delta %", "vs POC %", "OF Flag"]
FIXED_TREND = [">SMMA7", "SMMA7 slope\u00b0", "Slope chg\u00b0"]

BU_MAP = {"lng_bld": "LB", "sht_cov": "SC", "sht_bld": "SB", "lng_unv": "LU"}
BU_DIR = {"LB": 1.0, "SC": 0.5, "SB": -1.0, "LU": -0.5}
BU_COLORS = {
    "LB": ((20 / 255, 125 / 255, 111 / 255), (1.0, 1.0, 1.0)),
    "SC": ((99 / 255, 201 / 255, 154 / 255), (0.1, 0.1, 0.1)),
    "SB": ((240 / 255, 87 / 255, 111 / 255), (1.0, 1.0, 1.0)),
    "LU": ((246 / 255, 181 / 255, 69 / 255), (0.1, 0.1, 0.1)),
}


# ─────────────────────────── 1. ENGINE LOADER & PATCHES ───────────────────────────
def load_engine():
    G = {}
    for f in ("conviction_engine.py", "fvg_lab.py"):
        exec(compile(open(os.path.join(HERE, f)).read(), f, "exec"), G)
    os.makedirs(CACHE_DIR, exist_ok=True)
    G["CACHE"] = CACHE_DIR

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


# ─────────────────────────── 2. QUANT CONVICTION ENGINE v3 ───────────────────────────
def _smma_arr(v: np.ndarray, n: int) -> np.ndarray:
    o = np.full(len(v), np.nan)
    if len(v) < n:
        return o
    o[n - 1] = np.nanmean(v[:n])
    for i in range(n, len(v)):
        o[i] = (o[i - 1] * (n - 1) + v[i]) / n
    return o


def compute_v3_scores(G: dict, md: pd.DataFrame, of_latest: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Computes volatility-normalized, regime-damped Conviction Score v3 (-100..+100)
    for every (date, symbol) in `md`. Applies Dhan Order Flow modifier on the latest date if available.
    """
    latest_date = str(md["date"].max())
    of_map = {}
    if of_latest is not None and not of_latest.empty:
        of_map = of_latest.set_index("symbol").to_dict("index")

    out_frames = []
    for sym, g in md.sort_values(["symbol", "date"]).groupby("symbol"):
        g = g.reset_index(drop=True)
        n = len(g)
        cl = pd.to_numeric(g["close"], errors="coerce").to_numpy(float)
        hi = pd.to_numeric(g["high"], errors="coerce").to_numpy(float)
        lo = pd.to_numeric(g["low"], errors="coerce").to_numpy(float)
        vol = pd.to_numeric(g["volume"], errors="coerce").to_numpy(float)
        pxc = pd.to_numeric(g["pxChg"], errors="coerce").to_numpy(float)
        oic = pd.to_numeric(g["oiChg"], errors="coerce").to_numpy(float)

        # 1. Volatility-normalized Z-scores (20d rolling)
        tr = np.zeros(n)
        for i in range(1, n):
            tr[i] = max(hi[i] - lo[i], abs(hi[i] - cl[i - 1]), abs(lo[i] - cl[i - 1]))
        atr_pct = pd.Series(np.where(cl > 0, tr / cl * 100.0, np.nan)).rolling(20, min_periods=5).mean().to_numpy()
        oi_std = pd.Series(oic).rolling(20, min_periods=5).std().to_numpy()
        vol_med = pd.Series(vol).rolling(20, min_periods=5).median().to_numpy()

        z_px = np.where(atr_pct > 0, np.abs(pxc) / atr_pct, 0.0)
        z_oi = np.where(oi_std > 0, np.abs(oic) / oi_std, 0.0)
        z_vol = np.where(vol_med > 0, np.maximum(vol / vol_med, 0.2), 1.0)

        mag = np.clip(0.45 * z_px + 0.35 * z_oi + 0.20 * np.maximum(np.log(z_vol), 0.0), 0.0, 3.0)
        bu_codes = [BU_MAP.get(G["_bu"](p, o), "") for p, o in zip(pxc, oic)]
        bu_dir = np.array([BU_DIR.get(b, 0.0) for b in bu_codes], dtype=float)
        raw_imp = bu_dir * mag

        # 2. Regime classification: SMMA7 slope° + 10-day Kaufman Efficiency Ratio (ER10)
        sm = _smma_arr(cl, SMMA_N)
        slopes = np.full(n, 0.0)
        for i in range(SMMA_N + 1, n):
            if np.isfinite(sm[i]) and np.isfinite(sm[i - 2]) and sm[i - 2] > 0:
                slopes[i] = math.degrees(math.atan((sm[i] / sm[i - 2] - 1.0) * 100.0 / 2.0))

        er10 = np.full(n, 0.0)
        for i in range(10, n):
            net = abs(cl[i] - cl[i - 10])
            path = float(np.nansum(np.abs(np.diff(cl[i - 10 : i + 1]))))
            er10[i] = (net / path) if path > 0 else 0.0

        # 3. Regime-damped impulse
        adj_imp = np.copy(raw_imp)
        for i in range(n):
            if not np.isfinite(sm[i]):
                continue
            in_up = (cl[i] > sm[i]) and (slopes[i] >= 15.0) and (er10[i] >= 0.35)
            in_dn = (cl[i] < sm[i]) and (slopes[i] <= -15.0) and (er10[i] >= 0.35)
            is_side = (abs(slopes[i]) < 15.0) or (er10[i] < 0.30)

            if in_up and raw_imp[i] < 0 and z_oi[i] < 1.5:
                adj_imp[i] *= 0.50       # dampen mild LU/SB pullback noise in uptrend
            elif in_dn and raw_imp[i] > 0 and z_oi[i] < 1.5:
                adj_imp[i] *= 0.50       # dampen dead-cat SC/LB bounce in downtrend
            elif is_side:
                if z_oi[i] > 1.0 and z_px[i] > 1.0:
                    adj_imp[i] *= 1.50   # breakout out of sideways coil
                else:
                    adj_imp[i] *= 0.40   # suppress sideways chop

        # 4. 5-day EWMA -> smooth signed score (-100 .. +100)
        ewma = pd.Series(adj_imp).ewm(span=5, adjust=False).mean().to_numpy()
        score = np.round(100.0 * np.tanh(ewma / 1.4), 0)

        # 5. Apply Dhan Order Flow modifier on latest session if available
        if sym in of_map and n > 0 and str(g.at[n - 1, "date"]) == latest_date:
            flg = of_map[sym].get("of_flag", "")
            mod = {"BULL_ABSORB": 12.0, "BEAR_ABSORB": -12.0, "STRONG_BUY": 8.0, "STRONG_SELL": -8.0}.get(flg, 0.0)
            score[-1] = float(np.clip(score[-1] + mod, -100.0, 100.0))

        out_frames.append(pd.DataFrame({
            "date": g["date"],
            "symbol": sym,
            "close": cl,
            "bu_code": bu_codes,
            "v3_score": score,
        }))

    return pd.concat(out_frames, ignore_index=True)


# ─────────────────────────── 3. QUANT BACKTESTER (RANK IC & QUINTILES) ───────────────────────────
def run_v3_backtest(sc_df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Validates Conviction Score v3 using Rank IC, Quintile Monotonicity, and 3-day Flip Rate."""
    d = sc_df.sort_values(["symbol", "date"]).copy()
    d["fwd_ret"] = d.groupby("symbol")["close"].transform(lambda s: (s.shift(-horizon) / s - 1.0) * 100.0)
    d["score_3d_ago"] = d.groupby("symbol")["v3_score"].shift(3)
    d = d.dropna(subset=["v3_score", "fwd_ret"]).copy()

    # 1. Daily cross-sectional Rank IC (Spearman)
    ics = []
    for dt_k, grp in d.groupby("date"):
        if len(grp) >= 30 and grp["v3_score"].nunique() > 5:
            ic = grp["v3_score"].corr(grp["fwd_ret"], method="spearman")
            if pd.notna(ic):
                ics.append(float(ic))
    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1.0
    ic_tstat = mean_ic / (std_ic / math.sqrt(len(ics))) if (ics and std_ic > 0) else 0.0

    # 2. 3-day Flip Rate (score >= +40 flipping to <= -40 or vice versa within 3 sessions)
    strong_prev = d[d["score_3d_ago"].abs() >= 40]
    flips = strong_prev[(strong_prev["score_3d_ago"] * strong_prev["v3_score"] < 0) & (strong_prev["v3_score"].abs() >= 40)]
    flip_rate = (len(flips) / len(strong_prev) * 100.0) if len(strong_prev) else 0.0

    # 3. Quintile Monotonicity (Q1 = lowest score .. Q5 = highest score)
    d["quintile"] = d.groupby("date")["v3_score"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=["Q1 (Bearish)", "Q2", "Q3 (Neutral)", "Q4", "Q5 (Bullish)"])
    )
    rows = [
        {"metric": f"Rank IC (Spearman, {horizon}d fwd)", "value": round(mean_ic, 4), "detail": f"t-stat = {ic_tstat:.2f} over {len(ics)} days"},
        {"metric": "3-Day Flip Rate (|score|>=40)", "value": f"{flip_rate:.2f}%", "detail": f"{len(flips)} flips / {len(strong_prev):,} strong obs"},
    ]
    for q in ["Q5 (Bullish)", "Q4", "Q3 (Neutral)", "Q2", "Q1 (Bearish)"]:
        sub = d[d["quintile"] == q]
        rows.append({
            "metric": f"Quintile {q}",
            "value": f"{sub['fwd_ret'].mean():+.2f}%",
            "detail": f"Win% (>0): {(sub['fwd_ret'] > 0).mean() * 100:.1f}% | n={len(sub):,}",
        })
    return pd.DataFrame(rows)


# ─────────────────────────── 4. DASHBOARD & TREND BUILDERS ───────────────────────────
def _is_chg(c): return str(c).startswith("Chg% ")
def _is_dist(c): return str(c).startswith("Dist20 ")
def _is_vx(c): return str(c).startswith("Vol\u00d7 ")
def _is_bu(c): return str(c).startswith("BU ")


def trend_frame(md: pd.DataFrame) -> pd.DataFrame:
    px = (md.assign(date=pd.to_datetime(md["date"]))
            .pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
            .sort_index().apply(pd.to_numeric, errors="coerce"))
    vol = (md.assign(date=pd.to_datetime(md["date"]))
             .pivot_table(index="date", columns="symbol", values="volume", aggfunc="last")
             .sort_index().apply(pd.to_numeric, errors="coerce").reindex(px.index))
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
                row.update({">SMMA7": "Yes" if c[-1] > sm[-1] else "No",
                            "SMMA7 slope\u00b0": r(d0, 1), "Slope chg\u00b0": r(d0 - d1, 1)})
        rec.append(row)

    cols = (["symbol"] + [f"Chg% {l}" for l in lab] + FIXED_TREND
            + [f"Dist20 {l}" for l in lab] + [f"Vol\u00d7 {l}" for l in lab])
    return pd.DataFrame(rec, columns=cols)


def build_tables(G: dict, md: pd.DataFrame, sc_df: pd.DataFrame, of_latest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = sorted(sc_df["date"].unique())
    latest = dates[-1]
    today_syms = sorted(sc_df[sc_df["date"] == latest]["symbol"].unique())
    l5 = dates[-5:]

    piv_sc = (sc_df[sc_df["symbol"].isin(today_syms) & sc_df["date"].isin(l5)]
              .pivot_table(index="symbol", columns="date", values="v3_score", aggfunc="last")
              .reindex(index=today_syms, columns=l5))
    piv_sc.columns = [c[5:] for c in l5]

    piv_bu = (sc_df[sc_df["symbol"].isin(today_syms) & sc_df["date"].isin(l5)]
              .pivot_table(index="symbol", columns="date", values="bu_code", aggfunc="last")
              .reindex(index=today_syms, columns=l5).fillna(""))
    piv_bu.columns = [f"BU {c[5:]}" for c in l5]

    dash = (piv_sc.reset_index()
            .merge(piv_bu.reset_index(), on="symbol", how="left")
            .sort_values(piv_sc.columns[-1], ascending=False, na_position="last"))

    # Add 4 blank live columns + 3 Dhan Order Flow columns
    for c in LIVE_COLS:
        dash[c] = ""
    if of_latest is not None and not of_latest.empty:
        of_sub = of_latest.rename(columns={"delta_pct": "Delta %", "vs_poc_pct": "vs POC %", "of_flag": "OF Flag"})
        dash = dash.merge(of_sub[["symbol"] + OF_COLS], on="symbol", how="left")
    else:
        for c in OF_COLS:
            dash[c] = ""

    ni = G["nearest_imbalances"](md)
    tr = trend_frame(md)
    dash = dash.merge(tr, on="symbol", how="left").merge(ni, on="symbol", how="left")

    strip = [c for c in dash.columns if re.fullmatch(r"\d{2}-\d{2}", str(c))]
    bu    = [c for c in dash.columns if _is_bu(c)]
    chg_c = [c for c in dash.columns if _is_chg(c)]
    dst_c = [c for c in dash.columns if _is_dist(c)]
    vol_c = [c for c in dash.columns if _is_vx(c)]
    sup   = sorted([c for c in dash.columns if re.fullmatch(r"imb_sup\d+", c)], key=lambda x: int(x[7:]))
    res   = sorted([c for c in dash.columns if re.fullmatch(r"imb_res\d+", c)], key=lambda x: int(x[7:]))
    imb_tail = [c for c in ("in_imb",) if c in dash.columns]

    ordered = (["symbol"] + strip + bu + LIVE_COLS + OF_COLS
               + chg_c + FIXED_TREND + dst_c + vol_c + sup + res + imb_tail)

    cutoff = (pd.to_datetime(latest) - pd.DateOffset(months=HIST_MONTHS)).strftime("%Y-%m-%d")
    hd = [d for d in dates if d >= cutoff]
    hist = (sc_df[sc_df["symbol"].isin(today_syms) & sc_df["date"].isin(hd)]
            .pivot_table(index="symbol", columns="date", values="v3_score", aggfunc="last")
            .reindex(index=today_syms, columns=hd).round(0))
    hist.columns = [c[5:] for c in hist.columns]
    return dash[ordered], hist.reset_index()


# ─────────────────────────── 5. GOOGLE SHEETS & FORMATTING ───────────────────────────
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
        ws = sh.worksheet(title); ws.clear(); ws.resize(rows=rows, cols=cols)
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
    reqs.append({"repeatCell": {"range": rng, "cell": {"userEnteredFormat": {"horizontalAlignment": "CENTER"}},
                                "fields": "userEnteredFormat.horizontalAlignment"}})
    sh.batch_update({"requests": reqs})


def _numfmt(sh, ws, df):
    cols = list(df.columns)
    pats = {"LTP": "0.00", "Today %": "0.00", "High %": "0.00", "Low %": "0.00",
            "Delta %": "0.00", "vs POC %": "0.00", "SMMA7 slope\u00b0": "0.0", "Slope chg\u00b0": "0.0"}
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


def publish(dash, hist, latest, bt_df=None):
    sh = open_sheet()
    ws = _write(sh, DASH_TAB, dash)
    cols = list(dash.columns)
    specs = []
    strip = [i for i, c in enumerate(cols) if re.fullmatch(r"\d{2}-\d{2}", str(c))]
    if strip:
        specs.append((min(strip), max(strip) + 1, -60, 60))
    for nm in ["Today %", "High %", "Low %"] + [c for c in cols if _is_chg(c)]:
        if nm in cols:
            i = cols.index(nm); specs.append((i, i + 1, -5, 5))
    if "Delta %" in cols:
        i = cols.index("Delta %"); specs.append((i, i + 1, -15, 15))
    for nm in [c for c in cols if _is_dist(c)]:
        i = cols.index(nm); specs.append((i, i + 1, -10, 10))
    for nm, lim in (("SMMA7 slope\u00b0", 60), ("Slope chg\u00b0", 20)):
        if nm in cols:
            i = cols.index(nm); specs.append((i, i + 1, -lim, lim))
    if specs:
        _heat(sh, ws, specs)
    _color_buildup(sh, ws, dash)
    _numfmt(sh, ws, dash)

    wh = _write(sh, HIST_TAB, hist)
    _heat(sh, wh, [(1, len(hist.columns), -60, 60)])

    now = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M")
    _write(sh, INFO_TAB, pd.DataFrame({
        "item": ["Last run (IST)", "Latest data date", "Symbols", "Engine"],
        "value": [now, latest, len(dash), "v3 (Z-Impulse + Regime + Dhan OF)"],
    }))
    if bt_df is not None and not bt_df.empty:
        _write(sh, BT_TAB, bt_df)
    print(f"Published '{DASH_TAB}' ({len(dash)} symbols) & '{HIST_TAB}' (1M) through {latest}")


def main():
    ap = argparse.ArgumentParser(description="Nightly Conviction Engine v3")
    ap.add_argument("--backtest", action="store_true", help="Run 2024-2026 Rank IC & Quintile validation")
    args = ap.parse_args()

    today = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
    G = load_engine()
    seed_cache()
    print(f"Building masterdata {START} -> {today} (full={FULL})")
    md = G["build_masterdata_pit_fast"](START, today, full=FULL)
    latest = str(md["date"].max())
    age = (pd.Timestamp(today) - pd.Timestamp(latest)).days
    if age > 4:
        sys.exit(f"STALE DATA: latest session {latest} is {age} days old — NSE download issue.")

    today_syms = sorted(md[md["date"] == latest]["symbol"].unique())
    of_latest = OF.fetch_orderflow_for_date(today_syms, latest, CACHE_DIR)
    sc_df = compute_v3_scores(G, md, of_latest=of_latest)

    bt_df = None
    if args.backtest:
        bt_df = run_v3_backtest(sc_df, horizon=5)
        print("\n================ CONVICTION v3 BACKTEST (5-DAY FWD) ================")
        print(bt_df.to_string(index=False))

    dash, hist = build_tables(G, md, sc_df, of_latest)
    publish(dash, hist, latest, bt_df=bt_df)


if __name__ == "__main__":
    main()

