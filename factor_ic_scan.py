# ==================================================================================
# SINGLE-FACTOR IC SCANNER (NSE F&O Masterdata -> Terminal + "Factor IC Scan" Tab)
#   Tests 19 individual Bhavcopy features across 1d, 3d, 5d, and 10d forward returns
#   using cross-sectional Spearman Rank IC and t-statistics (no scipy required).
#   Also prints forward return breakdown by buildup type (LB / SC / SB / LU).
#
#   Env: CACHE_DIR | START_DATE | GCP_SA_JSON (opt) | SHEET_ID (opt)
#   Usage: python factor_ic_scan.py
# ==================================================================================
import os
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
HORIZONS  = (1, 3, 5, 10)
SCAN_TAB  = "Factor IC Scan"

BU_MAP = {"lng_bld": "LB", "sht_cov": "SC", "sht_bld": "SB", "lng_unv": "LU"}
BU_DIR = {"LB": 1.0, "SC": 0.5, "SB": -1.0, "LU": -0.5}


def load_engine():
    G = {}
    exec(compile(open(os.path.join(HERE, "conviction_engine.py")).read(), "conviction_engine.py", "exec"), G)
    os.makedirs(CACHE_DIR, exist_ok=True)
    G["CACHE"] = CACHE_DIR

    for fn in ("md_raw.parquet", "md_members.json"):
        dst = os.path.join(CACHE_DIR, fn)
        src = os.path.join(HERE, "seed", fn)
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copy(src, dst)

    orig_fin = G["_finalize_md"]
    def _safe_finalize_md(raw, start, *args, **kwargs):
        if not raw.empty:
            raw = raw.copy()
            for c in ("open", "high", "low", "close", "volume", "delivQty", "delivPct",
                      "oi", "oiChgAbs", "callOI", "putOI", "pcr"):
                if c in raw.columns:
                    raw[c] = pd.to_numeric(raw[c], errors="coerce")
        return orig_fin(raw, start, *args, **kwargs)

    G["_finalize_md"] = _safe_finalize_md
    return G


def _smma_arr(v: np.ndarray, n: int = 7) -> np.ndarray:
    o = np.full(len(v), np.nan)
    if len(v) < n:
        return o
    o[n - 1] = np.nanmean(v[:n])
    for i in range(n, len(v)):
        o[i] = (o[i - 1] * (n - 1) + v[i]) / n
    return o


def build_factor_panel(G: dict, md: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    for sym, g in md.sort_values(["symbol", "date"]).groupby("symbol"):
        g = g.reset_index(drop=True)
        n = len(g)
        cl = pd.to_numeric(g["close"], errors="coerce").to_numpy(float)
        hi = pd.to_numeric(g["high"], errors="coerce").to_numpy(float)
        lo = pd.to_numeric(g["low"], errors="coerce").to_numpy(float)
        vol = pd.to_numeric(g["volume"], errors="coerce").to_numpy(float)
        deliv = pd.to_numeric(g["delivPct"], errors="coerce").to_numpy(float)
        oi = pd.to_numeric(g["oi"], errors="coerce").to_numpy(float)
        pxc = pd.to_numeric(g["pxChg"], errors="coerce").to_numpy(float)
        oic = pd.to_numeric(g["oiChg"], errors="coerce").to_numpy(float)
        pcr = pd.to_numeric(g["pcr"], errors="coerce").to_numpy(float)

        cl_s = pd.Series(cl)
        oi_s = pd.Series(oi)
        vol_s = pd.Series(vol)
        del_s = pd.Series(deliv)
        pcr_s = pd.Series(pcr)

        sm7 = _smma_arr(cl, 7)
        ma20 = cl_s.rolling(20, min_periods=10).mean().to_numpy()
        slopes = np.full(n, np.nan)
        for i in range(9, n):
            if np.isfinite(sm7[i]) and np.isfinite(sm7[i - 2]) and sm7[i - 2] > 0:
                slopes[i] = math.degrees(math.atan((sm7[i] / sm7[i - 2] - 1.0) * 100.0 / 2.0))

        er10 = np.full(n, np.nan)
        for i in range(10, n):
            path = float(np.nansum(np.abs(np.diff(cl[i - 10 : i + 1]))))
            er10[i] = abs(cl[i] - cl[i - 10]) / path if path > 0 else np.nan

        bu_codes = [BU_MAP.get(G["_bu"](p, o), "") for p, o in zip(pxc, oic)]
        bu_dir = pd.Series([BU_DIR.get(b, np.nan) for b in bu_codes])

        rng = np.where((hi - lo) > 0, hi - lo, np.nan)
        vol_med = vol_s.rolling(20, min_periods=5).median().to_numpy()
        del_avg = del_s.rolling(20, min_periods=5).mean().to_numpy()

        df = pd.DataFrame({
            "date": g["date"],
            "symbol": sym,
            "bu_code": bu_codes,
            "pxChg_1d": pxc,
            "ret_3d": (cl_s / cl_s.shift(3) - 1.0) * 100.0,
            "ret_5d": (cl_s / cl_s.shift(5) - 1.0) * 100.0,
            "ret_10d": (cl_s / cl_s.shift(10) - 1.0) * 100.0,
            "dist_smma7": (cl / sm7 - 1.0) * 100.0,
            "dist_ma20": (cl / ma20 - 1.0) * 100.0,
            "smma7_slope": slopes,
            "er10": er10,
            "close_pos": (cl - lo) / rng,
            "oiChg_1d": oic,
            "oi_chg_5d": (oi_s / oi_s.shift(5) - 1.0) * 100.0,
            "bu_dir_1d": bu_dir,
            "bu_sum_5d": bu_dir.fillna(0.0).rolling(5, min_periods=3).sum(),
            "oi_px_coil": np.clip(oic / (np.abs(pxc) + 0.3), -20, 20),
            "volx_20d": np.where(vol_med > 0, vol / vol_med, np.nan),
            "deliv_pct": deliv,
            "delivx_20d": np.where(del_avg > 0, deliv / del_avg, np.nan),
            "pcr": pcr,
            "pcr_chg_5d": pcr_s - pcr_s.shift(5),
        })

        for h in HORIZONS:
            df[f"fwd_{h}d"] = (cl_s.shift(-h) / cl_s - 1.0) * 100.0

        frames.append(df)

    factors = [
        "pxChg_1d", "ret_3d", "ret_5d", "ret_10d", "dist_smma7", "dist_ma20",
        "smma7_slope", "er10", "close_pos", "oiChg_1d", "oi_chg_5d", "bu_dir_1d",
        "bu_sum_5d", "oi_px_coil", "volx_20d", "deliv_pct", "delivx_20d", "pcr", "pcr_chg_5d",
    ]
    return pd.concat(frames, ignore_index=True), factors


def run_ic_scan(panel: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    rows = []
    grouped = list(panel.groupby("date"))
    for f in factors:
        rec = {"factor": f}
        for h in HORIZONS:
            col = f"fwd_{h}d"
            ics = []
            for _, grp in grouped:
                sub = grp[[f, col]].dropna()
                if len(sub) >= 30 and sub[f].nunique() > 5:
                    ic = sub[f].rank().corr(sub[col].rank())
                    if pd.notna(ic):
                        ics.append(float(ic))
            if ics:
                m = float(np.mean(ics))
                sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1.0
                t = m / (sd / math.sqrt(len(ics))) if sd > 0 else 0.0
                rec[f"IC_{h}d"] = round(m, 4)
                rec[f"t_{h}d"] = round(t, 2)
            else:
                rec[f"IC_{h}d"] = np.nan
                rec[f"t_{h}d"] = np.nan
        rows.append(rec)

    res = pd.DataFrame(rows)
    res["abs_t5"] = res["t_5d"].abs()
    res = res.sort_values("abs_t5", ascending=False).drop(columns=["abs_t5"]).reset_index(drop=True)
    return res


def buildup_breakdown(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code in ("LB", "SC", "LU", "SB"):
        sub = panel[panel["bu_code"] == code]
        rec = {"buildup": code, "obs": len(sub)}
        for h in HORIZONS:
            s = sub[f"fwd_{h}d"].dropna()
            rec[f"avg_{h}d%"] = round(float(s.mean()), 3) if len(s) else np.nan
            rec[f"win_{h}d%"] = round(float((s > 0).mean() * 100.0), 1) if len(s) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def write_sheet(ic_df: pd.DataFrame, bu_df: pd.DataFrame):
    sa = os.environ.get("GCP_SA_JSON", "").strip()
    sid = os.environ.get("SHEET_ID", "").strip()
    if not sa or not sid:
        return
    creds = Credentials.from_service_account_info(
        json.loads(sa), scopes=["https://www.googleapis.com/auth/spreadsheets"]
    )
    sh = gspread.authorize(creds).open_by_key(sid)
    try:
        ws = sh.worksheet(SCAN_TAB); ws.clear()
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=SCAN_TAB, rows=60, cols=15)

    ic_vals = [list(ic_df.columns)] + ic_df.astype(object).where(pd.notna(ic_df), "").values.tolist()
    bu_vals = [list(bu_df.columns)] + bu_df.astype(object).where(pd.notna(bu_df), "").values.tolist()
    blank = [[""] * len(ic_df.columns)]
    ws.update(values=ic_vals + blank + bu_vals, range_name="A1", value_input_option="USER_ENTERED")
    print(f"Published results to Google Sheet tab '{SCAN_TAB}'.")


def main():
    G = load_engine()
    today = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
    md = G["build_masterdata_pit_fast"](START, today, full=False)
    panel, factors = build_factor_panel(G, md)

    ic_df = run_ic_scan(panel, factors)
    bu_df = buildup_breakdown(panel)

    print("\n================ SINGLE-FACTOR RANK IC SCAN (SORTED BY |t_5d|) ================")
    print(ic_df.to_string(index=False))
    print("\n================ BUILDUP FORWARD RETURN BREAKDOWN ================")
    print(bu_df.to_string(index=False))

    write_sheet(ic_df, bu_df)


if __name__ == "__main__":
    main()

