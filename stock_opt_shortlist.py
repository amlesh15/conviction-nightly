# ==================================================================================
# LEAN STOCK OPTIONS SHORTLIST & BACKTESTER (NSE Bhavcopy Cache -> Google Sheet)
#   Zero conviction score. Purely driven by:
#     1. Liquidity Gate (Top N stocks by front-month total Option OI)
#     2. SMMA7 Trend (Dist from SMMA7 %, SMMA7 slope°, Slope chg°)
#     3. Futures Buildup (latest + last 3 sessions: LB / SC / SB / LU)
#     4. Option Chain Migration (COP & POP 3-day shift %, Call/Put Wall 1 & Squeeze)
#
#   Modes:
#     - Shortlist mode (default): generates Top CE & PE shortlist for latest (or --asof) date
#       Writes tab: "Stock Opt Shortlist"
#     - Backtest mode (--backtest --start YYYY-MM-DD --end YYYY-MM-DD):
#       Replays every session chronologically (zero lookahead) and scores 3d/5d outcomes.
#       Writes tabs: "Stock Opt Backtest" & "Stock Opt BT Trades"
#
#   Usage:
#     python stock_opt_shortlist.py
#     python stock_opt_shortlist.py --asof 2026-12-24
#     python stock_opt_shortlist.py --backtest --start 2026-10-28 --end 2026-11-26
# ==================================================================================
import os
import sys
import json
import math
import shutil
import argparse
import numpy as np
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.abspath(os.path.expanduser(os.environ.get("CACHE_DIR", "~/fno_cache")))

# ── OPTIMIZABLE PARAMETERS (tune these after reviewing backtest results) ──
CFG = {
    "top_liquid": 60,          # keep top N F&O stocks by front-month total option OI
    "smma_n": 7,               # Wilder SMMA period
    "min_slope_deg": 15.0,     # minimum |SMMA7 slope°| to confirm trend
    "max_dist_smma_pct": 6.0,  # avoid chasing stocks >6% extended from SMMA7
    "min_bu_3d": 2,            # at least 2 of last 3 sessions aligned in buildup direction
    "cop_pop_win": 3,          # 3-session lookback for COP & POP migration %
    "strike_band_pct": 0.15,   # compute COP/POP/Walls within ±15% of spot
    "squeeze_prox_pct": 2.0,   # within 2% of Call/Put Wall 1 with negative COI => SQUEEZE
    "max_per_side": 6,         # final shortlist cap: Top 6 CE + Top 6 PE
    # Backtest outcome parameters
    "bt_horizon_days": 5,      # forward holding window (trading days)
    "bt_target_pct": 4.0,      # +4% underlying move = WIN
    "bt_stop_pct": 2.5,        # -2.5% underlying move = LOSS
}

BU_MAP = {"lng_bld": "LB", "sht_cov": "SC", "sht_bld": "SB", "lng_unv": "LU"}
SHORTLIST_TAB = "Stock Opt Shortlist"
BT_SUMMARY_TAB = "Stock Opt Backtest"
BT_TRADES_TAB = "Stock Opt BT Trades"


# ─────────────────────────── 1. ENGINE & CACHE LOADER ───────────────────────────
def load_engine():
    G = {}
    eng_path = os.path.join(HERE, "conviction_engine.py")
    exec(compile(open(eng_path).read(), "conviction_engine.py", "exec"), G)
    os.makedirs(CACHE_DIR, exist_ok=True)
    G["CACHE"] = CACHE_DIR

    # Seed cache from repo if empty (same as run_nightly.py)
    for fn in ("md_raw.parquet", "md_members.json"):
        dst = os.path.join(CACHE_DIR, fn)
        src = os.path.join(HERE, "seed", fn)
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copy(src, dst)

    # Coerce numeric columns before _finalize_md (prevents None-float TypeError)
    orig_fin = G["_finalize_md"]
    def safe_fin(raw, start, *args, **kwargs):
        if not raw.empty:
            raw = raw.copy()
            for c in ("open", "high", "low", "close", "volume", "delivQty", "delivPct",
                      "oi", "oiChgAbs", "callOI", "putOI", "pcr"):
                if c in raw.columns:
                    raw[c] = pd.to_numeric(raw[c], errors="coerce")
        return orig_fin(raw, start, *args, **kwargs)
    G["_finalize_md"] = safe_fin
    return G


# ─────────────────────────── 2. OPTION CHAIN METRICS (COP / POP / WALLS) ───────────────────────────
def _front_expiry(fut_df: pd.DataFrame, date_str: str, G: dict):
    exps = sorted(fut_df["XpryDt"].unique())
    dd = pd.to_datetime(date_str)
    for e in exps:
        if dd <= G["_biz_before"](pd.to_datetime(e), G["ROLL_BUF"]):
            return e
    return exps[-1]


def extract_option_metrics_day(G: dict, date_str: str, spot_map: dict[str, float]) -> pd.DataFrame:
    """Computes COP, POP, Call Wall 1, Put Wall 1, Wall COI, and Total Opt OI for all F&O stocks on `date_str`."""
    fo = G["get_fo_bhav"](date_str)
    if fo is None or fo.empty:
        return pd.DataFrame()

    fut = fo[fo["FinInstrmTp"] == "STF"]
    opt = fo[fo["FinInstrmTp"] == "STO"]
    if fut.empty or opt.empty:
        return pd.DataFrame()

    front = _front_expiry(fut, date_str, G)
    of = opt[opt["XpryDt"] == front].copy()
    if of.empty:
        return pd.DataFrame()

    for c in ("StrkPric", "OpnIntrst", "ChngInOpnIntrst"):
        if c in of.columns:
            of[c] = pd.to_numeric(of[c], errors="coerce").fillna(0.0)

    band = CFG["strike_band_pct"]
    recs = []
    for sym, g in of.groupby("TckrSymb"):
        spot = spot_map.get(sym)
        if not spot or spot <= 0:
            continue

        lo_k, hi_k = spot * (1.0 - band), spot * (1.0 + band)
        gb = g[(g["StrkPric"] >= lo_k) & (g["StrkPric"] <= hi_k)]
        if gb.empty:
            continue

        ce = gb[gb["OptnTp"] == "CE"]
        pe = gb[gb["OptnTp"] == "PE"]

        ce_oi_sum = float(ce["OpnIntrst"].sum())
        pe_oi_sum = float(pe["OpnIntrst"].sum())
        tot_opt_oi = ce_oi_sum + pe_oi_sum
        if tot_opt_oi <= 0:
            continue

        cop = float((ce["StrkPric"] * ce["OpnIntrst"]).sum() / ce_oi_sum) if ce_oi_sum > 0 else np.nan
        pop = float((pe["StrkPric"] * pe["OpnIntrst"]).sum() / pe_oi_sum) if pe_oi_sum > 0 else np.nan

        # OTM Call Wall 1 (Resistance >= spot) & OTM Put Wall 1 (Support <= spot)
        otm_ce = ce[ce["StrkPric"] >= spot].sort_values("OpnIntrst", ascending=False)
        otm_pe = pe[pe["StrkPric"] <= spot].sort_values("OpnIntrst", ascending=False)

        cw1 = float(otm_ce.iloc[0]["StrkPric"]) if len(otm_ce) else np.nan
        cw1_coi = float(otm_ce.iloc[0]["ChngInOpnIntrst"]) if len(otm_ce) else 0.0
        pw1 = float(otm_pe.iloc[0]["StrkPric"]) if len(otm_pe) else np.nan
        pw1_coi = float(otm_pe.iloc[0]["ChngInOpnIntrst"]) if len(otm_pe) else 0.0

        recs.append({
            "date": date_str,
            "symbol": sym,
            "tot_opt_oi": tot_opt_oi,
            "cop": cop,
            "pop": pop,
            "call_wall1": cw1,
            "cw1_coi": cw1_coi,
            "put_wall1": pw1,
            "pw1_coi": pw1_coi,
        })

    return pd.DataFrame(recs)


# ─────────────────────────── 3. SMMA7 + BUILDUP + COP/POP FEATURES ───────────────────────────
def _smma_arr(v: np.ndarray, n: int) -> np.ndarray:
    o = np.full(len(v), np.nan)
    if len(v) < n:
        return o
    o[n - 1] = np.nanmean(v[:n])
    for i in range(n, len(v)):
        o[i] = (o[i - 1] * (n - 1) + v[i]) / n
    return o


def build_lean_panel(G: dict, md: pd.DataFrame, target_dates: list[str]) -> pd.DataFrame:
    """Builds the lean feature panel (SMMA7, Buildups, COP/POP migration, Walls) for `target_dates`."""
    all_dates = sorted(md["date"].unique())
    if not target_dates:
        return pd.DataFrame()

    # Need `cop_pop_win` prior trading days before the earliest target date for COP/POP shift
    first_idx = max(0, all_dates.index(target_dates[0]) - CFG["cop_pop_win"] - 1)
    last_idx = all_dates.index(target_dates[-1])
    opt_dates = all_dates[first_idx : last_idx + 1]

    print(f"Extracting strike-level COP/POP/Walls for {len(opt_dates)} session(s) [{opt_dates[0]} .. {opt_dates[-1]}] ...")
    opt_frames = []
    for d in opt_dates:
        day_md = md[md["date"] == d]
        spot_map = dict(zip(day_md["symbol"], day_md["close"]))
        odf = extract_option_metrics_day(G, d, spot_map)
        if not odf.empty:
            opt_frames.append(odf)
    opt_all = pd.concat(opt_frames, ignore_index=True) if opt_frames else pd.DataFrame()

    # Compute SMMA7, Dist SMMA7%, SMMA7 slope°, Slope chg°, Buildup & 3d buildup counts per symbol
    smma_n = CFG["smma_n"]
    w_cp = CFG["cop_pop_win"]
    out_rows = []

    for sym, g in md.sort_values(["symbol", "date"]).groupby("symbol"):
        g = g.reset_index(drop=True)
        cl = g["close"].to_numpy(float)
        vol = g["volume"].to_numpy(float)
        pxc = g["pxChg"].to_numpy(float)
        oic = g["oiChg"].to_numpy(float)
        sm = _smma_arr(cl, smma_n)

        bu = [BU_MAP.get(G["_bu"](p, o), "") for p, o in zip(pxc, oic)]
        g["bu"] = bu
        g["smma7"] = sm
        g["dist_smma7"] = (cl / sm - 1.0) * 100.0

        # SMMA7 slope° (T vs T-2, %/session -> degrees) and Slope chg°
        slopes = np.full(len(g), np.nan)
        for i in range(smma_n + 1, len(g)):
            if np.isfinite(sm[i]) and np.isfinite(sm[i - 2]) and sm[i - 2] > 0:
                slopes[i] = math.degrees(math.atan((sm[i] / sm[i - 2] - 1.0) * 100.0 / 2.0))
        g["smma7_slope"] = slopes
        g["slope_chg"] = pd.Series(slopes).diff().to_numpy()

        # Volume multiple vs 20d SMA
        vsma = pd.Series(vol).rolling(20, min_periods=5).mean().to_numpy()
        g["volx"] = np.where(vsma > 0, vol / vsma, np.nan)

        # Last-3 buildup alignment counts & strip
        bull3 = [sum(1 for x in bu[max(0, i - 2) : i + 1] if x in ("LB", "SC")) for i in range(len(g))]
        bear3 = [sum(1 for x in bu[max(0, i - 2) : i + 1] if x in ("SB", "LU")) for i in range(len(g))]
        bu3_str = ["-".join(bu[max(0, i - 2) : i + 1]) for i in range(len(g))]
        g["bull3"] = bull3
        g["bear3"] = bear3
        g["bu_3d"] = bu3_str

        out_rows.append(g)

    panel = pd.concat(out_rows, ignore_index=True)

    if not opt_all.empty:
        opt_all = opt_all.sort_values(["symbol", "date"]).reset_index(drop=True)
        opt_all["dcop_pct"] = opt_all.groupby("symbol")["cop"].transform(lambda s: (s / s.shift(w_cp) - 1.0) * 100.0)
        opt_all["dpop_pct"] = opt_all.groupby("symbol")["pop"].transform(lambda s: (s / s.shift(w_cp) - 1.0) * 100.0)
        panel = panel.merge(opt_all, on=["date", "symbol"], how="left")
    else:
        for c in ("tot_opt_oi", "cop", "pop", "call_wall1", "cw1_coi", "put_wall1", "pw1_coi", "dcop_pct", "dpop_pct"):
            panel[c] = np.nan

    return panel


# ─────────────────────────── 4. SHORTLIST GENERATOR ───────────────────────────
def generate_shortlist_for_day(day_df: pd.DataFrame) -> pd.DataFrame:
    """Applies the lean liquidity + SMMA7 + Buildup + COP/POP rules for a single session."""
    d = day_df.dropna(subset=["tot_opt_oi", "close", "smma7", "smma7_slope", "dcop_pct", "dpop_pct"]).copy()
    if d.empty:
        return pd.DataFrame()

    # 1. Liquidity Gate: Top N stocks by front-month total option OI
    d = d.sort_values("tot_opt_oi", ascending=False).head(CFG["top_liquid"]).copy()

    d["dist_cw_pct"] = (d["call_wall1"] / d["close"] - 1.0) * 100.0
    d["dist_pw_pct"] = (d["close"] / d["put_wall1"] - 1.0) * 100.0

    prox = CFG["squeeze_prox_pct"]
    d["ce_squeeze"] = (d["dist_cw_pct"] <= prox) & (d["cw1_coi"] < 0)
    d["pe_squeeze"] = (d["dist_pw_pct"] <= prox) & (d["pw1_coi"] < 0)

    min_slp = CFG["min_slope_deg"]
    max_ext = CFG["max_dist_smma_pct"]
    min_bu = CFG["min_bu_3d"]

    # 2. Lean CALL Shortlist
    ce_mask = (
        (d["dist_smma7"] > 0) & (d["dist_smma7"] <= max_ext)
        & (d["smma7_slope"] >= min_slp)
        & (d["bu"].isin(["LB", "SC"])) & (d["bull3"] >= min_bu)
        & (d["dcop_pct"] > 0) & (d["dpop_pct"] > 0)
    )
    ce = d[ce_mask].copy()
    if not ce.empty:
        ce["side"] = "BUY CE"
        ce["wall_note"] = np.where(ce["ce_squeeze"], "CE SQUEEZE", "OPEN")
        ce["rank_score"] = (
            ce["smma7_slope"].clip(0, 60) / 60.0 * 35.0
            + (ce["dcop_pct"] + ce["dpop_pct"]).clip(0, 8) / 8.0 * 35.0
            + ce["oiChg"].fillna(0).clip(0, 10) / 10.0 * 20.0
            + np.where(ce["ce_squeeze"], 10.0, 0.0)
        ).round(1)
        ce = ce.sort_values("rank_score", ascending=False).head(CFG["max_per_side"])

    # 3. Lean PUT Shortlist
    pe_mask = (
        (d["dist_smma7"] < 0) & (d["dist_smma7"] >= -max_ext)
        & (d["smma7_slope"] <= -min_slp)
        & (d["bu"].isin(["SB", "LU"])) & (d["bear3"] >= min_bu)
        & (d["dcop_pct"] < 0) & (d["dpop_pct"] < 0)
    )
    pe = d[pe_mask].copy()
    if not pe.empty:
        pe["side"] = "BUY PE"
        pe["wall_note"] = np.where(pe["pe_squeeze"], "PE SQUEEZE", "OPEN")
        pe["rank_score"] = (
            (-pe["smma7_slope"]).clip(0, 60) / 60.0 * 35.0
            + (-(pe["dcop_pct"] + pe["dpop_pct"])).clip(0, 8) / 8.0 * 35.0
            + pe["oiChg"].fillna(0).clip(0, 10) / 10.0 * 20.0
            + np.where(pe["pe_squeeze"], 10.0, 0.0)
        ).round(1)
        pe = pe.sort_values("rank_score", ascending=False).head(CFG["max_per_side"])

    res = pd.concat([ce, pe], ignore_index=True)
    if res.empty:
        return res

    cols = [
        "date", "side", "symbol", "rank_score", "close", "pxChg", "oiChg",
        "bu", "bu_3d", "dist_smma7", "smma7_slope", "slope_chg", "volx",
        "cop", "dcop_pct", "pop", "dpop_pct",
        "call_wall1", "dist_cw_pct", "put_wall1", "dist_pw_pct", "wall_note",
    ]
    out = res[cols].copy()
    for c in ("close", "pxChg", "oiChg", "dist_smma7", "smma7_slope", "slope_chg", "volx",
              "cop", "dcop_pct", "pop", "dpop_pct", "dist_cw_pct", "dist_pw_pct"):
        out[c] = out[c].round(2)
    return out


# ─────────────────────────── 5. BACKTESTER (E.G. NOVEMBER EXPIRY) ───────────────────────────
def run_backtest(panel: pd.DataFrame, start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluates daily shortlist picks over [start_date, end_date] using forward 3d/5d spot moves."""
    bt_dates = sorted([d for d in panel["date"].unique() if start_date <= d <= end_date])
    H = CFG["bt_horizon_days"]
    tgt = CFG["bt_target_pct"]
    stp = CFG["bt_stop_pct"]

    # Index future OHLC by symbol for fast forward lookup
    by_sym = {sym: g.sort_values("date").reset_index(drop=True) for sym, g in panel.groupby("symbol")}
    trades = []

    for d in bt_dates:
        picks = generate_shortlist_for_day(panel[panel["date"] == d])
        if picks.empty:
            continue
        for _, r in picks.iterrows():
            sym = r["symbol"]
            sign = 1.0 if r["side"] == "BUY CE" else -1.0
            sg = by_sym[sym]
            idx_list = sg.index[sg["date"] == d].tolist()
            if not idx_list:
                continue
            i = idx_list[0]
            if i + 1 >= len(sg):
                continue

            entry = float(sg.at[i, "close"])
            fwd = sg.iloc[i + 1 : min(len(sg), i + 1 + H)]
            if fwd.empty:
                continue

            ret_3d = round(sign * (float(fwd.iloc[min(2, len(fwd) - 1)]["close"]) / entry - 1.0) * 100.0, 2)
            ret_5d = round(sign * (float(fwd.iloc[-1]["close"]) / entry - 1.0) * 100.0, 2)

            if sign > 0:
                mfe = round((float(fwd["high"].max()) / entry - 1.0) * 100.0, 2)
                mae = round((float(fwd["low"].min()) / entry - 1.0) * 100.0, 2)
            else:
                mfe = round((1.0 - float(fwd["low"].min()) / entry) * 100.0, 2)
                mae = round((1.0 - float(fwd["high"].max()) / entry) * 100.0, 2)

            outcome = "TIMEOUT"
            for _, fr in fwd.iterrows():
                up_hit = (float(fr["high"]) / entry - 1.0) * 100.0 >= (tgt if sign > 0 else stp)
                dn_hit = (1.0 - float(fr["low"]) / entry) * 100.0 >= (stp if sign > 0 else tgt)
                if sign > 0:
                    if up_hit and not dn_hit: outcome = "WIN"; break
                    if dn_hit and not up_hit: outcome = "LOSS"; break
                    if up_hit and dn_hit: outcome = "WIN" if (float(fr["close"]) >= entry) else "LOSS"; break
                else:
                    if dn_hit and not up_hit: outcome = "WIN"; break
                    if up_hit and not dn_hit: outcome = "LOSS"; break
                    if up_hit and dn_hit: outcome = "WIN" if (float(fr["close"]) <= entry) else "LOSS"; break

            trades.append({
                "date": d,
                "side": r["side"],
                "symbol": sym,
                "rank_score": r["rank_score"],
                "entry": round(entry, 2),
                "bu_3d": r["bu_3d"],
                "dist_smma7": r["dist_smma7"],
                "smma7_slope": r["smma7_slope"],
                "dcop_pct": r["dcop_pct"],
                "dpop_pct": r["dpop_pct"],
                "wall_note": r["wall_note"],
                "ret_3d%": ret_3d,
                "ret_5d%": ret_5d,
                "mfe_5d%": mfe,
                "mae_5d%": mae,
                f"rr_{tgt}_{stp}": outcome,
            })

    trades_df = pd.DataFrame(trades)
    rr_col = f"rr_{tgt}_{stp}"

    def _agg(label: str, sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"scope": label, "picks": 0, "wins": 0, "losses": 0, "rr_win%": 0.0,
                    "dir_5d_win%": 0.0, "avg_3d%": 0.0, "avg_5d%": 0.0, "avg_mfe%": 0.0, "avg_mae%": 0.0}
        w = int((sub[rr_col] == "WIN").sum())
        l = int((sub[rr_col] == "LOSS").sum())
        return {
            "scope": label,
            "picks": len(sub),
            "wins": w,
            "losses": l,
            "rr_win%": round(100.0 * w / (w + l), 1) if (w + l) else 0.0,
            "dir_5d_win%": round(100.0 * (sub["ret_5d%"] > 0).mean(), 1),
            "avg_3d%": round(float(sub["ret_3d%"].mean()), 2),
            "avg_5d%": round(float(sub["ret_5d%"].mean()), 2),
            "avg_mfe%": round(float(sub["mfe_5d%"].mean()), 2),
            "avg_mae%": round(float(sub["mae_5d%"].mean()), 2),
        }

    summary_rows = [
        _agg("OVERALL", trades_df),
        _agg("BUY CE", trades_df[trades_df["side"] == "BUY CE"] if not trades_df.empty else trades_df),
        _agg("BUY PE", trades_df[trades_df["side"] == "BUY PE"] if not trades_df.empty else trades_df),
    ]
    return pd.DataFrame(summary_rows), trades_df


# ─────────────────────────── 6. GOOGLE SHEETS WRITER ───────────────────────────
def write_sheet_tab(title: str, df: pd.DataFrame):
    sa = os.environ.get("GCP_SA_JSON", "").strip()
    sid = os.environ.get("SHEET_ID", "").strip()
    if not sa or not sid:
        print(f"GCP_SA_JSON/SHEET_ID not set — skipped writing '{title}'.")
        return
    creds = Credentials.from_service_account_info(
        json.loads(sa), scopes=["https://www.googleapis.com/auth/spreadsheets"]
    )
    sh = gspread.authorize(creds).open_by_key(sid)
    d = df.astype(object).where(pd.notna(df), "")
    rows, cols = max(len(d) + 10, 20), max(len(d.columns) + 2, 10)
    try:
        ws = sh.worksheet(title); ws.clear(); ws.resize(rows=rows, cols=cols)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=rows, cols=cols)
    ws.update(values=[list(d.columns)] + d.values.tolist(), range_name="A1", value_input_option="USER_ENTERED")
    try:
        ws.freeze(rows=1)
    except Exception:
        pass
    print(f"Updated Google Sheet tab '{title}' ({len(d)} rows).")


# ─────────────────────────── 7. CLI ENTRYPOINT ───────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Lean Stock Options Shortlist & Backtester")
    ap.add_argument("--asof", default="", help="Generate shortlist as of YYYY-MM-DD (default: latest session)")
    ap.add_argument("--backtest", action="store_true", help="Run historical backtest over --start .. --end")
    ap.add_argument("--start", default="2026-10-28", help="Backtest start date YYYY-MM-DD (default: Nov expiry start)")
    ap.add_argument("--end", default="2026-11-26", help="Backtest end date YYYY-MM-DD (default: Nov expiry end)")
    args = ap.parse_args()

    G = load_engine()
    today = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d")
    start_md = os.environ.get("START_DATE", "2023-08-01")
    md = G["build_masterdata_pit_fast"](start_md, today, full=False)
    all_dates = sorted(md["date"].unique())

    if args.backtest:
        bt_dates = [d for d in all_dates if args.start <= d <= args.end]
        if not bt_dates:
            sys.exit(f"No trading sessions found in masterdata between {args.start} and {args.end}.")
        panel = build_lean_panel(G, md, bt_dates)
        summary_df, trades_df = run_backtest(panel, args.start, args.end)
        print(f"\n================ BACKTEST SUMMARY ({args.start} .. {args.end}) ================")
        print(summary_df.to_string(index=False))
        if not trades_df.empty:
            print("\n================ SAMPLE TRADES (LATEST 20) ================")
            print(trades_df.tail(20).to_string(index=False))
            trades_df.to_csv("stock_opt_bt_trades.csv", index=False)
        summary_df.to_csv("stock_opt_bt_summary.csv", index=False)
        write_sheet_tab(BT_SUMMARY_TAB, summary_df)
        write_sheet_tab(BT_TRADES_TAB, trades_df)
    else:
        target = args.asof.strip() if args.asof.strip() else all_dates[-1]
        if target not in all_dates:
            sys.exit(f"Date {target} not found in masterdata (latest available: {all_dates[-1]}).")
        panel = build_lean_panel(G, md, [target])
        shortlist = generate_shortlist_for_day(panel[panel["date"] == target])
        print(f"\n================ STOCK OPTIONS SHORTLIST ({target}) ================")
        if shortlist.empty:
            print("No stocks passed all lean filters today.")
            shortlist = pd.DataFrame([{"date": target, "side": "NONE", "symbol": "(no qualifying stocks)"}])
        else:
            print(shortlist.to_string(index=False))
        shortlist.to_csv("stock_opt_shortlist.csv", index=False)
        write_sheet_tab(SHORTLIST_TAB, shortlist)


if __name__ == "__main__":
    main()

