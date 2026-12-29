# ==================================================================================
# LEAN STOCK OPTIONS SHORTLIST & OPTION-PREMIUM BACKTESTER (NSE Bhavcopy -> Sheet)
#   Zero conviction score. Purely driven by:
#     1. Liquidity Gate (Top N stocks by front-month total Option OI)
#     2. SMMA7 Trend (Dist from SMMA7 %, SMMA7 slope°, Slope chg°)
#     3. Futures Buildup (latest + last 3 sessions: LB / SC / SB / LU)
#     4. Option Chain Migration (COP & POP 3-day shift %, Call/Put Wall 1 & Squeeze)
#
#   Backtest tracks ACTUAL ATM option contract OHLC from NSE F&O Bhavcopy (STO):
#     - Exact expiry, strike, CE/PE, option entry price, option exit price, exit date,
#       exit reason (TARGET / STOP / TIME_EXIT), option P&L %, MFE %, MAE %, WIN/LOSS.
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
    # Backtest option-contract outcome parameters
    "bt_horizon_days": 5,      # max holding window (trading days)
    "bt_opt_target_pct": 30.0, # +30% option premium gain = WIN (TARGET)
    "bt_opt_stop_pct": 20.0,   # -20% option premium loss = LOSS (STOP)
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

    for fn in ("md_raw.parquet", "md_members.json"):
        dst = os.path.join(CACHE_DIR, fn)
        src = os.path.join(HERE, "seed", fn)
        if not os.path.exists(dst) and os.path.exists(src):
            shutil.copy(src, dst)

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


# ─────────────────────────── 2. OPTION CHAIN METRICS & PRICE BOOK ───────────────────────────
def _front_expiry(fut_df: pd.DataFrame, date_str: str, G: dict) -> str:
    exps = sorted(fut_df["XpryDt"].astype(str).unique())
    dd = pd.to_datetime(date_str)
    for e in exps:
        if dd <= G["_biz_before"](pd.to_datetime(e), G["ROLL_BUF"]):
            return e
    return exps[-1]


def extract_option_day(G: dict, date_str: str, spot_map: dict[str, float]) -> tuple[pd.DataFrame, dict]:
    """
    Returns:
      1) Per-symbol option metrics DataFrame (expiry, atm_strike, atm_ce_ltp, atm_pe_ltp, COP, POP, Walls)
      2) Price book dict: {(date, symbol, expiry, opt_type, strike): (open, high, low, close)}
    """
    fo = G["get_fo_bhav"](date_str)
    if fo is None or fo.empty:
        return pd.DataFrame(), {}

    fut = fo[fo["FinInstrmTp"] == "STF"]
    opt = fo[fo["FinInstrmTp"] == "STO"].copy()
    if fut.empty or opt.empty:
        return pd.DataFrame(), {}

    opt["XpryDt"] = opt["XpryDt"].astype(str)
    for c in ("StrkPric", "OpnIntrst", "ChngInOpnIntrst", "OpnPric", "HghPric", "LwPric", "ClsPric"):
        if c in opt.columns:
            opt[c] = pd.to_numeric(opt[c], errors="coerce").fillna(0.0)

    # Store OHLC for ALL expiries on this date so open trades across roll dates can still exit cleanly
    price_book = {}
    for sym, exp, otp, k, op, hi, lo, cl in zip(
        opt["TckrSymb"], opt["XpryDt"], opt["OptnTp"], opt["StrkPric"],
        opt["OpnPric"], opt["HghPric"], opt["LwPric"], opt["ClsPric"]
    ):
        if cl > 0:
            price_book[(date_str, str(sym), str(exp), str(otp), float(k))] = (
                float(op), float(hi if hi > 0 else cl), float(lo if lo > 0 else cl), float(cl)
            )

    front = _front_expiry(fut, date_str, G)
    of = opt[opt["XpryDt"] == front]
    if of.empty:
        return pd.DataFrame(), price_book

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

        # Exact ATM strike (closest traded strike with ClsPric > 0)
        ce_live = ce[ce["ClsPric"] > 0]
        pe_live = pe[pe["ClsPric"] > 0]
        atm_ce_k = float(ce_live.iloc[(ce_live["StrkPric"] - spot).abs().argsort().iloc[0]]["StrkPric"]) if len(ce_live) else np.nan
        atm_pe_k = float(pe_live.iloc[(pe_live["StrkPric"] - spot).abs().argsort().iloc[0]]["StrkPric"]) if len(pe_live) else np.nan
        atm_ce_px = price_book.get((date_str, str(sym), front, "CE", atm_ce_k), (0, 0, 0, np.nan))[3] if not math.isnan(atm_ce_k) else np.nan
        atm_pe_px = price_book.get((date_str, str(sym), front, "PE", atm_pe_k), (0, 0, 0, np.nan))[3] if not math.isnan(atm_pe_k) else np.nan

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
            "expiry": front,
            "atm_ce_strike": atm_ce_k,
            "atm_ce_ltp": atm_ce_px,
            "atm_pe_strike": atm_pe_k,
            "atm_pe_ltp": atm_pe_px,
            "tot_opt_oi": tot_opt_oi,
            "cop": cop,
            "pop": pop,
            "call_wall1": cw1,
            "cw1_coi": cw1_coi,
            "put_wall1": pw1,
            "pw1_coi": pw1_coi,
        })

    return pd.DataFrame(recs), price_book


# ─────────────────────────── 3. SMMA7 + BUILDUP + COP/POP FEATURES ───────────────────────────
def _smma_arr(v: np.ndarray, n: int) -> np.ndarray:
    o = np.full(len(v), np.nan)
    if len(v) < n:
        return o
    o[n - 1] = np.nanmean(v[:n])
    for i in range(n, len(v)):
        o[i] = (o[i - 1] * (n - 1) + v[i]) / n
    return o


def build_lean_panel(G: dict, md: pd.DataFrame, target_dates: list[str], forward_pad: int = 0) -> tuple[pd.DataFrame, dict]:
    """Builds the lean feature panel + full option OHLC price book covering target_dates (+ forward_pad days)."""
    all_dates = sorted(md["date"].unique())
    if not target_dates:
        return pd.DataFrame(), {}

    first_idx = max(0, all_dates.index(target_dates[0]) - CFG["cop_pop_win"] - 1)
    last_idx = min(len(all_dates) - 1, all_dates.index(target_dates[-1]) + forward_pad)
    opt_dates = all_dates[first_idx : last_idx + 1]

    print(f"Extracting option chain & premiums for {len(opt_dates)} session(s) [{opt_dates[0]} .. {opt_dates[-1]}] ...")
    opt_frames = []
    full_price_book = {}
    for d in opt_dates:
        day_md = md[md["date"] == d]
        spot_map = dict(zip(day_md["symbol"], day_md["close"]))
        odf, pbook = extract_option_day(G, d, spot_map)
        if not odf.empty:
            opt_frames.append(odf)
        full_price_book.update(pbook)

    opt_all = pd.concat(opt_frames, ignore_index=True) if opt_frames else pd.DataFrame()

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

        slopes = np.full(len(g), np.nan)
        for i in range(smma_n + 1, len(g)):
            if np.isfinite(sm[i]) and np.isfinite(sm[i - 2]) and sm[i - 2] > 0:
                slopes[i] = math.degrees(math.atan((sm[i] / sm[i - 2] - 1.0) * 100.0 / 2.0))
        g["smma7_slope"] = slopes
        g["slope_chg"] = pd.Series(slopes).diff().to_numpy()

        vsma = pd.Series(vol).rolling(20, min_periods=5).mean().to_numpy()
        g["volx"] = np.where(vsma > 0, vol / vsma, np.nan)

        g["bull3"] = [sum(1 for x in bu[max(0, i - 2) : i + 1] if x in ("LB", "SC")) for i in range(len(g))]
        g["bear3"] = [sum(1 for x in bu[max(0, i - 2) : i + 1] if x in ("SB", "LU")) for i in range(len(g))]
        g["bu_3d"] = ["-".join(bu[max(0, i - 2) : i + 1]) for i in range(len(g))]
        out_rows.append(g)

    panel = pd.concat(out_rows, ignore_index=True)

    if not opt_all.empty:
        opt_all = opt_all.sort_values(["symbol", "date"]).reset_index(drop=True)
        opt_all["dcop_pct"] = opt_all.groupby("symbol")["cop"].transform(lambda s: (s / s.shift(w_cp) - 1.0) * 100.0)
        opt_all["dpop_pct"] = opt_all.groupby("symbol")["pop"].transform(lambda s: (s / s.shift(w_cp) - 1.0) * 100.0)
        panel = panel.merge(opt_all, on=["date", "symbol"], how="left")
    else:
        for c in ("expiry", "atm_ce_strike", "atm_ce_ltp", "atm_pe_strike", "atm_pe_ltp",
                  "tot_opt_oi", "cop", "pop", "call_wall1", "cw1_coi", "put_wall1", "pw1_coi", "dcop_pct", "dpop_pct"):
            panel[c] = np.nan

    return panel, full_price_book


# ─────────────────────────── 4. SHORTLIST GENERATOR ───────────────────────────
def generate_shortlist_for_day(day_df: pd.DataFrame) -> pd.DataFrame:
    d = day_df.dropna(subset=["tot_opt_oi", "close", "smma7", "smma7_slope", "dcop_pct", "dpop_pct"]).copy()
    if d.empty:
        return pd.DataFrame()

    d = d.sort_values("tot_opt_oi", ascending=False).head(CFG["top_liquid"]).copy()

    d["dist_cw_pct"] = (d["call_wall1"] / d["close"] - 1.0) * 100.0
    d["dist_pw_pct"] = (d["close"] / d["put_wall1"] - 1.0) * 100.0

    prox = CFG["squeeze_prox_pct"]
    d["ce_squeeze"] = (d["dist_cw_pct"] <= prox) & (d["cw1_coi"] < 0)
    d["pe_squeeze"] = (d["dist_pw_pct"] <= prox) & (d["pw1_coi"] < 0)

    min_slp = CFG["min_slope_deg"]
    max_ext = CFG["max_dist_smma_pct"]
    min_bu = CFG["min_bu_3d"]

    ce_mask = (
        (d["dist_smma7"] > 0) & (d["dist_smma7"] <= max_ext)
        & (d["smma7_slope"] >= min_slp)
        & (d["bu"].isin(["LB", "SC"])) & (d["bull3"] >= min_bu)
        & (d["dcop_pct"] > 0) & (d["dpop_pct"] > 0)
        & d["atm_ce_strike"].notna() & (d["atm_ce_ltp"] > 0)
    )
    ce = d[ce_mask].copy()
    if not ce.empty:
        ce["side"] = "BUY CE"
        ce["opt_type"] = "CE"
        ce["strike"] = ce["atm_ce_strike"]
        ce["opt_ltp"] = ce["atm_ce_ltp"]
        ce["wall_note"] = np.where(ce["ce_squeeze"], "CE SQUEEZE", "OPEN")
        ce["rank_score"] = (
            ce["smma7_slope"].clip(0, 60) / 60.0 * 35.0
            + (ce["dcop_pct"] + ce["dpop_pct"]).clip(0, 8) / 8.0 * 35.0
            + ce["oiChg"].fillna(0).clip(0, 10) / 10.0 * 20.0
            + np.where(ce["ce_squeeze"], 10.0, 0.0)
        ).round(1)
        ce = ce.sort_values("rank_score", ascending=False).head(CFG["max_per_side"])

    pe_mask = (
        (d["dist_smma7"] < 0) & (d["dist_smma7"] >= -max_ext)
        & (d["smma7_slope"] <= -min_slp)
        & (d["bu"].isin(["SB", "LU"])) & (d["bear3"] >= min_bu)
        & (d["dcop_pct"] < 0) & (d["dpop_pct"] < 0)
        & d["atm_pe_strike"].notna() & (d["atm_pe_ltp"] > 0)
    )
    pe = d[pe_mask].copy()
    if not pe.empty:
        pe["side"] = "BUY PE"
        pe["opt_type"] = "PE"
        pe["strike"] = pe["atm_pe_strike"]
        pe["opt_ltp"] = pe["atm_pe_ltp"]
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
        "date", "side", "symbol", "expiry", "strike", "opt_type", "opt_ltp",
        "rank_score", "close", "pxChg", "oiChg", "bu", "bu_3d",
        "dist_smma7", "smma7_slope", "slope_chg", "volx",
        "cop", "dcop_pct", "pop", "dpop_pct",
        "call_wall1", "dist_cw_pct", "put_wall1", "dist_pw_pct", "wall_note",
    ]
    out = res[cols].copy()
    for c in ("opt_ltp", "close", "pxChg", "oiChg", "dist_smma7", "smma7_slope", "slope_chg",
              "volx", "cop", "dcop_pct", "pop", "dpop_pct", "dist_cw_pct", "dist_pw_pct"):
        out[c] = out[c].round(2)
    return out


# ─────────────────────────── 5. OPTION-CONTRACT BACKTESTER ───────────────────────────
def run_backtest(panel: pd.DataFrame, price_book: dict, start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluates each shortlist pick using the ACTUAL ATM option contract's OHLC premiums
    over the next `bt_horizon_days` trading sessions (stopping at expiry if earlier).
    """
    all_dates = sorted(panel["date"].unique())
    bt_dates = [d for d in all_dates if start_date <= d <= end_date]
    H = CFG["bt_horizon_days"]
    tgt_pct = CFG["bt_opt_target_pct"]
    stp_pct = CFG["bt_opt_stop_pct"]

    trades = []
    for d in bt_dates:
        picks = generate_shortlist_for_day(panel[panel["date"] == d])
        if picks.empty:
            continue
        d_idx = all_dates.index(d)
        fwd_dates = all_dates[d_idx + 1 : min(len(all_dates), d_idx + 1 + H)]
        if not fwd_dates:
            continue

        for _, r in picks.iterrows():
            sym = str(r["symbol"])
            exp = str(r["expiry"])
            otp = str(r["opt_type"])
            strike = float(r["strike"])
            opt_entry = float(r["opt_ltp"])
            if not (opt_entry > 0):
                continue

            tgt_px = round(opt_entry * (1.0 + tgt_pct / 100.0), 2)
            stp_px = round(opt_entry * (1.0 - stp_pct / 100.0), 2)

            exit_date = ""
            opt_exit = np.nan
            exit_reason = ""
            outcome = ""
            max_hi = opt_entry
            min_lo = opt_entry
            last_valid_date = ""
            last_valid_cl = np.nan

            for fd in fwd_dates:
                if fd > exp:
                    break
                ohlc = price_book.get((fd, sym, exp, otp, strike))
                if ohlc is None:
                    continue
                op, hi, lo, cl = ohlc
                max_hi = max(max_hi, hi)
                min_lo = min(min_lo, lo)
                last_valid_date = fd
                last_valid_cl = cl

                hit_tgt = hi >= tgt_px
                hit_stp = lo <= stp_px
                if hit_tgt and not hit_stp:
                    exit_date, opt_exit, exit_reason, outcome = fd, tgt_px, "TARGET", "WIN"
                    break
                if hit_stp and not hit_tgt:
                    exit_date, opt_exit, exit_reason, outcome = fd, stp_px, "STOP", "LOSS"
                    break
                if hit_tgt and hit_stp:
                    if cl >= opt_entry:
                        exit_date, opt_exit, exit_reason, outcome = fd, tgt_px, "TARGET", "WIN"
                    else:
                        exit_date, opt_exit, exit_reason, outcome = fd, stp_px, "STOP", "LOSS"
                    break

            if not exit_date:
                if math.isnan(last_valid_cl):
                    continue
                exit_date = last_valid_date
                opt_exit = round(last_valid_cl, 2)
                exit_reason = "TIME_EXIT"
                outcome = "WIN" if opt_exit > opt_entry else "LOSS"

            opt_pnl_pct = round((opt_exit / opt_entry - 1.0) * 100.0, 2)
            opt_mfe_pct = round((max_hi / opt_entry - 1.0) * 100.0, 2)
            opt_mae_pct = round((min_lo / opt_entry - 1.0) * 100.0, 2)

            trades.append({
                "entry_date": d,
                "exit_date": exit_date,
                "side": r["side"],
                "symbol": sym,
                "expiry": exp,
                "strike": strike,
                "opt_type": otp,
                "spot_entry": r["close"],
                "opt_entry": round(opt_entry, 2),
                "opt_exit": round(opt_exit, 2),
                "opt_pnl%": opt_pnl_pct,
                "opt_mfe%": opt_mfe_pct,
                "opt_mae%": opt_mae_pct,
                "exit_reason": exit_reason,
                "outcome": outcome,
                "rank_score": r["rank_score"],
                "bu_3d": r["bu_3d"],
                "smma7_slope": r["smma7_slope"],
                "dcop_pct": r["dcop_pct"],
                "dpop_pct": r["dpop_pct"],
                "wall_note": r["wall_note"],
            })

    trades_df = pd.DataFrame(trades)

    def _agg(label: str, sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {
                "scope": label, "trades": 0, "wins": 0, "losses": 0, "win%": 0.0,
                "target_hits": 0, "stop_hits": 0, "time_exits": 0,
                "avg_opt_pnl%": 0.0, "avg_mfe%": 0.0, "avg_mae%": 0.0,
            }
        w = int((sub["outcome"] == "WIN").sum())
        l = int((sub["outcome"] == "LOSS").sum())
        return {
            "scope": label,
            "trades": len(sub),
            "wins": w,
            "losses": l,
            "win%": round(100.0 * w / len(sub), 1),
            "target_hits": int((sub["exit_reason"] == "TARGET").sum()),
            "stop_hits": int((sub["exit_reason"] == "STOP").sum()),
            "time_exits": int((sub["exit_reason"] == "TIME_EXIT").sum()),
            "avg_opt_pnl%": round(float(sub["opt_pnl%"].mean()), 2),
            "avg_mfe%": round(float(sub["opt_mfe%"].mean()), 2),
            "avg_mae%": round(float(sub["opt_mae%"].mean()), 2),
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
    ap = argparse.ArgumentParser(description="Lean Stock Options Shortlist & Option-Premium Backtester")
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
        panel, price_book = build_lean_panel(G, md, bt_dates, forward_pad=CFG["bt_horizon_days"])
        summary_df, trades_df = run_backtest(panel, price_book, args.start, args.end)
        print(f"\n================ OPTION BACKTEST SUMMARY ({args.start} .. {args.end}) ================")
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
        panel, _ = build_lean_panel(G, md, [target], forward_pad=0)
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

