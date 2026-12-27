# ==================================================================================
# NIFTY INTRADAY OPTIONS BUYING ENGINE (Sensibull -> Google Sheet + Telegram)
#   3-Layer Architecture:
#     Layer 1 (Permission Gate): Rolling ATM Straddle + ATM IV + India VIX expansion
#     Layer 2 (Directional Fuel): 5m / 15m Options COI velocity + Futures OI buildup + PCR shift
#     Layer 3 (Wall & Squeeze):   ±12 strike OTM/ITM OI & COI walls (Call/Put) + breach/squeeze check
#
#   Modes:
#     - Live mode (no --asof-date): polls live every N seconds, updates Sheet, sends Telegram alerts
#     - Replay mode (--asof-date YYYY-MM-DD): replays that full session (09:15-15:30 IST) to Sheet
#
#   Writes to Google Sheet tabs:
#     - "Nifty Intraday OI" (newest-first 1M log for the session)
#     - "Nifty Signals"     (log of WATCH / BUY / EXIT transitions)
#
#   Env:
#     SENSIBULL_COOKIE | GCP_SA_JSON | SHEET_ID | TELEGRAM_TOKEN (opt) | TELEGRAM_CHAT_ID (opt)
#
#   Usage:
#     python nifty_intraday_oi_engine.py --once
#     python nifty_intraday_oi_engine.py --asof-date 2026-12-24
#     python nifty_intraday_oi_engine.py --interval 60 --max-minutes 210 --until-ist 15:35
# ==================================================================================
import os
import sys
import csv
import json
import time
import math
import argparse
import datetime as dt
import requests
import numpy as np
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials

BASE_URL = "https://oxide.sensibull.com"
UNDERLYING = "NIFTY"
STRIKE_STEP = 50
STRIKE_WINDOW = 12          # ±12 strikes around ATM (±600 pts)
WALL_PROXIMITY = 35.0       # points within an OI wall to flag DEFENDING / SQUEEZING
LIVE_TAB = "Nifty Intraday OI"
SIGNALS_TAB = "Nifty Signals"
MAX_SHEET_ROWS = 400        # fits a full 375-min NSE session (09:15-15:30 IST)
LOG_CSV = "nifty_intraday_log.csv"
SIGNALS_CSV = "nifty_signals_log.csv"

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

LOG_COLS = [
    "ts", "spot", "spot_chg_pct", "atm", "regime", "bias_score", "action", "strike",
    "straddle_ltp", "strad_5m", "strad_15m", "atm_iv", "iv_5m", "vix",
    "pcr", "pcr_15m", "max_pain", "fut_buildup", "net_coi_5m", "net_coi_15m",
    "call_wall1", "call_wall_status", "put_wall1", "put_wall_status", "reason",
]


def make_session(cookie: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "cookie": cookie,
        "content-type": "application/json",
        "origin": "https://web.sensibull.com",
        "referer": "https://web.sensibull.com/",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    })
    return s


def _num(x, default=np.nan):
    try:
        v = float(x)
        return default if math.isnan(v) else v
    except Exception:
        return default


def _clean_val(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if (math.isnan(v) or math.isinf(v)) else float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)


def _now_ist() -> dt.datetime:
    return dt.datetime.now(IST)


# ─────────────────────────── 1. SENSIBULL DATA LAYER ───────────────────────────
def fetch_oi_chart(sess: requests.Session, chart_selection: str = "oi", expiries: dict | None = None) -> dict:
    """Fetches strike-level Call/Put OI or COI from compute_intraday_oi_chart."""
    payload = {
        "chart_selection": chart_selection,
        "expiries": expiries or {},
        "underlying": UNDERLYING,
    }
    r = sess.post(f"{BASE_URL}/v1/compute/compute_intraday_oi_chart", json=payload, timeout=20)
    r.raise_for_status()
    js = r.json() or {}
    if not js.get("success"):
        raise RuntimeError(f"oi_chart ({chart_selection}) failed: {str(js)[:200]}")
    return js.get("payload") or {}


def pick_expiries(oi_payload: dict) -> tuple[str, list[str], dict]:
    """Returns (nearest_expiry, all_expiries_sorted, nearest_only_map)."""
    exp_map = oi_payload.get("expiries") or {}
    all_exps = sorted(exp_map.keys())
    if not all_exps:
        raise RuntimeError("No expiries returned by compute_intraday_oi_chart")
    enabled = sorted([k for k, v in exp_map.items() if isinstance(v, dict) and v.get("is_enabled")])
    nearest = enabled[0] if enabled else all_exps[0]
    nearest_only = {k: {"enabled": (k == nearest)} for k in all_exps}
    return nearest, all_exps, nearest_only


def fetch_intraday_series(
    sess: requests.Session,
    nearest_exp: str,
    all_exps: list[str],
    nearest_only: dict,
    offset: str | None = None,
) -> pd.DataFrame:
    """Fetches 1M intraday series for Spot, Options OI/COI, Futures OI/COI, PCR, MaxPain, IV, VIX, ATM Straddle."""
    fut_exps = {k: {"enabled": (k == nearest_exp)} for k in all_exps}
    iv_exps = {k: {"enabled": False} for k in all_exps}

    payload = {
        "underlying": UNDERLYING,
        "interval": "1M",
        "offset": offset,
        "update_atm": True,
        "client_atm_strikes_map": {},
        "chart_keys": [
            "oi_options",
            "oi_futures",
            "oi_change_options",
            "oi_change_futures",
            "pcr",
            "max_pain",
            "iv",
            "ivp",
            "rolling_atm_straddle",
            "indiavix",
        ],
        "oi_options": {
            "is_custom": False,
            "strikes_above_atm": "all",
            "strikes_below_atm": "all",
            "expiries": nearest_only,
            "custom_strikes": [],
            "strike_range_min": 1500,
            "strike_range_max": 48000,
        },
        "oi_change_options": {
            "is_custom": False,
            "strikes_above_atm": "all",
            "strikes_below_atm": "all",
            "expiries": nearest_only,
            "custom_strikes": [],
            "strike_range_min": 1500,
            "strike_range_max": 48000,
        },
        "oi_futures": {"expiries": fut_exps},
        "oi_change_futures": {"expiries": fut_exps},
        "pcr": {
            "is_custom": False,
            "automatic_expiry": False,
            "strikes_above_atm": "all",
            "strikes_below_atm": "all",
            "expiries": nearest_only,
            "custom_strikes": [],
            "strike_range_min": 1500,
            "strike_range_max": 48000,
        },
        "max_pain": {"automatic_expiry": False, "expiries": nearest_only},
        "iv": {"automatic_expiry": True, "selection": "atm_strike", "custom_strikes": [], "expiries": iv_exps},
        "ivp": {"automatic_expiry": True, "expiries": iv_exps},
        "rolling_atm_straddle": {"expiries": nearest_only, "price_display": {"ltp": True, "vwap": False}},
    }

    r = sess.post(f"{BASE_URL}/v1/compute/compute_intraday", json=payload, timeout=25)
    r.raise_for_status()
    js = r.json() or {}
    if not js.get("success"):
        raise RuntimeError(f"compute_intraday failed: {str(js)[:200]}")

    cdata = (js.get("payload") or {}).get("chart_data") or {}
    rows = []
    for ts, d in cdata.items():
        if not isinstance(d, dict):
            continue
        strad_map = d.get("rolling_atm_straddle") or {}
        strad = strad_map.get(nearest_exp) or (next(iter(strad_map.values())) if strad_map else {})
        iv_d = d.get("iv") or {}
        vix_d = d.get("indiavix") or {}
        ivp_d = d.get("ivp") or {}
        oio = d.get("oi_options") or {}
        oico = d.get("oi_change_options") or {}
        oif = d.get("oi_futures") or {}
        oicf = d.get("oi_change_futures") or {}

        rows.append({
            "ts": ts,
            "spot": _num(d.get("spot", d.get("nifty"))),
            "spot_chg_pct": _num(d.get("spot_change_percent", d.get("nifty_change_percent"))),
            "call_oi": _num(oio.get("call_oi")),
            "put_oi": _num(oio.get("put_oi")),
            "call_coi": _num(oico.get("call_oi_change")),
            "put_coi": _num(oico.get("put_oi_change")),
            "fut_oi": _num(oif.get("futures_oi")),
            "fut_coi": _num(oicf.get("future_oi_change")),
            "pcr": _num((d.get("pcr_data") or {}).get("pcr")),
            "max_pain": _num((d.get("max_pain_data") or {}).get("max_pain")),
            "atm_iv": _num(iv_d.get("atm_iv")),
            "atm_iv_chg": _num(iv_d.get("atm_iv_change")),
            "ivp": _num(ivp_d.get("ivp")),
            "vix": _num(vix_d.get("indiavix_price")),
            "vix_chg": _num(vix_d.get("indiavix_price_change")),
            "atm_strike": _num(strad.get("atm_strike", iv_d.get("atm_strike"))),
            "straddle_ltp": _num(strad.get("ltp")),
            "straddle_chg": _num(strad.get("ltp_change")),
        })

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts_dt"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts_dt").reset_index(drop=True)
    return df


def fetch_session_for_date(
    sess: requests.Session,
    nearest_exp: str,
    all_exps: list[str],
    nearest_only: dict,
    asof_date: str,
    max_steps: int = 15,
) -> pd.DataFrame:
    """Walks backwards via offset until all 1M bars for `asof_date` (YYYY-MM-DD, 09:15-15:30 IST) are fetched."""
    frames = []
    seen_ts = set()
    offset = None

    for step in range(max_steps):
        chunk = fetch_intraday_series(sess, nearest_exp, all_exps, nearest_only, offset=offset)
        if chunk.empty:
            break
        new_rows = chunk[~chunk["ts"].isin(seen_ts)]
        if new_rows.empty:
            break
        frames.append(new_rows)
        seen_ts.update(new_rows["ts"].tolist())

        all_df = pd.concat(frames, ignore_index=True)
        dates_ist = all_df["ts_dt"].dt.tz_convert(IST).dt.strftime("%Y-%m-%d")
        min_d, max_d = dates_ist.min(), dates_ist.max()
        print(f"  [asof fetch {step + 1}] {len(all_df):,} bars | range {min_d} .. {max_d}")

        # Stop once we have passed earlier than asof_date (ensures full 09:15-15:30 coverage for asof_date)
        if min_d < asof_date:
            break

        earliest_utc = all_df["ts_dt"].min().tz_convert("UTC") - pd.Timedelta(minutes=1)
        offset = earliest_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        time.sleep(0.4)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ts"]).sort_values("ts_dt").reset_index(drop=True)
    t_ist = df["ts_dt"].dt.tz_convert(IST)
    df["date_ist"] = t_ist.dt.strftime("%Y-%m-%d")
    df["hhmm"] = t_ist.dt.hour * 60 + t_ist.dt.minute
    day_df = df[(df["date_ist"] == asof_date) & (df["hhmm"] >= 9 * 60 + 15) & (df["hhmm"] <= 15 * 60 + 30)].reset_index(drop=True)
    return day_df


# ─────────────────────────── 2. STRIKE WALL & COI BUCKETS ───────────────────────────
def analyze_strike_chain(oi_data: dict, coi_data: dict | None, spot: float, atm: float, prev_oi_data: dict | None) -> dict:
    lo_k = atm - STRIKE_WINDOW * STRIKE_STEP
    hi_k = atm + STRIKE_WINDOW * STRIKE_STEP

    rows = []
    for k_str, vals in (oi_data or {}).items():
        try:
            strike = float(k_str)
        except Exception:
            continue
        if strike < lo_k or strike > hi_k:
            continue
        c_oi = _num((vals or {}).get("call"), 0.0)
        p_oi = _num((vals or {}).get("put"), 0.0)

        if coi_data and k_str in coi_data:
            c_coi = _num((coi_data[k_str] or {}).get("call"), 0.0)
            p_coi = _num((coi_data[k_str] or {}).get("put"), 0.0)
        elif prev_oi_data and k_str in prev_oi_data:
            c_coi = c_oi - _num((prev_oi_data[k_str] or {}).get("call"), c_oi)
            p_coi = p_oi - _num((prev_oi_data[k_str] or {}).get("put"), p_oi)
        else:
            c_coi, p_coi = 0.0, 0.0

        rows.append({"strike": strike, "c_oi": c_oi, "p_oi": p_oi, "c_coi": c_coi, "p_coi": p_coi})

    if not rows:
        return {
            "call_wall1": np.nan, "call_wall2": np.nan, "put_wall1": np.nan, "put_wall2": np.nan,
            "call_wall_status": "HIST_NA", "put_wall_status": "HIST_NA",
            "top_cotm_coi_pos": np.nan, "top_potm_coi_pos": np.nan,
            "top_cotm_coi_neg": np.nan, "top_potm_coi_neg": np.nan,
        }

    cdf = pd.DataFrame(rows)
    otm_c = cdf[cdf["strike"] >= spot].sort_values("c_oi", ascending=False)
    otm_p = cdf[cdf["strike"] <= spot].sort_values("p_oi", ascending=False)

    cw1 = float(otm_c.iloc[0]["strike"]) if len(otm_c) >= 1 else np.nan
    cw2 = float(otm_c.iloc[1]["strike"]) if len(otm_c) >= 2 else np.nan
    pw1 = float(otm_p.iloc[0]["strike"]) if len(otm_p) >= 1 else np.nan
    pw2 = float(otm_p.iloc[1]["strike"]) if len(otm_p) >= 2 else np.nan

    cw1_coi = float(otm_c.iloc[0]["c_coi"]) if len(otm_c) >= 1 else 0.0
    pw1_coi = float(otm_p.iloc[0]["p_coi"]) if len(otm_p) >= 1 else 0.0

    if not math.isnan(cw1):
        dist_c = cw1 - spot
        if dist_c <= WALL_PROXIMITY and cw1_coi < 0:
            cw_status = "SQUEEZING"
        elif dist_c <= WALL_PROXIMITY:
            cw_status = "DEFENDING"
        else:
            cw_status = "OPEN"
    else:
        cw_status = "UNKNOWN"

    if not math.isnan(pw1):
        dist_p = spot - pw1
        if dist_p <= WALL_PROXIMITY and pw1_coi < 0:
            pw_status = "SQUEEZING"
        elif dist_p <= WALL_PROXIMITY:
            pw_status = "DEFENDING"
        else:
            pw_status = "OPEN"
    else:
        pw_status = "UNKNOWN"

    c_pos = otm_c[otm_c["c_coi"] > 0].sort_values("c_coi", ascending=False)
    c_neg = otm_c[otm_c["c_coi"] < 0].sort_values("c_coi", ascending=True)
    p_pos = otm_p[otm_p["p_coi"] > 0].sort_values("p_coi", ascending=False)
    p_neg = otm_p[otm_p["p_coi"] < 0].sort_values("p_coi", ascending=True)

    return {
        "call_wall1": cw1,
        "call_wall2": cw2,
        "put_wall1": pw1,
        "put_wall2": pw2,
        "call_wall_status": cw_status,
        "put_wall_status": pw_status,
        "top_cotm_coi_pos": float(c_pos.iloc[0]["strike"]) if len(c_pos) else np.nan,
        "top_cotm_coi_neg": float(c_neg.iloc[0]["strike"]) if len(c_neg) else np.nan,
        "top_potm_coi_pos": float(p_pos.iloc[0]["strike"]) if len(p_pos) else np.nan,
        "top_potm_coi_neg": float(p_neg.iloc[0]["strike"]) if len(p_neg) else np.nan,
    }


# ─────────────────────────── 3. 3-LAYER DECISION ENGINE ───────────────────────────
def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _delta_n(series: pd.Series, n: int) -> float:
    s = series.dropna()
    if len(s) <= n:
        return 0.0
    return float(s.iloc[-1] - s.iloc[-1 - n])


def evaluate_engine(df: pd.DataFrame, walls: dict, prev_state: str = "SIT OUT") -> dict:
    last = df.iloc[-1]
    spot = float(last["spot"])
    atm = float(last["atm_strike"]) if not math.isnan(last["atm_strike"]) else round(spot / STRIKE_STEP) * STRIKE_STEP

    # ── LAYER 1: Permission to Buy Gate ──
    strad_5m = _delta_n(df["straddle_ltp"], 5)
    strad_15m = _delta_n(df["straddle_ltp"], 15)
    iv_5m = _delta_n(df["atm_iv"], 5)
    vix_5m = _delta_n(df["vix"], 5)

    strad_base = float(last["straddle_ltp"]) if not math.isnan(last["straddle_ltp"]) and last["straddle_ltp"] > 0 else 1.0
    strad_5m_pct = (strad_5m / strad_base) * 100.0
    strad_15m_pct = (strad_15m / strad_base) * 100.0

    is_expanding = (
        (strad_5m > 0.5 and strad_15m > -1.0)
        or (strad_15m_pct >= 0.4)
        or (strad_5m_pct >= -0.15 and (iv_5m > 0.08 or vix_5m > 0.05))
    )
    regime = "EXPANSION (Buy OK)" if is_expanding else "THETA DECAY (No Trade)"

    # ── LAYER 2: Directional Fuel (-100 to +100) ──
    d_put_5m = _delta_n(df["put_coi"], 5)
    d_call_5m = _delta_n(df["call_coi"], 5)
    d_put_15m = _delta_n(df["put_coi"], 15)
    d_call_15m = _delta_n(df["call_coi"], 15)

    net_coi_5m = d_put_5m - d_call_5m
    net_coi_15m = d_put_15m - d_call_15m
    tot_oi = max(
        (0.0 if math.isnan(last["call_oi"]) else float(last["call_oi"])) +
        (0.0 if math.isnan(last["put_oi"]) else float(last["put_oi"])),
        1e6,
    )
    coi_score = 0.55 * _clip(net_coi_5m / (tot_oi * 0.0025)) + 0.45 * _clip(net_coi_15m / (tot_oi * 0.005))

    spot_5m = _delta_n(df["spot"], 5)
    spot_15m = _delta_n(df["spot"], 15)
    fut_15m = _delta_n(df["fut_coi"], 15)

    if spot_15m > 0 and fut_15m > 0:
        fut_buildup, fut_score = "LB", 1.0
    elif spot_15m > 0 and fut_15m < 0:
        fut_buildup, fut_score = "SC", 0.6
    elif spot_15m < 0 and fut_15m > 0:
        fut_buildup, fut_score = "SB", -1.0
    elif spot_15m < 0 and fut_15m < 0:
        fut_buildup, fut_score = "LU", -0.6
    else:
        fut_buildup, fut_score = "FLAT", 0.0
    fut_score *= min(abs(spot_15m) / 25.0, 1.0)

    pcr_15m = _delta_n(df["pcr"], 15)
    pcr_score = _clip(pcr_15m / 0.05)
    mom_score = 0.5 * _clip(spot_5m / 20.0) + 0.5 * _clip(spot_15m / 40.0)

    bias_score = round(100.0 * (0.40 * coi_score + 0.25 * fut_score + 0.15 * pcr_score + 0.20 * mom_score), 1)

    # ── LAYER 3: Trigger, Wall Filter & Strike Suggestion ──
    cw_st = walls["call_wall_status"]
    pw_st = walls["put_wall_status"]

    action = "SIT OUT"
    suggested_strike = "-"
    reason = "Straddle decaying / no expansion" if not is_expanding else "Neutral flow"

    if is_expanding:
        if bias_score >= 55:
            if cw_st == "DEFENDING":
                action = "WATCH CE"
                reason = f"Bullish flow ({bias_score:+.1f}) but Call Wall {walls['call_wall1']:.0f} DEFENDING"
            else:
                action = "BUY CE"
                suggested_strike = f"{int(atm)} CE (or {int(atm - STRIKE_STEP)} CE ITM)"
                reason = (
                    f"Call Wall {walls['call_wall1']:.0f} SQUEEZING + strong bullish flow"
                    if cw_st == "SQUEEZING"
                    else f"Expansion + bullish COI/Fut flow ({fut_buildup})"
                )
        elif bias_score <= -55:
            if pw_st == "DEFENDING":
                action = "WATCH PE"
                reason = f"Bearish flow ({bias_score:+.1f}) but Put Wall {walls['put_wall1']:.0f} DEFENDING"
            else:
                action = "BUY PE"
                suggested_strike = f"{int(atm)} PE (or {int(atm + STRIKE_STEP)} PE ITM)"
                reason = (
                    f"Put Wall {walls['put_wall1']:.0f} SQUEEZING + strong bearish flow"
                    if pw_st == "SQUEEZING"
                    else f"Expansion + bearish COI/Fut flow ({fut_buildup})"
                )
        elif bias_score >= 35:
            action = "WATCH CE"
            reason = f"Building bullish flow ({bias_score:+.1f}), waiting for >= +55"
        elif bias_score <= -35:
            action = "WATCH PE"
            reason = f"Building bearish flow ({bias_score:+.1f}), waiting for <= -55"

    if prev_state == "BUY CE" and action != "BUY CE":
        action = "EXIT / TRAIL CE"
        reason = f"Momentum/regime faded (score {bias_score:+.1f}, {regime})"
    elif prev_state == "BUY PE" and action != "BUY PE":
        action = "EXIT / TRAIL PE"
        reason = f"Momentum/regime faded (score {bias_score:+.1f}, {regime})"

    return {
        "ts": str(last["ts"]),
        "spot": round(spot, 2),
        "spot_chg_pct": round(float(last["spot_chg_pct"]), 2) if not math.isnan(last["spot_chg_pct"]) else 0.0,
        "atm": int(atm),
        "regime": regime,
        "bias_score": bias_score,
        "action": action,
        "strike": suggested_strike,
        "straddle_ltp": round(float(last["straddle_ltp"]), 2) if not math.isnan(last["straddle_ltp"]) else np.nan,
        "strad_5m": round(strad_5m, 2),
        "strad_15m": round(strad_15m, 2),
        "atm_iv": round(float(last["atm_iv"]), 2) if not math.isnan(last["atm_iv"]) else np.nan,
        "iv_5m": round(iv_5m, 2),
        "vix": round(float(last["vix"]), 2) if not math.isnan(last["vix"]) else np.nan,
        "pcr": round(float(last["pcr"]), 2) if not math.isnan(last["pcr"]) else np.nan,
        "pcr_15m": round(pcr_15m, 3),
        "max_pain": int(last["max_pain"]) if not math.isnan(last["max_pain"]) else 0,
        "fut_buildup": fut_buildup,
        "net_coi_5m": int(net_coi_5m),
        "net_coi_15m": int(net_coi_15m),
        "call_wall1": walls["call_wall1"],
        "call_wall_status": cw_st,
        "put_wall1": walls["put_wall1"],
        "put_wall_status": pw_st,
        "reason": reason,
    }


# ─────────────────────────── 4. GOOGLE SHEETS + TELEGRAM ───────────────────────────
def open_sheet():
    sa = os.environ.get("GCP_SA_JSON", "").strip()
    sid = os.environ.get("SHEET_ID", "").strip()
    if not sa or not sid:
        return None
    creds = Credentials.from_service_account_info(
        json.loads(sa), scopes=["https://www.googleapis.com/auth/spreadsheets"]
    )
    return gspread.authorize(creds).open_by_key(sid)


def _get_or_create_ws(sh, title: str, rows: int = 420, cols: int = 28):
    try:
        return sh.worksheet(title)
    except gspread.WorksheetNotFound:
        return sh.add_worksheet(title=title, rows=rows, cols=cols)


def _apply_live_formatting(sh, ws):
    wid = ws.id
    meta = sh.fetch_sheet_metadata()
    cnt = next((len(s.get("conditionalFormats", [])) for s in meta["sheets"] if s["properties"]["sheetId"] == wid), 0)
    reqs = [{"deleteConditionalFormatRule": {"sheetId": wid, "index": 0}} for _ in range(cnt)]

    def text_rule(col_idx, word, bg, fg=(1.0, 1.0, 1.0)):
        return {
            "addConditionalFormatRule": {
                "index": 0,
                "rule": {
                    "ranges": [{"sheetId": wid, "startRowIndex": 1, "startColumnIndex": col_idx, "endColumnIndex": col_idx + 1}],
                    "booleanRule": {
                        "condition": {"type": "TEXT_CONTAINS", "values": [{"userEnteredValue": word}]},
                        "format": {
                            "backgroundColor": {"red": bg[0], "green": bg[1], "blue": bg[2]},
                            "textFormat": {"bold": True, "foregroundColor": {"red": fg[0], "green": fg[1], "blue": fg[2]}},
                        },
                    },
                },
            }
        }

    reqs.append({
        "addConditionalFormatRule": {
            "index": 0,
            "rule": {
                "ranges": [{"sheetId": wid, "startRowIndex": 1, "startColumnIndex": 5, "endColumnIndex": 6}],
                "gradientRule": {
                    "minpoint": {"color": {"red": 0.94, "green": 0.34, "blue": 0.44}, "type": "NUMBER", "value": "-75"},
                    "midpoint": {"color": {"red": 1.0, "green": 1.0, "blue": 1.0}, "type": "NUMBER", "value": "0"},
                    "maxpoint": {"color": {"red": 0.08, "green": 0.49, "blue": 0.44}, "type": "NUMBER", "value": "75"},
                },
            },
        }
    })
    reqs.append(text_rule(4, "EXPANSION", (0.08, 0.49, 0.44), (1.0, 1.0, 1.0)))
    reqs.append(text_rule(4, "THETA DECAY", (0.93, 0.93, 0.93), (0.3, 0.3, 0.3)))
    reqs.append(text_rule(6, "BUY CE", (0.08, 0.49, 0.44), (1.0, 1.0, 1.0)))
    reqs.append(text_rule(6, "BUY PE", (0.94, 0.34, 0.44), (1.0, 1.0, 1.0)))
    reqs.append(text_rule(6, "WATCH", (0.96, 0.71, 0.27), (0.1, 0.1, 0.1)))
    reqs.append(text_rule(6, "EXIT", (0.85, 0.85, 0.98), (0.1, 0.1, 0.3)))
    sh.batch_update({"requests": reqs})
    try:
        ws.freeze(rows=1)
    except Exception:
        pass


class SheetPublisher:
    def __init__(self):
        self.sh = open_sheet()
        self.ws_live = None
        self.ws_sig = None
        self.history_rows: list[list] = []
        self.session_date = ""
        if self.sh is not None:
            self.ws_live = _get_or_create_ws(self.sh, LIVE_TAB, rows=MAX_SHEET_ROWS + 10, cols=len(LOG_COLS) + 2)
            self.ws_sig = _get_or_create_ws(self.sh, SIGNALS_TAB, rows=500, cols=len(LOG_COLS) + 2)
            self._load_existing_live()
            self._ensure_signal_header()
            try:
                _apply_live_formatting(self.sh, self.ws_live)
            except Exception as e:
                print("sheet formatting skipped:", e)

    def _load_existing_live(self):
        try:
            vals = self.ws_live.get_all_values()
            if len(vals) > 1 and vals[0] == LOG_COLS:
                self.history_rows = vals[1:MAX_SHEET_ROWS]
                if self.history_rows and self.history_rows[0]:
                    self.session_date = str(self.history_rows[0][0])[:10]
        except Exception:
            self.history_rows = []

    def _ensure_signal_header(self):
        try:
            vals = self.ws_sig.get_all_values()
            if not vals or vals[0] != LOG_COLS:
                self.ws_sig.update(values=[LOG_COLS], range_name="A1", value_input_option="USER_ENTERED")
                try:
                    self.ws_sig.freeze(rows=1)
                except Exception:
                    pass
        except Exception as e:
            print("signals header check failed:", e)

    def push_tick(self, res: dict, is_signal: bool):
        if self.sh is None:
            return
        row = [_clean_val(res.get(c)) for c in LOG_COLS]
        row_date = str(res["ts"])[:10]
        if self.session_date and row_date != self.session_date:
            self.history_rows = []
        self.session_date = row_date

        if self.history_rows and self.history_rows[0] and str(self.history_rows[0][0]) == str(res["ts"]):
            self.history_rows[0] = row
        else:
            self.history_rows.insert(0, row)
            self.history_rows = self.history_rows[:MAX_SHEET_ROWS]

        self.ws_live.clear()
        self.ws_live.update(values=[LOG_COLS] + self.history_rows, range_name="A1", value_input_option="USER_ENTERED")

        if is_signal:
            self.ws_sig.append_row(row, value_input_option="USER_ENTERED")

    def push_replay_session(self, all_rows: list[dict], signal_rows: list[dict]):
        """Bulk-writes a full replayed session (newest-first) to Nifty Intraday OI and its signals to Nifty Signals."""
        if self.sh is None:
            return
        live_vals = [[_clean_val(r.get(c)) for c in LOG_COLS] for r in reversed(all_rows)][:MAX_SHEET_ROWS]
        self.ws_live.clear()
        self.ws_live.resize(rows=max(len(live_vals) + 10, 50), cols=len(LOG_COLS) + 2)
        self.ws_live.update(values=[LOG_COLS] + live_vals, range_name="A1", value_input_option="USER_ENTERED")

        sig_vals = [[_clean_val(r.get(c)) for c in LOG_COLS] for r in signal_rows]
        self.ws_sig.clear()
        self.ws_sig.resize(rows=max(len(sig_vals) + 10, 50), cols=len(LOG_COLS) + 2)
        self.ws_sig.update(values=[LOG_COLS] + sig_vals, range_name="A1", value_input_option="USER_ENTERED")
        try:
            _apply_live_formatting(self.sh, self.ws_sig)
        except Exception:
            pass


def send_telegram(res: dict, nearest_exp: str):
    tok = os.environ.get("TELEGRAM_TOKEN", "").strip()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not cid:
        return
    msg = (
        f"NIFTY INTRADAY OI: {res['action']}\n"
        f"Spot: {res['spot']} ({res['spot_chg_pct']:+.2f}%) | Exp: {nearest_exp}\n"
        f"Strike: {res['strike']}\n"
        f"Regime: {res['regime']} | Bias: {res['bias_score']:+.1f} | Fut: {res['fut_buildup']}\n"
        f"Straddle: {res['straddle_ltp']} (5m {res['strad_5m']:+.2f}) | IV: {res['atm_iv']} | PCR: {res['pcr']}\n"
        f"Walls: CE {res['call_wall1']} [{res['call_wall_status']}] | PE {res['put_wall1']} [{res['put_wall_status']}]\n"
        f"Reason: {res['reason']}"
    )
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": cid, "text": msg}, timeout=15)
    except Exception as e:
        print("telegram alert failed:", e)


def append_csv(path: str, row: dict):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if not exists:
            w.writeheader()
        w.writerow({c: _clean_val(row.get(c)) for c in LOG_COLS})


def print_strip(res: dict, nearest_exp: str):
    print("=" * 96)
    print(f"[{res['ts']}]  NIFTY: {res['spot']} ({res['spot_chg_pct']:+.2f}%) | ATM: {res['atm']} | Exp: {nearest_exp}")
    print(f"  LAYER 1 (Regime):  {res['regime']}  | Straddle: {res['straddle_ltp']} (5m: {res['strad_5m']:+.2f}, 15m: {res['strad_15m']:+.2f}) | IV: {res['atm_iv']} ({res['iv_5m']:+.2f}) | VIX: {res['vix']}")
    print(f"  LAYER 2 (Fuel):    Bias Score: {res['bias_score']:+.1f} / 100  | Fut: {res['fut_buildup']} | PCR: {res['pcr']} (15m: {res['pcr_15m']:+.3f}) | Net COI 5m: {res['net_coi_5m']:+,}")
    print(f"  LAYER 3 (Walls):   Call Wall: {res['call_wall1']} [{res['call_wall_status']}] | Put Wall: {res['put_wall1']} [{res['put_wall_status']}] | MaxPain: {res['max_pain']}")
    print(f"  >>> ACTION:        {res['action']}  | Strike: {res['strike']}")
    print(f"      Note:          {res['reason']}")
    print("=" * 96)


# ─────────────────────────── 5. AS-OF-DATE REPLAY MODE ───────────────────────────
def run_asof_replay(cookie: str, asof_date: str):
    """Replays an entire historical trading day (09:15-15:30 IST) and writes all ticks + signals to Google Sheet."""
    sess = make_session(cookie)
    pub = SheetPublisher()
    oi_payload = fetch_oi_chart(sess, chart_selection="oi")
    nearest_exp, all_exps, nearest_only = pick_expiries(oi_payload)

    print(f"Replaying Nifty Intraday OI for as-of date: {asof_date} (sheet={'ON' if pub.sh else 'OFF'})")
    day_df = fetch_session_for_date(sess, nearest_exp, all_exps, nearest_only, asof_date)
    if day_df.empty:
        sys.exit(f"No 1M intraday data found for {asof_date} (market holiday or outside Sensibull's intraday lookback).")

    n = len(day_df)
    print(f"Loaded {n} 1M bars for {asof_date} ({day_df.iloc[0]['ts']} .. {day_df.iloc[-1]['ts']})")

    hist_walls = {
        "call_wall1": np.nan, "call_wall2": np.nan, "put_wall1": np.nan, "put_wall2": np.nan,
        "call_wall_status": "HIST_NA", "put_wall_status": "HIST_NA",
        "top_cotm_coi_pos": np.nan, "top_potm_coi_pos": np.nan,
        "top_cotm_coi_neg": np.nan, "top_potm_coi_neg": np.nan,
    }

    all_rows = []
    signal_rows = []
    prev_state = "SIT OUT"
    spots = day_df["spot"].to_numpy(float)

    for i in range(15, n):
        sub = day_df.iloc[: i + 1]
        res = evaluate_engine(sub, hist_walls, prev_state=prev_state)

        # Annotate forward 15m & 30m Nifty spot move on BUY signals so performance is visible right in the sheet
        if res["action"] in ("BUY CE", "BUY PE"):
            sign = 1.0 if res["action"] == "BUY CE" else -1.0
            p15 = round(sign * (spots[min(n - 1, i + 15)] - spots[i]), 1)
            p30 = round(sign * (spots[min(n - 1, i + 30)] - spots[i]), 1)
            res["reason"] = f"{res['reason']} | Fwd: 15m {p15:+.1f} pts, 30m {p30:+.1f} pts"

        all_rows.append(res)
        if res["action"] != prev_state and res["action"] != "SIT OUT":
            signal_rows.append(res)

        prev_state = res["action"] if res["action"] in ("BUY CE", "BUY PE") else "SIT OUT"

    buys = [r for r in signal_rows if r["action"] in ("BUY CE", "BUY PE")]
    print(f"\nReplay complete for {asof_date}: {len(all_rows)} bars evaluated | {len(signal_rows)} transitions | {len(buys)} BUY signals")
    for r in buys:
        print(f"  [{r['ts'][11:16]}] {r['action']:6s} @ {r['spot']} | Bias {r['bias_score']:+.1f} | {r['reason']}")

    pub.push_replay_session(all_rows, signal_rows)
    print(f"Updated '{LIVE_TAB}' ({len(all_rows)} rows) and '{SIGNALS_TAB}' ({len(signal_rows)} rows) for {asof_date}.")


# ─────────────────────────── 6. LIVE POLLING MODE ───────────────────────────
def _past_cutoff_ist(until_ist: str) -> bool:
    if not until_ist:
        return False
    hh, mm = [int(x) for x in until_ist.split(":")]
    now = _now_ist()
    return (now.hour, now.minute) >= (hh, mm)


def run_engine(cookie: str, interval_sec: int = 60, once: bool = False, max_minutes: int = 210, until_ist: str = "15:35"):
    sess = make_session(cookie)
    pub = SheetPublisher()
    prev_oi_data = None
    prev_state = "SIT OUT"
    last_written_ts = None
    start_mono = time.monotonic()

    print(f"Started Nifty Intraday OI Engine (LIVE) | sheet={'ON' if pub.sh else 'OFF'} | interval={interval_sec}s | once={once}")

    while True:
        try:
            oi_payload = fetch_oi_chart(sess, chart_selection="oi")
            nearest_exp, all_exps, nearest_only = pick_expiries(oi_payload)

            coi_data = None
            try:
                coi_payload = fetch_oi_chart(sess, chart_selection="oi_change")
                coi_data = coi_payload.get("data")
            except Exception:
                coi_data = None

            df = fetch_intraday_series(sess, nearest_exp, all_exps, nearest_only)
            if df.empty:
                print(f"[{_now_ist().strftime('%H:%M:%S')} IST] No intraday chart_data returned yet.")
            else:
                spot = float(df.iloc[-1]["spot"])
                atm = float(oi_payload.get("atm_strike") or round(spot / STRIKE_STEP) * STRIKE_STEP)
                walls = analyze_strike_chain(oi_payload.get("data") or {}, coi_data, spot, atm, prev_oi_data)
                res = evaluate_engine(df, walls, prev_state=prev_state)

                is_new_ts = (res["ts"] != last_written_ts)
                if is_new_ts or once:
                    print_strip(res, nearest_exp)
                    append_csv(LOG_CSV, res)
                    is_signal = (res["action"] != prev_state and res["action"] != "SIT OUT")
                    if is_signal:
                        append_csv(SIGNALS_CSV, res)
                        if res["action"].startswith(("BUY", "EXIT")):
                            send_telegram(res, nearest_exp)
                    pub.push_tick(res, is_signal=is_signal)
                    last_written_ts = res["ts"]
                else:
                    print(f"[{_now_ist().strftime('%H:%M:%S')} IST] No new candle yet (latest: {res['ts']}).")

                prev_oi_data = oi_payload.get("data")
                prev_state = res["action"] if res["action"] in ("BUY CE", "BUY PE") else "SIT OUT"

        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            print(f"[{_now_ist().strftime('%H:%M:%S')} IST] Poll error: {e}")

        if once:
            break
        if (time.monotonic() - start_mono) / 60.0 >= max_minutes:
            print(f"[{_now_ist().strftime('%H:%M:%S')} IST] Reached max_minutes={max_minutes}. Clean exit.")
            break
        if _past_cutoff_ist(until_ist):
            print(f"[{_now_ist().strftime('%H:%M:%S')} IST] Market cutoff ({until_ist} IST) reached. Clean exit.")
            break
        time.sleep(interval_sec)


def main():
    ap = argparse.ArgumentParser(description="Nifty Intraday Options Buying Engine (Sensibull)")
    ap.add_argument("--cookie", default=os.environ.get("SENSIBULL_COOKIE", ""), help="Sensibull browser cookie")
    ap.add_argument("--asof-date", default=os.environ.get("ASOF_DATE", ""), help="Optional YYYY-MM-DD to replay a past session")
    ap.add_argument("--interval", type=int, default=60, help="Polling interval in seconds (default: 60)")
    ap.add_argument("--max-minutes", type=int, default=210, help="Max runtime per run in minutes (default: 210)")
    ap.add_argument("--until-ist", default="15:35", help="Stop time in IST HH:MM (default: 15:35; empty to disable)")
    ap.add_argument("--once", action="store_true", help="Run a single live snapshot and exit")
    args = ap.parse_args()

    if not args.cookie.strip():
        sys.exit("Error: pass --cookie '<cookie>' or set SENSIBULL_COOKIE env var.")

    asof = args.asof_date.strip()
    if asof:
        run_asof_replay(args.cookie.strip(), asof)
    else:
        run_engine(
            args.cookie.strip(),
            interval_sec=args.interval,
            once=args.once,
            max_minutes=args.max_minutes,
            until_ist=args.until_ist,
        )


if __name__ == "__main__":
    main()

