# ==================================================================================
# NIFTY FUTURES DUAL-REGIME ENGINE (TREND + REVERSAL)
#   Fuses:
#     1. Dhan 1M->5M Footprint (Delta%, Bar POC, Session VWAP, Z-VWAP, CVD, Stacked Imbalances)
#     2. Sensibull Intraday OI & Rolling ATM Straddle (optional; auto-merged if SENSIBULL_COOKIE set)
#
#   Regimes:
#     - TREND MODE    (ER12 >= 0.40 & |Z_VWAP| >= 0.8): Momentum Ignition + Pullback Continuation
#     - REVERSAL MODE (ER12 < 0.40 OR |Z_VWAP| >= 2.2): 2-Bar Trapped Aggressors + Delta Flip
#
#   Env: DHAN_ACCESS_TOKEN | SENSIBULL_COOKIE (opt) | GCP_SA_JSON (opt) | SHEET_ID (opt)
#   Usage: python nifty_fut_engine.py --days 14
# ==================================================================================
import os
import sys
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

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
SCRIP_CACHE = "dhan_scrip_master.csv"
OF_URL = "https://ticks.dhan.co/orderflow/getOrderFlow/v2"
SENSI_BASE = "https://oxide.sensibull.com"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SHEET_TAB = "Nifty Fut Engine"

TARGET_PTS   = 100.0
STOP_PTS     = 40.0
HORIZON_BARS = 6      # 6 x 5m = 30 mins


# ─────────────────────────── 1. DHAN CONTRACT & FOOTPRINT ───────────────────────────
def find_nifty_fut_sec_id() -> tuple[int, str, str]:
    if not os.path.exists(SCRIP_CACHE):
        r = requests.get(SCRIP_MASTER_URL, timeout=60)
        r.raise_for_status()
        with open(SCRIP_CACHE, "wb") as f:
            f.write(r.content)
    df = pd.read_csv(SCRIP_CACHE, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    mask = (
        (df["SEM_EXM_EXCH_ID"].astype(str).str.strip() == "NSE")
        & (df["SEM_SEGMENT"].astype(str).str.strip() == "D")
        & (df["SEM_INSTRUMENT_NAME"].astype(str).str.strip() == "FUTIDX")
        & (df["SEM_TRADING_SYMBOL"].astype(str).str.strip().str.startswith("NIFTY-"))
    )
    nf = df[mask].copy()
    nf["exp_dt"] = pd.to_datetime(nf["SEM_EXPIRY_DATE"], errors="coerce")
    today_naive = pd.Timestamp(dt.datetime.now(IST).date())
    nf = nf[nf["exp_dt"] >= today_naive].sort_values("exp_dt")
    row = nf.iloc[0]
    return int(float(row["SEM_SMST_SECURITY_ID"])), str(row["SEM_TRADING_SYMBOL"]).strip(), str(row["exp_dt"].date())


def fetch_fut_orderflow(sess: requests.Session, sec_id: int, date_ist: dt.date) -> list[dict]:
    s_utc = dt.datetime(date_ist.year, date_ist.month, date_ist.day, 9, 15, tzinfo=IST).astimezone(dt.timezone.utc)
    e_utc = dt.datetime(date_ist.year, date_ist.month, date_ist.day, 15, 30, tzinfo=IST).astimezone(dt.timezone.utc)
    payload = {
        "EXCH": "NSE", "SEG": "D", "SEC_ID": int(sec_id),
        "START": int(s_utc.timestamp()), "END": int(e_utc.timestamp()),
        "START_TIME": s_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "END_TIME": e_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
    }
    r = sess.post(OF_URL, json=payload, timeout=20)
    if r.status_code != 200:
        return []
    return (((r.json() or {}).get("data") or {}).get("candles")) or []


# ─────────────────────────── 2. SENSIBULL INTRADAY OI (OPTIONAL) ───────────────────────────
def fetch_sensibull_oi_map(cookie: str) -> dict[str, dict]:
    """Fetches recent Sensibull 1M OI/Straddle series and buckets into 5M keys ('YYYY-MM-DD HH:MM')."""
    if not cookie.strip():
        return {}
    s = requests.Session()
    s.headers.update({
        "cookie": cookie.strip(), "content-type": "application/json",
        "origin": "https://web.sensibull.com", "referer": "https://web.sensibull.com/",
        "user-agent": "Mozilla/5.0",
    })
    try:
        r0 = s.post(f"{SENSI_BASE}/v1/compute/compute_intraday_oi_chart",
                    json={"chart_selection": "oi", "expiries": {}, "underlying": "NIFTY"}, timeout=15)
        exp_map = ((r0.json() or {}).get("payload") or {}).get("expiries") or {}
        all_exps = sorted(exp_map.keys())
        if not all_exps:
            return {}
        enabled = sorted([k for k, v in exp_map.items() if isinstance(v, dict) and v.get("is_enabled")])
        nearest = enabled[0] if enabled else all_exps[0]
        n_only = {k: {"enabled": (k == nearest)} for k in all_exps}

        payload = {
            "underlying": "NIFTY", "interval": "1M", "offset": None, "update_atm": True,
            "client_atm_strikes_map": {},
            "chart_keys": ["oi_change_options", "oi_change_futures", "rolling_atm_straddle"],
            "oi_change_options": {"is_custom": False, "strikes_above_atm": "all", "strikes_below_atm": "all",
                                  "expiries": n_only, "custom_strikes": [], "strike_range_min": 1500, "strike_range_max": 48000},
            "oi_change_futures": {"expiries": n_only},
            "rolling_atm_straddle": {"expiries": n_only, "price_display": {"ltp": True, "vwap": False}},
        }
        r1 = s.post(f"{SENSI_BASE}/v1/compute/compute_intraday", json=payload, timeout=20)
        cdata = ((r1.json() or {}).get("payload") or {}).get("chart_data") or {}
        rows = []
        for ts, d in cdata.items():
            if not isinstance(d, dict):
                continue
            oico = d.get("oi_change_options") or {}
            oicf = d.get("oi_change_futures") or {}
            smap = d.get("rolling_atm_straddle") or {}
            st = smap.get(nearest) or (next(iter(smap.values())) if smap else {})
            t_ist = pd.to_datetime(ts).tz_convert(IST)
            b_min = (t_ist.minute // 5) * 5
            b_key = t_ist.replace(minute=b_min, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M")
            rows.append({
                "ts": b_key,
                "net_coi": float(oico.get("put_oi_change") or 0) - float(oico.get("call_oi_change") or 0),
                "fut_coi": float(oicf.get("future_oi_change") or 0),
                "straddle": float(st.get("ltp") or np.nan),
            })
        if not rows:
            return {}
        odf = pd.DataFrame(rows).groupby("ts", as_index=False).last().sort_values("ts").reset_index(drop=True)
        odf["net_coi_15m"] = odf["net_coi"].diff(3)
        odf["strad_15m"] = odf["straddle"].diff(3)
        print(f"Sensibull OI/Straddle loaded: {len(odf)} 5M buckets ({odf['ts'].min()} .. {odf['ts'].max()})")
        return odf.set_index("ts").to_dict("index")
    except Exception as e:
        print(f"Sensibull OI skipped ({e}) — running pure Footprint+VWAP mode.")
        return {}


# ─────────────────────────── 3. 5M FOOTPRINT + VWAP + STACKED IMBALANCES ───────────────────────────
def build_5m_bars(candles: list[dict], oi_map: dict) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()

    buckets = {}
    for c in sorted(candles, key=lambda x: x.get("time", 0)):
        ts = int(c.get("time", 0))
        if ts > 0:
            buckets.setdefault((ts // 300) * 300, []).append(c)

    rows = []
    cvd = 0.0
    cum_pv = cum_v = cum_p2v = 0.0

    for b_ts in sorted(buckets):
        grp = buckets[b_ts]
        vol_px = {}
        tot_b = tot_s = 0.0
        all_px = []
        o_px = c_px = np.nan
        stack_b = stack_s = 0

        for c in grp:
            prices = c.get("price") or []
            buys = c.get("buy_vol") or []
            sells = c.get("sell_vol") or []
            if not prices:
                continue
            if np.isnan(o_px):
                o_px = float(prices[-1])
            c_px = float(prices[0])
            all_px.extend(prices)
            tot_b += float(sum(buys))
            tot_s += float(sum(sells))

            b_run = s_run = 0
            for i in range(len(prices)):
                pf, bf, sf = float(prices[i]), float(buys[i]), float(sells[i])
                vol_px[pf] = vol_px.get(pf, 0.0) + bf + sf
                if i < len(prices) - 1:
                    s_nxt, b_nxt = float(sells[i + 1]), float(buys[i + 1])
                    if bf > 0 and (s_nxt == 0 or bf >= 3.0 * s_nxt):
                        b_run += 1
                        if b_run == 3:
                            stack_b += 1
                    else:
                        b_run = 0
                    if sf > 0 and (b_nxt == 0 or sf >= 3.0 * b_nxt):
                        s_run += 1
                        if s_run == 3:
                            stack_s += 1
                    else:
                        s_run = 0

        tot_v = tot_b + tot_s
        if tot_v <= 0 or not all_px:
            continue

        hi, lo = max(all_px), min(all_px)
        rng = hi - lo
        tp = (hi + lo + c_px) / 3.0
        cum_pv += tp * tot_v
        cum_p2v += (tp ** 2) * tot_v
        cum_v += tot_v
        vwap = cum_pv / cum_v
        vwap_sd = math.sqrt(max(cum_p2v / cum_v - vwap ** 2, 1e-6))
        z_vwap = (c_px - vwap) / max(vwap_sd, 5.0)

        delta = tot_b - tot_s
        cvd += delta
        poc = max(vol_px.items(), key=lambda kv: kv[1])[0]
        t_ist = dt.datetime.fromtimestamp(b_ts, tz=IST)
        ts_str = t_ist.strftime("%Y-%m-%d %H:%M")
        oi_info = oi_map.get(ts_str, {})

        rows.append({
            "ts": ts_str,
            "hhmm": t_ist.hour * 60 + t_ist.minute,
            "open": round(o_px, 2), "high": round(hi, 2), "low": round(lo, 2), "close": round(c_px, 2),
            "close_pos": round((c_px - lo) / rng, 2) if rng > 0 else 0.5,
            "vol": int(tot_v), "delta": int(delta), "delta_pct": round(delta / tot_v * 100.0, 2),
            "poc": round(poc, 2), "cvd": int(cvd),
            "vwap": round(vwap, 2), "z_vwap": round(z_vwap, 2),
            "stack_b": stack_b, "stack_s": stack_s,
            "net_coi_15m": oi_info.get("net_coi_15m", np.nan),
            "strad_15m": oi_info.get("strad_15m", np.nan),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Kaufman Efficiency Ratio (12 bars = 60 mins) & Relative Volume (6-bar median)
    cl = df["close"].to_numpy(float)
    er = np.full(len(df), 0.0)
    for i in range(12, len(df)):
        path = float(np.sum(np.abs(np.diff(cl[i - 12 : i + 1]))))
        er[i] = abs(cl[i] - cl[i - 12]) / path if path > 0 else 0.0
    df["er12"] = np.round(er, 2)
    df["rvol"] = (df["vol"] / df["vol"].rolling(6, min_periods=3).median().replace(0, np.nan)).round(2)
    return df


# ─────────────────────────── 4. DUAL-REGIME SIGNAL ROUTER ───────────────────────────
def run_dual_engine(df: pd.DataFrame) -> list[dict]:
    if len(df) < 15:
        return []

    signals = []
    last_sig_i = -10
    n = len(df)

    for i in range(12, n - 1):
        cur = df.iloc[i]
        prev = df.iloc[i - 1]
        if cur["hhmm"] < 9 * 60 + 35 or cur["hhmm"] > 14 * 60 + 55 or (i - last_sig_i) < 4:
            continue

        er = float(cur["er12"])
        zv = float(cur["z_vwap"])
        rvol = float(cur["rvol"]) if pd.notna(cur["rvol"]) else 1.0
        coi_15 = cur["net_coi_15m"]
        oi_bull_ok = True if pd.isna(coi_15) else (coi_15 > 0)
        oi_bear_ok = True if pd.isna(coi_15) else (coi_15 < 0)

        win = df.iloc[i - 7 : i - 1]
        win_hi, win_lo = float(win["high"].max()), float(win["low"].min())
        win_cvd_hi, win_cvd_lo = float(win["cvd"].max()), float(win["cvd"].min())
        sess_cvd_hi = float(df.iloc[:i]["cvd"].max())
        sess_cvd_lo = float(df.iloc[:i]["cvd"].min())

        regime = "TREND" if (er >= 0.40 and abs(zv) >= 0.8 and abs(zv) < 2.2) else "RANGE/EXH"
        side = setup = ""

        # ── PLAYBOOK 1: TREND MODE (Momentum Ignition + VWAP Pullback Continuation) ──
        if regime == "TREND":
            if zv > 0 and cur["close"] > cur["vwap"]:
                ign = (cur["close_pos"] >= 0.72 and cur["delta_pct"] >= 12.0 and rvol >= 1.3
                       and cur["stack_b"] >= 1 and cur["cvd"] >= sess_cvd_hi and oi_bull_ok)
                pb = (prev["delta_pct"] <= -5.0 and prev["low"] <= cur["vwap"] + 25.0
                      and cur["delta_pct"] >= 8.0 and cur["close"] > prev["high"] and oi_bull_ok)
                if ign:
                    side, setup = "TREND LONG (CE)", "MOMENTUM_IGNITION"
                elif pb:
                    side, setup = "TREND LONG (CE)", "VWAP_PULLBACK_CONT"

            elif zv < 0 and cur["close"] < cur["vwap"]:
                ign = (cur["close_pos"] <= 0.28 and cur["delta_pct"] <= -12.0 and rvol >= 1.3
                       and cur["stack_s"] >= 1 and cur["cvd"] <= sess_cvd_lo and oi_bear_ok)
                pb = (prev["delta_pct"] >= 5.0 and prev["high"] >= cur["vwap"] - 25.0
                      and cur["delta_pct"] <= -8.0 and cur["close"] < prev["low"] and oi_bear_ok)
                if ign:
                    side, setup = "TREND SHORT (PE)", "MOMENTUM_IGNITION"
                elif pb:
                    side, setup = "TREND SHORT (PE)", "VWAP_PULLBACK_CONT"

        # ── PLAYBOOK 2: REVERSAL / EXHAUSTION MODE (Trapped Aggressors + Delta Flip) ──
        else:
            new_hi = prev["high"] >= win_hi
            bull_trap = (prev["delta_pct"] >= 10.0 and prev["close_pos"] <= 0.45)
            bear_div = (new_hi and prev["cvd"] < win_cvd_hi and prev["close_pos"] <= 0.45)
            if new_hi and (bull_trap or bear_div) and cur["delta_pct"] <= -5.0 and cur["close"] < prev["poc"]:
                side = "REV SHORT (PE)"
                setup = "TRAPPED_BUYERS" if bull_trap else "CVD_BEAR_DIV"

            new_lo = prev["low"] <= win_lo
            bear_trap = (prev["delta_pct"] <= -10.0 and prev["close_pos"] >= 0.55)
            bull_div = (new_lo and prev["cvd"] > win_cvd_lo and prev["close_pos"] >= 0.55)
            if not side and new_lo and (bear_trap or bull_div) and cur["delta_pct"] >= 5.0 and cur["close"] > prev["poc"]:
                side = "REV LONG (CE)"
                setup = "TRAPPED_SELLERS" if bear_trap else "CVD_BULL_DIV"

        if not side:
            continue

        last_sig_i = i
        entry = float(cur["close"])
        sign = 1.0 if "LONG" in side else -1.0
        fwd = df.iloc[i + 1 : min(n, i + 1 + HORIZON_BARS)]
        if fwd.empty:
            continue

        mfe = mae = 0.0
        outcome = ""
        exit_pts = 0.0
        for _, fb in fwd.iterrows():
            fav = sign * (float(fb["high"] if sign > 0 else fb["low"]) - entry)
            adv = sign * (float(fb["low"] if sign > 0 else fb["high"]) - entry)
            mfe = max(mfe, fav)
            mae = min(mae, adv)
            if not outcome:
                if fav >= TARGET_PTS and adv > -STOP_PTS:
                    outcome, exit_pts = "WIN (TGT)", TARGET_PTS
                elif adv <= -STOP_PTS:
                    outcome, exit_pts = "LOSS (SL)", -STOP_PTS

        net_30m = round(sign * (float(fwd.iloc[-1]["close"]) - entry), 1)
        if not outcome:
            outcome = "WIN (TIME)" if net_30m > 0 else "LOSS (TIME)"
            exit_pts = net_30m

        signals.append({
            "timestamp": cur["ts"],
            "regime": regime,
            "signal": side,
            "setup": setup,
            "entry_fut": entry,
            "vwap": cur["vwap"],
            "er12": er,
            "z_vwap": zv,
            "delta%": cur["delta_pct"],
            "rvol": rvol,
            "mfe_30m": round(mfe, 1),
            "mae_30m": round(mae, 1),
            "pnl_pts": round(exit_pts, 1),
            "outcome": outcome,
        })

    return signals


def write_sheet(df: pd.DataFrame):
    sa = os.environ.get("GCP_SA_JSON", "").strip()
    sid = os.environ.get("SHEET_ID", "").strip()
    if not sa or not sid or df.empty:
        return
    creds = Credentials.from_service_account_info(
        json.loads(sa), scopes=["https://www.googleapis.com/auth/spreadsheets"]
    )
    sh = gspread.authorize(creds).open_by_key(sid)
    try:
        ws = sh.worksheet(SHEET_TAB); ws.clear()
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=SHEET_TAB, rows=max(len(df) + 20, 50), cols=16)
    vals = [list(df.columns)] + df.astype(object).where(pd.notna(df), "").values.tolist()
    ws.update(values=vals, range_name="A1", value_input_option="USER_ENTERED")
    print(f"Published {len(df)} signals to '{SHEET_TAB}'.")


def main():
    ap = argparse.ArgumentParser(description="Nifty Futures Dual-Regime Engine (Trend + Reversal)")
    ap.add_argument("--days", type=int, default=14, help="Calendar days back to replay")
    args = ap.parse_args()

    tok = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
    if not tok:
        sys.exit("Error: DHAN_ACCESS_TOKEN env var is empty.")

    sec_id, tsym, exp = find_nifty_fut_sec_id()
    print(f"Contract: {tsym} | SEC_ID={sec_id} | Expiry={exp}")

    oi_map = fetch_sensibull_oi_map(os.environ.get("SENSIBULL_COOKIE", ""))
    sess = requests.Session()
    sess.headers.update({
        "content-type": "application/json", "origin": "https://tv.dhan.co", "referer": "https://tv.dhan.co/",
        "access-token": tok, "auth": tok, "user-agent": "Mozilla/5.0",
    })

    today = dt.datetime.now(IST).date()
    all_sigs = []
    for back in range(0, args.days):
        d = today - dt.timedelta(days=back)
        if d.weekday() >= 5:
            continue
        candles = fetch_fut_orderflow(sess, sec_id, d)
        if not candles:
            continue
        df5 = build_5m_bars(candles, oi_map)
        sigs = run_dual_engine(df5)
        print(f"  {d} | 5m bars: {len(df5):2d} | Signals: {len(sigs)}")
        all_sigs.extend(sigs)
        time.sleep(0.25)

    if not all_sigs:
        print("\nNo signals detected in window.")
        return

    res = pd.DataFrame(all_sigs).sort_values("timestamp").reset_index(drop=True)
    print("\n================ NIFTY FUTURES DUAL-REGIME SIGNAL LOG ================")
    print(res.to_string(index=False))

    print("\n================ PERFORMANCE BREAKDOWN ================")
    for label, sub in [
        ("OVERALL", res),
        ("TREND PLAYBOOK", res[res["regime"] == "TREND"]),
        ("REVERSAL PLAYBOOK", res[res["regime"] != "TREND"]),
    ]:
        if sub.empty:
            continue
        w = int(sub["outcome"].str.startswith("WIN").sum())
        print(f"  {label:18s} | Trades: {len(sub):2d} | Win%: {w/len(sub)*100:5.1f}% | "
              f"Net: {sub['pnl_pts'].sum():+6.1f} pts | Avg: {sub['pnl_pts'].mean():+5.1f} pts | "
              f"MFE/MAE: +{sub['mfe_30m'].mean():.1f} / {sub['mae_30m'].mean():.1f}")
    write_sheet(res)


if __name__ == "__main__":
    main()

