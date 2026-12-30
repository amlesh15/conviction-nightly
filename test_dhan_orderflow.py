# ==================================================================================
# DHAN ORDER FLOW TESTER (Footprint Metrics + History Depth Probe)
#   1. Auto-maps NSE equity symbols -> Dhan SEC_ID via Dhan's public scrip master
#   2. Calls https://ticks.dhan.co/orderflow/getOrderFlow/v2
#   3. Computes: Day Delta %, CVD, Daily POC, Close vs POC, Absorption, Stacked Imbalances
#   4. Probes how many days back the endpoint returns data
#
#   Usage:
#     export DHAN_ACCESS_TOKEN="<your_dhan_jwt_token>"
#     python test_dhan_orderflow.py --symbols RELIANCE SBIN INFY --days-probe 15
#
#     # Or pass full headers JSON (if you copied headers from DevTools):
#     export DHAN_HEADERS_JSON='{"auth":"...","access-token":"..."}'
#     python test_dhan_orderflow.py --symbols RELIANCE --days-probe 15
# ==================================================================================
import os
import sys
import json
import time
import argparse
import datetime as dt
import requests
import numpy as np
import pandas as pd

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
SCRIP_CACHE = "dhan_scrip_master.csv"
OF_URL = "https://ticks.dhan.co/orderflow/getOrderFlow/v2"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ─────────────────────────── 1. SYMBOL -> SEC_ID MAP ───────────────────────────
def load_nse_eq_sec_ids() -> dict[str, int]:
    """Downloads (and caches) Dhan's scrip master and returns {SYMBOL: SEC_ID} for NSE Equity."""
    if not os.path.exists(SCRIP_CACHE):
        print(f"Downloading Dhan scrip master -> {SCRIP_CACHE} ...")
        r = requests.get(SCRIP_MASTER_URL, timeout=60)
        r.raise_for_status()
        with open(SCRIP_CACHE, "wb") as f:
            f.write(r.content)

    df = pd.read_csv(SCRIP_CACHE, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Filter to NSE Equity (EQ series)
    mask = (
        (df["SEM_EXM_EXCH_ID"].astype(str).str.strip() == "NSE")
        & (df["SEM_SEGMENT"].astype(str).str.strip() == "E")
        & (df["SEM_INSTRUMENT_NAME"].astype(str).str.strip() == "EQUITY")
    )
    eq = df[mask].copy()
    if "SEM_SERIES" in eq.columns:
        eq = eq[eq["SEM_SERIES"].astype(str).str.strip() == "EQ"]

    sec_map = {}
    for sym, sid in zip(eq["SEM_TRADING_SYMBOL"], eq["SEM_SMST_SECURITY_ID"]):
        try:
            s = str(sym).strip().upper()
            if s.endswith("-EQ"):
                s = s[:-3]
            sec_map[s] = int(float(sid))
        except Exception:
            continue
    return sec_map


# ─────────────────────────── 2. DHAN ORDER FLOW CLIENT ───────────────────────────
def make_session(token: str = "", headers_json: str = "") -> requests.Session:
    s = requests.Session()
    hdrs = {
        "content-type": "application/json",
        "origin": "https://tv.dhan.co",
        "referer": "https://tv.dhan.co/",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    }
    if headers_json.strip():
        hdrs.update(json.loads(headers_json))
    if token.strip():
        hdrs["access-token"] = token.strip()
        hdrs["auth"] = token.strip()
    s.headers.update(hdrs)
    return s


def fetch_orderflow_day(sess: requests.Session, sec_id: int, date_ist: dt.date) -> list[dict]:
    """Fetches footprint candles for a single NSE session (09:15 - 15:30 IST)."""
    start_ist = dt.datetime(date_ist.year, date_ist.month, date_ist.day, 9, 15, tzinfo=IST)
    end_ist = dt.datetime(date_ist.year, date_ist.month, date_ist.day, 15, 30, tzinfo=IST)
    start_utc = start_ist.astimezone(dt.timezone.utc)
    end_utc = end_ist.astimezone(dt.timezone.utc)

    payload = {
        "EXCH": "NSE",
        "SEG": "E",
        "SEC_ID": int(sec_id),
        "START": int(start_utc.timestamp()),
        "END": int(end_utc.timestamp()),
        "START_TIME": start_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "END_TIME": end_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
    }
    r = sess.post(OF_URL, json=payload, timeout=20)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    js = r.json() or {}
    if not js.get("success"):
        return []
    return ((js.get("data") or {}).get("candles")) or []


# ─────────────────────────── 3. FOOTPRINT METRICS ───────────────────────────
def analyze_footprint(candles: list[dict]) -> dict | None:
    """Computes Day Delta %, CVD, Daily POC, Close vs POC, Absorption, and Stacked Imbalances."""
    if not candles:
        return None

    vol_by_price = {}
    delta_by_price = {}
    total_buy = 0.0
    total_sell = 0.0
    candle_deltas = []
    stacked_buy_cnt = 0
    stacked_sell_cnt = 0

    all_prices = []
    last_close = np.nan

    for c in candles:
        prices = c.get("price") or []
        buys = c.get("buy_vol") or []
        sells = c.get("sell_vol") or []
        if not prices:
            continue

        cb = float(sum(buys))
        cs = float(sum(sells))
        total_buy += cb
        total_sell += cs
        candle_deltas.append(cb - cs)

        # Approximate candle close as weighted price or first/last tick; track session range
        all_prices.extend(prices)
        last_close = float(prices[0])

        # Aggregate volume-at-price across the session
        for p, b, s in zip(prices, buys, sells):
            pf = float(p)
            vol_by_price[pf] = vol_by_price.get(pf, 0.0) + float(b) + float(s)
            delta_by_price[pf] = delta_by_price.get(pf, 0.0) + (float(b) - float(s))

        # Stacked imbalances (diagonal 3x ratio across >= 3 consecutive price levels)
        b_run = s_run = 0
        for i in range(len(prices) - 1):
            b_cur = float(buys[i])
            s_nxt = float(sells[i + 1])
            s_cur = float(sells[i])
            b_nxt = float(buys[i + 1])

            if b_cur > 0 and (s_nxt == 0 or b_cur >= 3.0 * s_nxt):
                b_run += 1
                if b_run == 3:
                    stacked_buy_cnt += 1
            else:
                b_run = 0

            if s_cur > 0 and (b_nxt == 0 or s_cur >= 3.0 * b_nxt):
                s_run += 1
                if s_run == 3:
                    stacked_sell_cnt += 1
            else:
                s_run = 0

    tot_vol = total_buy + total_sell
    if tot_vol <= 0 or not all_prices:
        return None

    day_hi, day_lo = max(all_prices), min(all_prices)
    day_rng = day_hi - day_lo
    poc = max(vol_by_price.items(), key=lambda kv: kv[1])[0]
    delta_pct = ((total_buy - total_sell) / tot_vol) * 100.0
    cvd = float(sum(candle_deltas))
    close_vs_poc_pct = ((last_close / poc) - 1.0) * 100.0 if poc > 0 else 0.0

    # Absorption check: heavy negative delta in bottom 20% of range, yet price finishes in upper half
    absorption = "NONE"
    if day_rng > 0:
        bot_cut = day_lo + 0.20 * day_rng
        top_cut = day_hi - 0.20 * day_rng
        bot_delta = sum(d for p, d in delta_by_price.items() if p <= bot_cut)
        top_delta = sum(d for p, d in delta_by_price.items() if p >= top_cut)
        close_pos = (last_close - day_lo) / day_rng

        if bot_delta < -0.05 * tot_vol and close_pos >= 0.55:
            absorption = "BULL_ABSORB"
        elif top_delta > 0.05 * tot_vol and close_pos <= 0.45:
            absorption = "BEAR_ABSORB"

    return {
        "candles": len(candles),
        "total_vol": int(tot_vol),
        "delta_pct": round(delta_pct, 2),
        "cvd": int(cvd),
        "poc": round(poc, 2),
        "close_approx": round(last_close, 2),
        "vs_poc_pct": round(close_vs_poc_pct, 2),
        "absorption": absorption,
        "stack_buy": stacked_buy_cnt,
        "stack_sell": stacked_sell_cnt,
    }


# ─────────────────────────── 4. MAIN & HISTORY PROBE ───────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Test Dhan Order Flow v2 endpoint & history depth")
    ap.add_argument("--symbols", nargs="+", default=["RELIANCE", "SBIN", "INFY"], help="NSE symbols to test")
    ap.add_argument("--days-probe", type=int, default=15, help="Calendar days back to probe history depth")
    ap.add_argument("--token", default=os.environ.get("DHAN_ACCESS_TOKEN", ""), help="Dhan access token")
    ap.add_argument("--headers-json", default=os.environ.get("DHAN_HEADERS_JSON", ""), help="Optional JSON headers")
    args = ap.parse_args()

    sec_map = load_nse_eq_sec_ids()
    sess = make_session(token=args.token, headers_json=args.headers_json)

    today = dt.datetime.now(IST).date()
    probe_sym = args.symbols[0].upper()
    probe_id = sec_map.get(probe_sym)
    if not probe_id:
        sys.exit(f"Could not find SEC_ID for {probe_sym} in Dhan scrip master.")

    print(f"\n=== 1. PROBING HISTORY DEPTH FOR {probe_sym} (SEC_ID={probe_id}) ===")
    valid_dates = []
    for back in range(0, args.days_probe):
        d = today - dt.timedelta(days=back)
        if d.weekday() >= 5:
            continue
        try:
            candles = fetch_orderflow_day(sess, probe_id, d)
            if candles:
                m = analyze_footprint(candles)
                valid_dates.append(d)
                print(f"  {d} | OK | candles={m['candles']:2d} | Delta%={m['delta_pct']:+6.2f}% | "
                      f"POC={m['poc']:8.2f} | vsPOC={m['vs_poc_pct']:+5.2f}% | {m['absorption']:11s} | "
                      f"Stack B/S={m['stack_buy']}/{m['stack_sell']}")
            else:
                print(f"  {d} | EMPTY (holiday or beyond history window)")
        except Exception as e:
            print(f"  {d} | ERROR: {e}")
            break
        time.sleep(0.3)

    if not valid_dates:
        print("\nNo order flow data returned. Check if DHAN_ACCESS_TOKEN / DHAN_HEADERS_JSON is required or expired.")
        return

    latest_d = valid_dates[0]
    print(f"\n=== 2. MULTI-SYMBOL SNAPSHOT ON {latest_d} ===")
    rows = []
    for sym in [s.upper() for s in args.symbols]:
        sid = sec_map.get(sym)
        if not sid:
            print(f"  {sym}: SEC_ID not found")
            continue
        candles = fetch_orderflow_day(sess, sid, latest_d)
        m = analyze_footprint(candles)
        if m:
            rows.append({"symbol": sym, "sec_id": sid, **m})
        time.sleep(0.3)

    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()



