# ==================================================================================
# PURE RAW FOOTPRINT ENGINE — NIFTY FUTURES (TREND + REVERSAL)
#   Uses ONLY Dhan raw footprint arrays: price[], buy_vol[], sell_vol[]
#   Zero VWAP, zero OI, zero moving averages, zero lagging indicators.
#
#   Env: DHAN_ACCESS_TOKEN | GCP_SA_JSON (opt) | SHEET_ID (opt)
#   Usage: python nifty_footprint_raw.py --days 14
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
import gspread
from google.oauth2.service_account import Credentials

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
SCRIP_CACHE = "dhan_scrip_master.csv"
OF_URL = "https://ticks.dhan.co/orderflow/getOrderFlow/v2"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SHEET_TAB = "Nifty Raw Footprint"

TARGET_PTS   = 80.0
STOP_PTS     = 40.0
HORIZON_BARS = 12    # 6 x 5m = 30 minutes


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


def fetch_raw_footprint(sess: requests.Session, sec_id: int, date_ist: dt.date) -> list[dict]:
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


def build_5m_raw_bars(candles: list[dict]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame()

    buckets = {}
    for c in sorted(candles, key=lambda x: x.get("time", 0)):
        ts = int(c.get("time", 0))
        if ts > 0:
            buckets.setdefault((ts // 300) * 300, []).append(c)

    rows = []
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
        delta = tot_b - tot_s
        poc = max(vol_px.items(), key=lambda kv: kv[1])[0]
        t_ist = dt.datetime.fromtimestamp(b_ts, tz=IST)

        rows.append({
            "ts": t_ist.strftime("%Y-%m-%d %H:%M"),
            "hhmm": t_ist.hour * 60 + t_ist.minute,
            "open": round(o_px, 2),
            "high": round(hi, 2),
            "low": round(lo, 2),
            "close": round(c_px, 2),
            "close_pos": round((c_px - lo) / rng, 2) if rng > 0 else 0.5,
            "buy_vol": int(tot_b),
            "sell_vol": int(tot_s),
            "vol": int(tot_v),
            "delta": int(delta),
            "delta_pct": round(delta / tot_v * 100.0, 2),
            "poc": round(poc, 2),
            "stack_b": stack_b,
            "stack_s": stack_s,
        })

    return pd.DataFrame(rows)


def scan_raw_signals(df: pd.DataFrame) -> list[dict]:
    if len(df) < 10:
        return []

    signals = []
    last_sig_i = -10
    n = len(df)

    for i in range(6, n - 1):
        cur = df.iloc[i]
        prev = df.iloc[i - 1]

        # Skip opening 15 mins & last 35 mins; 20m cooldown between signals
        if cur["hhmm"] < 9 * 60 + 30 or cur["hhmm"] > 14 * 60 + 55 or (i - last_sig_i) < 4:
            continue

        win = df.iloc[i - 6 : i - 1]
        win_hi, win_lo = float(win["high"].max()), float(win["low"].min())

        kind = side = ""

        # ── 1. RAW TREND CONTINUATION (2-bar aggression + POC migration + stacked imbalance) ──
        if (prev["delta_pct"] >= 12.0 and cur["delta_pct"] >= 12.0
                and cur["poc"] > prev["poc"] and cur["close"] > prev["high"] and cur["stack_b"] >= 1):
            kind, side = "TREND", "TREND LONG (CE)"
        elif (prev["delta_pct"] <= -12.0 and cur["delta_pct"] <= -12.0
                and cur["poc"] < prev["poc"] and cur["close"] < prev["low"] and cur["stack_s"] >= 1):
            kind, side = "TREND", "TREND SHORT (PE)"

        # ── 2. RAW REVERSAL (Trapped Aggressors at extreme + Delta Flip through POC) ──
        elif (prev["high"] >= win_hi and prev["delta_pct"] >= 12.0 and prev["close_pos"] <= 0.45
                and cur["delta_pct"] <= -6.0 and cur["close"] < prev["poc"]):
            kind, side = "REVERSAL", "REV SHORT (PE)"
        elif (prev["low"] <= win_lo and prev["delta_pct"] <= -12.0 and prev["close_pos"] >= 0.55
                and cur["delta_pct"] >= 6.0 and cur["close"] > prev["poc"]):
            kind, side = "REVERSAL", "REV LONG (CE)"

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
            "type": kind,
            "signal": side,
            "entry": entry,
            "prev_poc": prev["poc"],
            "cur_poc": cur["poc"],
            "prev_d%": prev["delta_pct"],
            "cur_d%": cur["delta_pct"],
            "stack_b": cur["stack_b"],
            "stack_s": cur["stack_s"],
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
    ap = argparse.ArgumentParser(description="Pure Raw Footprint Engine — Nifty Futures")
    ap.add_argument("--days", type=int, default=14, help="Calendar days back to replay")
    args = ap.parse_args()

    tok = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
    if not tok:
        sys.exit("Error: DHAN_ACCESS_TOKEN env var is empty.")

    sec_id, tsym, exp = find_nifty_fut_sec_id()
    print(f"Contract: {tsym} | SEC_ID={sec_id} | Expiry={exp}")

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
        candles = fetch_raw_footprint(sess, sec_id, d)
        if not candles:
            continue
        df5 = build_5m_raw_bars(candles)
        sigs = scan_raw_signals(df5)
        print(f"  {d} | 5m bars: {len(df5):2d} | Signals: {len(sigs)}")
        all_sigs.extend(sigs)
        time.sleep(0.25)

    if not all_sigs:
        print("\nNo raw footprint signals detected in window.")
        return

    res = pd.DataFrame(all_sigs).sort_values("timestamp").reset_index(drop=True)
    print("\n================ RAW FOOTPRINT SIGNAL LOG ================")
    print(res.to_string(index=False))

    print("\n================ PERFORMANCE BREAKDOWN ================")
    for label, sub in [
        ("OVERALL", res),
        ("TREND", res[res["type"] == "TREND"]),
        ("REVERSAL", res[res["type"] == "REVERSAL"]),
    ]:
        if sub.empty:
            continue
        w = int(sub["outcome"].str.startswith("WIN").sum())
        print(f"  {label:10s} | Trades: {len(sub):2d} | Win%: {w/len(sub)*100:5.1f}% | "
              f"Net: {sub['pnl_pts'].sum():+6.1f} pts | Avg: {sub['pnl_pts'].mean():+5.1f} pts | "
              f"MFE/MAE: +{sub['mfe_30m'].mean():.1f} / {sub['mae_30m'].mean():.1f}")
    write_sheet(res)


if __name__ == "__main__":
    main()

