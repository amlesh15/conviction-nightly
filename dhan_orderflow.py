# ==================================================================================
# DHAN ORDER FLOW MODULE (Nightly Footprint Fetcher & Cache)
#   Fetches 1M footprint candles for all active F&O stocks from:
#     https://ticks.dhan.co/orderflow/getOrderFlow/v2
#   Computes per-stock daily metrics:
#     - delta_pct   : (BuyVol - SellVol) / TotalVol * 100
#     - poc         : Price level with highest traded volume
#     - vs_poc_pct  : (Approx Close / POC - 1) * 100
#     - of_flag     : BULL_ABSORB | BEAR_ABSORB | STRONG_BUY | STRONG_SELL | ""
#   Caches each session to <CACHE_DIR>/orderflow/YYYY-MM-DD.parquet.
#   Fail-safe: returns empty DataFrame if DHAN_ACCESS_TOKEN is missing/expired.
# ==================================================================================
import os
import datetime as dt
import concurrent.futures as cf
import requests
import numpy as np
import pandas as pd

SCRIP_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
OF_URL = "https://ticks.dhan.co/orderflow/getOrderFlow/v2"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def _load_sec_map(cache_dir: str) -> dict[str, int]:
    os.makedirs(cache_dir, exist_ok=True)
    fp = os.path.join(cache_dir, "dhan_scrip_master.csv")
    if not os.path.exists(fp):
        r = requests.get(SCRIP_MASTER_URL, timeout=60)
        r.raise_for_status()
        with open(fp, "wb") as f:
            f.write(r.content)

    df = pd.read_csv(fp, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    mask = (
        (df["SEM_EXM_EXCH_ID"].astype(str).str.strip() == "NSE")
        & (df["SEM_SEGMENT"].astype(str).str.strip() == "E")
        & (df["SEM_INSTRUMENT_NAME"].astype(str).str.strip() == "EQUITY")
    )
    eq = df[mask]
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


def _analyze_candles(candles: list[dict]) -> dict | None:
    if not candles:
        return None
    vol_by_px, delta_by_px = {}, {}
    tot_buy = tot_sell = 0.0
    all_px = []
    last_close = np.nan

    for c in candles:
        prices = c.get("price") or []
        buys = c.get("buy_vol") or []
        sells = c.get("sell_vol") or []
        if not prices:
            continue
        tot_buy += float(sum(buys))
        tot_sell += float(sum(sells))
        all_px.extend(prices)
        last_close = float(prices[0])
        for p, b, s in zip(prices, buys, sells):
            pf = float(p)
            bf, sf = float(b), float(s)
            vol_by_px[pf] = vol_by_px.get(pf, 0.0) + bf + sf
            delta_by_px[pf] = delta_by_px.get(pf, 0.0) + (bf - sf)

    tot_vol = tot_buy + tot_sell
    if tot_vol <= 0 or not all_px:
        return None

    day_hi, day_lo = max(all_px), min(all_px)
    day_rng = day_hi - day_lo
    poc = max(vol_by_px.items(), key=lambda kv: kv[1])[0]
    delta_pct = round(((tot_buy - tot_sell) / tot_vol) * 100.0, 2)
    vs_poc_pct = round(((last_close / poc) - 1.0) * 100.0, 2) if poc > 0 else 0.0

    of_flag = ""
    if day_rng > 0:
        bot_cut = day_lo + 0.20 * day_rng
        top_cut = day_hi - 0.20 * day_rng
        bot_delta = sum(d for p, d in delta_by_px.items() if p <= bot_cut)
        top_delta = sum(d for p, d in delta_by_px.items() if p >= top_cut)
        close_pos = (last_close - day_lo) / day_rng

        if (bot_delta < -0.05 * tot_vol and close_pos >= 0.55) or (delta_pct <= -10.0 and vs_poc_pct > 0.15):
            of_flag = "BULL_ABSORB"
        elif (top_delta > 0.05 * tot_vol and close_pos <= 0.45) or (delta_pct >= 10.0 and vs_poc_pct < -0.15):
            of_flag = "BEAR_ABSORB"
        elif delta_pct >= 8.0 and vs_poc_pct >= 0.0:
            of_flag = "STRONG_BUY"
        elif delta_pct <= -8.0 and vs_poc_pct <= 0.0:
            of_flag = "STRONG_SELL"

    return {
        "delta_pct": delta_pct,
        "poc": round(poc, 2),
        "vs_poc_pct": vs_poc_pct,
        "of_flag": of_flag,
    }


def fetch_orderflow_for_date(
    symbols: list[str],
    date_str: str,
    cache_dir: str,
    token: str = "",
    workers: int = 10,
) -> pd.DataFrame:
    """Returns DataFrame [symbol, delta_pct, poc, vs_poc_pct, of_flag] for `date_str` (cached)."""
    of_dir = os.path.join(cache_dir, "orderflow")
    os.makedirs(of_dir, exist_ok=True)
    fp = os.path.join(of_dir, f"{date_str}.parquet")
    if os.path.exists(fp):
        try:
            df = pd.read_parquet(fp)
            if not df.empty:
                print(f"Order flow loaded from cache: {date_str} ({len(df)} symbols)")
                return df
        except Exception:
            pass

    tok = (token or os.environ.get("DHAN_ACCESS_TOKEN", "")).strip()
    if not tok:
        print("DHAN_ACCESS_TOKEN not set — skipping order flow fetch.")
        return pd.DataFrame()

    try:
        sec_map = _load_sec_map(cache_dir)
    except Exception as e:
        print(f"Dhan scrip master load failed: {e}")
        return pd.DataFrame()

    d = dt.date.fromisoformat(date_str)
    s_utc = dt.datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).astimezone(dt.timezone.utc)
    e_utc = dt.datetime(d.year, d.month, d.day, 15, 30, tzinfo=IST).astimezone(dt.timezone.utc)
    s_ts, e_ts = int(s_utc.timestamp()), int(e_utc.timestamp())
    s_iso, e_iso = s_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z"), e_utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    sess = requests.Session()
    sess.headers.update({
        "content-type": "application/json",
        "origin": "https://tv.dhan.co",
        "referer": "https://tv.dhan.co/",
        "access-token": tok,
        "auth": tok,
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    })
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20))

    def one(sym: str):
        sid = sec_map.get(sym.upper())
        if not sid:
            return None
        payload = {
            "EXCH": "NSE", "SEG": "E", "SEC_ID": sid,
            "START": s_ts, "END": e_ts, "START_TIME": s_iso, "END_TIME": e_iso,
        }
        try:
            r = sess.post(OF_URL, json=payload, timeout=15)
            if r.status_code != 200:
                return None
            js = r.json() or {}
            if not js.get("success"):
                return None
            m = _analyze_candles(((js.get("data") or {}).get("candles")) or [])
            return {"symbol": sym, **m} if m else None
        except Exception:
            return None

    rows = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(one, symbols):
            if res is not None:
                rows.append(res)

    if not rows:
        print(f"Order flow returned 0 symbols for {date_str} (token expired or holiday).")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.to_parquet(fp, index=False)
    print(f"Order flow fetched & cached: {date_str} ({len(df)}/{len(symbols)} symbols)")
    return df

