# ==================================================================================
# LIVE PRICE REFRESHER (GitHub Actions -> "Conviction Dashboard")
#   Updates ONLY the 4 live columns: LTP, Today %, High %, Low %
#   Source: Sensibull 1D candles (threaded; works reliably from GitHub Actions IPs)
#   Env: GCP_SA_JSON | SHEET_ID | SENSIBULL_COOKIE
# ==================================================================================
import os
import sys
import json
import time
import argparse
import datetime as dt
import concurrent.futures as cf
import requests
import gspread
from google.oauth2.service_account import Credentials

DASH_TAB = "Conviction Dashboard"
LIVE_MAP = [("LTP", "ltp"), ("Today %", "pct"), ("High %", "high_pct"), ("Low %", "low_pct")]
SENSI_URL = "https://oxide.sensibull.com/v1/compute/1/candles/"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def open_sheet():
    creds = Credentials.from_service_account_info(
        json.loads(os.environ["GCP_SA_JSON"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    return gspread.authorize(creds).open_by_key(os.environ["SHEET_ID"])


def fetch_sensibull_live(symbols: list[str], cookie: str, workers: int = 12) -> dict:
    sess = requests.Session()
    sess.headers.update({
        "cookie": cookie,
        "content-type": "application/json",
        "origin": "https://web.sensibull.com",
        "referer": "https://web.sensibull.com/",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    })
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24))

    today = dt.datetime.now(IST).date()
    body = {
        "from_date": (today - dt.timedelta(days=8)).isoformat(),
        "to_date": (today + dt.timedelta(days=1)).isoformat(),
        "interval": "1D",
        "skip_last_ts": False,
    }

    def one(sym):
        try:
            r = sess.post(SENSI_URL + sym, json=body, timeout=20)
            c = ((r.json() or {}).get("payload") or {}).get("candles") or []
            if len(c) < 2:
                return sym, None
            prev = float(c[-2]["close"])
            cur = c[-1]
            ltp, hi, lo = float(cur["close"]), float(cur["high"]), float(cur["low"])
            if prev <= 0:
                return sym, None
            return sym, {
                "ltp": round(ltp, 2),
                "pct": round((ltp - prev) / prev * 100, 2),
                "high_pct": round((hi - prev) / prev * 100, 2),
                "low_pct": round((lo - prev) / prev * 100, 2),
            }
        except Exception:
            return sym, None

    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for sym, val in ex.map(one, symbols):
            if val:
                out[sym] = val
    return out


def refresh_once(sh, cookie: str) -> int:
    ws = sh.worksheet(DASH_TAB)
    hdr = [h.strip() for h in ws.row_values(1)]
    hmap = {h.lower(): i + 1 for i, h in enumerate(hdr)}
    sym_col = hmap.get("symbol", 1)
    symbols = [s.strip().upper() for s in ws.col_values(sym_col)[1:] if s.strip()]
    if not symbols:
        return 0

    live = fetch_sensibull_live(symbols, cookie)
    if not live:
        print("Warning: 0 symbols returned from Sensibull (check SENSIBULL_COOKIE).")
        return 0

    n = len(symbols)
    batch = []
    for col_name, key in LIVE_MAP:
        ci = hmap.get(col_name.lower())
        if not ci:
            continue
        rng = f"{gspread.utils.rowcol_to_a1(2, ci)}:{gspread.utils.rowcol_to_a1(1 + n, ci)}"
        batch.append({"range": rng, "values": [[live.get(s, {}).get(key, "")] for s in symbols]})
    if batch:
        ws.batch_update(batch, value_input_option="USER_ENTERED")
    return len(live)


def _past_cutoff(until_ist: str) -> bool:
    hh, mm = [int(x) for x in until_ist.split(":")]
    now = dt.datetime.now(IST)
    return (now.hour, now.minute) >= (hh, mm)


def main():
    ap = argparse.ArgumentParser(description="Live price refresher for Conviction Dashboard")
    ap.add_argument("--once", action="store_true", help="Refresh once and exit")
    ap.add_argument("--interval", type=int, default=300, help="Seconds between refreshes (default: 300 = 5m)")
    ap.add_argument("--max-minutes", type=int, default=210, help="Max runtime per job in minutes")
    ap.add_argument("--until-ist", default="15:35", help="Stop time in IST HH:MM")
    args = ap.parse_args()

    cookie = os.environ.get("SENSIBULL_COOKIE", "").strip()
    if not cookie:
        sys.exit("Error: SENSIBULL_COOKIE env var is empty.")

    sh = open_sheet()
    t0 = time.monotonic()

    while True:
        now = dt.datetime.now(IST)
        try:
            n = refresh_once(sh, cookie)
            print(f"[{now.strftime('%H:%M:%S')} IST] Refreshed {n} symbols in '{DASH_TAB}'")
        except Exception as e:
            print(f"[{now.strftime('%H:%M:%S')} IST] Refresh error: {e}")

        if args.once:
            break
        if (time.monotonic() - t0) / 60.0 >= args.max_minutes or _past_cutoff(args.until_ist):
            print(f"[{now.strftime('%H:%M:%S')} IST] Session window complete. Exiting cleanly.")
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
