# ==================================================================================
# IMBALANCE LEVELS -> DHAN PINE SCRIPT
#   Reads imb_sup1..3 (Green) and imb_res1..3 (Red) from "Conviction Dashboard"
#   and writes imbalance_levels.pine for TradingView / Dhan.
#
#   Env: GCP_SA_JSON | SHEET_ID
#   Usage: python make_imbalance_pine.py
# ==================================================================================
import os
import json
import datetime as dt
import gspread
from google.oauth2.service_account import Credentials

DASH_TAB = "Conviction Dashboard"
INFO_TAB = "Run Info"
OUT_FILE = "imbalance_levels.pine"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

TEMPLATE = r'''//@version=5
indicator("Imbalance Levels", shorttitle="IMB", overlay=true)

// Imbalance (FVG) levels from Conviction Dashboard. Built __ASOF__. __COUNT__ symbols.
// Resistance (R1..R3) in Red, Support (S1..S3) in Green.

colR        = input.color(color.red, "Resistance colour")
colS        = input.color(color.green, "Support colour")
lineW       = input.int(2, "Line width", minval=1, maxval=4)
showL       = input.bool(true, "Show level labels")
labelOffset = input.int(4, "Label right offset (bars)", minval=1, maxval=50)

tk = syminfo.ticker
var string op = ""

if barstate.isfirst
__BLOCKS__

var array<line> ls = array.new<line>()
var array<label> lb = array.new<label>()

if barstate.islast
    if array.size(ls) > 0
        for i = 0 to array.size(ls) - 1
            line.delete(array.get(ls, i))
        array.clear(ls)
    if array.size(lb) > 0
        for i = 0 to array.size(lb) - 1
            label.delete(array.get(lb, i))
        array.clear(lb)
    if str.length(op) > 0
        a = str.split(op, ",")
        for i = 0 to array.size(a) - 1
            p = str.split(array.get(a, i), "~")
            if array.size(p) >= 2
                v = str.tonumber(array.get(p, 0))
                tag = array.get(p, 1)
                if not na(v)
                    c = str.startswith(tag, "R") ? colR : colS
                    array.push(ls, line.new(bar_index - 1, v, bar_index, v, extend = extend.both, color = c, width = lineW, style = line.style_solid))
                    if showL
                        array.push(lb, label.new(bar_index + labelOffset, v, tag + " " + str.tostring(v, "#.##"), style = label.style_label_left, color = color.white, textcolor = c, size = size.small))
'''


def _num(x):
    try:
        v = float(str(x).replace(",", "").strip())
        return None if v != v else v
    except Exception:
        return None


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def open_sheet():
    creds = Credentials.from_service_account_info(
        json.loads(os.environ["GCP_SA_JSON"]),
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )
    return gspread.authorize(creds).open_by_key(os.environ["SHEET_ID"])


def read_levels(sh) -> tuple[dict, str]:
    ws = sh.worksheet(DASH_TAB)
    vals = ws.get_all_values()
    if not vals:
        return {}, dt.datetime.now(IST).strftime("%Y-%m-%d")

    hdr = [h.strip() for h in vals[0]]
    si = hdr.index("symbol")
    sup_cols = [(hdr.index(f"imb_sup{n}"), f"S{n}") for n in (1, 2, 3) if f"imb_sup{n}" in hdr]
    res_cols = [(hdr.index(f"imb_res{n}"), f"R{n}") for n in (1, 2, 3) if f"imb_res{n}" in hdr]

    levels = {}
    for row in vals[1:]:
        if si >= len(row) or not row[si].strip():
            continue
        sym = row[si].strip().upper()
        items = []
        for ci, tag in res_cols + sup_cols:
            if ci < len(row):
                v = _num(row[ci])
                if v is not None:
                    items.append((v, tag))
        if items:
            levels[sym] = items

    asof = dt.datetime.now(IST).strftime("%Y-%m-%d")
    try:
        info = {r[0].strip(): r[1].strip() for r in sh.worksheet(INFO_TAB).get_all_values()[1:] if len(r) >= 2}
        if info.get("Latest data date"):
            asof = info["Latest data date"][:10]
    except Exception:
        pass
    return levels, asof


def build_pine(levels: dict, asof: str) -> str:
    blocks = []
    for sym in sorted(levels):
        assert '"' not in sym and "\\" not in sym
        joined = ",".join(f"{_fmt(v)}~{tag}" for v, tag in levels[sym])
        blocks.append(f'    if tk == "{sym}"\n        op := "{joined}"')
    return (
        TEMPLATE
        .replace("__BLOCKS__", "\n".join(blocks))
        .replace("__ASOF__", asof)
        .replace("__COUNT__", str(len(levels)))
    )


def main():
    sh = open_sheet()
    levels, asof = read_levels(sh)
    src = build_pine(levels, asof)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"Generated {OUT_FILE} as of {asof}: {len(levels)} symbols ({len(src):,} chars)")


if __name__ == "__main__":
    main()
