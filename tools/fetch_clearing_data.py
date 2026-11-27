"""Download the public market data for the clearing-house risk case.

    python -I fetch_clearing_data.py C:/Users/rodri/data/clearing

* Coinbase Exchange daily candles, BTC-USD since 2015-07 and ETH-USD since 2016-05 (public).
* Deribit public API: book summaries of every BTC and ETH option and future (mark price, mark
  IV, open interest), order books of the perpetuals and futures (depth 1000), the DVOL
  implied-volatility index history, and the daily history of the perpetuals.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

UA = {"User-Agent": "market-data-fetch/1.0"}


def get(url, params=None):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # rate limits: back off
            time.sleep(2 + 3 * k)
            err = e
    raise err


def coinbase(product, start, out):
    rows, t = [], start
    end_all = datetime.now(timezone.utc)
    while t < end_all:
        t2 = min(t + timedelta(days=299), end_all)
        rows += get(f"https://api.exchange.coinbase.com/products/{product}/candles",
                    {"granularity": 86400, "start": t.isoformat(), "end": t2.isoformat()})
        t = t2
        time.sleep(0.4)
    rows = sorted({r[0]: r for r in rows}.values())
    with open(out, "w") as f:
        f.write("date,low,high,open,close,volume\n")
        for r in rows:
            f.write(f"{datetime.fromtimestamp(r[0], timezone.utc):%Y-%m-%d},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]}\n")
    return len(rows)


def main(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    print("BTC", coinbase("BTC-USD", datetime(2015, 7, 20, tzinfo=timezone.utc), root / "coinbase_btc_usd.csv"))
    print("ETH", coinbase("ETH-USD", datetime(2016, 5, 18, tzinfo=timezone.utc), root / "coinbase_eth_usd.csv"))
    D = "https://www.deribit.com/api/v2/public/"
    snap = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M")
    s = root / f"deribit_{snap}"
    s.mkdir(exist_ok=True)
    for cur in ("BTC", "ETH"):
        for kind in ("option", "future"):
            r = get(D + "get_book_summary_by_currency", {"currency": cur, "kind": kind})["result"]
            (s / f"summary_{cur}_{kind}.json").write_text(json.dumps(r))
            print(cur, kind, len(r))
        futs = [x["instrument_name"] for x in get(D + "get_instruments", {"currency": cur, "kind": "future"})["result"]]
        books = {}
        for name in futs:
            books[name] = get(D + "get_order_book", {"instrument_name": name, "depth": 1000})["result"]
            time.sleep(0.2)
        (s / f"books_{cur}_future.json").write_text(json.dumps(books))
        now = int(time.time() * 1000)
        dvol = get(D + "get_volatility_index_data", {"currency": cur, "start_timestamp": now - 6 * 365 * 86400000,
                                                      "end_timestamp": now, "resolution": "1D"})["result"]
        (root / f"deribit_dvol_{cur}.json").write_text(json.dumps(dvol))
        perp = get(D + "get_tradingview_chart_data", {"instrument_name": f"{cur}-PERPETUAL", "resolution": "1D",
                                                      "start_timestamp": now - 8 * 365 * 86400000, "end_timestamp": now})["result"]
        (root / f"deribit_perp_{cur}_daily.json").write_text(json.dumps(perp))
        print(cur, "books", len(books), "dvol", len(dvol.get("data", [])), "perp", len(perp.get("ticks", [])))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
