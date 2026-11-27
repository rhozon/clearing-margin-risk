"""Public market data: Coinbase daily closes, Deribit DVOL and a Deribit snapshot of every
listed option and future with its order book. See tools/fetch in the README for the download."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("CCP_DATA", Path.home() / "data" / "clearing"))
NAME = re.compile(r"^(BTC|ETH)-(\d{1,2}[A-Z]{3}\d{2})-(\d+)-([CP])$")


def closes(root: Path = DATA_DIR) -> pd.DataFrame:
    out = {}
    for cur in ("BTC", "ETH"):
        d = pd.read_csv(root / f"coinbase_{cur.lower()}_usd.csv", parse_dates=["date"]).set_index("date")["close"]
        out[cur] = d
    return pd.DataFrame(out).dropna()


def log_returns(px: pd.DataFrame) -> pd.DataFrame:
    return np.log(px).diff().dropna()


def dvol(root: Path = DATA_DIR) -> pd.DataFrame:
    out = {}
    for cur in ("BTC", "ETH"):
        d = json.loads((root / f"deribit_dvol_{cur}.json").read_text())["data"]
        s = pd.Series([r[4] for r in d], index=pd.to_datetime([r[0] for r in d], unit="ms").normalize())
        out[cur] = s.sort_index()
    return pd.DataFrame(out) / 100.0


def snapshot_dir(root: Path = DATA_DIR) -> Path:
    return sorted(root.glob("deribit_2*"))[-1]


def options(root: Path = DATA_DIR) -> pd.DataFrame:
    snap = snapshot_dir(root)
    rows = []
    for cur in ("BTC", "ETH"):
        for o in json.loads((snap / f"summary_{cur}_option.json").read_text()):
            m = NAME.match(o["instrument_name"])
            if not m or o.get("mark_iv") is None:
                continue
            exp = datetime.strptime(m.group(2), "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
            t0 = datetime.fromtimestamp(o["creation_timestamp"] / 1000, timezone.utc)
            rows.append({"instrument": o["instrument_name"], "cur": cur, "expiry": exp.date().isoformat(),
                         "T": max((exp - t0).total_seconds() / (365 * 86400), 1e-6), "K": float(m.group(3)),
                         "kind": m.group(4), "iv": o["mark_iv"] / 100.0, "F": o["underlying_price"],
                         "mark_usd": o["mark_price"] * o["underlying_price"], "oi": o["open_interest"],
                         "bid": o.get("bid_price"), "ask": o.get("ask_price"), "volume_usd": o.get("volume_usd", 0.0)})
    return pd.DataFrame(rows)


def futures(root: Path = DATA_DIR) -> pd.DataFrame:
    snap = snapshot_dir(root)
    rows = []
    for cur in ("BTC", "ETH"):
        for f in json.loads((snap / f"summary_{cur}_future.json").read_text()):
            rows.append({"instrument": f["instrument_name"], "cur": cur, "mark": f["mark_price"],
                         "oi_usd": f["open_interest"], "volume_usd": f.get("volume_usd", 0.0)})
    return pd.DataFrame(rows)


def books(cur: str, root: Path = DATA_DIR) -> dict:
    return json.loads((snapshot_dir(root) / f"books_{cur}_future.json").read_text())
