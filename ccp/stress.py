"""Stress testing and default fund sizing ("Cover 2").

Clearing members are synthetic: the live open interest of each instrument is split at random
between members on the long side and, separately, on the short side, so the cleared book nets
to zero as a real one does. Each member's margin is its FHS expected shortfall. Under each
stress scenario, the loss a member's margin does not cover is what the default fund has to
absorb if that member fails. Cover 2 is the largest, across scenarios, of the sum of the two
largest uncovered losses: the fund a clearing house must hold to survive the default of its
two most exposed members in extreme but plausible conditions (PFMI principle 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import margin
from .pricing import OptionPosition


@dataclass
class Member:
    name: str
    futures: dict = field(default_factory=dict)      # cur -> US$ exposure (signed)
    options: list = field(default_factory=list)       # OptionPosition


def split_zero_sum(oi: float, n: int, rng: np.random.Generator, concentration: float = 0.6) -> np.ndarray:
    """Signed positions of n members on one instrument, summing to zero, each side summing to oi."""
    longs = rng.dirichlet(np.full(n, concentration)) * oi
    shorts = rng.dirichlet(np.full(n, concentration)) * oi
    return longs - shorts


def synthetic_members(fut: pd.DataFrame, opts: pd.DataFrame, n: int = 10, top_options: int = 60, seed: int = 0) -> list[Member]:
    rng = np.random.default_rng(seed)
    members = [Member(f"Member {chr(65 + i)}") for i in range(n)]
    for cur, g in fut.groupby("cur"):
        pos = split_zero_sum(g["oi_usd"].sum(), n, rng)
        for m, v in zip(members, pos):
            m.futures[cur] = float(v)
    for _, o in opts.sort_values("oi", ascending=False).head(top_options).iterrows():
        pos = split_zero_sum(o["oi"], n, rng)
        for m, q in zip(members, pos):
            m.options.append(OptionPosition(o["cur"], o["kind"], o["K"], o["T"], float(q), o["iv"]))
    return members


def member_pnl(m: Member, forward: dict, ret: dict, dvol: dict, horizon_days: int = margin.MPOR) -> np.ndarray:
    n = len(next(iter(ret.values())))
    out = np.zeros(n)
    for cur, v in m.futures.items():
        out += v * np.expm1(ret[cur])
    if m.options:
        out += margin.option_pnl(m.options, forward, ret, dvol, horizon_days)
    return out


def historical_scenarios(returns: pd.DataFrame, dvol: pd.DataFrame, horizon: int = margin.MPOR, k: int = 6) -> pd.DataFrame:
    """The k worst and k best `horizon`-day moves of BTC since 2015, with ETH on the same days
    and the change of implied volatility where DVOL exists (otherwise +0.10 on a fall, 0 on a rise)."""
    r = returns.rolling(horizon).sum().dropna()
    dv = dvol.diff(horizon).reindex(r.index)
    picks = []
    for side in (r["BTC"].nsmallest(300).index, r["BTC"].nlargest(300).index):
        got = []
        for d in side:
            if any(abs((d - u).days) < 10 for u in got):
                continue
            got.append(d)
            if len(got) >= k:
                break
        picks += got
    rows = []
    for d in picks:
        row = {"date": d.date().isoformat(), "BTC": r.at[d, "BTC"], "ETH": r.at[d, "ETH"]}
        for c in ("BTC", "ETH"):
            x = dv.at[d, c] if d in dv.index else np.nan
            row[f"dvol_{c}"] = float(x) if np.isfinite(x) else (0.10 if row["BTC"] < 0 else 0.0)
        rows.append(row)
    hyp = [{"date": "hypothetical: -40%, vol +30 pts", "BTC": np.log(0.6), "ETH": np.log(0.55), "dvol_BTC": 0.30, "dvol_ETH": 0.30},
           {"date": "hypothetical: +40%, vol +20 pts", "BTC": np.log(1.4), "ETH": np.log(1.45), "dvol_BTC": 0.20, "dvol_ETH": 0.20}]
    return pd.DataFrame(rows + hyp)


def cover2(members: list[Member], margins: dict, scen: pd.DataFrame, forward: dict) -> dict:
    ret = {c: scen[c].to_numpy() for c in ("BTC", "ETH")}
    dvol = {c: scen[f"dvol_{c}"].to_numpy() for c in ("BTC", "ETH")}
    loss = pd.DataFrame({m.name: -member_pnl(m, forward, ret, dvol) for m in members}, index=scen["date"])
    uncovered = (loss - pd.Series(margins)).clip(lower=0)
    top2 = uncovered.apply(lambda row: row.nlargest(2).sum(), axis=1)
    worst = top2.idxmax()
    return {"loss": loss, "uncovered": uncovered, "cover2_by_scenario": top2, "worst_scenario": worst,
            "cover2": float(top2.max()), "members_in_cover2": list(uncovered.loc[worst].nlargest(2).index)}
