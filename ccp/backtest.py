"""Margin back-testing: does the margin cover the realised loss as often as it promises?

A breach is a day where the realised loss over the margin period exceeds the margin set the
day before. At a 99% level about 1% of days should breach, and breaches should not cluster.

* Kupiec (1995): likelihood-ratio test of the breach rate.
* Christoffersen (1998): test that a breach today does not make one tomorrow more likely.
* Basel traffic light on the last 250 days at 99%: up to 4 breaches green, 5 to 9 yellow,
  10 or more red.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import margin


def kupiec(hits: np.ndarray, level: float = 0.99) -> dict:
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    p = 1 - level
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph) if 0 < x < n else 0.0
    lr = -2 * (ll0 - ll1)
    return {"n": n, "breaches": x, "rate": ph, "lr": float(lr), "p": float(chi2.sf(lr, 1))}


def christoffersen(hits: np.ndarray) -> dict:
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(q, k0, k1):
        return (k0 * np.log(1 - q) if k0 and q < 1 else 0.0) + (k1 * np.log(q) if k1 and q > 0 else 0.0)

    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return {"n01": n01, "n11": n11, "lr": float(lr), "p": float(chi2.sf(max(lr, 0.0), 1))}


def traffic_light(breaches_250: int) -> str:
    return "green" if breaches_250 <= 4 else ("yellow" if breaches_250 <= 9 else "red")


def rolling_margin(returns: pd.DataFrame, exposure: dict, start: str, horizon: int = margin.MPOR,
                   lookback: int = 1500, n: int = 4000, refit_every: int = 5, seed: int = 0,
                   step: int | None = None, garch: bool = True) -> pd.DataFrame:
    """Margin set each day from data up to that day only, and the loss realised over the next
    `horizon` days. GARCH parameters are refitted every `refit_every` days; the volatility
    forecast is updated daily by the filter."""
    r = returns.dropna()
    days = r.index[r.index >= pd.Timestamp(start)]
    rows = []
    params: dict = {}
    step = step or horizon  # non-overlapping windows, so breaches are independent under the model
    for i, d in enumerate(days[:-horizon:step]):
        hist = r.loc[:d].iloc[-lookback:]
        refit = i % refit_every == 0 or not params
        got: dict = {}
        sc = margin.fhs_scenarios(hist, horizon, n, seed=seed + i, garch=garch,
                                  params=None if refit else params, out_params=got)
        if refit:
            params = got
        lp = margin.linear_pnl(exposure, sc)
        m, var = margin.expected_shortfall(lp), margin.value_at_risk(lp)
        pos = r.index.get_loc(d)
        fut = r.iloc[pos + 1: pos + 1 + horizon].sum()
        pnl = float(margin.linear_pnl(exposure, fut.to_frame().T)[0])
        rows.append({"date": d, "margin": m, "var": var, "pnl": pnl})
    out = pd.DataFrame(rows).set_index("date")
    out["breach"] = -out["pnl"] > out["margin"]
    out["var_breach"] = -out["pnl"] > out["var"]
    return out


def summary(bt: pd.DataFrame, level: float = 0.99) -> dict:
    """Statistical tests on the 99% VaR, which should be breached 1% of the time; the margin
    itself is the 99% expected shortfall, so its own breach rate (coverage) should be lower."""
    hits = bt["var_breach"].to_numpy()
    last = hits[-250:]
    return {"kupiec": kupiec(hits, level), "christoffersen": christoffersen(hits),
            "breaches_last_250": int(last.sum()), "zone": traffic_light(int(last.sum())),
            "margin_breaches": int(bt["breach"].sum()), "margin_coverage": float(1 - bt["breach"].mean()),
            "windows": int(len(bt)), "mean_margin": float(bt["margin"].mean())}
