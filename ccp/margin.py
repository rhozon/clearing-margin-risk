"""Initial margin by filtered historical simulation (FHS), the method most clearing houses use
for futures and options portfolios (Barone-Adesi, Giannopoulos and Vosper, 1999).

1. Each asset's daily log return gets a GARCH(1,1) with Student-t errors.
2. Returns are divided by their conditional volatility; the standardised residual vectors keep
   the dependence between assets on the same day.
3. A scenario draws `horizon` days of residual vectors at random (the margin period of risk),
   scales each by today's forecast volatility and adds them up.
4. Each portfolio is revalued in every scenario; the margin is the expected shortfall of the
   loss at 99%: the mean of the worst 1% of scenarios.

Options are repriced in full (Black-76) on each scenario of the underlying and of implied
volatility, so their gamma and vega enter the margin, not only their delta.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .pricing import OptionPosition, black76

LEVEL = 0.99
MPOR = 2  # margin period of risk, days


def garch_filter(r: pd.Series, params=None):
    """Standardised residuals and the one-day-ahead volatility forecast, both in return units.
    With `params` the model is not re-estimated, only run through the data (cheap); the fitted
    parameters are returned as the third value."""
    from arch import arch_model

    mod = arch_model(100 * r.dropna(), mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mod.fix(params) if params is not None else mod.fit(disp="off")
    sig = fit.conditional_volatility / 100
    z = r.dropna() / sig
    f = fit.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
    return z, float(np.sqrt(f) / 100), fit.params


def fhs_scenarios(returns: pd.DataFrame, horizon: int = MPOR, n: int = 10000, seed: int = 0,
                  garch: bool = True, vol_floor: dict | None = None, params: dict | None = None,
                  out_params: dict | None = None) -> pd.DataFrame:
    """Joint scenarios of the `horizon`-day log return of every column. `params` reuses GARCH
    parameters per column; `out_params`, if given, receives the parameters used."""
    r = returns.dropna()
    if garch:
        zs, now = {}, {}
        for c in r:
            zs[c], now[c], pr = garch_filter(r[c], (params or {}).get(c))
            if out_params is not None:
                out_params[c] = pr
            if vol_floor and c in vol_floor:
                now[c] = max(now[c], vol_floor[c])
        Z = pd.DataFrame(zs).dropna()
        scale = np.array([now[c] for c in Z.columns])
    else:
        Z = r / r.std()
        scale = r.std().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(Z), size=(n, horizon))
    sims = Z.to_numpy()[idx].sum(axis=1) * scale
    return pd.DataFrame(sims, columns=Z.columns)


def fhs_with_vol(returns: pd.DataFrame, dvol: pd.DataFrame, horizon: int = MPOR, n: int = 10000, seed: int = 0):
    """Joint scenarios of returns (FHS with GARCH) and of implied-volatility changes. Each drawn
    day carries its own change of implied volatility: the DVOL change where DVOL exists, and,
    before it, the change predicted from that day's return by a regression on the overlap plus a
    residual drawn from the overlap. Returns (ret, dvol) as dicts of arrays."""
    r = returns.dropna()
    zs, now = {}, {}
    for c in r:
        zs[c], now[c], _ = garch_filter(r[c])
    Z = pd.DataFrame(zs).dropna()
    dv_obs = dvol.diff().reindex(Z.index)
    rng = np.random.default_rng(seed)
    dv = pd.DataFrame(index=Z.index)
    for c in r:
        both = pd.concat([r[c].reindex(Z.index), dv_obs[c]], axis=1, keys=["r", "v"]).dropna()
        b = np.polyfit(both["r"], both["v"], 1)
        resid = (both["v"] - np.polyval(b, both["r"])).to_numpy()
        fill = np.polyval(b, r[c].reindex(Z.index)) + rng.choice(resid, len(Z))
        dv[c] = dv_obs[c].fillna(pd.Series(fill, index=Z.index))
    idx = rng.integers(0, len(Z), size=(n, horizon))
    scale = np.array([now[c] for c in Z.columns])
    ret = Z.to_numpy()[idx].sum(axis=1) * scale
    dvs = dv[list(Z.columns)].to_numpy()[idx].sum(axis=1)
    return ({c: ret[:, j] for j, c in enumerate(Z.columns)}, {c: dvs[:, j] for j, c in enumerate(Z.columns)},
            {c: now[c] for c in Z.columns})


def expected_shortfall(pnl: np.ndarray, level: float = LEVEL) -> float:
    """Mean loss in the worst (1 - level) share of scenarios, as a positive number. `pnl` is a
    profit and loss; losses are negative."""
    loss = -np.asarray(pnl, float)
    q = np.quantile(loss, level)
    return float(loss[loss >= q].mean())


def value_at_risk(pnl: np.ndarray, level: float = LEVEL) -> float:
    return float(np.quantile(-np.asarray(pnl, float), level))


def linear_pnl(exposure: dict, scenarios: pd.DataFrame) -> np.ndarray:
    """P&L of linear positions; `exposure` is the US$ value held per asset."""
    out = np.zeros(len(scenarios))
    for c, v in exposure.items():
        out += v * np.expm1(scenarios[c].to_numpy())
    return out


def portfolio_margin(exposure: dict, scenarios: pd.DataFrame, level: float = LEVEL) -> float:
    return expected_shortfall(linear_pnl(exposure, scenarios), level)


def option_pnl(positions: list[OptionPosition], forward: dict, ret: dict, dvol: dict, horizon_days: int = MPOR) -> np.ndarray:
    """Full revaluation of option positions. `ret[cur]` are log returns of the underlying and
    `dvol[cur]` absolute changes of implied volatility (decimals), one value per scenario."""
    n = len(next(iter(ret.values())))
    out = np.zeros(n)
    dt = horizon_days / 365.0
    for p in positions:
        F0 = forward[p.cur]
        v0 = black76(F0, p.K, p.T, p.iv, p.kind)
        F1 = F0 * np.exp(ret[p.cur])
        s1 = np.maximum(p.iv + dvol[p.cur], 0.05)
        v1 = black76(F1, p.K, max(p.T - dt, 1e-6), s1, p.kind)
        out += p.qty * (v1 - v0)
    return out


def span_grid(positions: list[OptionPosition], forward: dict, price_range: dict, vol_range: float = 0.15) -> pd.DataFrame:
    """A SPAN-style grid for comparison: 7 price moves (0, ±1/3, ±2/3, ±1 of the range) times 2 vol
    moves, plus two extreme price moves at 3x the range counted at 35%. Returns the loss of each
    scenario; the requirement is the worst one."""
    rows = []
    cur = next(iter(price_range))
    for frac in (0, 1 / 3, -1 / 3, 2 / 3, -2 / 3, 1, -1):
        for dv in (vol_range, -vol_range):
            r = np.log1p(frac * price_range[cur])
            pnl = option_pnl(positions, forward, {cur: np.array([r])}, {cur: np.array([dv])})
            rows.append({"price_move": frac * price_range[cur], "vol_move": dv, "loss": float(-pnl[0])})
    for frac in (3, -3):
        r = np.log1p(max(frac * price_range[cur], -0.95))
        pnl = option_pnl(positions, forward, {cur: np.array([r])}, {cur: np.array([0.0])})
        rows.append({"price_move": frac * price_range[cur], "vol_move": 0.0, "loss": 0.35 * float(-pnl[0])})
    return pd.DataFrame(rows)
