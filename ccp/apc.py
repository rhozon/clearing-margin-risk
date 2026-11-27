"""Procyclicality: margin that jumps in a crisis drains liquidity from members exactly when it
is scarcest. Three anti-procyclicality (APC) tools, the ones in EMIR RTS article 28:

* buffer: charge 25% above the model in calm times and let the buffer be used in stress;
* stressed floor: never go below the margin computed on a stressed period, weighted;
* weighting: give 25% weight to the stressed-period margin at all times.

Metrics: peak-to-trough ratio of the margin, and its largest increase over 1 and 30 days.
"""
from __future__ import annotations

import pandas as pd


def buffer(m: pd.Series, size: float = 0.25, release_above: float = 1.5) -> pd.Series:
    """Margin with a buffer of `size`, released (charged at the model level) on days when the
    model margin is above `release_above` times its median so far."""
    med = m.expanding().median()
    stressed = m > release_above * med
    return m.where(stressed, m * (1 + size))


def stressed_floor(m: pd.Series, stressed_margin: float, weight: float = 1.0) -> pd.Series:
    return m.clip(lower=weight * stressed_margin)


def weighted(m: pd.Series, stressed_margin: float, weight: float = 0.25) -> pd.Series:
    return (1 - weight) * m + weight * stressed_margin


def metrics(m: pd.Series, window: int = 30) -> dict:
    return {"peak_to_trough": float(m.max() / m.min()),
            "max_1d_increase": float((m / m.shift(1) - 1).max()),
            f"max_{window}d_increase": float((m / m.shift(window) - 1).max()),
            "mean": float(m.mean())}
