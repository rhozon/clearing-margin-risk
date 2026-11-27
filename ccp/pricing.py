"""Black-76 for options on futures, and digital (cash-or-nothing) options.

Deribit options are European and settle on the futures index, so Black-76 on the forward is
the standard valuation. Prices here are in the quote currency (US$) per unit of underlying.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def _d1d2(F, K, T, s):
    F, K, T, s = (np.asarray(x, float) for x in (F, K, T, s))
    T = np.maximum(T, 1e-10)
    s = np.maximum(s, 1e-6)
    v = s * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return d1, d1 - v


def black76(F, K, T, s, kind: str):
    """Undiscounted Black-76 price (Deribit rates are near zero)."""
    d1, d2 = _d1d2(F, K, T, s)
    F, K = np.asarray(F, float), np.asarray(K, float)
    if kind == "C":
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - F * norm.cdf(-d1)


def delta(F, K, T, s, kind: str):
    d1, _ = _d1d2(F, K, T, s)
    return norm.cdf(d1) if kind == "C" else norm.cdf(d1) - 1.0


def digital_call(F, K, T, s):
    """Pays 1 if the underlying ends above K. Flat-smile price: N(d2)."""
    _, d2 = _d1d2(F, K, T, s)
    return norm.cdf(d2)


@dataclass
class OptionPosition:
    cur: str
    kind: str     # "C" or "P"
    K: float
    T: float      # years to expiry
    qty: float    # units of underlying, negative for short
    iv: float     # implied volatility, decimal
