"""Binary (digital) options: pay a fixed amount if the underlying ends above a level.

They are priced here from the live option surface: the price of a digital call is the slope
of call prices in the strike, so a tight call spread on the interpolated smile gives the
risk-neutral probability, skew included. Their risk differs from vanilla options in two ways
a margin model has to handle: the loss is bounded (a short digital can lose at most the payout
minus the premium), and near expiry the value jumps from 0 to 1 over a small price move, so a
scenario margin climbs to the bound as expiry approaches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import margin
from .pricing import black76, digital_call


def smile(opts: pd.DataFrame, cur: str, expiry: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    g = opts[(opts["cur"] == cur) & (opts["expiry"] == expiry)].sort_values("K")
    g = g.groupby("K").agg(iv=("iv", "mean"), F=("F", "first"), T=("T", "first")).reset_index()
    return g["K"].to_numpy(), g["iv"].to_numpy(), float(g["F"].iloc[0]), float(g["T"].iloc[0])


def digital_from_surface(K: float, Ks: np.ndarray, ivs: np.ndarray, F: float, T: float, h: float | None = None) -> float:
    h = h or 0.002 * F
    iv = lambda k: float(np.interp(k, Ks, ivs))
    c1 = black76(F, K - h, T, iv(K - h), "C")
    c2 = black76(F, K + h, T, iv(K + h), "C")
    return float((c1 - c2) / (2 * h))


def short_digital_margin(K: float, F: float, T: float, iv: float, ret: np.ndarray, dvol: np.ndarray,
                         payout: float = 1.0, horizon_days: int = margin.MPOR) -> dict:
    """Margin of a short digital call by scenario ES, against the bound payout - premium."""
    p0 = payout * digital_call(F, K, T, iv)
    T1 = max(T - horizon_days / 365, 1e-6)
    p1 = payout * digital_call(F * np.exp(ret), K, T1, np.maximum(iv + dvol, 0.05))
    pnl = -(p1 - p0)
    es = margin.expected_shortfall(pnl)
    bound = payout - p0
    return {"premium": float(p0), "es": float(min(es, bound)), "bound": float(bound), "es_over_bound": float(min(es, bound) / bound)}
