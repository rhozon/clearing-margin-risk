"""Cost of closing a defaulted member's position, from a real order book.

* walk_book: selling q contracts at once takes the bids in order until q is filled; the cost
  is the gap between that average price and the mid, times the quantity.
* schedule: splitting the order into k slices over a horizon pays less impact per slice (the
  book refills between slices, here assumed fully) but carries the price risk of holding the
  rest; Almgren and Chriss (2001) trade the two off. The cost of a schedule is the impact
  plus a risk charge of `z` standard deviations of the price move on the unexecuted part.
"""
from __future__ import annotations

import numpy as np


def walk_book(levels: list, qty: float, mid: float) -> dict:
    """levels: [[price, size], ...] best first. Returns average price, cost (US$ per unit of
    `qty` units, for Deribit futures sizes are in US$ notional) and whether the book ran out."""
    left, value, filled = qty, 0.0, 0.0
    for price, size in levels:
        take = min(left, size)
        value += take * price
        filled += take
        left -= take
        if left <= 0:
            break
    avg = value / filled if filled else mid
    slip = abs(avg - mid) / mid
    return {"avg_price": avg, "slippage": slip, "cost_usd": slip * filled, "filled": filled, "exhausted": left > 0}


def schedule_cost(levels: list, qty: float, mid: float, daily_vol: float, hours: float, slices: int, z: float = 2.33) -> dict:
    """Cost of selling qty in `slices` equal parts spread over `hours`."""
    per = qty / slices
    w = walk_book(levels, per, mid)
    impact = w["slippage"] * qty
    # unexecuted inventory decays linearly; risk on the average holding over the horizon
    sigma_h = daily_vol * np.sqrt(hours / 24.0)
    risk = z * sigma_h * qty * 0.5 * (1 - 1 / slices) if slices > 1 else 0.0
    return {"hours": hours, "slices": slices, "impact_usd": float(impact), "risk_usd": float(risk),
            "total_usd": float(impact + risk), "book_exhausted": w["exhausted"]}


def option_close_cost(qty: float, bid: float | None, ask: float | None, F: float, oi: float) -> float:
    """US$ cost of closing an option position at half the bid-ask spread, doubled when the
    position is more than a fifth of the open interest (thin markets move against size)."""
    ok = lambda x: x is not None and np.isfinite(x) and x > 0
    if not (ok(bid) and ok(ask)):
        spread = 0.1 * (ask if ok(ask) else (bid if ok(bid) else 0.0))
    else:
        spread = ask - bid
    mult = 2.0 if oi > 0 and abs(qty) > 0.2 * oi else 1.0
    return float(abs(qty) * 0.5 * spread * F * mult)
