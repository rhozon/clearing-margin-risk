import numpy as np
import pandas as pd
import pytest

from ccp import binary, liquidation, stress
from ccp.pricing import OptionPosition


def test_synthetic_members_net_to_zero_on_every_instrument():
    fut = pd.DataFrame({"instrument": ["BTC-PERPETUAL", "ETH-PERPETUAL"], "cur": ["BTC", "ETH"], "mark": [6e4, 3e3],
                        "oi_usd": [1e9, 4e8], "volume_usd": [0, 0]})
    opts = pd.DataFrame({"cur": ["BTC"], "kind": ["C"], "K": [6e4], "T": [0.1], "iv": [0.6], "oi": [500.0]})
    ms = stress.synthetic_members(fut, opts, n=8, seed=1)
    assert abs(sum(m.futures["BTC"] for m in ms)) < 1e-3
    assert abs(sum(m.options[0].qty for m in ms)) < 1e-9


def test_cover2_is_sum_of_two_largest_uncovered_losses_in_worst_scenario():
    ms = [stress.Member("A", {"BTC": 100.0, "ETH": 0.0}), stress.Member("B", {"BTC": -50.0, "ETH": 0.0}),
          stress.Member("C", {"BTC": 30.0, "ETH": 0.0})]
    scen = pd.DataFrame({"date": ["down", "up"], "BTC": [np.log(0.5), np.log(1.5)], "ETH": [0.0, 0.0],
                         "dvol_BTC": [0.0, 0.0], "dvol_ETH": [0.0, 0.0]})
    out = stress.cover2(ms, {"A": 10.0, "B": 5.0, "C": 1.0}, scen, {"BTC": 1.0, "ETH": 1.0})
    # down: A loses 50 (uncovered 40), C loses 15 (14) -> 54; up: B loses 25 (20) -> 20
    assert out["worst_scenario"] == "down"
    assert out["cover2"] == pytest.approx(54.0)
    assert set(out["members_in_cover2"]) == {"A", "C"}


def test_walking_the_book_costs_more_for_larger_orders():
    bids = [[100.0, 10.0], [99.0, 10.0], [97.0, 100.0]]
    small = liquidation.walk_book(bids, 5, mid=100.5)
    big = liquidation.walk_book(bids, 50, mid=100.5)
    assert big["slippage"] > small["slippage"] and not big["exhausted"]
    assert liquidation.walk_book(bids, 1000, mid=100.5)["exhausted"]


def test_slicing_trades_impact_for_risk():
    bids = [[100.0, 10.0]] + [[100.0 - i, 10.0] for i in range(1, 50)]
    fast = liquidation.schedule_cost(bids, 200, 100.5, daily_vol=0.0, hours=1, slices=1)
    slow = liquidation.schedule_cost(bids, 200, 100.5, daily_vol=0.0, hours=8, slices=8)
    assert slow["impact_usd"] < fast["impact_usd"]
    risky = liquidation.schedule_cost(bids, 200, 100.5, daily_vol=0.05, hours=8, slices=8)
    assert risky["risk_usd"] > 0


def test_digital_from_surface_matches_flat_smile_and_margin_respects_bound():
    Ks = np.array([40000.0, 60000.0, 80000.0])
    ivs = np.array([0.6, 0.6, 0.6])
    from ccp.pricing import digital_call
    d = binary.digital_from_surface(60000.0, Ks, ivs, 60000.0, 0.25)
    assert d == pytest.approx(float(digital_call(60000.0, 60000.0, 0.25, 0.6)), abs=1e-3)
    rng = np.random.default_rng(0)
    m = binary.short_digital_margin(60000.0, 60000.0, 0.01, 0.6, rng.normal(0, 0.05, 5000), np.zeros(5000))
    assert m["es"] <= m["bound"] + 1e-12 and m["es_over_bound"] > 0.9  # two days before expiry: near the bound
