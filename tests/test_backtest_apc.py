import numpy as np
import pandas as pd
import pytest

from ccp import apc, backtest


def test_kupiec_accepts_the_right_rate_and_rejects_a_wrong_one():
    rng = np.random.default_rng(0)
    ok = rng.random(2500) < 0.01
    bad = rng.random(2500) < 0.04
    assert backtest.kupiec(ok, 0.99)["p"] > 0.05
    assert backtest.kupiec(bad, 0.99)["p"] < 0.001


def test_christoffersen_detects_clustered_breaches():
    hits = np.zeros(2000, bool)
    hits[100:110] = True   # ten breaches in a row
    assert backtest.christoffersen(hits)["p"] < 0.01
    spread = np.zeros(2000, bool)
    spread[::200] = True
    assert backtest.christoffersen(spread)["p"] > 0.05


def test_traffic_light_zones():
    assert backtest.traffic_light(4) == "green"
    assert backtest.traffic_light(5) == "yellow"
    assert backtest.traffic_light(9) == "yellow"
    assert backtest.traffic_light(10) == "red"


def test_buffer_tool_releases_in_stress_and_floor_tool_never_goes_below_stressed():
    m = pd.Series([1.0] * 50 + [3.0] * 10 + [1.0] * 40)
    stressed = 2.0
    buf = apc.buffer(m, 0.25)
    assert buf.iloc[0] == pytest.approx(1.25)
    assert buf.iloc[55] <= 3.0 * 1.25
    fl = apc.stressed_floor(m, stressed, weight=0.5)
    assert (fl >= 0.5 * stressed - 1e-12).all()
    w = apc.weighted(m, stressed, 0.25)
    assert w.iloc[0] == pytest.approx(0.75 * 1.0 + 0.25 * 2.0)


def test_procyclicality_metrics():
    m = pd.Series([1.0, 1.0, 2.0, 2.0, 1.0], index=pd.date_range("2020-01-01", periods=5))
    out = apc.metrics(m, window=2)
    assert out["peak_to_trough"] == pytest.approx(2.0)
    assert out["max_1d_increase"] == pytest.approx(1.0)
