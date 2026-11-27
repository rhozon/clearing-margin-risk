import numpy as np
import pandas as pd
import pytest

from ccp import margin, pricing


def test_black76_put_call_parity_and_digital_from_spread():
    F, K, T, s = 60000.0, 55000.0, 0.25, 0.6
    c = pricing.black76(F, K, T, s, "C")
    p = pricing.black76(F, K, T, s, "P")
    assert c - p == pytest.approx(F - K, rel=1e-10)
    d = pricing.digital_call(F, K, T, s)
    spread = (pricing.black76(F, K - 1, T, s, "C") - pricing.black76(F, K + 1, T, s, "C")) / 2
    assert d == pytest.approx(spread, abs=1e-6)


def test_black76_vectorises_over_scenarios():
    F = np.array([50000.0, 60000.0, 70000.0])
    v = pricing.black76(F, 60000.0, 0.1, np.array([0.5, 0.6, 0.7]), "C")
    assert v.shape == (3,) and np.all(np.diff(v) > 0)


def gaussian_returns(n=3000, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n, freq="D")
    return pd.DataFrame({"BTC": rng.normal(0, sigma, n), "ETH": rng.normal(0, sigma * 1.3, n)}, index=idx)


def test_fhs_es_matches_normal_es_on_gaussian_returns():
    r = gaussian_returns()
    sc = margin.fhs_scenarios(r, horizon=1, n=20000, seed=1, garch=False)
    pnl = sc["BTC"].to_numpy()  # one unit long
    es = margin.expected_shortfall(pnl, 0.99)
    # ES of a normal at 99%: sigma * pdf(2.326) / 0.01
    assert es == pytest.approx(0.02 * 2.665, rel=0.08)


def test_two_day_horizon_scales_by_root_two_without_dependence():
    r = gaussian_returns(seed=2)
    es1 = margin.expected_shortfall(margin.fhs_scenarios(r, 1, 20000, seed=3, garch=False)["BTC"].to_numpy(), 0.99)
    es2 = margin.expected_shortfall(margin.fhs_scenarios(r, 2, 20000, seed=3, garch=False)["BTC"].to_numpy(), 0.99)
    assert es2 / es1 == pytest.approx(np.sqrt(2), rel=0.08)


def test_hedged_portfolio_needs_less_margin_than_its_legs():
    r = gaussian_returns(seed=4)
    r["ETH"] = 0.9 * r["BTC"] + 0.1 * r["ETH"]
    sc = margin.fhs_scenarios(r, 2, 10000, seed=5, garch=False)
    long_btc = margin.portfolio_margin({"BTC": 1.0}, sc)
    hedge = margin.portfolio_margin({"BTC": 1.0, "ETH": -1.0}, sc)
    assert hedge < 0.5 * long_btc


def test_option_position_repriced_on_price_and_vol_scenarios():
    pos = [pricing.OptionPosition("BTC", "C", K=60000.0, T=0.1, qty=-1.0, iv=0.6)]
    out = margin.option_pnl(pos, forward={"BTC": 60000.0}, ret={"BTC": np.array([0.0, -0.2, 0.2])},
                            dvol={"BTC": np.zeros(3)}, horizon_days=2)
    assert out[0] > 0 and out[1] > out[0] and out[2] < -5000  # short call: gains if price falls, loses if it rises
