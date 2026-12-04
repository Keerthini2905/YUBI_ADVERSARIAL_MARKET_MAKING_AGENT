"""Unit tests for Avellaneda-Stoikov quoting formulas and online estimators."""

import math

import pytest

from mm.strategy.estimators import FillIntensityEstimator, SigmaEstimator
from mm.strategy.quoting import clamp_quotes, micro_price, optimal_half_spread, reservation_price


def test_micro_price_and_as_formulas_against_hand_values() -> None:
    # micro = (100 * 30 + 102 * 10) / 40 = 4020 / 40 = 100.5
    mp = micro_price(100, 102, bid_qty=10, ask_qty=30)
    assert math.isclose(mp, 100.5, rel_tol=1e-9)
    assert micro_price(100, 102, 0, 0) == 101.0

    # r = 100.5 - 5 * 0.1 * 2.0 * 10.0 = 90.5
    r = reservation_price(100.5, inventory=5, gamma=0.1, sigma2=2.0, tau=10.0)
    assert math.isclose(r, 90.5, rel_tol=1e-9)

    # delta = 0.5 * (0.1 * 2.0 * 10.0 + (2 / 0.1) * ln(1 + 0.1 / 0.5))
    expected_delta = 0.5 * (2.0 + 20.0 * math.log(1.2))
    delta = optimal_half_spread(gamma=0.1, sigma2=2.0, tau=10.0, k=0.5)
    assert math.isclose(delta, expected_delta, rel_tol=1e-9)


def test_reservation_price_monotonic_in_inventory() -> None:
    r_short = reservation_price(100.0, inventory=-10, gamma=0.1, sigma2=1.0, tau=5.0)
    r_flat = reservation_price(100.0, inventory=0, gamma=0.1, sigma2=1.0, tau=5.0)
    r_long = reservation_price(100.0, inventory=10, gamma=0.1, sigma2=1.0, tau=5.0)
    assert r_short > r_flat > r_long


def test_clamp_quotes_non_crossing() -> None:
    bid, ask = clamp_quotes(101.8, 100.2, best_bid=99, best_ask=101)
    assert bid < 101
    assert ask > 99
    assert bid < ask

    with pytest.raises(ValueError):
        optimal_half_spread(gamma=0.0, sigma2=1.0, tau=1.0, k=0.5)
    with pytest.raises(ValueError):
        optimal_half_spread(gamma=0.1, sigma2=1.0, tau=1.0, k=0.0)


def test_sigma_and_fill_intensity_estimators() -> None:
    sig = SigmaEstimator(alpha=0.2, initial_sigma2=0.5)
    sig.update(100.0)
    v1 = sig.update(102.0)
    assert v1 > 0.5

    k_est = FillIntensityEstimator(k_default=0.8)
    # More fills at delta=1 than delta=4 -> positive k
    for _ in range(15):
        k_est.record_fill(1.0)
    for _ in range(5):
        k_est.record_fill(2.0)
    for _ in range(2):
        k_est.record_fill(4.0)
    assert 0.05 <= k_est.k <= 5.0
