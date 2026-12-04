"""Unit tests for ToxicityEngine: informed vs noise flow and hysteresis."""

from mm.core.types import BookUpdate, Fill, Side, Trade
from mm.risk.limits import StrategyParams
from mm.strategy.toxicity import ToxicityEngine


def test_toxicity_rises_under_informed_flow_and_falls_under_noise() -> None:
    params = StrategyParams()
    tox = ToxicityEngine(params=params, vpin_bucket_vol=10, vpin_num_buckets=4)

    # Informed one-sided buy flow + negative markouts
    for i in range(1, 30):
        tox.on_book_update(BookUpdate(i, ((100 + i // 3, 2),), ((101 + i // 3, 20),), 100 + i // 3, 101 + i // 3, i))
        tox.on_trade(Trade(i, i, 101 + i // 3, 5, Side.BUY, i, i + 1000, "mm", "informed"))
        if i % 3 == 0:
            tox.on_fill(Fill(i, i, "c", "mm", Side.SELL, 100 + i // 3, 3, i, True, 0, "informed"))
    informed_score, _ = tox.evaluate(30, params)

    # Balanced noise flow
    for j in range(31, 130):
        side = Side.BUY if j % 2 == 0 else Side.SELL
        tox.on_book_update(BookUpdate(j, ((110, 10),), ((112, 10),), 110, 112, j))
        tox.on_trade(Trade(j, j, 111, 2, side, j, j + 1000, "mm", "noise"))
    noise_score, _ = tox.evaluate(130, params)

    assert informed_score > noise_score
    assert informed_score > 0.35


def test_hysteresis_prevents_flapping() -> None:
    params = StrategyParams(
        tox_thresh_widen=0.30,
        tox_thresh_one_sided=0.60,
        tox_thresh_pull=0.85,
        tox_hysteresis=0.05,
    )
    tox = ToxicityEngine(params=params)

    # Push score just above 0.30 -> level 1
    tox._ofi_fast = 0.8
    tox._trade_imb = 0.8
    tox._vpin = 0.8
    score, lvl = tox.evaluate(10, params)
    assert score >= 0.30 and lvl >= 1

    # Now set score to 0.27 (below 0.30, but inside hysteresis band [0.25, 0.30])
    # Force ladder_level = 1 and tune features so score ~ 0.27
    tox.ladder_level = 1
    tox._ofi_fast = 0.25
    tox._ofi_slow = 0.25
    tox._trade_imb = 0.35
    tox._vpin = 0.20
    tox._markout_ewma = 0.0
    score_mid, lvl_mid = tox.evaluate(20, params)
    assert 0.25 <= score_mid < 0.30
    assert lvl_mid == 1  # did NOT flap back down to 0
