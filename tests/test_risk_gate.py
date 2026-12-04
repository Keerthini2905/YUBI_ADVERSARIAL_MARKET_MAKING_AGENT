"""Unit tests for RiskGate, KillSwitch, and invariants I1, I5, I6, I8, I9, I10."""

import pytest
from pydantic import ValidationError

from mm.core.types import BookUpdate, Fill, QuoteAction, ReasonCode, Reject, Side
from mm.risk.gate import RiskGate
from mm.risk.killswitch import KillState
from mm.risk.limits import RiskLimits, StrategyParams
from mm.strategy.agent import MarketMakerAgent


def test_position_cap_including_resting_orders_i1() -> None:
    limits = RiskLimits(max_position=10, max_order_size=10, max_orders_per_sec=100)
    gate = RiskGate(limits)
    gate.on_book_update(BookUpdate(1, ((99, 10),), ((101, 10),), 99, 101, 1))
    gate.position = 4

    # 4 + 4 + 4 = 12 > 10 -> second buy must be blocked
    out = gate.filter_actions(
        10,
        [
            QuoteAction("PLACE", Side.BUY, 99, 4, "b1"),
            QuoteAction("PLACE", Side.BUY, 98, 4, "b2"),
        ],
    )
    assert len(out) == 1
    assert out[0].client_id == "b1"
    buy_q, _ = gate.resting_exposure()
    assert gate.position + buy_q <= limits.max_position


def test_price_band_self_cross_and_rate_limit_i5_i8() -> None:
    limits = RiskLimits(max_position=50, max_order_size=10, max_orders_per_sec=2, price_band_ticks=10)
    gate = RiskGate(limits)
    gate.on_book_update(BookUpdate(1, ((99, 10),), ((101, 10),), 99, 101, 1))

    # Price outside band blocked; self-cross blocked; rate limit caps at 2
    out = gate.filter_actions(
        1,
        [
            QuoteAction("PLACE", Side.BUY, 50, 2, "bad_band"),
            QuoteAction("PLACE", Side.SELL, 102, 2, "ok_ask"),
            QuoteAction("PLACE", Side.BUY, 102, 2, "self_cross"),
            QuoteAction("PLACE", Side.BUY, 99, 2, "ok_bid"),
            QuoteAction("PLACE", Side.BUY, 98, 2, "rate_limited"),
        ],
    )
    cids = [a.client_id for a in out]
    assert cids == ["ok_ask", "ok_bid"]


def test_kill_paths_i6_and_stale_data_i10() -> None:
    # 1. Drawdown kill -> HALTED and CANCEL_ALL
    limits = RiskLimits(max_drawdown_ticks=50, stale_data_ms=100, max_rejects_window=3)
    gate = RiskGate(limits)
    gate.on_book_update(BookUpdate(10, ((99, 10),), ((101, 10),), 99, 101, 1))
    gate.on_pnl_mark(10, 100)
    gate.on_pnl_mark(20, 40)  # drawdown 60 >= 50
    out = gate.filter_actions(20, [QuoteAction("PLACE", Side.BUY, 99, 1, "c1")])
    assert gate.kill_switch.state is KillState.HALTED
    assert len(out) == 1 and out[0].action == "CANCEL_ALL"
    # Subsequent calls emit nothing while halted
    assert gate.filter_actions(25, [QuoteAction("PLACE", Side.BUY, 99, 1, "c2")]) == []

    # 2. Stale market data -> PAUSED then auto-resumes on fresh update
    gate2 = RiskGate(limits)
    gate2.on_book_update(BookUpdate(10, ((99, 10),), ((101, 10),), 99, 101, 1))
    out2 = gate2.filter_actions(200, [QuoteAction("PLACE", Side.BUY, 99, 1, "c3")])
    assert gate2.kill_switch.state is KillState.PAUSED
    assert out2[0].action == "CANCEL_ALL"
    gate2.on_book_update(BookUpdate(205, ((99, 10),), ((101, 10),), 99, 101, 2))
    assert gate2.kill_switch.state is KillState.ACTIVE

    # 3. Reject storm -> PAUSED then auto-resumes after reject_pause_ms
    gate3 = RiskGate(limits)
    gate3.on_book_update(BookUpdate(10, ((99, 10),), ((101, 10),), 99, 101, 1))
    for t in (11, 12, 13):
        gate3.on_reject(Reject("c", "mm", None, t, "ERR"))
    assert gate3.kill_switch.state is KillState.PAUSED
    assert gate3.filter_actions(20, [QuoteAction("PLACE", Side.BUY, 99, 1, "c4")])[0].action == "CANCEL_ALL"
    gate3.on_book_update(BookUpdate(600, ((99, 10),), ((101, 10),), 99, 101, 2))
    out3 = gate3.filter_actions(600, [QuoteAction("PLACE", Side.BUY, 99, 1, "c5")])
    assert gate3.kill_switch.state is KillState.ACTIVE
    assert out3[0].action == "PLACE"

    # 4. Duplicate client_id -> HALTED; reconciliation mismatch -> HALTED
    gate4 = RiskGate(limits)
    gate4.on_book_update(BookUpdate(10, ((99, 10),), ((101, 10),), 99, 101, 1))
    res = gate4.filter_actions(10, [QuoteAction("PLACE", Side.BUY, 99, 1, "dup"), QuoteAction("PLACE", Side.BUY, 98, 1, "dup")])
    assert gate4.kill_switch.state is KillState.HALTED
    assert res[-1].action == "CANCEL_ALL"

    gate5 = RiskGate(limits)
    assert not gate5.kill_switch.reconcile_position(5, 3)
    assert gate5.kill_switch.state is KillState.HALTED


def test_config_safety_and_atomic_hot_reload_i9() -> None:
    with pytest.raises(ValidationError):
        StrategyParams.model_validate({"gamma": -1.0})
    with pytest.raises(ValidationError):
        StrategyParams.model_validate({"tox_thresh_widen": 0.7, "tox_thresh_one_sided": 0.5})

    agent = MarketMakerAgent()
    agent.reload_params({"gamma": 0.12, "base_size": 6})
    assert agent.params.gamma == 0.08  # not applied until event boundary
    agent.on_book_update(BookUpdate(1, ((99, 10),), ((101, 10),), 99, 101, 1))
    agent.decide(20)
    assert agent.params.gamma == 0.12 and agent.params.base_size == 6


def test_agent_profiles_and_decision_latency() -> None:
    for prof in ("safe", "balanced", "tournament"):
        agent = MarketMakerAgent(profile=prof)  # type: ignore[arg-type]
        agent.on_book_update(BookUpdate(1, ((999, 10),), ((1001, 10),), 999, 1001, 1))
        actions = agent.decide(20)
        assert any(a.action == "PLACE" for a in actions)
        assert agent.decision_latencies_ns[-1] < 5_000_000  # < 5ms (I11)

    # Loss-per-window kill
    limits = RiskLimits(max_loss_per_window_ticks=40, max_drawdown_ticks=500)
    gate = RiskGate(limits)
    gate.on_fill(Fill(1, 1, "c1", "mm", Side.BUY, 100, 1, 1, True, 0), net_pnl=10)
    gate.on_pnl_mark(50, -35)
    assert gate.kill_switch.state is KillState.HALTED
    assert gate.kill_switch.last_reason is ReasonCode.RISK_KILL_LOSS


def test_agent_in_sim_engine_never_breaches_i1_i3_i5() -> None:
    from mm.sim.engine import SimEngine
    from mm.sim.scenarios import get_scenario

    limits = RiskLimits.from_file("config/limits.json")
    params = StrategyParams.from_file("config/params.json")
    for sc_name in ("calm", "informed-burst", "flash-crash"):
        agent = MarketMakerAgent("mm", params=params, limits=limits)
        sc = get_scenario(sc_name, duration_ms=3_000)
        res = SimEngine(sc, seed=77).run(primary_agent=agent)
        agent.ledger.check_invariant_i3(res.final_mark_ticks)
        assert max(abs(q) for q in res.inventory_series) <= limits.max_position
