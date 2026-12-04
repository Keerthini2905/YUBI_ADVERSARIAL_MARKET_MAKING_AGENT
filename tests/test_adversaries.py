"""Tests for all 8 simulator scenarios, adversaries, rivals, and edge conditions."""

from mm.core.orderbook import OrderBook
from mm.core.types import Side
from mm.sim.adversaries import ParticipantConfig, ParticipantFlow
from mm.sim.engine import SimEngine
from mm.sim.rivals import ASCloneRival, FixedSpreadRival, PennyJumperRival
from mm.sim.scenarios import SCENARIO_NAMES, get_profile_specs, get_scenario


def test_all_eight_scenarios_run_cleanly_and_preserve_invariants() -> None:
    for name in SCENARIO_NAMES:
        sc = get_scenario(name, duration_ms=2_000)
        res = SimEngine(sc, seed=11).run(
            primary_agent=ASCloneRival("mm"),
            extra_agents=[PennyJumperRival("pj")] if name != "rival-war" else None,
        )
        assert res.state_hash
        for led in res.ledgers.values():
            led.check_invariant_i3(res.final_mark_ticks)


def test_latency_sniper_hits_stale_quote_after_jump() -> None:
    book = OrderBook()
    from mm.core.types import Order

    book.add_resting_order(Order(1, "c1", "mm", Side.SELL, 10_002, 5, 5, 1))
    flow = ParticipantFlow(ParticipantConfig(sniper_prob=1.0, passive_prob=0.0, noise_prob=0.0), seed=1)
    cmds = flow.step(t_ms=10, book=book, fair_ticks=10_010, future_move=0.0, last_jump=10.0)
    assert any(c.owner_id == "sniper" and c.side is Side.BUY and c.price_ticks == 10_002 for c in cmds)


def test_zero_liquidity_and_empty_book_do_not_crash() -> None:
    book = OrderBook()
    flow = ParticipantFlow(ParticipantConfig(passive_prob=0.0, noise_prob=0.5, sniper_prob=1.0), seed=2)
    cmds = flow.step(t_ms=1, book=book, fair_ticks=10_000, future_move=5.0, last_jump=10.0)
    assert isinstance(cmds, list)

    # Rivals on empty book
    rival = FixedSpreadRival("r1")
    assert rival.decide(100) == []


def test_profile_specs() -> None:
    seeds_ci, dur_ci = get_profile_specs("ci")
    seeds_full, dur_full = get_profile_specs("full")
    assert len(seeds_ci) == 5 and dur_ci == 60_000
    assert len(seeds_full) == 30 and dur_full == 600_000
    assert set(seeds_ci).isdisjoint(set(seeds_full))
