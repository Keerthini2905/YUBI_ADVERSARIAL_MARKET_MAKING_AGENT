"""Tests for simulator determinism and event-log replay (invariant I7)."""

from mm.sim.engine import SimEngine, replay_event_log
from mm.sim.rivals import ASCloneRival, FixedSpreadRival
from mm.sim.scenarios import get_scenario


def test_same_seed_gives_identical_hash_and_pnl() -> None:
    sc = get_scenario("volatile", duration_ms=3_000)

    r1 = SimEngine(sc, seed=42).run(primary_agent=ASCloneRival("mm"))
    r2 = SimEngine(sc, seed=42).run(primary_agent=ASCloneRival("mm"))
    r3 = SimEngine(sc, seed=43).run(primary_agent=ASCloneRival("mm"))

    assert r1.state_hash == r2.state_hash
    assert r1.ledgers["mm"].net_pnl(r1.final_mark_ticks) == r2.ledgers["mm"].net_pnl(r2.final_mark_ticks)
    assert r1.event_log == r2.event_log
    assert r1.state_hash != r3.state_hash


def test_replay_event_log_matches_live_ledgers() -> None:
    sc = get_scenario("rival-war", duration_ms=3_000)
    res = SimEngine(sc, seed=7).run(primary_agent=FixedSpreadRival("mm"))

    replayed = replay_event_log(res.event_log, maker_fee_bps=sc.maker_fee_bps, taker_fee_bps=sc.taker_fee_bps)
    for owner, led in res.ledgers.items():
        if owner not in replayed:
            assert led.fill_count == 0
            continue
        assert replayed[owner]["cash"] == led.cash
        assert replayed[owner]["pos"] == led.position
        assert replayed[owner]["realized"] == led.realized_pnl
        assert replayed[owner]["fees"] == led.fees_paid
