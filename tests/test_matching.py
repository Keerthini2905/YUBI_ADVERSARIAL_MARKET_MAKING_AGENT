"""Unit tests for MatchingEngine: FIFO, partial fills, STP, cancel/replace, fees."""

from mm.core.matching import MatchingEngine, compute_fee_tick_lots
from mm.core.types import OrderType, Side, STPMode, TimeInForce


def test_fifo_partial_fills_and_unique_ids() -> None:
    eng = MatchingEngine(maker_fee_bps=-1, taker_fee_bps=2)
    r1 = eng.submit_order("alice", "a1", Side.SELL, 100, 5, 1)
    r2 = eng.submit_order("bob", "b1", Side.SELL, 100, 5, 2)
    assert r1.acks[0].status == "ACCEPTED"
    assert r2.acks[0].status == "ACCEPTED"

    r3 = eng.submit_order("charlie", "c1", Side.BUY, 100, 7, 3)
    assert len(r3.trades) == 2
    assert r3.trades[0].maker_id == "alice" and r3.trades[0].qty == 5
    assert r3.trades[1].maker_id == "bob" and r3.trades[1].qty == 2
    assert r3.trades[0].trade_id != r3.trades[1].trade_id

    fill_ids = [f.fill_id for f in r3.fills]
    assert len(fill_ids) == len(set(fill_ids)) == 4
    assert eng.book.best_ask() == 100
    assert eng.book.best_ask_qty() == 3
    eng.book.check_integrity()


def test_self_trade_prevention_modes() -> None:
    eng = MatchingEngine(stp_mode=STPMode.CANCEL_OLDEST)
    r1 = eng.submit_order("mm", "q1", Side.SELL, 100, 5, 1)
    r2 = eng.submit_order("mm", "q2", Side.BUY, 100, 3, 2)
    assert any(a.status == "CANCELED_STP" and a.order_id == r1.order_id for a in r2.acks)
    assert not r2.trades
    assert eng.book.best_bid() == 100
    eng.book.check_integrity()

    eng2 = MatchingEngine(stp_mode=STPMode.CANCEL_NEWEST)
    eng2.submit_order("mm", "q1", Side.SELL, 100, 5, 1)
    r3 = eng2.submit_order("mm", "q2", Side.BUY, 100, 3, 2)
    assert r3.acks[-1].status == "CANCELED_STP"
    assert not r3.trades
    assert eng2.book.best_ask() == 100
    eng2.book.check_integrity()


def test_post_only_ioc_market_and_cancel_replace() -> None:
    eng = MatchingEngine()
    eng.submit_order("bob", "b1", Side.SELL, 100, 10, 1)

    # POST_ONLY crossing rejected
    po = eng.submit_order("alice", "a1", Side.BUY, 100, 2, 2, tif=TimeInForce.POST_ONLY)
    assert po.rejects and po.rejects[0].reason == "POST_ONLY_WOULD_CROSS"

    # IOC partial fill cancels remainder
    ioc = eng.submit_order("alice", "a2", Side.BUY, 100, 4, 3, tif=TimeInForce.IOC)
    assert len(ioc.trades) == 1 and ioc.trades[0].qty == 4
    assert eng.book.best_ask_qty() == 6

    # Replace order
    b1_id = eng.book.orders_for_owner("bob")[0].order_id
    rep = eng.replace_order("bob", b1_id, "b2", 101, 8, 4)
    assert rep.acks[0].status == "REPLACED_CANCEL"
    assert eng.book.best_ask() == 101
    assert eng.book.best_ask_qty() == 8

    # Market order sweeps
    mkt = eng.submit_order("alice", "m1", Side.BUY, 0, 10, 5, order_type=OrderType.MARKET)
    assert len(mkt.trades) == 1 and mkt.trades[0].qty == 8
    assert mkt.acks[-1].status == "CANCELED_IOC"
    assert eng.book.best_ask() is None
    eng.book.check_integrity()


def test_cancel_races_and_fee_truncation() -> None:
    eng = MatchingEngine()
    r = eng.submit_order("alice", "a1", Side.BUY, 99, 5, 1)
    oid = r.order_id
    assert oid is not None

    # Unauthorized cancel
    unauth = eng.cancel_order("bob", oid, 2)
    assert unauth.rejects[0].reason == "UNAUTHORIZED_CANCEL"

    # Valid cancel then second cancel race
    ok = eng.cancel_order("alice", oid, 3)
    assert ok.acks[0].status == "CANCELED"
    race = eng.cancel_order("alice", oid, 4)
    assert race.rejects[0].reason == "UNKNOWN_ORDER"

    assert compute_fee_tick_lots(100, 1, -1) == 0
    assert compute_fee_tick_lots(10_000, 1, -1) == -1
    assert compute_fee_tick_lots(10_000, 1, 2) == 2
