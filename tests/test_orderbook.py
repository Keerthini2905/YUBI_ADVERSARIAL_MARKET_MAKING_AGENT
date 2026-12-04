"""Unit tests for OrderBook (I4 integrity, FIFO, cancel, edge cases)."""

import pytest

from mm.core.orderbook import OrderBook
from mm.core.types import Order, Side


def _make_order(oid: int, side: Side, price: int, qty: int, owner: str = "mm") -> Order:
    return Order(
        order_id=oid,
        client_id=f"c{oid}",
        owner_id=owner,
        side=side,
        price_ticks=price,
        qty=qty,
        remaining_qty=qty,
        timestamp_ms=oid,
    )


def test_empty_and_one_sided_book() -> None:
    book = OrderBook()
    assert book.best_bid() is None
    assert book.best_ask() is None
    assert book.mid_ticks() is None
    assert book.spread_ticks() is None
    assert book.best_bid_qty() == 0
    assert book.best_ask_qty() == 0
    book.check_integrity()

    book.add_resting_order(_make_order(1, Side.BUY, 100, 5))
    assert book.best_bid() == 100
    assert book.best_ask() is None
    assert book.mid_ticks() is None
    assert book.spread_ticks() is None
    assert book.best_bid_qty() == 5
    book.check_integrity()


def test_fifo_and_best_bid_ask_updates() -> None:
    book = OrderBook()
    book.add_resting_order(_make_order(1, Side.BUY, 99, 10))
    book.add_resting_order(_make_order(2, Side.BUY, 100, 5))
    book.add_resting_order(_make_order(3, Side.BUY, 100, 7))
    book.add_resting_order(_make_order(4, Side.SELL, 102, 8))
    book.add_resting_order(_make_order(5, Side.SELL, 103, 4))

    assert book.best_bid() == 100
    assert book.best_bid_qty() == 12
    assert book.best_ask() == 102
    assert book.best_ask_qty() == 8
    assert book.mid_ticks() == 101.0
    assert book.spread_ticks() == 2
    book.check_integrity()

    # Partial fill on head at 100
    head = book.reduce_head_order(Side.BUY, 100, 3)
    assert head.order_id == 2
    assert head.remaining_qty == 2
    assert book.best_bid_qty() == 9

    # Finish head order 2, next head must be 3 (FIFO)
    book.reduce_head_order(Side.BUY, 100, 2)
    assert book.get_order(2) is None
    head2 = book.reduce_head_order(Side.BUY, 100, 7)
    assert head2.order_id == 3
    assert book.best_bid() == 99
    book.check_integrity()


def test_cancel_and_l2_snapshot() -> None:
    book = OrderBook()
    book.add_resting_order(_make_order(1, Side.BUY, 100, 5))
    book.add_resting_order(_make_order(2, Side.BUY, 99, 6))
    book.add_resting_order(_make_order(3, Side.SELL, 101, 4))

    canceled = book.cancel_order(1)
    assert canceled is not None and canceled.order_id == 1
    assert book.best_bid() == 99
    assert book.cancel_order(999) is None

    bids, asks = book.l2_snapshot(depth=5)
    assert bids == ((99, 6),)
    assert asks == ((101, 4),)
    book.check_integrity()


def test_reject_crossing_and_invalid_orders() -> None:
    book = OrderBook()
    book.add_resting_order(_make_order(1, Side.BUY, 100, 5))
    book.add_resting_order(_make_order(2, Side.SELL, 102, 5))

    with pytest.raises(ValueError):
        book.add_resting_order(_make_order(3, Side.BUY, 102, 1))
    with pytest.raises(ValueError):
        book.add_resting_order(_make_order(4, Side.SELL, 100, 1))
    with pytest.raises(ValueError):
        book.add_resting_order(_make_order(5, Side.BUY, 99, 0))
    with pytest.raises(ValueError):
        book.add_resting_order(_make_order(1, Side.BUY, 98, 1))
    book.check_integrity()
