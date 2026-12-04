"""Hypothesis property-based tests for invariants I2, I3, I4."""

from hypothesis import given, settings
from hypothesis import strategies as st

from mm.core.ledger import Ledger
from mm.core.matching import MatchingEngine
from mm.core.types import OrderType, Side, TimeInForce


@settings(max_examples=50, deadline=None)
@given(
    ops=st.lists(
        st.tuples(
            st.sampled_from(["alice", "bob", "mm"]),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(min_value=95, max_value=105),
            st.integers(min_value=1, max_value=10),
            st.sampled_from(["LIMIT", "MARKET", "CANCEL"]),
        ),
        min_size=5,
        max_size=60,
    )
)
def test_random_event_stream_preserves_i2_i3_i4(ops: list[tuple[str, Side, int, int, str]]) -> None:
    eng = MatchingEngine(maker_fee_bps=-1, taker_fee_bps=2)
    ledgers = {"alice": Ledger(), "bob": Ledger(), "mm": Ledger()}
    orig_qtys: dict[int, int] = {}
    seen_trade_ids: set[int] = set()
    seen_fill_ids: set[int] = set()

    for t, (owner, side, price, qty, kind) in enumerate(ops, start=1):
        if kind == "CANCEL":
            resting = eng.book.orders_for_owner(owner)
            if resting:
                eng.cancel_order(owner, resting[0].order_id, t)
        elif kind == "MARKET":
            res = eng.submit_order(owner, f"c{t}", side, 0, qty, t, order_type=OrderType.MARKET)
            _apply_and_check(res, orig_qtys, qty, ledgers, seen_trade_ids, seen_fill_ids)
        else:
            res = eng.submit_order(owner, f"c{t}", side, price, qty, t, tif=TimeInForce.GTC)
            _apply_and_check(res, orig_qtys, qty, ledgers, seen_trade_ids, seen_fill_ids)

        eng.book.check_integrity()
        mark = 100
        if eng.book.best_bid() is not None and eng.book.best_ask() is not None:
            mark = (eng.book.best_bid() + eng.book.best_ask()) // 2
        for ledger in ledgers.values():
            ledger.check_invariant_i3(mark)


def _apply_and_check(
    res,
    orig_qtys: dict[int, int],
    qty: int,
    ledgers: dict[str, Ledger],
    seen_trade_ids: set[int],
    seen_fill_ids: set[int],
) -> None:
    if res.order_id is not None:
        orig_qtys[res.order_id] = qty
    for tr in res.trades:
        assert tr.trade_id not in seen_trade_ids
        seen_trade_ids.add(tr.trade_id)
    for fill in res.fills:
        assert fill.fill_id not in seen_fill_ids
        seen_fill_ids.add(fill.fill_id)
        ledgers[fill.owner_id].apply_fill(fill, order_orig_qty=orig_qtys[fill.order_id])
