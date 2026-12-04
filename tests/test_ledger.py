"""Unit tests for integer Ledger (I2 no double fills, I3 exact accounting)."""

import pytest

from mm.core.ledger import Ledger
from mm.core.types import Fill, Side


def _fill(fid: int, oid: int, side: Side, price: int, qty: int, fee: int = 0) -> Fill:
    return Fill(
        fill_id=fid,
        order_id=oid,
        client_id=f"c{oid}",
        owner_id="mm",
        side=side,
        price_ticks=price,
        qty=qty,
        timestamp_ms=fid,
        is_maker=True,
        fee_tick_lots=fee,
    )


def test_exact_accounting_partial_close_and_flip_through_zero() -> None:
    ledger = Ledger(initial_cash=100_000)

    # Buy 1 @ 100 and 1 @ 101 (fractional average 100.5 if floats were used)
    ledger.apply_fill(_fill(1, 1, Side.BUY, 100, 1, fee=1), order_orig_qty=1)
    ledger.check_invariant_i3(100)
    ledger.apply_fill(_fill(2, 2, Side.BUY, 101, 1, fee=-1), order_orig_qty=1)
    ledger.check_invariant_i3(102)

    # Partial close: sell 1 @ 105
    ledger.apply_fill(_fill(3, 3, Side.SELL, 105, 1, fee=2), order_orig_qty=1)
    ledger.check_invariant_i3(105)
    assert ledger.position == 1

    # Flip through zero: sell 4 @ 103 -> closes +1, opens -3
    ledger.apply_fill(_fill(4, 4, Side.SELL, 103, 4, fee=3), order_orig_qty=4)
    assert ledger.position == -3
    ledger.check_invariant_i3(99)
    ledger.check_invariant_i3(110)

    # Partial close of short: buy 1 @ 98
    ledger.apply_fill(_fill(5, 5, Side.BUY, 98, 1, fee=1), order_orig_qty=1)
    assert ledger.position == -2
    ledger.check_invariant_i3(98)

    # Flip short to long: buy 5 @ 97 -> closes -2, opens +3
    ledger.apply_fill(_fill(6, 6, Side.BUY, 97, 5, fee=2), order_orig_qty=5)
    assert ledger.position == 3
    ledger.check_invariant_i3(100)


def test_duplicate_fill_and_overfill_rejected() -> None:
    ledger = Ledger()
    ledger.apply_fill(_fill(1, 10, Side.BUY, 100, 5), order_orig_qty=5)
    with pytest.raises(ValueError, match="Duplicate fill_id"):
        ledger.apply_fill(_fill(1, 10, Side.BUY, 100, 1), order_orig_qty=6)
    with pytest.raises(ValueError, match="Overfill"):
        ledger.apply_fill(_fill(2, 10, Side.BUY, 100, 1), order_orig_qty=5)
