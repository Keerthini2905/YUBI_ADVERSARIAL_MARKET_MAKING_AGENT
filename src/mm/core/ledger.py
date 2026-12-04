"""Exact integer-math ledger enforcing invariants I2 and I3.

All prices are integer ticks, quantities are integer lots, and cash/PnL/fees
are integer tick-lots. No floating-point arithmetic is used anywhere in state
updates or accounting checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mm.core.types import Fill, Side


@dataclass(slots=True)
class Ledger:
    """Tracks exact integer position, cash, realized PnL, fees, and fill dedup."""

    initial_cash: int = 0
    cash: int = 0
    position: int = 0
    cost_basis: int = 0
    realized_pnl: int = 0
    fees_paid: int = 0  # positive = cost paid, negative = rebate earned
    volume_lots: int = 0
    fill_count: int = 0
    _seen_fill_ids: set[int] = field(default_factory=set)
    _order_cum_qty: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cash == 0 and self.initial_cash != 0:
            self.cash = self.initial_cash

    def apply_fill(self, fill: Fill, order_orig_qty: int | None = None) -> None:
        """Book a fill with exact integer accounting and duplicate/overfill checks (I2, I3)."""
        if fill.qty <= 0 or fill.price_ticks <= 0:
            raise ValueError(f"Fill must have positive qty and price: {fill}")
        if fill.fill_id in self._seen_fill_ids:
            raise ValueError(f"Duplicate fill_id {fill.fill_id}")
        self._seen_fill_ids.add(fill.fill_id)

        cum = self._order_cum_qty.get(fill.order_id, 0) + fill.qty
        if order_orig_qty is not None and cum > order_orig_qty:
            raise ValueError(
                f"Overfill on order {fill.order_id}: cum={cum} > orig={order_orig_qty}"
            )
        self._order_cum_qty[fill.order_id] = cum

        signed_qty = fill.qty if fill.side is Side.BUY else -fill.qty
        notional = fill.price_ticks * fill.qty

        # Update cash and fees
        if fill.side is Side.BUY:
            self.cash -= notional + fill.fee_tick_lots
        else:
            self.cash += notional - fill.fee_tick_lots
        self.fees_paid += fill.fee_tick_lots
        self.volume_lots += fill.qty
        self.fill_count += 1

        # Update position, cost_basis, and realized_pnl using exact integer math
        if self.position == 0 or (self.position > 0 and signed_qty > 0) or (self.position < 0 and signed_qty < 0):
            # Opening or adding to existing position
            self.position += signed_qty
            self.cost_basis += signed_qty * fill.price_ticks
        else:
            # Reducing, closing, or flipping through zero
            abs_pos = abs(self.position)
            abs_fill = abs(signed_qty)
            closed_qty = min(abs_pos, abs_fill)

            if self.position > 0:
                # Closing long with SELL
                closed_cost = (self.cost_basis * closed_qty) // abs_pos
                self.realized_pnl += (closed_qty * fill.price_ticks) - closed_cost
                self.cost_basis -= closed_cost
            else:
                # Closing short with BUY (cost_basis is negative)
                closed_cost = (self.cost_basis * closed_qty) // abs_pos
                # Short PnL: (-closed_cost) - closed_qty * fill_price
                self.realized_pnl += (-closed_cost) - (closed_qty * fill.price_ticks)
                self.cost_basis -= closed_cost

            self.position += signed_qty
            remaining_open = abs_fill - closed_qty
            if remaining_open > 0:
                # Flipped through zero
                new_sign = 1 if signed_qty > 0 else -1
                self.cost_basis = new_sign * remaining_open * fill.price_ticks

    def unrealized_pnl(self, mark_ticks: int) -> int:
        """Return unrealized PnL in integer tick-lots at integer mark_ticks."""
        return (self.position * mark_ticks) - self.cost_basis

    def net_pnl(self, mark_ticks: int) -> int:
        """Return net PnL (equity - initial_cash) in integer tick-lots."""
        return (self.cash - self.initial_cash) + (self.position * mark_ticks)

    def check_invariant_i3(self, mark_ticks: int) -> None:
        """Assert invariant I3: cash + position * mark == initial_cash + realized + unrealized - fees_paid."""
        lhs = self.cash + (self.position * mark_ticks)
        rhs = self.initial_cash + self.realized_pnl + self.unrealized_pnl(mark_ticks) - self.fees_paid
        if lhs != rhs:
            raise AssertionError(f"I3 violation: lhs={lhs} != rhs={rhs}")
