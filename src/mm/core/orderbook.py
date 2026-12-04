"""Price-time priority limit order book with O(1) cancel lookup."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

from sortedcontainers import SortedDict

from mm.core.types import Order, Side


@dataclass(slots=True)
class PriceLevel:
    """FIFO queue of resting orders at a single price level."""

    price_ticks: int
    orders: deque[Order] = field(default_factory=deque)
    total_qty: int = 0

    def append(self, order: Order) -> None:
        """Append an order to the tail of the FIFO queue."""
        self.orders.append(order)
        self.total_qty += order.remaining_qty

    def remove(self, order: Order) -> None:
        """Remove an order from this price level."""
        self.orders.remove(order)
        self.total_qty -= order.remaining_qty

    def reduce_head(self, qty: int) -> None:
        """Reduce the head order's remaining quantity by qty."""
        head = self.orders[0]
        if qty <= 0 or qty > head.remaining_qty:
            raise ValueError(f"Invalid fill qty {qty} for head remaining {head.remaining_qty}")
        head.remaining_qty -= qty
        self.total_qty -= qty
        if head.remaining_qty == 0:
            self.orders.popleft()


class OrderBook:
    """Price-time priority order book with cached best bid/ask and O(1) order lookup."""

    def __init__(self) -> None:
        self._bids: SortedDict[int, PriceLevel] = SortedDict()
        self._asks: SortedDict[int, PriceLevel] = SortedDict()
        self._orders: dict[int, Order] = {}
        self._best_bid: int | None = None
        self._best_ask: int | None = None
        self._l2_dirty: bool = True
        self._l2_cache: dict[int, tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = {}

    def best_bid(self) -> int | None:
        """Return cached best bid price in ticks, or None if bid side is empty."""
        return self._best_bid

    def best_ask(self) -> int | None:
        """Return cached best ask price in ticks, or None if ask side is empty."""
        return self._best_ask

    def best_bid_qty(self) -> int:
        """Return total resting quantity at the best bid, or 0 if empty."""
        if self._best_bid is None:
            return 0
        return self._bids[self._best_bid].total_qty

    def best_ask_qty(self) -> int:
        """Return total resting quantity at the best ask, or 0 if empty."""
        if self._best_ask is None:
            return 0
        return self._asks[self._best_ask].total_qty

    def mid_ticks(self) -> float | None:
        """Return mid price in ticks as float for analytics/strategy, or None if one-sided."""
        if self._best_bid is None or self._best_ask is None:
            return None
        return 0.5 * (self._best_bid + self._best_ask)

    def spread_ticks(self) -> int | None:
        """Return bid-ask spread in ticks, or None if one-sided."""
        if self._best_bid is None or self._best_ask is None:
            return None
        return self._best_ask - self._best_bid

    def get_order(self, order_id: int) -> Order | None:
        """Return resting order by order_id in O(1), or None."""
        return self._orders.get(order_id)

    def order_count(self) -> int:
        """Return number of resting orders in the book."""
        return len(self._orders)

    def _side_map(self, side: Side) -> SortedDict[int, PriceLevel]:
        return self._bids if side is Side.BUY else self._asks

    def _refresh_best(self, side: Side) -> None:
        if side is Side.BUY:
            self._best_bid = self._bids.peekitem(-1)[0] if self._bids else None
        else:
            self._best_ask = self._asks.peekitem(0)[0] if self._asks else None

    def add_resting_order(self, order: Order) -> None:
        """Insert a non-crossing limit order into the book."""
        if order.remaining_qty <= 0 or order.qty <= 0:
            raise ValueError("Order quantities must be positive")
        if order.price_ticks <= 0:
            raise ValueError("Order price must be positive")
        if order.order_id in self._orders:
            raise ValueError(f"Duplicate order_id {order.order_id}")
        if order.side is Side.BUY and self._best_ask is not None and order.price_ticks >= self._best_ask:
            raise ValueError(f"Bid {order.price_ticks} would cross best ask {self._best_ask}")
        if order.side is Side.SELL and self._best_bid is not None and order.price_ticks <= self._best_bid:
            raise ValueError(f"Ask {order.price_ticks} would cross best bid {self._best_bid}")

        side_map = self._side_map(order.side)
        level = side_map.get(order.price_ticks)
        if level is None:
            level = PriceLevel(price_ticks=order.price_ticks)
            side_map[order.price_ticks] = level
        level.append(order)
        self._orders[order.order_id] = order
        self._l2_dirty = True

        if order.side is Side.BUY:
            if self._best_bid is None or order.price_ticks > self._best_bid:
                self._best_bid = order.price_ticks
        else:
            if self._best_ask is None or order.price_ticks < self._best_ask:
                self._best_ask = order.price_ticks

    def cancel_order(self, order_id: int) -> Order | None:
        """Cancel and remove a resting order by order_id. Returns the order or None."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return None
        self._l2_dirty = True
        side_map = self._side_map(order.side)
        level = side_map[order.price_ticks]
        level.remove(order)
        if not level.orders:
            del side_map[order.price_ticks]
            if (order.side is Side.BUY and order.price_ticks == self._best_bid) or (
                order.side is Side.SELL and order.price_ticks == self._best_ask
            ):
                self._refresh_best(order.side)
        return order

    def reduce_head_order(self, side: Side, price_ticks: int, fill_qty: int) -> Order:
        """Reduce the head order at (side, price_ticks) by fill_qty."""
        side_map = self._side_map(side)
        level = side_map[price_ticks]
        head = level.orders[0]
        level.reduce_head(fill_qty)
        self._l2_dirty = True
        if head.remaining_qty == 0:
            self._orders.pop(head.order_id, None)
        if not level.orders:
            del side_map[price_ticks]
            if (side is Side.BUY and price_ticks == self._best_bid) or (
                side is Side.SELL and price_ticks == self._best_ask
            ):
                self._refresh_best(side)
        return head

    def iter_opposite_levels(self, aggressor_side: Side) -> Iterator[tuple[int, PriceLevel]]:
        """Yield (price_ticks, PriceLevel) on the opposite side in price priority order."""
        if aggressor_side is Side.BUY:
            for price in list(self._asks.keys()):
                level = self._asks.get(price)
                if level is not None:
                    yield price, level
        else:
            for price in reversed(list(self._bids.keys())):
                level = self._bids.get(price)
                if level is not None:
                    yield price, level

    def orders_for_owner(self, owner_id: str) -> list[Order]:
        """Return all resting orders belonging to owner_id."""
        return [o for o in self._orders.values() if o.owner_id == owner_id]

    def l2_snapshot(self, depth: int = 10) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
        """Return top-N bid and ask (price_ticks, total_qty) levels."""
        if self._l2_dirty:
            self._l2_cache.clear()
            self._l2_dirty = False
        cached = self._l2_cache.get(depth)
        if cached is not None:
            return cached

        bids: list[tuple[int, int]] = []
        for price in reversed(self._bids.keys()):
            bids.append((price, self._bids[price].total_qty))
            if len(bids) >= depth:
                break

        asks: list[tuple[int, int]] = []
        for price in self._asks.keys():
            asks.append((price, self._asks[price].total_qty))
            if len(asks) >= depth:
                break

        res = (tuple(bids), tuple(asks))
        self._l2_cache[depth] = res
        return res

    def check_integrity(self) -> None:
        """Assert invariant I4: book not crossed, level sums exact, no negative qty."""
        if self._best_bid is not None and self._best_ask is not None:
            if self._best_bid >= self._best_ask:
                raise AssertionError(f"Crossed book: best_bid={self._best_bid} >= best_ask={self._best_ask}")

        expected_bid = self._bids.peekitem(-1)[0] if self._bids else None
        expected_ask = self._asks.peekitem(0)[0] if self._asks else None
        if self._best_bid != expected_bid:
            raise AssertionError(f"Cached best_bid {self._best_bid} != {expected_bid}")
        if self._best_ask != expected_ask:
            raise AssertionError(f"Cached best_ask {self._best_ask} != {expected_ask}")

        seen_ids: set[int] = set()
        for side_map in (self._bids, self._asks):
            for price, level in side_map.items():
                if level.price_ticks != price:
                    raise AssertionError(f"Level price mismatch: {level.price_ticks} != {price}")
                if not level.orders:
                    raise AssertionError(f"Empty price level at {price}")
                qty_sum = 0
                for order in level.orders:
                    if order.remaining_qty <= 0 or order.remaining_qty > order.qty:
                        raise AssertionError(f"Invalid order qty: {order}")
                    if order.order_id in seen_ids:
                        raise AssertionError(f"Duplicate order in book: {order.order_id}")
                    seen_ids.add(order.order_id)
                    qty_sum += order.remaining_qty
                if qty_sum != level.total_qty:
                    raise AssertionError(f"Level qty {level.total_qty} != sum {qty_sum} at {price}")

        if seen_ids != set(self._orders.keys()):
            raise AssertionError("Order index _orders out of sync with price levels")
