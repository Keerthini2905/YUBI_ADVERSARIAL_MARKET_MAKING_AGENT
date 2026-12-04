"""SimAdapter driving MatchingEngine and emitting canonical internal events."""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator

from mm.adapters.base import ExchangeAdapter, ExchangeEvent
from mm.core.matching import MatchingEngine, MatchResult
from mm.core.types import BookUpdate, OrderType, Side, TimeInForce


class SimAdapter(ExchangeAdapter):
    """ExchangeAdapter backed by the local deterministic MatchingEngine."""

    def __init__(self, owner_id: str = "mm", matching: MatchingEngine | None = None) -> None:
        self.owner_id = owner_id
        self.matching = matching if matching is not None else MatchingEngine()
        self._queue: deque[ExchangeEvent] = deque()
        self._now_ms: int = 0
        self._seq: int = 0
        self._connected: bool = False

    async def connect(self) -> None:
        self._connected = True

    async def close(self) -> None:
        self._connected = False

    def set_time(self, now_ms: int) -> None:
        """Advance adapter clock for scripted or stepped simulation."""
        self._now_ms = now_ms

    def push_book_snapshot(self, depth: int = 5) -> None:
        """Emit a BookUpdate snapshot from the current MatchingEngine book."""
        bids, asks = self.matching.book.l2_snapshot(depth=depth)
        self._seq += 1
        self._queue.append(
            BookUpdate(
                timestamp_ms=self._now_ms,
                bids=bids,
                asks=asks,
                best_bid=self.matching.book.best_bid(),
                best_ask=self.matching.book.best_ask(),
                seq=self._seq,
            )
        )

    def _enqueue_result(self, res: MatchResult) -> None:
        for ack in res.acks:
            if ack.owner_id == self.owner_id:
                self._queue.append(ack)
        for rej in res.rejects:
            if rej.owner_id == self.owner_id:
                self._queue.append(rej)
        for tr in res.trades:
            self._queue.append(tr)
        for fill in res.fills:
            if fill.owner_id == self.owner_id:
                self._queue.append(fill)

    async def send_quote(self, side: Side, price_ticks: int, qty: int, client_id: str) -> None:
        res = self.matching.submit_order(
            owner_id=self.owner_id,
            client_id=client_id,
            side=side,
            price_ticks=price_ticks,
            qty=qty,
            timestamp_ms=self._now_ms,
            order_type=OrderType.LIMIT,
            tif=TimeInForce.GTC,
        )
        self._enqueue_result(res)

    async def cancel(self, order_id: int) -> None:
        res = self.matching.cancel_order(self.owner_id, order_id, self._now_ms)
        self._enqueue_result(res)

    async def cancel_all(self) -> None:
        res = self.matching.cancel_all(self.owner_id, self._now_ms)
        self._enqueue_result(res)

    async def events(self) -> AsyncIterator[ExchangeEvent]:
        while self._queue:
            yield self._queue.popleft()
