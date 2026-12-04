"""Rival market makers for simulation benchmarks and league play."""

from __future__ import annotations

import math
from typing import Protocol

from mm.core.types import Ack, BookUpdate, Fill, QuoteAction, ReasonCode, Reject, Side


class SimAgent(Protocol):
    """Protocol for any agent running inside SimEngine."""

    owner_id: str

    def on_book_update(self, update: BookUpdate) -> None: ...
    def on_fill(self, fill: Fill) -> None: ...
    def on_ack(self, ack: Ack) -> None: ...
    def on_reject(self, reject: Reject) -> None: ...
    def decide(self, t_ms: int) -> list[QuoteAction]: ...


class BaseRival:
    """Shared state tracking for built-in rival market makers."""

    def __init__(self, owner_id: str, max_pos: int = 50, quote_interval_ms: int = 10) -> None:
        self.owner_id = owner_id
        self.max_pos = max_pos
        self.quote_interval_ms = quote_interval_ms
        self.position: int = 0
        self.last_mid: float | None = None
        self.best_bid: int | None = None
        self.best_ask: int | None = None
        self._last_quote_ms: int = -1000
        self._seq: int = 0
        self._resting_bids: int = 0
        self._resting_asks: int = 0

    def on_book_update(self, update: BookUpdate) -> None:
        self.best_bid = update.best_bid
        self.best_ask = update.best_ask
        if update.best_bid is not None and update.best_ask is not None:
            self.last_mid = 0.5 * (update.best_bid + update.best_ask)

    def on_fill(self, fill: Fill) -> None:
        if fill.side is Side.BUY:
            self.position += fill.qty
        else:
            self.position -= fill.qty

    def on_ack(self, ack: Ack) -> None:
        pass

    def on_reject(self, reject: Reject) -> None:
        pass

    def _next_cid(self) -> str:
        self._seq += 1
        return f"{self.owner_id}_{self._seq}"


class FixedSpreadRival(BaseRival):
    """Baseline fixed-spread market maker with simple linear inventory skew."""

    def __init__(
        self,
        owner_id: str = "fixed_mm",
        half_spread_ticks: int = 3,
        base_size: int = 3,
        max_pos: int = 50,
    ) -> None:
        super().__init__(owner_id=owner_id, max_pos=max_pos, quote_interval_ms=20)
        self.half_spread_ticks = half_spread_ticks
        self.base_size = base_size

    def decide(self, t_ms: int) -> list[QuoteAction]:
        if self.last_mid is None or (t_ms - self._last_quote_ms) < self.quote_interval_ms:
            return []
        self._last_quote_ms = t_ms

        actions: list[QuoteAction] = [
            QuoteAction("CANCEL_ALL", reason_codes=(ReasonCode.NORMAL_QUOTE,))
        ]
        skew = int(round(self.position * 0.05))
        bid = max(1, int(round(self.last_mid - self.half_spread_ticks - skew)))
        ask = max(bid + 1, int(round(self.last_mid + self.half_spread_ticks - skew)))
        if self.best_ask is not None and bid >= self.best_ask:
            bid = max(1, self.best_ask - 1)
        if self.best_bid is not None and ask <= self.best_bid:
            ask = self.best_bid + 1
        if bid >= ask:
            ask = bid + 1

        if self.position + self.base_size <= self.max_pos:
            actions.append(QuoteAction("PLACE", Side.BUY, bid, self.base_size, self._next_cid()))
        if self.position - self.base_size >= -self.max_pos:
            actions.append(QuoteAction("PLACE", Side.SELL, ask, self.base_size, self._next_cid()))
        return actions


class PennyJumperRival(BaseRival):
    """Rival that steps 1 tick inside the best bid/ask when spread allows."""

    def __init__(self, owner_id: str = "penny_jumper", base_size: int = 2, max_pos: int = 40) -> None:
        super().__init__(owner_id=owner_id, max_pos=max_pos, quote_interval_ms=15)
        self.base_size = base_size

    def decide(self, t_ms: int) -> list[QuoteAction]:
        if self.best_bid is None or self.best_ask is None:
            return []
        if (t_ms - self._last_quote_ms) < self.quote_interval_ms:
            return []
        self._last_quote_ms = t_ms

        spread = self.best_ask - self.best_bid
        bid = self.best_bid + 1 if spread >= 3 else self.best_bid
        ask = self.best_ask - 1 if spread >= 3 else self.best_ask
        if bid >= ask:
            bid = self.best_bid
            ask = self.best_ask

        actions: list[QuoteAction] = [QuoteAction("CANCEL_ALL")]
        if self.position + self.base_size <= self.max_pos:
            actions.append(QuoteAction("PLACE", Side.BUY, bid, self.base_size, self._next_cid()))
        if self.position - self.base_size >= -self.max_pos:
            actions.append(QuoteAction("PLACE", Side.SELL, ask, self.base_size, self._next_cid()))
        return actions


class ASCloneRival(BaseRival):
    """Naive Avellaneda-Stoikov rival without toxicity defense."""

    def __init__(
        self,
        owner_id: str = "naive_as",
        gamma: float = 0.08,
        tau: float = 10.0,
        k_fill: float = 0.6,
        base_size: int = 3,
        max_pos: int = 50,
    ) -> None:
        super().__init__(owner_id=owner_id, max_pos=max_pos, quote_interval_ms=15)
        self.gamma = gamma
        self.tau = tau
        self.k_fill = k_fill
        self.base_size = base_size
        self._sigma2: float = 0.5
        self._prev_mid: float | None = None

    def on_book_update(self, update: BookUpdate) -> None:
        super().on_book_update(update)
        if self.last_mid is not None:
            if self._prev_mid is not None:
                ret = max(-50.0, min(50.0, self.last_mid - self._prev_mid))
                self._sigma2 = min(2500.0, 0.95 * self._sigma2 + 0.05 * (ret * ret))
            self._prev_mid = self.last_mid

    def decide(self, t_ms: int) -> list[QuoteAction]:
        if self.last_mid is None or (t_ms - self._last_quote_ms) < self.quote_interval_ms:
            return []
        self._last_quote_ms = t_ms

        sigma2 = max(0.05, min(2500.0, self._sigma2))
        skew = max(-50.0, min(50.0, self.position * self.gamma * sigma2 * self.tau))
        r = self.last_mid - skew
        delta = 0.5 * (
            self.gamma * sigma2 * self.tau + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.k_fill)
        )
        delta = max(1.0, min(50.0, delta))
        bid = max(1, int(math.floor(r - delta)))
        ask = max(bid + 1, int(math.ceil(r + delta)))
        if self.best_ask is not None and bid >= self.best_ask:
            bid = max(1, self.best_ask - 1)
        if self.best_bid is not None and ask <= self.best_bid:
            ask = self.best_bid + 1
        if bid >= ask:
            ask = bid + 1

        actions: list[QuoteAction] = [QuoteAction("CANCEL_ALL")]
        if self.position + self.base_size <= self.max_pos:
            actions.append(QuoteAction("PLACE", Side.BUY, bid, self.base_size, self._next_cid()))
        if self.position - self.base_size >= -self.max_pos:
            actions.append(QuoteAction("PLACE", Side.SELL, ask, self.base_size, self._next_cid()))
        return actions
