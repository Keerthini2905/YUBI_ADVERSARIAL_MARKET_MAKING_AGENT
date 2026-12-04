"""Abstract ExchangeAdapter port isolating strategy/risk from exchange protocols."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from mm.core.types import Ack, BookUpdate, Fill, Reject, Side, Trade

ExchangeEvent = BookUpdate | Trade | Fill | Ack | Reject


class ExchangeAdapter(ABC):
    """Port for exchange connectivity (simulator or live WebSocket/JSON)."""

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the exchange or initialize simulator."""

    @abstractmethod
    async def close(self) -> None:
        """Close connection cleanly."""

    @abstractmethod
    async def send_quote(self, side: Side, price_ticks: int, qty: int, client_id: str) -> None:
        """Submit a limit quote to the exchange."""

    @abstractmethod
    async def cancel(self, order_id: int) -> None:
        """Cancel a resting order by exchange order_id."""

    @abstractmethod
    async def cancel_all(self) -> None:
        """Cancel all resting orders for this agent."""

    @abstractmethod
    def events(self) -> AsyncIterator[ExchangeEvent]:
        """Yield internal ExchangeEvent objects asynchronously."""
