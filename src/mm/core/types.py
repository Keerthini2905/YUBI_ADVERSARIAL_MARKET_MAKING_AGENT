"""Core domain types for the adversarial market-making engine.

All prices are integer ticks, all quantities are integer lots, and all cash
and PnL quantities are integer tick-lots. No floats appear in ledger state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Side(StrEnum):
    """Order or trade side."""

    BUY = "BUY"
    SELL = "SELL"

    @property
    def opposite(self) -> Side:
        """Return the opposite side."""
        return Side.SELL if self is Side.BUY else Side.BUY

    @property
    def sign(self) -> int:
        """Return +1 for BUY and -1 for SELL."""
        return 1 if self is Side.BUY else -1


class OrderType(StrEnum):
    """Supported order types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"


class TimeInForce(StrEnum):
    """Order time-in-force instructions."""

    GTC = "GTC"
    IOC = "IOC"
    POST_ONLY = "POST_ONLY"


class STPMode(StrEnum):
    """Self-trade prevention modes."""

    CANCEL_OLDEST = "CANCEL_OLDEST"
    CANCEL_NEWEST = "CANCEL_NEWEST"


class ReasonCode(StrEnum):
    """Structured reason codes for strategy decisions and risk gate actions."""

    NORMAL_QUOTE = "NORMAL_QUOTE"
    SKEW_LONG = "SKEW_LONG"
    SKEW_SHORT = "SKEW_SHORT"
    TOX_WIDEN = "TOX_WIDEN"
    TOX_ONE_SIDED = "TOX_ONE_SIDED"
    STALE_REQUOTE = "STALE_REQUOTE"
    PULL_COOLDOWN = "PULL_COOLDOWN"
    INV_SOFT_CAP = "INV_SOFT_CAP"
    INV_HARD_CAP = "INV_HARD_CAP"
    UNWIND_PASSIVE = "UNWIND_PASSIVE"
    UNWIND_AGGRESSIVE = "UNWIND_AGGRESSIVE"

    RISK_OK = "RISK_OK"
    RISK_POS_CAP = "RISK_POS_CAP"
    RISK_NOTIONAL_CAP = "RISK_NOTIONAL_CAP"
    RISK_ORDER_SIZE = "RISK_ORDER_SIZE"
    RISK_RATE_LIMIT = "RISK_RATE_LIMIT"
    RISK_PRICE_BAND = "RISK_PRICE_BAND"
    RISK_SELF_CROSS = "RISK_SELF_CROSS"
    RISK_KILL_DRAWDOWN = "RISK_KILL_DRAWDOWN"
    RISK_KILL_LOSS = "RISK_KILL_LOSS"
    RISK_STALE_DATA = "RISK_STALE_DATA"
    RISK_REJECT_STORM = "RISK_REJECT_STORM"
    RISK_DUP_ID = "RISK_DUP_ID"
    RISK_RECONCILE = "RISK_RECONCILE"
    RISK_HALTED = "RISK_HALTED"
    RISK_PAUSED = "RISK_PAUSED"


@dataclass(slots=True)
class Order:
    """An order resting in or submitted to the order book."""

    order_id: int
    client_id: str
    owner_id: str
    side: Side
    price_ticks: int
    qty: int
    remaining_qty: int
    timestamp_ms: int
    order_type: OrderType = OrderType.LIMIT
    tif: TimeInForce = TimeInForce.GTC


@dataclass(frozen=True, slots=True)
class BookUpdate:
    """L2 order book snapshot update event."""

    timestamp_ms: int
    bids: tuple[tuple[int, int], ...]
    asks: tuple[tuple[int, int], ...]
    best_bid: int | None
    best_ask: int | None
    seq: int = 0


@dataclass(frozen=True, slots=True)
class Trade:
    """Public trade print emitted on match."""

    trade_id: int
    timestamp_ms: int
    price_ticks: int
    qty: int
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str


@dataclass(frozen=True, slots=True)
class Fill:
    """Private fill event emitted to an order owner."""

    fill_id: int
    order_id: int
    client_id: str
    owner_id: str
    side: Side
    price_ticks: int
    qty: int
    timestamp_ms: int
    is_maker: bool
    fee_tick_lots: int
    aggressor_id: str | None = None


@dataclass(frozen=True, slots=True)
class Ack:
    """Order acknowledgement or cancellation confirmation."""

    order_id: int
    client_id: str
    owner_id: str
    timestamp_ms: int
    status: str


@dataclass(frozen=True, slots=True)
class Reject:
    """Order or cancel rejection event."""

    client_id: str
    owner_id: str
    order_id: int | None
    timestamp_ms: int
    reason: str


@dataclass(frozen=True, slots=True)
class QuoteAction:
    """Outgoing quote or cancel intent produced by strategy or risk gate."""

    action: str  # "PLACE" | "CANCEL" | "CANCEL_ALL"
    side: Side | None = None
    price_ticks: int = 0
    qty: int = 0
    client_id: str = ""
    order_id: int | None = None
    reason_codes: tuple[ReasonCode, ...] = field(default_factory=tuple)
