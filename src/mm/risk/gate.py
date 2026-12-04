"""Independent pre-trade RiskGate sitting between strategy and exchange adapter."""

from __future__ import annotations

from dataclasses import dataclass

from mm.core.types import Ack, BookUpdate, Fill, QuoteAction, ReasonCode, Reject, Side
from mm.risk.killswitch import KillState, KillSwitch
from mm.risk.limits import RiskLimits


@dataclass(slots=True)
class GateDecisionLog:
    """Audit record for a risk gate decision."""

    timestamp_ms: int
    action: str
    allowed: bool
    reason: ReasonCode


@dataclass(slots=True)
class _RestingOrder:
    side: Side
    price_ticks: int
    remaining_qty: int


class RiskGate:
    """Non-bypassable risk gate enforcing invariants I1, I5, I6, I8, I10."""

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.kill_switch = KillSwitch(limits)
        self.position: int = 0
        self.last_mid: float | None = None
        self._resting_by_cid: dict[str, _RestingOrder] = {}
        self._resting_by_oid: dict[int, str] = {}
        self._tokens: float = float(limits.max_orders_per_sec)
        self._last_refill_ms: int = 0
        self.decision_log: list[GateDecisionLog] = []

    def on_book_update(self, update: BookUpdate) -> None:
        """Update market-data freshness and mid reference."""
        self.kill_switch.on_book_update(update.timestamp_ms)
        if update.best_bid is not None and update.best_ask is not None:
            if update.best_bid < update.best_ask:
                self.last_mid = 0.5 * (update.best_bid + update.best_ask)

    def on_ack(self, ack: Ack) -> None:
        """Track order IDs and remove canceled/filled orders from resting exposure."""
        if ack.status == "ACCEPTED" and ack.client_id in self._resting_by_cid:
            self._resting_by_oid[ack.order_id] = ack.client_id
        elif ack.status in ("CANCELED", "CANCELED_STP", "REPLACED_CANCEL", "FILLED", "CANCELED_IOC"):
            cid = self._resting_by_oid.pop(ack.order_id, ack.client_id)
            self._resting_by_cid.pop(cid, None)

    def on_fill(self, fill: Fill, net_pnl: int | None = None) -> None:
        """Update position and resting exposure on fill."""
        if fill.side is Side.BUY:
            self.position += fill.qty
        else:
            self.position -= fill.qty

        if fill.client_id in self._resting_by_cid:
            ro = self._resting_by_cid[fill.client_id]
            ro.remaining_qty -= fill.qty
            if ro.remaining_qty <= 0:
                self._resting_by_cid.pop(fill.client_id, None)
                self._resting_by_oid.pop(fill.order_id, None)

        if net_pnl is not None:
            self.kill_switch.on_pnl(fill.timestamp_ms, net_pnl)

    def on_reject(self, reject: Reject) -> None:
        """Clear rejected resting intent and notify reject-storm monitor."""
        if reject.client_id:
            self._resting_by_cid.pop(reject.client_id, None)
        self.kill_switch.on_reject(reject.timestamp_ms)

    def on_pnl_mark(self, now_ms: int, net_pnl: int) -> None:
        """Notify kill-switch of current marked PnL."""
        self.kill_switch.on_pnl(now_ms, net_pnl)

    def resting_exposure(self) -> tuple[int, int]:
        """Return (resting_buy_qty, resting_sell_qty)."""
        buy_q = sum(o.remaining_qty for o in self._resting_by_cid.values() if o.side is Side.BUY)
        sell_q = sum(o.remaining_qty for o in self._resting_by_cid.values() if o.side is Side.SELL)
        return buy_q, sell_q

    def _refill_tokens(self, now_ms: int) -> None:
        if now_ms > self._last_refill_ms:
            elapsed_s = (now_ms - self._last_refill_ms) / 1000.0
            self._tokens = min(
                float(self.limits.max_orders_per_sec),
                self._tokens + elapsed_s * self.limits.max_orders_per_sec,
            )
            self._last_refill_ms = now_ms

    def _log(self, now_ms: int, action: str, allowed: bool, reason: ReasonCode) -> None:
        if len(self.decision_log) > 2000:
            self.decision_log = self.decision_log[-1000:]
        self.decision_log.append(GateDecisionLog(now_ms, action, allowed, reason))

    def filter_actions(self, now_ms: int, actions: list[QuoteAction]) -> list[QuoteAction]:
        """Validate and filter outgoing strategy actions through all hard risk checks."""
        state, emit_cancel = self.kill_switch.evaluate(now_ms)
        if state is not KillState.ACTIVE:
            reason = self.kill_switch.last_reason
            self._log(now_ms, "KILL_BLOCK", False, reason)
            if emit_cancel:
                self._resting_by_cid.clear()
                self._resting_by_oid.clear()
                return [QuoteAction("CANCEL_ALL", reason_codes=(reason,))]
            return []

        self._refill_tokens(now_ms)
        approved: list[QuoteAction] = []

        # Track batch buy/sell prices for self-cross check (I5)
        batch_bids: list[int] = []
        batch_asks: list[int] = []

        for act in actions:
            if act.action == "CANCEL_ALL":
                self._resting_by_cid.clear()
                self._resting_by_oid.clear()
                approved.append(act)
                self._log(now_ms, "CANCEL_ALL", True, ReasonCode.RISK_OK)
                continue

            if act.action == "CANCEL":
                if act.order_id is not None:
                    cid = self._resting_by_oid.pop(act.order_id, None)
                    if cid is not None:
                        self._resting_by_cid.pop(cid, None)
                approved.append(act)
                self._log(now_ms, "CANCEL", True, ReasonCode.RISK_OK)
                continue

            if act.action != "PLACE" or act.side is None:
                continue

            # Duplicate client_id check
            if not self.kill_switch.check_client_id(act.client_id):
                self._resting_by_cid.clear()
                self._resting_by_oid.clear()
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_DUP_ID)
                return [QuoteAction("CANCEL_ALL", reason_codes=(ReasonCode.RISK_DUP_ID,))]

            # Order size cap
            if act.qty <= 0 or act.qty > self.limits.max_order_size:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_ORDER_SIZE)
                continue

            # Price sanity band (I5)
            if act.price_ticks <= 0:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_PRICE_BAND)
                continue
            if self.last_mid is not None and abs(act.price_ticks - self.last_mid) > self.limits.price_band_ticks:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_PRICE_BAND)
                continue

            # Self-cross check against resting and same-batch opposite orders (I5)
            if act.side is Side.BUY:
                opp_asks = [o.price_ticks for o in self._resting_by_cid.values() if o.side is Side.SELL] + batch_asks
                if opp_asks and act.price_ticks >= min(opp_asks):
                    self._log(now_ms, "PLACE", False, ReasonCode.RISK_SELF_CROSS)
                    continue
            else:
                opp_bids = [o.price_ticks for o in self._resting_by_cid.values() if o.side is Side.BUY] + batch_bids
                if opp_bids and act.price_ticks <= max(opp_bids):
                    self._log(now_ms, "PLACE", False, ReasonCode.RISK_SELF_CROSS)
                    continue

            # Position cap including resting orders (I1)
            buy_q, sell_q = self.resting_exposure()
            if act.side is Side.BUY:
                worst_pos = self.position + buy_q + act.qty
            else:
                worst_pos = self.position - sell_q - act.qty
            if abs(worst_pos) > self.limits.max_position:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_POS_CAP)
                continue

            # Notional cap
            if abs(worst_pos) * act.price_ticks > self.limits.max_notional:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_NOTIONAL_CAP)
                continue

            # Token bucket rate limit (I8)
            if self._tokens < 1.0:
                self._log(now_ms, "PLACE", False, ReasonCode.RISK_RATE_LIMIT)
                continue
            self._tokens -= 1.0

            # Approved! Record resting exposure and batch price
            if act.client_id:
                self._resting_by_cid[act.client_id] = _RestingOrder(act.side, act.price_ticks, act.qty)
            if act.side is Side.BUY:
                batch_bids.append(act.price_ticks)
            else:
                batch_asks.append(act.price_ticks)
            approved.append(act)
            self._log(now_ms, "PLACE", True, ReasonCode.RISK_OK)

        return approved
