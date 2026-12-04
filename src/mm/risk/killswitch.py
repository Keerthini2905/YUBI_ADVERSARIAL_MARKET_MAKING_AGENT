"""Kill-switch state machine (ACTIVE, PAUSED, HALTED) for the risk gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from mm.core.types import ReasonCode
from mm.risk.limits import RiskLimits


class KillState(StrEnum):
    """Operational state of the risk kill-switch."""

    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    HALTED = "HALTED"


@dataclass(slots=True)
class KillSwitch:
    """Monitors drawdown, window loss, stale data, reject storms, dup IDs, and reconciliation."""

    limits: RiskLimits
    state: KillState = KillState.ACTIVE
    last_reason: ReasonCode = ReasonCode.RISK_OK
    _peak_pnl: int = 0
    _pnl_window: deque[tuple[int, int]] = field(default_factory=deque)
    _reject_window: deque[int] = field(default_factory=deque)
    _last_book_ms: int | None = None
    _pause_until_ms: int = 0
    _seen_client_ids: set[str] = field(default_factory=set)
    _kill_cancel_pending: bool = False

    def on_book_update(self, now_ms: int) -> None:
        """Record fresh market data timestamp and auto-resume if paused only for stale data."""
        self._last_book_ms = now_ms
        if self.state is KillState.PAUSED and self.last_reason is ReasonCode.RISK_STALE_DATA:
            self.state = KillState.ACTIVE
            self.last_reason = ReasonCode.RISK_OK

    def check_client_id(self, client_id: str) -> bool:
        """Return True if client_id is unique; otherwise HALT on duplicate ID."""
        if not client_id:
            return True
        if client_id in self._seen_client_ids:
            self._trigger(KillState.HALTED, ReasonCode.RISK_DUP_ID)
            return False
        self._seen_client_ids.add(client_id)
        return True

    def on_reject(self, now_ms: int) -> None:
        """Record a reject and trigger PAUSED if reject-storm threshold is breached."""
        self._reject_window.append(now_ms)
        cutoff = now_ms - self.limits.reject_window_ms
        while self._reject_window and self._reject_window[0] < cutoff:
            self._reject_window.popleft()
        if len(self._reject_window) >= self.limits.max_rejects_window:
            self._pause_until_ms = max(self._pause_until_ms, now_ms + self.limits.reject_pause_ms)
            self._trigger(KillState.PAUSED, ReasonCode.RISK_REJECT_STORM)

    def on_pnl(self, now_ms: int, net_pnl: int) -> None:
        """Update peak-to-trough drawdown and rolling window loss checks."""
        if net_pnl > self._peak_pnl:
            self._peak_pnl = net_pnl
        drawdown = self._peak_pnl - net_pnl
        if drawdown >= self.limits.max_drawdown_ticks:
            self._trigger(KillState.HALTED, ReasonCode.RISK_KILL_DRAWDOWN)
            return

        while self._pnl_window and self._pnl_window[-1][1] <= net_pnl:
            self._pnl_window.pop()
        self._pnl_window.append((now_ms, net_pnl))
        cutoff = now_ms - self.limits.loss_window_ms
        while self._pnl_window and self._pnl_window[0][0] < cutoff:
            self._pnl_window.popleft()
        if self._pnl_window:
            window_high = self._pnl_window[0][1]
            if window_high - net_pnl >= self.limits.max_loss_per_window_ticks:
                self._trigger(KillState.HALTED, ReasonCode.RISK_KILL_LOSS)

    def reconcile_position(self, internal_pos: int, exchange_pos: int) -> bool:
        """Verify internal position matches exchange-reported position; HALT on mismatch."""
        if internal_pos != exchange_pos:
            self._trigger(KillState.HALTED, ReasonCode.RISK_RECONCILE)
            return False
        return True

    def evaluate(self, now_ms: int) -> tuple[KillState, bool]:
        """Evaluate stale-data and pause-expiry timers. Returns (state, emit_cancel_all)."""
        if self.state is KillState.ACTIVE and self._last_book_ms is not None:
            if now_ms - self._last_book_ms > self.limits.stale_data_ms:
                self._trigger(KillState.PAUSED, ReasonCode.RISK_STALE_DATA)

        if self.state is KillState.PAUSED and self.last_reason is not ReasonCode.RISK_STALE_DATA:
            if now_ms >= self._pause_until_ms:
                self.state = KillState.ACTIVE
                self.last_reason = ReasonCode.RISK_OK

        emit_cancel = self._kill_cancel_pending
        self._kill_cancel_pending = False
        return self.state, emit_cancel

    def manual_resume(self) -> None:
        """Manually resume from HALTED or PAUSED state."""
        self.state = KillState.ACTIVE
        self.last_reason = ReasonCode.RISK_OK
        self._kill_cancel_pending = False
        self._reject_window.clear()

    def _trigger(self, new_state: KillState, reason: ReasonCode) -> None:
        if self.state is KillState.HALTED and new_state is KillState.PAUSED:
            return
        if self.state is not new_state or self.last_reason is not reason:
            self._kill_cancel_pending = True
        self.state = new_state
        self.last_reason = reason
