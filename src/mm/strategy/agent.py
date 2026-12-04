"""Complete MarketMakerAgent combining AS quoting, toxicity, regime, and RiskGate."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

from mm.core.ledger import Ledger
from mm.core.types import Ack, BookUpdate, Fill, QuoteAction, ReasonCode, Reject, Side, Trade
from mm.risk.gate import RiskGate
from mm.risk.limits import ProfileName, RiskLimits, StrategyParams
from mm.strategy.estimators import FillIntensityEstimator, SigmaEstimator
from mm.strategy.quoting import clamp_quotes, micro_price, optimal_half_spread, reservation_price
from mm.strategy.regime import RegimeClassifier
from mm.strategy.toxicity import ToxicityEngine


class MarketMakerAgent:
    """Adversarial market-making agent with mandatory RiskGate and hot-reloadable params."""

    def __init__(
        self,
        owner_id: str = "mm",
        params: StrategyParams | None = None,
        limits: RiskLimits | None = None,
        profile: ProfileName = "balanced",
        enable_toxicity: bool = True,
    ) -> None:
        self.owner_id = owner_id
        self.params = params or StrategyParams()
        self.limits = limits or RiskLimits()
        self.profile: ProfileName = profile
        self.enable_toxicity = enable_toxicity

        self.risk_gate = RiskGate(self.limits)
        self.ledger = Ledger()
        self.sigma_est = SigmaEstimator(alpha=self.params.sigma_ewma_alpha)
        self.k_est = FillIntensityEstimator(k_default=self.params.k_default)
        self.toxicity = ToxicityEngine(self.params)
        self.regime_clf = RegimeClassifier()

        self._pending_params: StrategyParams | None = None
        self._seq: int = 0
        self._last_quote_ms: int = -1000
        self._last_quote_mid: float | None = None
        self._best_bid: int | None = None
        self._best_ask: int | None = None
        self._bid_qty: int = 0
        self._ask_qty: int = 0
        self._micro: float | None = None

        self._order_quote_dist: dict[int, float] = {}
        self._cid_quote_dist: dict[str, float] = {}
        self.decision_latencies_ns: list[int] = []
        self.decision_tape: deque[dict[str, Any]] = deque(maxlen=200)
        self.last_status: str = "QUOTING"

    def reload_params(self, new_params: StrategyParams | dict[str, Any]) -> StrategyParams:
        """Validate new parameters with Pydantic and stage for atomic apply at next event boundary."""
        validated = (
            new_params
            if isinstance(new_params, StrategyParams)
            else StrategyParams.model_validate(new_params)
        )
        self._pending_params = validated
        return validated

    def _apply_pending_params(self) -> None:
        if self._pending_params is not None:
            self.params = self._pending_params
            self.sigma_est.alpha = self.params.sigma_ewma_alpha
            self.k_est.k_default = self.params.k_default
            self._pending_params = None

    def on_book_update(self, update: BookUpdate) -> None:
        """Ingest L2 book update into estimators, toxicity, regime, and risk gate."""
        self.risk_gate.on_book_update(update)
        self.toxicity.on_book_update(update)
        self._best_bid = update.best_bid
        self._best_ask = update.best_ask
        self._bid_qty = update.bids[0][1] if update.bids else 0
        self._ask_qty = update.asks[0][1] if update.asks else 0

        if update.best_bid is not None and update.best_ask is not None and update.best_bid < update.best_ask:
            mid = 0.5 * (update.best_bid + update.best_ask)
            self._micro = micro_price(update.best_bid, update.best_ask, self._bid_qty, self._ask_qty)
            self.sigma_est.update(mid)
            self.regime_clf.update(mid)
            self.risk_gate.on_pnl_mark(update.timestamp_ms, self.ledger.net_pnl(int(round(mid))))

    def on_trade(self, trade: Trade) -> None:
        """Ingest public trade event into toxicity engine."""
        self.toxicity.on_trade(trade)

    def on_ack(self, ack: Ack) -> None:
        """Forward ack to risk gate and track order distance for k estimation."""
        self.risk_gate.on_ack(ack)
        if ack.status == "ACCEPTED" and ack.client_id in self._cid_quote_dist:
            self._order_quote_dist[ack.order_id] = self._cid_quote_dist.pop(ack.client_id)

    def on_fill(self, fill: Fill) -> None:
        """Book fill in integer ledger, update k estimator, markout tracker, and risk gate."""
        self.ledger.apply_fill(fill)
        mark = fill.price_ticks
        if self._best_bid is not None and self._best_ask is not None:
            mark = (self._best_bid + self._best_ask) // 2
        self.risk_gate.on_fill(fill, net_pnl=self.ledger.net_pnl(mark))
        self.toxicity.on_fill(fill)
        if fill.is_maker and fill.order_id in self._order_quote_dist:
            self.k_est.record_fill(self._order_quote_dist[fill.order_id])

    def on_reject(self, reject: Reject) -> None:
        """Forward reject to risk gate."""
        self.risk_gate.on_reject(reject)
        self._cid_quote_dist.pop(reject.client_id, None)

    def _next_cid(self) -> str:
        self._seq += 1
        return f"{self.owner_id}_{self._seq}"

    def _profile_multipliers(self) -> tuple[float, float, float]:
        if self.profile == "safe":
            return 0.5, 1.35, 0.5
        if self.profile == "tournament":
            return 1.0, 0.85, 1.25
        return 1.0, 1.0, 1.0

    def decide(self, t_ms: int) -> list[QuoteAction]:
        """Compute quotes/cancels and pass every action through the independent RiskGate."""
        t0 = time.perf_counter_ns()
        try:
            return self._decide_inner(t_ms)
        finally:
            self.decision_latencies_ns.append(time.perf_counter_ns() - t0)

    def _decide_inner(self, t_ms: int) -> list[QuoteAction]:
        self._apply_pending_params()

        if self._micro is None or self._best_bid is None or self._best_ask is None:
            return self.risk_gate.filter_actions(t_ms, [])

        mid = 0.5 * (self._best_bid + self._best_ask)
        stale_move = (
            self._last_quote_mid is not None
            and abs(mid - self._last_quote_mid) >= self.params.stale_requote_ticks
        )
        interval_due = (t_ms - self._last_quote_ms) >= self.params.quote_interval_ms

        if not stale_move and not interval_due:
            return self.risk_gate.filter_actions(t_ms, [])

        self._last_quote_ms = t_ms
        self._last_quote_mid = mid

        reasons: list[ReasonCode] = []
        if stale_move:
            reasons.append(ReasonCode.STALE_REQUOTE)

        tox_score, ladder = (
            self.toxicity.evaluate(t_ms, self.params) if self.enable_toxicity else (0.0, 0)
        )

        if ladder == 3:
            self.last_status = "PULLED"
            reasons.append(ReasonCode.PULL_COOLDOWN)
            raw = [QuoteAction("CANCEL_ALL", reason_codes=tuple(reasons))]
            gated = self.risk_gate.filter_actions(t_ms, raw)
            self._record_tape(t_ms, reasons, tox_score)
            return gated

        g_scale, sp_scale, sz_scale = self.regime_clf.scales(self.params)
        p_lim_mult, p_sp_mult, p_sz_mult = self._profile_multipliers()

        gamma = self.params.gamma * g_scale
        sigma2 = self.sigma_est.sigma2
        tau = self.params.tau
        k = self.k_est.k
        pos = self.ledger.position

        r = reservation_price(self._micro, pos, gamma, sigma2, tau)
        delta = optimal_half_spread(gamma, sigma2, tau, k) * sp_scale * p_sp_mult

        if ladder == 1:
            delta *= 1.0 + self.params.tox_widen_alpha * tox_score
            self.last_status = "WIDENED"
            reasons.append(ReasonCode.TOX_WIDEN)
        elif ladder == 2:
            delta *= 1.0 + 1.5 * self.params.tox_widen_alpha * tox_score
            self.last_status = "WIDENED"
            reasons.append(ReasonCode.TOX_ONE_SIDED)
        else:
            self.last_status = "QUOTING"

        if pos > 0:
            reasons.append(ReasonCode.SKEW_LONG)
        elif pos < 0:
            reasons.append(ReasonCode.SKEW_SHORT)

        q_max = self.limits.max_position
        soft_cap = max(1, int(q_max * self.params.soft_limit_ratio * p_lim_mult))
        aggr_cap = max(1, int(q_max * self.params.unwind_aggressive_ratio))

        allow_cross_bid = pos <= -aggr_cap
        allow_cross_ask = pos >= aggr_cap
        if allow_cross_bid or allow_cross_ask:
            reasons.append(ReasonCode.UNWIND_AGGRESSIVE)

        bid_px, ask_px = clamp_quotes(
            r - delta,
            r + delta,
            self._best_bid,
            self._best_ask,
            allow_cross_bid=allow_cross_bid,
            allow_cross_ask=allow_cross_ask,
        )

        # Size scaling by headroom and toxicity
        base_sz = max(1, int(round(self.params.base_size * sz_scale * p_sz_mult)))
        if ladder == 1:
            base_sz = max(1, int(math.floor(base_sz * 0.6)))
        elif ladder == 2:
            base_sz = 1

        buy_headroom = max(0, q_max - pos)
        sell_headroom = max(0, q_max + pos)
        buy_qty = min(base_sz, buy_headroom)
        sell_qty = min(base_sz, sell_headroom)

        # Soft limit: one-sided quoting to unwind
        if pos >= soft_cap:
            buy_qty = 0
            reasons.append(ReasonCode.INV_SOFT_CAP)
        elif pos <= -soft_cap:
            sell_qty = 0
            reasons.append(ReasonCode.INV_SOFT_CAP)

        # Toxicity level 2: quote only the safe side
        if ladder == 2:
            if self.toxicity.last_direction > 0:
                sell_qty = 0  # buyers are informed -> pull ask
            elif self.toxicity.last_direction < 0:
                buy_qty = 0  # sellers are informed -> pull bid

        if not reasons:
            reasons.append(ReasonCode.NORMAL_QUOTE)

        raw_actions: list[QuoteAction] = [QuoteAction("CANCEL_ALL", reason_codes=tuple(reasons))]
        if buy_qty > 0:
            cid_b = self._next_cid()
            self._cid_quote_dist[cid_b] = max(0.0, mid - bid_px)
            raw_actions.append(
                QuoteAction("PLACE", Side.BUY, bid_px, buy_qty, cid_b, reason_codes=tuple(reasons))
            )
        if sell_qty > 0:
            cid_s = self._next_cid()
            self._cid_quote_dist[cid_s] = max(0.0, ask_px - mid)
            raw_actions.append(
                QuoteAction("PLACE", Side.SELL, ask_px, sell_qty, cid_s, reason_codes=tuple(reasons))
            )

        gated = self.risk_gate.filter_actions(t_ms, raw_actions)
        if self.risk_gate.kill_switch.state.value != "ACTIVE":
            self.last_status = "HALTED"
        self._record_tape(t_ms, reasons, tox_score, bid_px if buy_qty > 0 else None, ask_px if sell_qty > 0 else None)
        return gated

    def _record_tape(
        self,
        t_ms: int,
        reasons: list[ReasonCode],
        tox: float,
        bid_px: int | None = None,
        ask_px: int | None = None,
    ) -> None:
        self.decision_tape.appendleft(
            {
                "t": t_ms,
                "status": self.last_status,
                "reasons": [r.value for r in reasons],
                "tox": round(tox, 3),
                "pos": self.ledger.position,
                "bid": bid_px,
                "ask": ask_px,
            }
        )
