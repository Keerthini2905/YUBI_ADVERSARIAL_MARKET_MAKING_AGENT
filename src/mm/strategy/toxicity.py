"""Adverse-selection defense: O(1) toxicity signals, logistic score, and hysteresis ladder."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from mm.core.types import BookUpdate, Fill, Side, Trade
from mm.risk.limits import StrategyParams


@dataclass(slots=True)
class _PendingMarkout:
    fill_price: int
    side: Side
    qty: int
    key: str
    event_idx: int
    done_1: bool = False
    done_5: bool = False
    done_20: bool = False


@dataclass(slots=True)
class ToxicityEngine:
    """Computes O(1) OFI, trade-sign imbalance, VPIN, markout, and logistic toxicity score."""

    params: StrategyParams
    vpin_bucket_vol: int = 20
    vpin_num_buckets: int = 10

    _prev_bid: int | None = None
    _prev_ask: int | None = None
    _prev_bid_qty: int = 0
    _prev_ask_qty: int = 0

    _ofi_fast: float = 0.0
    _ofi_slow: float = 0.0
    _trade_imb: float = 0.0

    _cur_buy_vol: int = 0
    _cur_sell_vol: int = 0
    _vpin_buckets: deque[float] = field(default_factory=deque)
    _vpin: float = 0.0

    _event_counter: int = 0
    _pending_markouts: deque[_PendingMarkout] = field(default_factory=deque)
    _markout_ewma: float = 0.0
    _entity_markout: dict[str, float] = field(default_factory=dict)

    score: float = 0.0
    ladder_level: int = 0  # 0=normal, 1=widen, 2=one_sided, 3=pull
    pull_until_ms: int = 0
    last_direction: int = 0  # +1 buy pressure, -1 sell pressure

    def on_book_update(self, update: BookUpdate) -> None:
        """Update O(1) OFI and resolve pending markout horizons."""
        self._event_counter += 1
        bid = update.best_bid
        ask = update.best_ask
        bid_qty = update.bids[0][1] if update.bids else 0
        ask_qty = update.asks[0][1] if update.asks else 0

        if bid is not None and ask is not None and self._prev_bid is not None and self._prev_ask is not None:
            ofi_b = 0
            if bid > self._prev_bid:
                ofi_b = bid_qty
            elif bid == self._prev_bid:
                ofi_b = bid_qty - self._prev_bid_qty
            else:
                ofi_b = -self._prev_bid_qty

            ofi_a = 0
            if ask < self._prev_ask:
                ofi_a = -ask_qty
            elif ask == self._prev_ask:
                ofi_a = -(ask_qty - self._prev_ask_qty)
            else:
                ofi_a = self._prev_ask_qty

            raw_ofi = float(ofi_b + ofi_a)
            norm = max(1.0, float(bid_qty + ask_qty))
            scaled = max(-1.0, min(1.0, raw_ofi / norm))
            self._ofi_fast = 0.80 * self._ofi_fast + 0.20 * scaled
            self._ofi_slow = 0.95 * self._ofi_slow + 0.05 * scaled

            mid = 0.5 * (bid + ask)
            self._resolve_markouts(mid)

        self._prev_bid = bid
        self._prev_ask = ask
        self._prev_bid_qty = bid_qty
        self._prev_ask_qty = ask_qty

    def on_trade(self, trade: Trade) -> None:
        """Update O(1) trade-sign EWMA and volume-bucket VPIN."""
        sign = 1.0 if trade.aggressor_side is Side.BUY else -1.0
        self._trade_imb = 0.85 * self._trade_imb + 0.15 * sign

        if trade.aggressor_side is Side.BUY:
            self._cur_buy_vol += trade.qty
        else:
            self._cur_sell_vol += trade.qty

        while self._cur_buy_vol + self._cur_sell_vol >= self.vpin_bucket_vol:
            imb = abs(self._cur_buy_vol - self._cur_sell_vol) / float(self.vpin_bucket_vol)
            self._vpin_buckets.append(min(1.0, imb))
            if len(self._vpin_buckets) > self.vpin_num_buckets:
                self._vpin_buckets.popleft()
            self._vpin = sum(self._vpin_buckets) / len(self._vpin_buckets)
            overflow = (self._cur_buy_vol + self._cur_sell_vol) - self.vpin_bucket_vol
            # Keep remainder proportional to latest aggressor side
            if trade.aggressor_side is Side.BUY:
                self._cur_buy_vol = overflow
                self._cur_sell_vol = 0
            else:
                self._cur_buy_vol = 0
                self._cur_sell_vol = overflow

    def on_fill(self, fill: Fill) -> None:
        """Register a fill for +1, +5, +20 event markout tracking."""
        if not fill.is_maker:
            return
        key = fill.aggressor_id if fill.aggressor_id else f"sz_{min(3, fill.qty // 4)}"
        self._pending_markouts.append(
            _PendingMarkout(
                fill_price=fill.price_ticks,
                side=fill.side,
                qty=fill.qty,
                key=key,
                event_idx=self._event_counter,
            )
        )

    def _resolve_markouts(self, mid: float) -> None:
        while self._pending_markouts and (self._event_counter - self._pending_markouts[0].event_idx) > 25:
            self._pending_markouts.popleft()

        for pm in self._pending_markouts:
            age = self._event_counter - pm.event_idx
            signed_mo = (mid - pm.fill_price) if pm.side is Side.BUY else (pm.fill_price - mid)
            if not pm.done_1 and age >= 1:
                pm.done_1 = True
                self._update_markout_stat(pm.key, signed_mo, weight=0.10)
            if not pm.done_5 and age >= 5:
                pm.done_5 = True
                self._update_markout_stat(pm.key, signed_mo, weight=0.15)
            if not pm.done_20 and age >= 20:
                pm.done_20 = True
                self._update_markout_stat(pm.key, signed_mo, weight=0.20)

    def _update_markout_stat(self, key: str, signed_mo: float, weight: float) -> None:
        # Adverse selection = negative markout; convert to positive toxicity feature
        adverse = max(-2.0, min(2.0, -signed_mo / 3.0))
        self._markout_ewma = (1.0 - weight) * self._markout_ewma + weight * adverse
        prev = self._entity_markout.get(key, 0.0)
        self._entity_markout[key] = 0.8 * prev + 0.2 * adverse

    def evaluate(self, now_ms: int, params: StrategyParams) -> tuple[float, int]:
        """Compute logistic toxicity score T in [0, 1] and update hysteresis ladder."""
        self.params = params
        w = params.tox_weights
        ofi_feat = max(abs(self._ofi_fast), abs(self._ofi_slow))
        imb_feat = abs(self._trade_imb)
        mo_feat = max(0.0, self._markout_ewma)

        z = w.bias + w.ofi * ofi_feat + w.trade_imb * imb_feat + w.vpin * self._vpin + w.markout * mo_feat
        z = max(-20.0, min(20.0, z))
        self.score = 1.0 / (1.0 + math.exp(-z))

        # Direction of toxic flow (+1 = buyers lifting asks, -1 = sellers hitting bids)
        dir_sig = 0.6 * self._trade_imb + 0.4 * self._ofi_fast
        if dir_sig > 0.1:
            self.last_direction = 1
        elif dir_sig < -0.1:
            self.last_direction = -1
        else:
            self.last_direction = 0

        # Response ladder with hysteresis
        t = self.score
        h = params.tox_hysteresis
        lvl = self.ladder_level

        if lvl == 0:
            if t >= params.tox_thresh_pull:
                lvl = 3
            elif t >= params.tox_thresh_one_sided:
                lvl = 2
            elif t >= params.tox_thresh_widen:
                lvl = 1
        elif lvl == 1:
            if t >= params.tox_thresh_pull:
                lvl = 3
            elif t >= params.tox_thresh_one_sided:
                lvl = 2
            elif t < params.tox_thresh_widen - h:
                lvl = 0
        elif lvl == 2:
            if t >= params.tox_thresh_pull:
                lvl = 3
            elif t < params.tox_thresh_widen - h:
                lvl = 0
            elif t < params.tox_thresh_one_sided - h:
                lvl = 1
        else:  # lvl == 3
            if now_ms >= self.pull_until_ms:
                if t < params.tox_thresh_widen - h:
                    lvl = 0
                elif t < params.tox_thresh_one_sided - h:
                    lvl = 1
                elif t < params.tox_thresh_pull - h:
                    lvl = 2

        if lvl == 3 and self.ladder_level < 3:
            self.pull_until_ms = now_ms + params.pull_cooldown_ms

        self.ladder_level = lvl
        return self.score, self.ladder_level
