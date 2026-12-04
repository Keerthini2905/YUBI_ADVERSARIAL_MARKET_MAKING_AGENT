"""Market participants: noise traders, informed, momentum, sweepers, snipers, stuffers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mm.core.orderbook import OrderBook
from mm.core.types import OrderType, Side, TimeInForce


@dataclass(frozen=True, slots=True)
class SimOrderCmd:
    """Order or cancel command emitted by a simulated participant."""

    kind: str  # "SUBMIT" | "CANCEL" | "CANCEL_ALL"
    owner_id: str
    side: Side = Side.BUY
    price_ticks: int = 0
    qty: int = 0
    order_type: OrderType = OrderType.LIMIT
    tif: TimeInForce = TimeInForce.GTC
    order_id: int | None = None


@dataclass(slots=True)
class ParticipantConfig:
    """Intensities for background and adversarial flow in a scenario."""

    noise_prob: float = 0.25
    passive_prob: float = 0.35
    informed_prob: float = 0.03
    momentum_prob: float = 0.04
    sweeper_prob: float = 0.01
    sniper_prob: float = 0.20
    stuffer_prob: float = 0.02


class ParticipantFlow:
    """Generates deterministic background and adversarial order flow."""

    def __init__(self, config: ParticipantConfig, seed: int) -> None:
        self.config = config
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self._recent_mids: list[float] = []
        self._stuffer_counter: int = 0
        self._buf_idx: int = 4096
        self._u_pas: list[float] = []
        self._u_noi: list[float] = []
        self._u_inf: list[float] = []
        self._u_mom: list[float] = []
        self._u_swp: list[float] = []
        self._u_snp: list[float] = []
        self._u_stf: list[float] = []

    def _refill(self) -> None:
        n = 4096
        self._u_pas = self._rng.random(n).tolist()
        self._u_noi = self._rng.random(n).tolist()
        self._u_inf = self._rng.random(n).tolist()
        self._u_mom = self._rng.random(n).tolist()
        self._u_swp = self._rng.random(n).tolist()
        self._u_snp = self._rng.random(n).tolist()
        self._u_stf = self._rng.random(n).tolist()
        self._buf_idx = 0

    def step(
        self,
        t_ms: int,
        book: OrderBook,
        fair_ticks: int,
        future_move: float,
        last_jump: float,
    ) -> list[SimOrderCmd]:
        """Generate participant commands for 1 ms step t_ms."""
        cmds: list[SimOrderCmd] = []
        mid = book.mid_ticks() or float(fair_ticks)
        self._recent_mids.append(mid)
        if len(self._recent_mids) > 25:
            self._recent_mids.pop(0)

        if self._buf_idx >= 4096:
            self._refill()
        bi = self._buf_idx
        self._buf_idx += 1

        # 1. Background passive liquidity providers (keep book populated)
        if self._u_pas[bi] < self.config.passive_prob:
            side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
            offset = int(self._rng.integers(2, 10))
            px = max(1, fair_ticks - offset if side is Side.BUY else fair_ticks + offset)
            qty = int(self._rng.integers(2, 10))
            cmds.append(SimOrderCmd("SUBMIT", "bg_lp", side, px, qty, OrderType.LIMIT, TimeInForce.GTC))
            # Periodically trim old bg_lp orders so book stays bounded
            bg_orders = book.orders_for_owner("bg_lp")
            if len(bg_orders) > 24:
                cmds.append(SimOrderCmd("CANCEL", "bg_lp", order_id=bg_orders[0].order_id))

        # 2. Noise traders (uninformed Poisson market orders: profit source)
        if self._u_noi[bi] < self.config.noise_prob:
            side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
            qty = int(self._rng.integers(1, 5))
            cmds.append(SimOrderCmd("SUBMIT", "noise", side, 0, qty, OrderType.MARKET, TimeInForce.IOC))

        # 3. Informed trader (anticipates upcoming fair-value move)
        if abs(future_move) >= 2.5 and self._u_inf[bi] < self.config.informed_prob:
            side = Side.BUY if future_move > 0 else Side.SELL
            qty = int(self._rng.integers(3, 9))
            cmds.append(SimOrderCmd("SUBMIT", "informed", side, 0, qty, OrderType.MARKET, TimeInForce.IOC))

        # 4. Momentum trader (follows short-term mid trend)
        if len(self._recent_mids) >= 15 and self._u_mom[bi] < self.config.momentum_prob:
            trend = self._recent_mids[-1] - self._recent_mids[0]
            if abs(trend) >= 2.0:
                side = Side.BUY if trend > 0 else Side.SELL
                qty = int(self._rng.integers(3, 8))
                cmds.append(SimOrderCmd("SUBMIT", "momentum", side, 0, qty, OrderType.MARKET, TimeInForce.IOC))

        # 5. Toxic sweeper (large aggressive bursts)
        if self._u_swp[bi] < self.config.sweeper_prob:
            side = Side.BUY if self._rng.random() < 0.5 else Side.SELL
            qty = int(self._rng.integers(8, 18))
            cmds.append(SimOrderCmd("SUBMIT", "sweeper", side, 0, qty, OrderType.MARKET, TimeInForce.IOC))

        # 6. Latency sniper (hits stale quotes right after a fair-value jump)
        if abs(last_jump) >= 3.0 and self._u_snp[bi] < self.config.sniper_prob:
            best_bid = book.best_bid()
            best_ask = book.best_ask()
            if last_jump > 0 and best_ask is not None and best_ask < fair_ticks - 1:
                cmds.append(SimOrderCmd("SUBMIT", "sniper", Side.BUY, best_ask, 5, OrderType.LIMIT, TimeInForce.IOC))
            elif last_jump < 0 and best_bid is not None and best_bid > fair_ticks + 1:
                cmds.append(SimOrderCmd("SUBMIT", "sniper", Side.SELL, best_bid, 5, OrderType.LIMIT, TimeInForce.IOC))

        # 7. Quote stuffer (floods far-from-touch limits and cancels)
        if self._u_stf[bi] < self.config.stuffer_prob:
            self._stuffer_counter += 1
            side = Side.BUY if self._stuffer_counter % 2 == 0 else Side.SELL
            px = max(1, fair_ticks - 15 if side is Side.BUY else fair_ticks + 15)
            cmds.append(SimOrderCmd("SUBMIT", "stuffer", side, px, 2, OrderType.LIMIT, TimeInForce.GTC))
            stuffer_orders = book.orders_for_owner("stuffer")
            for old in stuffer_orders[:2]:
                cmds.append(SimOrderCmd("CANCEL", "stuffer", order_id=old.order_id))

        return cmds
