"""Jump-diffusion fair-value process with a 3-state Markov regime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class Regime(StrEnum):
    """Market fair-value regime."""

    CALM = "CALM"
    VOLATILE = "VOLATILE"
    TRENDING = "TRENDING"


@dataclass(frozen=True, slots=True)
class FairValueConfig:
    """Parameters for the 3-state jump-diffusion fair-value process."""

    initial_price: float = 10_000.0
    sigma_calm: float = 0.35
    sigma_volatile: float = 1.20
    sigma_trending: float = 0.65
    trend_drift: float = 0.25
    jump_prob_calm: float = 0.0005
    jump_prob_volatile: float = 0.0040
    jump_prob_trending: float = 0.0015
    jump_std: float = 12.0
    stay_calm: float = 0.997
    stay_volatile: float = 0.993
    stay_trending: float = 0.994
    forced_regime: Regime | None = None
    shock_at_ms: int | None = None
    shock_ticks: float = 0.0


class FairValueProcess:
    """Deterministic seeded jump-diffusion with 3-state Markov regime and lookahead."""

    def __init__(self, config: FairValueConfig, seed: int) -> None:
        self.config = config
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self.price: float = config.initial_price
        self.regime: Regime = config.forced_regime or Regime.CALM
        self._trend_dir: int = 1 if self._rng.random() < 0.5 else -1
        self._step_idx: int = 0
        self._buf_idx: int = 4096
        self._u_reg: list[float] = []
        self._u_dir: list[float] = []
        self._n_diff: list[float] = []
        self._u_jump: list[float] = []
        self._n_jump: list[float] = []
        # Pre-generate a small lookahead buffer so informed traders can anticipate moves
        self._lookahead: list[tuple[float, Regime, float]] = []
        self._fill_lookahead(20)

    def _refill_rng(self) -> None:
        n = 4096
        self._u_reg = self._rng.random(n).tolist()
        self._u_dir = self._rng.random(n).tolist()
        self._n_diff = self._rng.normal(0.0, 1.0, n).tolist()
        self._u_jump = self._rng.random(n).tolist()
        self._n_jump = self._rng.normal(0.0, self.config.jump_std, n).tolist()
        self._buf_idx = 0

    def _next_regime(self, u: float) -> Regime:
        if self.config.forced_regime is not None:
            return self.config.forced_regime
        if self.regime is Regime.CALM:
            if u < self.config.stay_calm:
                return Regime.CALM
            return Regime.VOLATILE if u < self.config.stay_calm + 0.5 * (1.0 - self.config.stay_calm) else Regime.TRENDING
        if self.regime is Regime.VOLATILE:
            if u < self.config.stay_volatile:
                return Regime.VOLATILE
            return Regime.CALM if u < self.config.stay_volatile + 0.7 * (1.0 - self.config.stay_volatile) else Regime.TRENDING
        if u < self.config.stay_trending:
            return Regime.TRENDING
        return Regime.CALM if u < self.config.stay_trending + 0.7 * (1.0 - self.config.stay_trending) else Regime.VOLATILE

    def _generate_one(self) -> tuple[float, Regime, float]:
        if self._buf_idx >= 4096:
            self._refill_rng()
        i = self._buf_idx
        self._buf_idx += 1

        next_reg = self._next_regime(self._u_reg[i])
        if next_reg is Regime.TRENDING and self.regime is not Regime.TRENDING:
            self._trend_dir = 1 if self._u_dir[i] < 0.5 else -1

        if next_reg is Regime.CALM:
            sigma = self.config.sigma_calm
            jump_p = self.config.jump_prob_calm
            drift = 0.0
        elif next_reg is Regime.VOLATILE:
            sigma = self.config.sigma_volatile
            jump_p = self.config.jump_prob_volatile
            drift = 0.0
        else:
            sigma = self.config.sigma_trending
            jump_p = self.config.jump_prob_trending
            drift = self._trend_dir * self.config.trend_drift

        diff = drift + self._n_diff[i] * sigma
        jump = self._n_jump[i] if self._u_jump[i] < jump_p else 0.0

        if self.config.shock_at_ms is not None and self._step_idx == self.config.shock_at_ms:
            jump += self.config.shock_ticks

        self._step_idx += 1
        self.regime = next_reg
        return diff + jump, next_reg, jump

    def _fill_lookahead(self, n: int) -> None:
        while len(self._lookahead) < n:
            self._lookahead.append(self._generate_one())

    def peek_future_move(self, horizon_ms: int = 5) -> float:
        """Return cumulative fair-value change over the next horizon_ms steps."""
        self._fill_lookahead(horizon_ms)
        return sum(self._lookahead[i][0] for i in range(horizon_ms))

    def step(self) -> tuple[float, int, Regime, float]:
        """Advance fair value by 1 ms. Returns (price, price_ticks, regime, jump_size)."""
        self._fill_lookahead(1)
        delta, regime, jump = self._lookahead.pop(0)
        self._fill_lookahead(20)
        self.price = max(100.0, self.price + delta)
        return self.price, max(1, int(round(self.price))), regime, jump
