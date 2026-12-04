"""Lightweight online regime classifier (CALM, VOLATILE, TRENDING)."""

from __future__ import annotations

from collections import deque

from mm.risk.limits import StrategyParams
from mm.sim.fair_value import Regime


class RegimeClassifier:
    """Classifies market regime from realized-volatility ratio and trend persistence."""

    def __init__(self, short_alpha: float = 0.15, long_alpha: float = 0.02, window: int = 20) -> None:
        self.short_alpha = short_alpha
        self.long_alpha = long_alpha
        self._short_var: float = 0.25
        self._long_var: float = 0.25
        self._prev_mid: float | None = None
        self._signs: deque[int] = deque(maxlen=window)
        self.regime: Regime = Regime.CALM

    def update(self, mid: float) -> Regime:
        """Update classifiers with latest mid and return current Regime."""
        if self._prev_mid is not None:
            ret = max(-50.0, min(50.0, mid - self._prev_mid))
            r2 = ret * ret
            self._short_var = (1.0 - self.short_alpha) * self._short_var + self.short_alpha * r2
            self._long_var = max(0.02, (1.0 - self.long_alpha) * self._long_var + self.long_alpha * r2)
            if abs(ret) > 1e-6:
                self._signs.append(1 if ret > 0 else -1)
        self._prev_mid = mid

        vol_ratio = self._short_var / max(0.02, self._long_var)
        persistence = abs(sum(self._signs)) / len(self._signs) if len(self._signs) >= 8 else 0.0

        if vol_ratio > 2.0 or self._short_var > 2.5:
            self.regime = Regime.VOLATILE
        elif persistence > 0.45:
            self.regime = Regime.TRENDING
        else:
            self.regime = Regime.CALM
        return self.regime

    def scales(self, params: StrategyParams) -> tuple[float, float, float]:
        """Return (gamma_scale, spread_scale, size_scale) for the current regime."""
        key = self.regime.value
        return (
            params.regime_gamma_scale.get(key, 1.0),
            params.regime_spread_scale.get(key, 1.0),
            params.regime_size_scale.get(key, 1.0),
        )
