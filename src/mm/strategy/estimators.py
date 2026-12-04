"""Online O(1) estimators for return variance (sigma^2) and fill-intensity decay (k)."""

from __future__ import annotations

import math
from collections import deque


class SigmaEstimator:
    """EWMA variance estimator of mid-price changes in ticks^2 per step."""

    def __init__(self, alpha: float = 0.05, initial_sigma2: float = 0.25, max_sigma2: float = 2500.0) -> None:
        self.alpha = alpha
        self.sigma2 = initial_sigma2
        self.max_sigma2 = max_sigma2
        self._prev_mid: float | None = None

    def update(self, mid: float) -> float:
        """Update variance estimate with a new mid price and return current sigma^2."""
        if self._prev_mid is not None:
            ret = max(-50.0, min(50.0, mid - self._prev_mid))
            self.sigma2 = min(self.max_sigma2, max(0.02, (1.0 - self.alpha) * self.sigma2 + self.alpha * (ret * ret)))
        self._prev_mid = mid
        return self.sigma2


class FillIntensityEstimator:
    """Online estimator of k in lambda(delta) = A * exp(-k * delta) from rolling distance buckets."""

    def __init__(self, k_default: float = 0.8, num_buckets: int = 8, window_size: int = 200) -> None:
        self.k_default = k_default
        self.k = k_default
        self.num_buckets = num_buckets
        self.window_size = window_size
        self._counts = [0] * num_buckets
        self._history: deque[int] = deque()

    def record_fill(self, distance_ticks: float) -> float:
        """Record a maker fill at distance_ticks from reference mid and update k."""
        bucket = min(self.num_buckets - 1, max(0, int(round(abs(distance_ticks)))))
        self._history.append(bucket)
        self._counts[bucket] += 1
        if len(self._history) > self.window_size:
            old = self._history.popleft()
            self._counts[old] -= 1

        if len(self._history) >= 15:
            self._refit()
        return self.k

    def _refit(self) -> None:
        """Log-linear least squares fit of ln(count + 1) = ln(A) - k * delta."""
        xs: list[float] = []
        ys: list[float] = []
        for d, c in enumerate(self._counts):
            if c > 0:
                xs.append(float(d))
                ys.append(math.log(float(c)))
        if len(xs) < 2:
            return
        n = float(len(xs))
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
        den = sum((x - mean_x) ** 2 for x in xs)
        if den <= 1e-9:
            return
        slope = num / den
        # lambda(delta) = A * exp(-k * delta) => slope = -k
        est_k = -slope
        if math.isfinite(est_k) and est_k > 0.0:
            self.k = max(0.05, min(5.0, est_k))
