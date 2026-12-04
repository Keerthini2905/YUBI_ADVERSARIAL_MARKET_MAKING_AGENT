"""Seeded bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and (1 - alpha) bootstrap confidence interval."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return {"mean": round(mean_val, 3), "ci_low": round(mean_val, 3), "ci_high": round(mean_val, 3)}

    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    samples = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": round(mean_val, 3),
        "ci_low": round(lo, 3),
        "ci_high": round(hi, 3),
    }
