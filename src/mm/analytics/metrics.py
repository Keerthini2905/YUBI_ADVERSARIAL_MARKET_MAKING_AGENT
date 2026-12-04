"""Run-level performance, drawdown, Sharpe, fill rate, and latency metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mm.sim.engine import SimResult


def max_drawdown(pnl_series: list[int]) -> int:
    """Compute peak-to-trough maximum drawdown over an integer PnL series."""
    if not pnl_series:
        return 0
    peak = pnl_series[0]
    mdd = 0
    for val in pnl_series:
        if val > peak:
            peak = val
        dd = peak - val
        if dd > mdd:
            mdd = dd
    return mdd


def sharpe_ratio(pnl_series: list[int]) -> float:
    """Compute step-return Sharpe ratio scaled to sqrt(len)."""
    if len(pnl_series) < 3:
        return 0.0
    arr = np.asarray(pnl_series, dtype=np.float64)
    diffs = np.diff(arr)
    std = float(np.std(diffs))
    if std <= 1e-12:
        return 0.0
    mean = float(np.mean(diffs))
    return (mean / std) * math.sqrt(len(diffs))


def latency_percentiles_us(latencies_ns: list[int]) -> dict[str, float]:
    """Compute p50, p95, p99, p99.9 decision latencies in microseconds."""
    if not latencies_ns:
        return {"p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0, "p999_us": 0.0}
    arr = np.asarray(latencies_ns, dtype=np.float64) / 1000.0
    return {
        "p50_us": round(float(np.percentile(arr, 50.0)), 2),
        "p95_us": round(float(np.percentile(arr, 95.0)), 2),
        "p99_us": round(float(np.percentile(arr, 99.0)), 2),
        "p999_us": round(float(np.percentile(arr, 99.9)), 2),
    }


def compute_run_metrics(res: SimResult, owner_id: str, quote_count: int = 0) -> dict[str, Any]:
    """Compute summary metrics dictionary for one completed simulation run."""
    led = res.ledgers[owner_id]
    pnl = led.net_pnl(res.final_mark_ticks)
    pnl_ser = res.pnl_series_by_owner.get(owner_id, res.pnl_series)
    inv_ser = res.inv_series_by_owner.get(owner_id, res.inventory_series)
    mdd = max_drawdown(pnl_ser)
    sr = sharpe_ratio(pnl_ser)
    abs_inv = [abs(q) for q in inv_ser]
    mean_abs_inv = sum(abs_inv) / len(abs_inv) if abs_inv else 0.0
    max_abs_inv = max(abs_inv) if abs_inv else 0
    fill_rate = led.fill_count / max(1, quote_count)
    risk_adj = pnl - 0.25 * mdd - 1.5 * mean_abs_inv

    return {
        "scenario": res.scenario,
        "seed": res.seed,
        "pnl": pnl,
        "realized_pnl": led.realized_pnl,
        "unrealized_pnl": led.unrealized_pnl(res.final_mark_ticks),
        "fees_paid": led.fees_paid,
        "volume_lots": led.volume_lots,
        "fill_count": led.fill_count,
        "fill_rate": round(fill_rate, 4),
        "max_drawdown": mdd,
        "sharpe": round(sr, 3),
        "mean_abs_inv": round(mean_abs_inv, 2),
        "max_abs_inv": max_abs_inv,
        "risk_adj_pnl": round(risk_adj, 2),
    }
