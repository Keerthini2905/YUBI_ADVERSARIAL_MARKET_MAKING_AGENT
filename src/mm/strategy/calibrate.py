"""Seeded random-search calibration on training seeds with disjoint held-out evaluation."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import orjson

from mm.analytics.metrics import compute_run_metrics
from mm.risk.limits import RiskLimits, StrategyParams, ToxicityWeights
from mm.sim.engine import SimEngine
from mm.sim.scenarios import get_scenario
from mm.strategy.agent import MarketMakerAgent


def _eval_one_run(
    args: tuple[str, int, int, dict[str, Any], dict[str, Any]]
) -> float:
    sc_name, seed, duration_ms, params_d, limits_d = args
    params = StrategyParams.model_validate(params_d)
    limits = RiskLimits.model_validate(limits_d)
    sc = get_scenario(sc_name, duration_ms=duration_ms)
    agent = MarketMakerAgent("mm", params=params, limits=limits)
    res = SimEngine(sc, seed=seed).run(primary_agent=agent)
    m = compute_run_metrics(res, "mm")
    return float(m["risk_adj_pnl"])


def evaluate_params(
    params: StrategyParams,
    limits: RiskLimits,
    seeds: list[int],
    scenarios: tuple[str, ...] = ("calm", "volatile", "informed-burst", "trending"),
    duration_ms: int = 8_000,
) -> dict[str, float]:
    """Evaluate a StrategyParams candidate across (scenarios x seeds) and return objective stats."""
    params_d = params.model_dump()
    limits_d = limits.model_dump()
    tasks = [(sc, s, duration_ms, params_d, limits_d) for sc in scenarios for s in seeds]
    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scores = list(pool.map(_eval_one_run, tasks))
    mean_score = sum(scores) / max(1, len(scores))
    return {
        "mean_risk_adj_pnl": round(mean_score, 2),
        "min_risk_adj_pnl": round(min(scores), 2),
        "runs": float(len(scores)),
    }


def calibrate_params(
    limits: RiskLimits,
    base_params: StrategyParams | None = None,
    n_trials: int = 16,
    train_seeds: list[int] | None = None,
    heldout_seeds: list[int] | None = None,
    duration_ms: int = 6_000,
    search_seed: int = 777,
    out_path: Path | str = "config/params.json",
) -> tuple[StrategyParams, dict[str, Any]]:
    """Run seeded random search on train_seeds and evaluate on disjoint heldout_seeds."""
    train_seeds = train_seeds or [1, 2, 3]
    heldout_seeds = heldout_seeds or [101, 102, 103]
    assert set(train_seeds).isdisjoint(set(heldout_seeds)), "Train and held-out seeds must be disjoint"

    best_params = base_params or StrategyParams()
    best_train = evaluate_params(best_params, limits, train_seeds, duration_ms=duration_ms)

    rng = np.random.Generator(np.random.PCG64(search_seed))
    for _ in range(n_trials):
        t_widen = float(rng.uniform(0.22, 0.38))
        t_one = float(rng.uniform(max(t_widen + 0.12, 0.50), 0.72))
        t_pull = float(rng.uniform(max(t_one + 0.10, 0.78), 0.92))
        cand = StrategyParams(
            gamma=round(float(rng.uniform(0.04, 0.16)), 4),
            tau=best_params.tau,
            base_size=int(rng.integers(2, 7)),
            k_default=best_params.k_default,
            sigma_ewma_alpha=best_params.sigma_ewma_alpha,
            quote_interval_ms=best_params.quote_interval_ms,
            stale_requote_ticks=best_params.stale_requote_ticks,
            tox_weights=ToxicityWeights(
                bias=round(float(rng.uniform(-2.6, -1.5)), 3),
                ofi=round(float(rng.uniform(0.6, 1.8)), 3),
                trade_imb=round(float(rng.uniform(0.8, 2.0)), 3),
                vpin=round(float(rng.uniform(1.0, 2.4)), 3),
                markout=round(float(rng.uniform(0.8, 2.2)), 3),
            ),
            tox_widen_alpha=round(float(rng.uniform(0.8, 2.4)), 3),
            tox_thresh_widen=round(t_widen, 3),
            tox_thresh_one_sided=round(t_one, 3),
            tox_thresh_pull=round(t_pull, 3),
            tox_hysteresis=best_params.tox_hysteresis,
            pull_cooldown_ms=best_params.pull_cooldown_ms,
        )
        res = evaluate_params(cand, limits, train_seeds, duration_ms=duration_ms)
        if res["mean_risk_adj_pnl"] > best_train["mean_risk_adj_pnl"]:
            best_train = res
            best_params = cand

    heldout = evaluate_params(best_params, limits, heldout_seeds, duration_ms=duration_ms)
    Path(out_path).write_bytes(orjson.dumps(best_params.model_dump(), option=orjson.OPT_INDENT_2))
    summary = {"train": best_train, "heldout": heldout, "trials": n_trials}
    return best_params, summary
