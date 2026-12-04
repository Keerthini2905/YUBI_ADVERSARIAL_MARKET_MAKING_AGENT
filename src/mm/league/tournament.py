"""Round-robin tournament runner writing out/league.json."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import orjson

from mm.league.elo import EloTable
from mm.risk.limits import RiskLimits, StrategyParams
from mm.sim.engine import SimEngine
from mm.sim.rivals import ASCloneRival, FixedSpreadRival, PennyJumperRival, SimAgent
from mm.sim.scenarios import get_scenario
from mm.strategy.agent import MarketMakerAgent


def _make_roster(params: StrategyParams, limits: RiskLimits) -> dict[str, Callable[[], SimAgent]]:
    frozen_params = params.model_copy(update={"gamma": 0.12, "tox_widen_alpha": 0.8})
    return {
        "ours_balanced": lambda: MarketMakerAgent("ours_balanced", params=params, limits=limits, profile="balanced"),
        "ours_tournament": lambda: MarketMakerAgent("ours_tournament", params=params, limits=limits, profile="tournament"),
        "ours_frozen_v1": lambda: MarketMakerAgent("ours_frozen_v1", params=frozen_params, limits=limits, profile="safe"),
        "fixed_mm": lambda: FixedSpreadRival("fixed_mm", max_pos=limits.max_position),
        "naive_as": lambda: ASCloneRival("naive_as", max_pos=limits.max_position),
        "penny_jumper": lambda: PennyJumperRival("penny_jumper", max_pos=limits.max_position),
    }


def _run_league_match(
    task: tuple[str, str, str, int, int, dict[str, Any], dict[str, Any]]
) -> dict[str, Any]:
    a_name, b_name, sc_name, seed, duration_ms, params_d, limits_d = task
    params = StrategyParams.model_validate(params_d)
    limits = RiskLimits.model_validate(limits_d)
    roster = _make_roster(params, limits)
    sc = get_scenario(sc_name, duration_ms=duration_ms)
    res = SimEngine(sc, seed=seed, record_events=False).run(
        primary_agent=roster[a_name](), extra_agents=[roster[b_name]()]
    )
    return {
        "a": a_name,
        "b": b_name,
        "scenario": sc_name,
        "seed": seed,
        "pnl_a": res.ledgers[a_name].net_pnl(res.final_mark_ticks),
        "pnl_b": res.ledgers[b_name].net_pnl(res.final_mark_ticks),
    }


def run_league(
    params: StrategyParams,
    limits: RiskLimits,
    seeds: list[int] | None = None,
    duration_ms: int = 10_000,
    scenario_names: tuple[str, ...] = ("calm", "volatile", "informed-burst"),
    out_dir: Path | str = "out",
) -> dict[str, Any]:
    """Run a round-robin head-to-head league and write out/league.json."""
    seeds = seeds or [201, 202]
    roster = _make_roster(params, limits)
    names = list(roster.keys())
    elo = EloTable()
    params_d = params.model_dump()
    limits_d = limits.model_dump()

    tasks = [
        (names[i], names[j], sc_name, seed, duration_ms, params_d, limits_d)
        for i in range(len(names))
        for j in range(i + 1, len(names))
        for sc_name in scenario_names
        for seed in seeds
    ]
    workers = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        matches = list(pool.map(_run_league_match, tasks))

    for m in matches:
        elo.record_match(m["a"], m["b"], float(m["pnl_a"]), float(m["pnl_b"]))

    payload = {"standings": elo.standings(), "match_count": len(matches), "matches": matches}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "league.json").write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
    return payload
