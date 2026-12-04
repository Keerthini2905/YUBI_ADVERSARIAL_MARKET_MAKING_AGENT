"""Round-robin tournament runner writing out/league.json."""

from __future__ import annotations

from collections.abc import Callable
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
    matches: list[dict[str, Any]] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            for sc_name in scenario_names:
                sc = get_scenario(sc_name, duration_ms=duration_ms)
                for seed in seeds:
                    ag_a = roster[a_name]()
                    ag_b = roster[b_name]()
                    res = SimEngine(sc, seed=seed).run(primary_agent=ag_a, extra_agents=[ag_b])
                    pnl_a = res.ledgers[a_name].net_pnl(res.final_mark_ticks)
                    pnl_b = res.ledgers[b_name].net_pnl(res.final_mark_ticks)
                    elo.record_match(a_name, b_name, float(pnl_a), float(pnl_b))
                    matches.append(
                        {
                            "a": a_name,
                            "b": b_name,
                            "scenario": sc_name,
                            "seed": seed,
                            "pnl_a": pnl_a,
                            "pnl_b": pnl_b,
                        }
                    )

    payload = {"standings": elo.standings(), "match_count": len(matches), "matches": matches}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "league.json").write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
    return payload
