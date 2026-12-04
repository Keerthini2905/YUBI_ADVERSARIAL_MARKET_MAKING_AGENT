"""Tests for decision latency percentiles (invariant I11: p99 < 5 ms)."""

from mm.analytics.metrics import latency_percentiles_us
from mm.risk.limits import RiskLimits, StrategyParams
from mm.sim.engine import SimEngine
from mm.sim.scenarios import get_scenario
from mm.strategy.agent import MarketMakerAgent


def test_decision_latency_percentiles_within_budget() -> None:
    params = StrategyParams.from_file("config/params.json")
    limits = RiskLimits.from_file("config/limits.json")
    agent = MarketMakerAgent("mm", params=params, limits=limits)
    sc = get_scenario("volatile", duration_ms=5_000)
    SimEngine(sc, seed=55).run(primary_agent=agent)

    stats = latency_percentiles_us(agent.decision_latencies_ns)
    assert stats["p50_us"] > 0.0
    assert stats["p95_us"] >= stats["p50_us"]
    assert stats["p99_us"] >= stats["p95_us"]
    assert stats["p999_us"] >= stats["p99_us"]
    # I11: target 1 ms, test fails at 5 ms (5000 us) to avoid CI flakiness
    assert stats["p99_us"] < 5000.0
