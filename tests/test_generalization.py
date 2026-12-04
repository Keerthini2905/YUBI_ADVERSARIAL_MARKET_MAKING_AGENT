"""Generalization tests: 20 unseen seeds, perturbed params (+-20%), zero breaches, beats baseline."""

import numpy as np

from mm.analytics.metrics import compute_run_metrics
from mm.risk.limits import RiskLimits, StrategyParams
from mm.sim.engine import SimEngine
from mm.sim.rivals import FixedSpreadRival
from mm.sim.scenarios import get_scenario
from mm.strategy.agent import MarketMakerAgent


def test_generalization_20_unseen_seeds_and_perturbed_params() -> None:
    base_params = StrategyParams.from_file("config/params.json")
    limits = RiskLimits.from_file("config/limits.json")
    rng = np.random.Generator(np.random.PCG64(999))

    unseen_seeds = list(range(2001, 2021))
    wins_vs_fixed = 0
    sc = get_scenario("informed-burst", duration_ms=3_000)

    for idx, seed in enumerate(unseen_seeds):
        # Perturb gamma, tox_widen_alpha, and tau by up to +-20%
        mult = float(rng.uniform(0.80, 1.20))
        perturbed = base_params.model_copy(
            update={
                "gamma": base_params.gamma * mult,
                "tox_widen_alpha": base_params.tox_widen_alpha * (2.0 - mult),
                "tau": base_params.tau * (0.9 + 0.2 * (idx % 2)),
            }
        )
        ours = MarketMakerAgent("mm", params=perturbed, limits=limits)
        fixed = FixedSpreadRival("mm", max_pos=limits.max_position)

        res_ours = SimEngine(sc, seed=seed).run(primary_agent=ours)
        res_fixed = SimEngine(sc, seed=seed).run(primary_agent=fixed)

        # Zero limit breaches (I1) and exact accounting (I3)
        assert max(abs(q) for q in res_ours.inventory_series) <= limits.max_position
        ours.ledger.check_invariant_i3(res_ours.final_mark_ticks)

        m_ours = compute_run_metrics(res_ours, "mm")
        m_fixed = compute_run_metrics(res_fixed, "mm")
        if m_ours["risk_adj_pnl"] >= m_fixed["risk_adj_pnl"]:
            wins_vs_fixed += 1

    # Beats fixed-spread baseline on risk-adjusted PnL in the large majority (>= 70%) of seeds
    assert wins_vs_fixed >= 14
