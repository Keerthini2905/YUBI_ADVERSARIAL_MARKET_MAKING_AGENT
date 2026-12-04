"""Named simulation scenarios and benchmark profiles (ci / full)."""

from __future__ import annotations

from dataclasses import dataclass

from mm.sim.adversaries import ParticipantConfig
from mm.sim.fair_value import FairValueConfig, Regime


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Complete configuration for a named simulation scenario."""

    name: str
    duration_ms: int
    fair_value: FairValueConfig
    participants: ParticipantConfig
    maker_fee_bps: int = -1
    taker_fee_bps: int = 2
    latency_ms: int = 2
    latency_jitter_ms: int = 1
    include_rivals: bool = False


SCENARIO_NAMES: tuple[str, ...] = (
    "calm",
    "volatile",
    "trending",
    "flash-crash",
    "informed-burst",
    "liquidity-drought",
    "stuffing-storm",
    "rival-war",
)


def get_scenario(name: str, duration_ms: int = 60_000) -> ScenarioConfig:
    """Build a ScenarioConfig by name without any seed-specific logic."""
    if name == "calm":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(forced_regime=Regime.CALM, sigma_calm=0.30, jump_prob_calm=0.0003),
            participants=ParticipantConfig(noise_prob=0.14, passive_prob=0.15, informed_prob=0.01, sweeper_prob=0.003),
        )
    if name == "volatile":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(forced_regime=Regime.VOLATILE, sigma_volatile=1.25, jump_prob_volatile=0.004),
            participants=ParticipantConfig(noise_prob=0.14, passive_prob=0.14, informed_prob=0.03, sweeper_prob=0.012),
        )
    if name == "trending":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(forced_regime=Regime.TRENDING, sigma_trending=0.65, trend_drift=0.22),
            participants=ParticipantConfig(noise_prob=0.12, passive_prob=0.14, momentum_prob=0.08, informed_prob=0.03),
        )
    if name == "flash-crash":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(
                sigma_volatile=1.1,
                shock_at_ms=duration_ms // 3,
                shock_ticks=-120.0,
            ),
            participants=ParticipantConfig(noise_prob=0.12, passive_prob=0.12, sweeper_prob=0.025, sniper_prob=0.40),
        )
    if name == "informed-burst":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(sigma_calm=0.45, jump_prob_calm=0.002, jump_std=14.0),
            participants=ParticipantConfig(noise_prob=0.10, passive_prob=0.14, informed_prob=0.15, sniper_prob=0.35),
        )
    if name == "liquidity-drought":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(sigma_volatile=0.95),
            participants=ParticipantConfig(noise_prob=0.08, passive_prob=0.05, sweeper_prob=0.012, informed_prob=0.04),
        )
    if name == "stuffing-storm":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(),
            participants=ParticipantConfig(noise_prob=0.12, passive_prob=0.14, stuffer_prob=0.20, informed_prob=0.03),
        )
    if name == "rival-war":
        return ScenarioConfig(
            name=name,
            duration_ms=duration_ms,
            fair_value=FairValueConfig(),
            participants=ParticipantConfig(noise_prob=0.15, passive_prob=0.12, informed_prob=0.04),
            include_rivals=True,
        )
    raise ValueError(f"Unknown scenario: {name}")


def get_profile_specs(profile: str) -> tuple[list[int], int]:
    """Return (seeds, duration_ms) for 'ci', 'full', or 'smoke' profile."""
    if profile == "smoke":
        return [101, 102], 5_000
    if profile == "ci":
        return [101, 102, 103, 104, 105], 60_000
    if profile == "full":
        # Disjoint held-out seeds 1001..1030
        return list(range(1001, 1031)), 600_000
    raise ValueError(f"Unknown profile: {profile}")
