"""Standard Elo rating system for head-to-head market-maker matches."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class EloEntry:
    """Elo rating and match record for one participant."""

    agent: str
    elo: float = 1500.0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    total_pnl: float = 0.0
    matches: int = 0

    @property
    def mean_pnl(self) -> float:
        return self.total_pnl / max(1, self.matches)


@dataclass(slots=True)
class EloTable:
    """Tracks Elo ratings across round-robin head-to-head matches."""

    k_factor: float = 32.0
    entries: dict[str, EloEntry] = field(default_factory=dict)

    def ensure(self, agent: str) -> EloEntry:
        if agent not in self.entries:
            self.entries[agent] = EloEntry(agent=agent)
        return self.entries[agent]

    def record_match(self, agent_a: str, agent_b: str, pnl_a: float, pnl_b: float, draw_tol: float = 10.0) -> None:
        """Update Elo ratings from a head-to-head match between agent_a and agent_b."""
        ea = self.ensure(agent_a)
        eb = self.ensure(agent_b)
        ea.matches += 1
        eb.matches += 1
        ea.total_pnl += pnl_a
        eb.total_pnl += pnl_b

        if abs(pnl_a - pnl_b) <= draw_tol:
            sa, sb = 0.5, 0.5
            ea.draws += 1
            eb.draws += 1
        elif pnl_a > pnl_b:
            sa, sb = 1.0, 0.0
            ea.wins += 1
            eb.losses += 1
        else:
            sa, sb = 0.0, 1.0
            ea.losses += 1
            eb.wins += 1

        exp_a = 1.0 / (1.0 + 10.0 ** ((eb.elo - ea.elo) / 400.0))
        exp_b = 1.0 - exp_a
        ea.elo += self.k_factor * (sa - exp_a)
        eb.elo += self.k_factor * (sb - exp_b)

    def standings(self) -> list[dict[str, object]]:
        """Return sorted leaderboard entries."""
        ranked = sorted(self.entries.values(), key=lambda e: (e.elo, e.mean_pnl), reverse=True)
        return [
            {
                "agent": e.agent,
                "elo": round(e.elo, 2),
                "wins": e.wins,
                "losses": e.losses,
                "draws": e.draws,
                "mean_pnl": round(e.mean_pnl, 2),
                "matches": e.matches,
            }
            for e in ranked
        ]
