"""Post-trade markout curve (+1, +5, +20 trade events) from event log."""

from __future__ import annotations

from typing import Any


def compute_markout_curve(event_log: list[dict[str, Any]], owner_id: str) -> dict[str, float]:
    """Compute mean signed markout in ticks at +1, +5, +20 trades for owner_id."""
    trades = [ev for ev in event_log if ev.get("k") == "tr"]
    if not trades:
        return {"mo_1": 0.0, "mo_5": 0.0, "mo_20": 0.0}

    horizons = (1, 5, 20)
    sums = {h: 0.0 for h in horizons}
    counts = {h: 0 for h in horizons}

    for idx, tr in enumerate(trades):
        px = int(tr["px"])
        side_sign = 0
        if tr.get("m") == owner_id:
            # Maker sold if aggressor bought, bought if aggressor sold
            side_sign = -1 if tr["side"] == "BUY" else 1
        elif tr.get("tk") == owner_id:
            side_sign = 1 if tr["side"] == "BUY" else -1
        else:
            continue

        for h in horizons:
            if idx + h < len(trades):
                fut_px = int(trades[idx + h]["px"])
                sums[h] += side_sign * (fut_px - px)
                counts[h] += 1

    return {
        f"mo_{h}": round(sums[h] / counts[h], 3) if counts[h] > 0 else 0.0
        for h in horizons
    }
