"""Avellaneda-Stoikov stationary quoting formulas and micro-price."""

from __future__ import annotations

import math


def micro_price(best_bid: int, best_ask: int, bid_qty: int, ask_qty: int) -> float:
    """Compute volume-weighted micro-price; falls back to mid if total qty <= 0."""
    denom = bid_qty + ask_qty
    if denom <= 0:
        return 0.5 * (best_bid + best_ask)
    return (best_bid * ask_qty + best_ask * bid_qty) / denom


def reservation_price(micro: float, inventory: int, gamma: float, sigma2: float, tau: float) -> float:
    """Compute Avellaneda-Stoikov reservation price r = s - q * gamma * sigma^2 * tau."""
    return micro - inventory * gamma * sigma2 * tau


def optimal_half_spread(gamma: float, sigma2: float, tau: float, k: float) -> float:
    """Compute AS optimal half-spread: 0.5 * (gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/k))."""
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if k <= 0.0:
        raise ValueError("k must be positive")
    return 0.5 * (gamma * sigma2 * tau + (2.0 / gamma) * math.log(1.0 + gamma / k))


def clamp_quotes(
    raw_bid: float,
    raw_ask: float,
    best_bid: int | None,
    best_ask: int | None,
    allow_cross_bid: bool = False,
    allow_cross_ask: bool = False,
) -> tuple[int, int]:
    """Round raw bid/ask to integer ticks, ensuring 1 <= bid < ask and non-crossing unless unwinding."""
    bid = max(1, int(math.floor(raw_bid)))
    ask = max(2, int(math.ceil(raw_ask)))

    if not allow_cross_bid and best_ask is not None and bid >= best_ask:
        bid = max(1, best_ask - 1)
    if not allow_cross_ask and best_bid is not None and ask <= best_bid:
        ask = best_bid + 1

    if bid >= ask:
        ask = bid + 1
    return bid, ask
