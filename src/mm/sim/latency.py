"""Deterministic order/cancel latency queue with configurable delay and jitter."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(order=True, slots=True)
class DelayedMessage:
    """Message scheduled to arrive at the matching engine at arrival_ms."""

    arrival_ms: int
    seq: int
    payload: Any = field(compare=False)


class LatencyQueue:
    """Min-heap latency queue delivering messages after base_delay_ms + jitter."""

    def __init__(self, base_delay_ms: int = 2, jitter_ms: int = 1, seed: int = 0) -> None:
        self.base_delay_ms = max(0, base_delay_ms)
        self.jitter_ms = max(0, jitter_ms)
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self._heap: list[DelayedMessage] = []
        self._seq: int = 0

    def schedule(self, now_ms: int, payload: Any) -> int:
        """Schedule a payload to arrive after simulated latency. Returns arrival_ms."""
        jitter = int(self._rng.integers(0, self.jitter_ms + 1)) if self.jitter_ms > 0 else 0
        arrival_ms = now_ms + self.base_delay_ms + jitter
        self._seq += 1
        heapq.heappush(self._heap, DelayedMessage(arrival_ms, self._seq, payload))
        return arrival_ms

    def pop_ready(self, now_ms: int) -> list[Any]:
        """Pop and return all payloads with arrival_ms <= now_ms in deterministic order."""
        ready: list[Any] = []
        while self._heap and self._heap[0].arrival_ms <= now_ms:
            ready.append(heapq.heappop(self._heap).payload)
        return ready
