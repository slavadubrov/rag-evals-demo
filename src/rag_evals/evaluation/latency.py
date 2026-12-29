"""Measure stages with ``Tracer`` and summarise them as p50, p95 and p99."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Tracer:
    events: list[tuple[str, float]] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Record the milliseconds of this block, also if it raises an error."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.events.append((name, (time.perf_counter() - started) * 1000))


@dataclass
class StageStats:
    p50: float
    p95: float
    p99: float
    n: int


def _quantile(ordered: list[float], q: float) -> float:
    """Linear interpolation between the two nearest values."""
    rank = q * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


def quantiles(
    values: list[float], qs: tuple[float, float, float] = (0.5, 0.95, 0.99)
) -> StageStats:
    if not values:
        return StageStats(0.0, 0.0, 0.0, 0)
    ordered = sorted(values)
    p50, p95, p99 = (_quantile(ordered, q) for q in qs)
    return StageStats(p50, p95, p99, len(ordered))


def summarise(tracers: list[Tracer]) -> dict[str, StageStats]:
    stages: dict[str, list[float]] = defaultdict(list)
    for tracer in tracers:
        for name, ms in tracer.events:
            stages[name].append(ms)
    return {name: quantiles(ms) for name, ms in stages.items()}
