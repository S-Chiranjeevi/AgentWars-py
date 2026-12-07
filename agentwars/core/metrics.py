"""Small, dependency-free search telemetry shared by AgentWars agents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    """Summary of one decision; counters are zero when an engine did no search."""

    engine: str
    nodes: int = 0
    completed_depth: int = 0
    iterations: int = 0
    elapsed_seconds: float = 0.0

    @property
    def nodes_per_second(self) -> float:
        return self.nodes / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    @property
    def iterations_per_second(self) -> float:
        return self.iterations / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0
