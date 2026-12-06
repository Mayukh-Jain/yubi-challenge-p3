"""Performance, adverse-selection, and latency metric definitions and aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Single-episode evaluation metrics for one agent on one scenario and seed."""

    scenario: str
    agent_name: str
    seed: int
    final_pnl: float
    sharpe_like: float
    max_drawdown: float
    mean_abs_inventory: float
    max_abs_inventory: int
    total_fills: int
    maker_fills: int
    filled_qty: int
    quoted_qty: int
    fill_rate: float
    avg_markout_1: float
    avg_markout_5: float
    avg_markout_20: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    updates_per_sec: float
    num_updates: int


@dataclass(frozen=True, slots=True)
class AggregateMetric:
    """Mean, standard deviation, and 95% normal confidence interval."""

    mean: float
    std: float
    ci95_half: float

    @property
    def ci95_low(self) -> float:
        return self.mean - self.ci95_half

    @property
    def ci95_high(self) -> float:
        return self.mean + self.ci95_half


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    """Aggregated multi-seed metrics for one (scenario, agent_name) pair."""

    scenario: str
    agent_name: str
    num_seeds: int
    final_pnl: AggregateMetric
    sharpe_like: AggregateMetric
    max_drawdown: AggregateMetric
    mean_abs_inventory: AggregateMetric
    max_abs_inventory: AggregateMetric
    fill_rate: AggregateMetric
    avg_markout_5: AggregateMetric
    avg_markout_20: AggregateMetric
    latency_p50_us: AggregateMetric
    latency_p95_us: AggregateMetric
    latency_p99_us: AggregateMetric
    updates_per_sec: AggregateMetric


def _agg(values: Sequence[float]) -> AggregateMetric:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return AggregateMetric(0.0, 0.0, 0.0)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return AggregateMetric(mean=mean, std=std, ci95_half=ci)


def aggregate_metrics(runs: Sequence[RunMetrics]) -> ScenarioSummary:
    """Aggregate a homogeneous list of RunMetrics (same scenario & agent)."""
    if not runs:
        raise ValueError("Cannot aggregate empty RunMetrics list")
    scenario = runs[0].scenario
    agent_name = runs[0].agent_name
    return ScenarioSummary(
        scenario=scenario,
        agent_name=agent_name,
        num_seeds=len(runs),
        final_pnl=_agg([r.final_pnl for r in runs]),
        sharpe_like=_agg([r.sharpe_like for r in runs]),
        max_drawdown=_agg([r.max_drawdown for r in runs]),
        mean_abs_inventory=_agg([r.mean_abs_inventory for r in runs]),
        max_abs_inventory=_agg([float(r.max_abs_inventory) for r in runs]),
        fill_rate=_agg([r.fill_rate for r in runs]),
        avg_markout_5=_agg([r.avg_markout_5 for r in runs]),
        avg_markout_20=_agg([r.avg_markout_20 for r in runs]),
        latency_p50_us=_agg([r.latency_p50_us for r in runs]),
        latency_p95_us=_agg([r.latency_p95_us for r in runs]),
        latency_p99_us=_agg([r.latency_p99_us for r in runs]),
        updates_per_sec=_agg([r.updates_per_sec for r in runs]),
    )
