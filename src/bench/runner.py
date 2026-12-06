"""Deterministic benchmark runner across scenarios, seeds, and market-making agents."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Callable, Optional, Sequence

import numpy as np

from adapter.base import AgentProtocol
from adapter.local_sim import LocalSimulatorAdapter
from baselines.fixed_spread import NaiveFixedSpreadMaker
from baselines.symmetric_maker import SymmetricInventoryAgnosticMaker
from bench.metrics import RunMetrics, ScenarioSummary, aggregate_metrics
from exchange.simulator import MarketSimulator
from exchange.types import OrderAction, OrderType, Side
from flow.generators import CompetingMarketMaker, FlowOrchestrator, seed_initial_book
from flow.regime import ScenarioConfig, load_scenarios_config

AgentFactory = Callable[[ScenarioConfig], AgentProtocol]


def capture_environment() -> dict[str, object]:
    """Capture hardware and software environment metadata for reproducible reporting."""
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
    }


def _compute_markout(
    fills: Sequence[object],
    owner_id: str,
    mid_series: Sequence[Optional[int]],
    horizon: int,
) -> float:
    markouts: list[float] = []
    n = len(mid_series)
    for f in fills:
        step = f.step  # type: ignore[attr-defined]
        target = step + horizon
        if target >= n:
            continue
        future_mid = mid_series[target]
        if future_mid is None:
            continue
        is_buy = (
            (f.taker_owner_id == owner_id and f.taker_side is Side.BUY)  # type: ignore[attr-defined]
            or (f.maker_owner_id == owner_id and f.taker_side is Side.SELL)  # type: ignore[attr-defined]
        )
        direction = 1.0 if is_buy else -1.0
        markouts.append(direction * (float(future_mid) - float(f.price_ticks)))  # type: ignore[attr-defined]
    if not markouts:
        return 0.0
    return float(sum(markouts) / len(markouts))


def run_episode(
    agent: AgentProtocol,
    agent_name: str,
    scenario: ScenarioConfig,
    seed: int,
    competing_mm: Optional[CompetingMarketMaker] = None,
) -> RunMetrics:
    """Execute one deterministic episode for an agent on a scenario and seed."""
    sim = MarketSimulator(scenario.exchange)
    seed_initial_book(sim, scenario.initial_mid_ticks, levels=5, qty_per_level=10)
    flow = FlowOrchestrator(scenario, seed=seed)
    adapter = LocalSimulatorAdapter(sim, owner_id="agent")

    mid_series: list[Optional[int]] = []
    equities: list[float] = [float(scenario.exchange.initial_cash)]
    abs_inventories: list[int] = []
    latencies_ns: list[int] = []
    quoted_qty = 0

    for _ in range(scenario.horizon_steps):
        snap = adapter.get_snapshot()
        own = adapter.get_own_state()

        t0 = time.perf_counter_ns()
        actions = agent.on_book_update(snap, own)
        t1 = time.perf_counter_ns()
        latencies_ns.append(t1 - t0)

        for act in actions:
            if isinstance(act, OrderAction) and act.order_type is OrderType.LIMIT:
                quoted_qty += act.qty

        adapter.submit_actions(actions)

        if competing_mm is not None:
            rival_own = sim.get_own_state(competing_mm.owner_id, clear_recent_fills=True)
            rival_actions = competing_mm.on_book_update(snap, rival_own)
            sim.submit_actions(competing_mm.owner_id, rival_actions)

        exo = flow.step_flow(sim)
        sim.step(exogenous_actions=exo)

        mark = sim.current_mark_ticks()
        mid_series.append(mark)
        acc = sim.accounts["agent"]
        equities.append(float(acc.equity_at(mark, scenario.exchange.tick_size)))
        abs_inventories.append(abs(acc.position))

    acc = sim.accounts["agent"]
    final_pnl = equities[-1] - float(scenario.exchange.initial_cash)
    eq_arr = np.asarray(equities, dtype=np.float64)
    diffs = np.diff(eq_arr)
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    sharpe_like = (
        (float(np.mean(diffs)) / std_diff) * math.sqrt(scenario.horizon_steps)
        if std_diff > 1e-12
        else 0.0
    )

    maker_fills = sum(1 for f in acc.fills if f.maker_owner_id == "agent")
    filled_qty = sum(f.qty for f in acc.fills)
    fill_rate = float(filled_qty) / float(max(1, quoted_qty))

    lat_us = np.asarray(latencies_ns, dtype=np.float64) / 1000.0
    total_time_s = float(np.sum(latencies_ns)) / 1e9
    ups = float(len(latencies_ns)) / total_time_s if total_time_s > 0 else 0.0

    return RunMetrics(
        scenario=scenario.name,
        agent_name=agent_name,
        seed=seed,
        final_pnl=final_pnl,
        sharpe_like=sharpe_like,
        max_drawdown=float(acc.max_drawdown),
        mean_abs_inventory=float(np.mean(abs_inventories)) if abs_inventories else 0.0,
        max_abs_inventory=max(abs_inventories) if abs_inventories else 0,
        total_fills=len(acc.fills),
        maker_fills=maker_fills,
        filled_qty=filled_qty,
        quoted_qty=quoted_qty,
        fill_rate=fill_rate,
        avg_markout_1=_compute_markout(acc.fills, "agent", mid_series, 1),
        avg_markout_5=_compute_markout(acc.fills, "agent", mid_series, 5),
        avg_markout_20=_compute_markout(acc.fills, "agent", mid_series, 20),
        latency_p50_us=float(np.percentile(lat_us, 50)) if len(lat_us) else 0.0,
        latency_p95_us=float(np.percentile(lat_us, 95)) if len(lat_us) else 0.0,
        latency_p99_us=float(np.percentile(lat_us, 99)) if len(lat_us) else 0.0,
        updates_per_sec=ups,
        num_updates=len(latencies_ns),
    )


def default_agent_factories(agent_config_path: Optional[Path] = None) -> dict[str, AgentFactory]:
    """Return baseline factories plus AdversarialMarketMaker if available."""
    factories: dict[str, AgentFactory] = {
        "NaiveFixed": lambda sc: NaiveFixedSpreadMaker(
            half_spread_ticks=2,
            quote_size=3,
            lot_size=sc.exchange.lot_size,
        ),
        "SymmetricVol": lambda sc: SymmetricInventoryAgnosticMaker(
            min_half_spread_ticks=1,
            vol_alpha=0.10,
            vol_spread_mult=2.0,
            quote_size=3,
            lot_size=sc.exchange.lot_size,
        ),
    }
    try:
        from agent import AdversarialMarketMaker, load_agent_config

        cfg_path = agent_config_path or Path("configs/agent.json")
        if cfg_path.exists():
            agent_cfg = load_agent_config(cfg_path)
            factories["AdversarialMM"] = lambda sc: AdversarialMarketMaker(
                config=agent_cfg,
                lot_size=sc.exchange.lot_size,
            )
    except ImportError:
        pass
    return factories


def run_benchmark_suite(
    scenarios: dict[str, ScenarioConfig],
    factories: dict[str, AgentFactory],
    seeds: Sequence[int],
    scenario_names: Optional[Sequence[str]] = None,
) -> tuple[list[RunMetrics], list[ScenarioSummary]]:
    """Run all requested scenarios across seeds and agents."""
    target_scenarios = list(scenario_names) if scenario_names is not None else list(scenarios.keys())
    all_runs: list[RunMetrics] = []
    summaries: list[ScenarioSummary] = []

    for sname in target_scenarios:
        sc = scenarios[sname]
        for aname, factory in factories.items():
            runs = [run_episode(factory(sc), aname, sc, seed) for seed in seeds]
            all_runs.extend(runs)
            summaries.append(aggregate_metrics(runs))
    return all_runs, summaries


def format_summaries_table(summaries: Sequence[ScenarioSummary]) -> str:
    """Format ScenarioSummary rows into a readable CLI/Markdown table."""
    header = (
        "| Scenario | Agent | PnL (mean±std [95% CI]) | Sharpe | MaxDD | "
        "Mean|q| | Max|q| | FillRate | Markout5 | p50/p95/p99 (us) | Upd/s |"
    )
    sep = "|" + "---|" * 11
    lines = [header, sep]
    for s in summaries:
        pnl_str = f"{s.final_pnl.mean:.2f}±{s.final_pnl.std:.2f} [{s.final_pnl.ci95_low:.2f},{s.final_pnl.ci95_high:.2f}]"
        lat_str = f"{s.latency_p50_us.mean:.1f}/{s.latency_p95_us.mean:.1f}/{s.latency_p99_us.mean:.1f}"
        lines.append(
            f"| {s.scenario} | {s.agent_name} | {pnl_str} | "
            f"{s.sharpe_like.mean:.2f} | {s.max_drawdown.mean:.2f} | "
            f"{s.mean_abs_inventory.mean:.2f} | {s.max_abs_inventory.mean:.1f} | "
            f"{s.fill_rate.mean:.3f} | {s.avg_markout_5.mean:.3f} | "
            f"{lat_str} | {s.updates_per_sec.mean:.0f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run adversarial market-making benchmarks.")
    parser.add_argument("--scenarios-config", type=Path, default=Path("configs/scenarios.json"))
    parser.add_argument("--agent-config", type=Path, default=Path("configs/agent.json"))
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=100)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    scenarios = load_scenarios_config(args.scenarios_config)
    factories = default_agent_factories(args.agent_config)
    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))

    env = capture_environment()
    _, summaries = run_benchmark_suite(
        scenarios=scenarios,
        factories=factories,
        seeds=seeds,
        scenario_names=args.scenarios,
    )

    print("Environment:", json.dumps(env))
    print(f"Seeds: {seeds[0]}..{seeds[-1]} (N={len(seeds)})")
    print()
    print(format_summaries_table(summaries))

    if args.json_out is not None:
        payload = {
            "environment": env,
            "seeds": seeds,
            "summaries": [
                {
                    "scenario": s.scenario,
                    "agent_name": s.agent_name,
                    "num_seeds": s.num_seeds,
                    "final_pnl": {
                        "mean": s.final_pnl.mean,
                        "std": s.final_pnl.std,
                        "ci95_half": s.final_pnl.ci95_half,
                    },
                    "sharpe_like": {"mean": s.sharpe_like.mean, "std": s.sharpe_like.std},
                    "max_drawdown": {"mean": s.max_drawdown.mean, "std": s.max_drawdown.std},
                    "mean_abs_inventory": {"mean": s.mean_abs_inventory.mean, "std": s.mean_abs_inventory.std},
                    "max_abs_inventory": {"mean": s.max_abs_inventory.mean, "std": s.max_abs_inventory.std},
                    "fill_rate": {"mean": s.fill_rate.mean, "std": s.fill_rate.std},
                    "avg_markout_5": {"mean": s.avg_markout_5.mean, "std": s.avg_markout_5.std},
                    "avg_markout_20": {"mean": s.avg_markout_20.mean, "std": s.avg_markout_20.std},
                    "latency_p50_us": s.latency_p50_us.mean,
                    "latency_p95_us": s.latency_p95_us.mean,
                    "latency_p99_us": s.latency_p99_us.mean,
                    "updates_per_sec": s.updates_per_sec.mean,
                }
                for s in summaries
            ],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
