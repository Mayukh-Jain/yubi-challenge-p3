"""Tests for flow generators, baselines, adapter, and benchmark harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from adapter import LocalSimulatorAdapter, TournamentApiAdapter
from baselines import NaiveFixedSpreadMaker, SymmetricInventoryAgnosticMaker
from bench import aggregate_metrics, run_benchmark_suite, run_episode
from exchange import MarketSimulator
from flow import CompetingMarketMaker, load_scenarios_config

SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"


def test_load_scenarios_and_determinism() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    assert set(scenarios.keys()) == {"calm", "volatile", "toxic_flow", "regime_shift"}

    sc = scenarios["toxic_flow"]
    r1 = run_episode(NaiveFixedSpreadMaker(), "NaiveFixed", sc, seed=123)
    r2 = run_episode(NaiveFixedSpreadMaker(), "NaiveFixed", sc, seed=123)
    assert r1.final_pnl == r2.final_pnl
    assert r1.total_fills == r2.total_fills
    assert r1.avg_markout_5 == r2.avg_markout_5
    assert r1.max_abs_inventory == r2.max_abs_inventory


def test_toxic_flow_produces_negative_markout_for_naive_maker() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    sc = scenarios["toxic_flow"]
    runs = [run_episode(NaiveFixedSpreadMaker(half_spread_ticks=1), "NaiveFixed", sc, seed=s) for s in range(5)]
    summary = aggregate_metrics(runs)
    # In toxic_flow, naive tight quoting suffers adverse selection on average.
    assert summary.avg_markout_5.mean < 0.0


def test_baselines_and_competing_mm() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    sc = scenarios["calm"]
    rival = CompetingMarketMaker(owner_id="rival_mm")
    res = run_episode(
        SymmetricInventoryAgnosticMaker(),
        "SymmetricVol",
        sc,
        seed=42,
        competing_mm=rival,
    )
    assert res.num_updates == sc.horizon_steps
    assert res.updates_per_sec > 0.0
    assert res.latency_p99_us >= res.latency_p50_us >= 0.0


def test_tournament_stub_raises_and_adapter_works() -> None:
    stub = TournamentApiAdapter(endpoint="wss://example.invalid")
    with pytest.raises(NotImplementedError):
        stub.get_snapshot()
    with pytest.raises(NotImplementedError):
        stub.get_own_state()
    with pytest.raises(NotImplementedError):
        stub.submit_actions([])
    with pytest.raises(NotImplementedError):
        stub.poll_fills()

    sim = MarketSimulator()
    adapter = LocalSimulatorAdapter(sim, owner_id="mm")
    assert adapter.get_snapshot().step == 0
    assert adapter.poll_fills() == ()


def test_benchmark_suite_smoke() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    factories = {
        "NaiveFixed": lambda sc: NaiveFixedSpreadMaker(lot_size=sc.exchange.lot_size),
        "SymmetricVol": lambda sc: SymmetricInventoryAgnosticMaker(lot_size=sc.exchange.lot_size),
    }
    runs, summaries = run_benchmark_suite(
        scenarios=scenarios,
        factories=factories,
        seeds=[1, 2],
        scenario_names=["calm", "regime_shift"],
    )
    assert len(runs) == 8
    assert len(summaries) == 4
