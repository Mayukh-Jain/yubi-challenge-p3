"""Automated invariant tests for exchange, accounting, determinism, and RiskGuard."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path

import pytest

from agent import AdversarialMarketMaker, RiskGuard, load_agent_config
from bench import run_episode
from exchange import (
    Action,
    BookLevel,
    BookSnapshot,
    CancelAction,
    ExchangeConfig,
    MarketSimulator,
    OrderAction,
    OrderType,
    OwnOrder,
    OwnState,
    Side,
)
from flow import FlowOrchestrator, load_scenarios_config, seed_initial_book

AGENT_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "agent.json"
SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"


class _BuggyOversizedStrategy:
    """Deliberately buggy strategy emitting oversized, crossing, and invalid orders."""

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        mid = int(round(book_snapshot.mid_ticks or 10000.0))
        return [
            OrderAction(Side.BUY, mid + 5, 9999, OrderType.LIMIT),
            OrderAction(Side.SELL, mid - 5, 9999, OrderType.LIMIT),
            OrderAction(Side.BUY, -10, 5, OrderType.LIMIT),
            OrderAction(Side.BUY, 100.5, 5, OrderType.LIMIT),  # type: ignore[arg-type]
            OrderAction(Side.BUY, mid, True, OrderType.LIMIT),  # type: ignore[arg-type]
        ]


def test_invariant_zero_double_fills_and_exact_reconciliation() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    sc = scenarios["toxic_flow"]

    sim = MarketSimulator(sc.exchange)
    seed_initial_book(sim, sc.initial_mid_ticks, levels=5, qty_per_level=10)
    flow = FlowOrchestrator(sc, seed=77)
    agent = AdversarialMarketMaker(agent_cfg, lot_size=sc.exchange.lot_size)

    for _ in range(300):
        snap = sim.get_snapshot()
        own = sim.get_own_state("agent", clear_recent_fills=True)
        actions = agent.on_book_update(snap, own)
        sim.submit_actions("agent", actions)
        exo = flow.step_flow(sim)
        sim.step(exogenous_actions=exo)

    # Zero duplicate fill IDs and cumulative fills <= orig_qty.
    fill_ids = [f.fill_id for f in sim.all_fills]
    assert len(fill_ids) == len(set(fill_ids))

    filled_by_order: dict[str, int] = defaultdict(int)
    for f in sim.all_fills:
        filled_by_order[f.maker_order_id] += f.qty
        filled_by_order[f.taker_order_id] += f.qty
    for oid, qty_sum in filled_by_order.items():
        if oid in sim.book._orders:
            resting = sim.book._orders[oid]
            assert qty_sum + resting.remaining_qty == resting.orig_qty

    # Exact cash, position, and PnL = cash + position * mark reconciliation.
    acc = sim.accounts["agent"]
    replayed_cash = sc.exchange.initial_cash
    replayed_pos = 0
    seen_agent_fills: set[int] = set()
    for f in acc.fills:
        assert f.fill_id not in seen_agent_fills
        seen_agent_fills.add(f.fill_id)
        notional = Decimal(f.price_ticks) * sc.exchange.tick_size * Decimal(f.qty)
        if f.maker_owner_id == "agent":
            side = f.taker_side.opposite
            fee = f.maker_fee
        else:
            side = f.taker_side
            fee = f.taker_fee
        if side is Side.BUY:
            replayed_cash -= notional + fee
            replayed_pos += f.qty
        else:
            replayed_cash += notional - fee
            replayed_pos -= f.qty

    assert acc.cash == replayed_cash
    assert acc.position == replayed_pos
    mark_ticks = sim.current_mark_ticks()
    assert mark_ticks is not None
    mark_price = Decimal(mark_ticks) * sc.exchange.tick_size
    pnl = (acc.cash + Decimal(acc.position) * mark_price) - sc.exchange.initial_cash
    assert acc.equity_at(mark_ticks, sc.exchange.tick_size) - sc.exchange.initial_cash == pnl


def test_invariant_hard_inventory_limit_under_rapid_bursts() -> None:
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    tight_risk = replace(agent_cfg.risk, max_inventory=8, max_quote_size=4)
    tight_cfg = replace(agent_cfg, risk=tight_risk)

    ex_cfg = ExchangeConfig(latency_steps=1, prevent_self_trade=True)
    sim = MarketSimulator(ex_cfg)
    seed_initial_book(sim, 10000, levels=5, qty_per_level=20)
    agent = AdversarialMarketMaker(tight_cfg, lot_size=ex_cfg.lot_size)

    for step in range(80):
        snap = sim.get_snapshot()
        own = sim.get_own_state("agent", clear_recent_fills=True)
        actions = agent.on_book_update(snap, own)
        sim.submit_actions("agent", actions)

        # Rapid one-sided buy burst hitting all agent asks repeatedly, then sell burst.
        burst_side = Side.BUY if step < 40 else Side.SELL
        burst = [("burst_attacker", OrderAction(burst_side, 0, 10, OrderType.MARKET)) for _ in range(5)]
        # Re-seed background book lightly so market stays two-sided.
        burst.append(("bg", OrderAction(Side.BUY, 9995, 5, OrderType.LIMIT)))
        burst.append(("bg", OrderAction(Side.SELL, 10005, 5, OrderType.LIMIT)))
        sim.step(exogenous_actions=burst)

        pos = sim.accounts["agent"].position
        assert abs(pos) <= tight_risk.max_inventory


def test_invariant_risk_layer_always_wins_over_buggy_strategy() -> None:
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    risk_cfg = replace(agent_cfg.risk, max_inventory=6, max_quote_size=3, max_notional=Decimal("1000.00"))
    guard = RiskGuard(strategy=_BuggyOversizedStrategy(), config=risk_cfg, lot_size=2)

    ex_cfg = ExchangeConfig(tick_size=Decimal("0.01"), lot_size=2, latency_steps=0)
    sim = MarketSimulator(ex_cfg)
    seed_initial_book(sim, 10000, levels=3, qty_per_level=10)

    for _ in range(25):
        snap = sim.get_snapshot()
        own = sim.get_own_state("agent", clear_recent_fills=True)
        actions = guard.on_book_update(snap, own)

        # Verify all emitted orders are valid ints on tick/lot grid, within max_quote_size, and non-crossing.
        emitted_bids: list[int] = []
        emitted_asks: list[int] = []
        for a in actions:
            if isinstance(a, OrderAction):
                assert isinstance(a.price_ticks, int) and not isinstance(a.price_ticks, bool)
                assert isinstance(a.qty, int) and not isinstance(a.qty, bool)
                assert a.price_ticks > 0
                assert a.qty > 0 and a.qty <= risk_cfg.max_quote_size
                assert a.qty % 2 == 0
                if a.side is Side.BUY:
                    emitted_bids.append(a.price_ticks)
                else:
                    emitted_asks.append(a.price_ticks)

        if emitted_bids and emitted_asks:
            assert max(emitted_bids) < min(emitted_asks)

        sim.submit_actions("agent", actions)
        sim.step(
            exogenous_actions=[
                ("taker", OrderAction(Side.BUY, 0, 2, OrderType.MARKET)),
                ("taker", OrderAction(Side.SELL, 0, 2, OrderType.MARKET)),
            ]
        )
        assert abs(sim.accounts["agent"].position) <= risk_cfg.max_inventory


def test_risk_guard_allows_risk_reducing_order_at_max_notional() -> None:
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    # At price 10000 * 0.01 = $100/unit, max_notional $1000 allows 10 units.
    risk_cfg = replace(agent_cfg.risk, max_inventory=50, max_quote_size=10, max_notional=Decimal("1000.00"))

    class _BothSidesStrategy:
        def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
            return [
                OrderAction(Side.BUY, 9998, 5, OrderType.LIMIT),
                OrderAction(Side.SELL, 10002, 5, OrderType.LIMIT),
            ]

    guard = RiskGuard(strategy=_BothSidesStrategy(), config=risk_cfg, lot_size=1)
    snap = BookSnapshot(
        step=1,
        timestamp_ms=100,
        tick_size=Decimal("0.01"),
        lot_size=1,
        bids=(BookLevel(9999, 10, 1),),
        asks=(BookLevel(10001, 10, 1),),
        last_trade_price_ticks=10000,
        last_trade_qty=1,
        sequence=1,
    )
    own = OwnState(
        owner_id="agent",
        step=1,
        cash=Decimal("100000.00"),
        position=10,  # Already at $1000 max_notional!
        open_orders=(),
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=(),
        mark_price_ticks=10000,
        equity=Decimal("101000.00"),
        peak_equity=Decimal("101000.00"),
        drawdown=Decimal("0.00"),
    )
    actions = guard.on_book_update(snap, own)
    orders = [a for a in actions if isinstance(a, OrderAction)]
    # BUY must be blocked, SELL (risk-reducing) must be allowed!
    assert len(orders) == 1
    assert orders[0].side is Side.SELL
    assert orders[0].qty == 5


def test_invariant_kill_switch_cancels_all_and_halts_permanently() -> None:
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    risk_cfg = replace(agent_cfg.risk, max_drawdown=Decimal("25.00"))
    guard = RiskGuard(strategy=_BuggyOversizedStrategy(), config=risk_cfg, lot_size=1)

    snap = BookSnapshot(
        step=1,
        timestamp_ms=100,
        tick_size=Decimal("0.01"),
        lot_size=1,
        bids=(BookLevel(9999, 10, 1),),
        asks=(BookLevel(10001, 10, 1),),
        last_trade_price_ticks=10000,
        last_trade_qty=1,
        sequence=1,
    )
    open_orders = (
        OwnOrder("ORD-1", "", Side.BUY, 9998, 2, 2, 0),
        OwnOrder("ORD-2", "", Side.SELL, 10002, 2, 2, 0),
    )
    # Drawdown >= max_drawdown triggers kill switch.
    own_breach = OwnState(
        owner_id="agent",
        step=1,
        cash=Decimal("99970.00"),
        position=0,
        open_orders=open_orders,
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=(),
        mark_price_ticks=10000,
        equity=Decimal("99970.00"),
        peak_equity=Decimal("100000.00"),
        drawdown=Decimal("30.00"),
    )
    acts1 = guard.on_book_update(snap, own_breach)
    assert guard.killed is True
    assert all(isinstance(a, CancelAction) for a in acts1)
    assert {a.order_id for a in acts1 if isinstance(a, CancelAction)} == {"ORD-1", "ORD-2"}

    # Even if drawdown recovers on a later snapshot, kill switch remains latched.
    snap2 = replace(snap, step=2, timestamp_ms=200)
    own_recovered = replace(own_breach, step=2, open_orders=(), drawdown=Decimal("0.00"))
    acts2 = guard.on_book_update(snap2, own_recovered)
    assert guard.killed is True
    assert acts2 == []


def test_invariant_risk_layer_price_collar() -> None:
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    risk_cfg = replace(agent_cfg.risk, max_price_collar_ticks=50)

    class _FatFingerStrategy:
        def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
            return [
                OrderAction(Side.BUY, 50000, 2, OrderType.LIMIT),
                OrderAction(Side.SELL, 10002, 2, OrderType.LIMIT),
            ]

    guard = RiskGuard(strategy=_FatFingerStrategy(), config=risk_cfg, lot_size=1)
    snap = BookSnapshot(
        step=1,
        timestamp_ms=100,
        tick_size=Decimal("0.01"),
        lot_size=1,
        bids=(BookLevel(9999, 10, 1),),
        asks=(BookLevel(10001, 10, 1),),
        last_trade_price_ticks=10000,
        last_trade_qty=1,
        sequence=1,
    )
    own = OwnState(
        owner_id="agent",
        step=1,
        cash=Decimal("100000.00"),
        position=0,
        open_orders=(),
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=(),
        mark_price_ticks=10000,
        equity=Decimal("100000.00"),
        peak_equity=Decimal("100000.00"),
        drawdown=Decimal("0.00"),
    )
    acts = guard.on_book_update(snap, own)
    orders = [a for a in acts if isinstance(a, OrderAction)]
    assert len(orders) == 1
    assert orders[0].side is Side.SELL and orders[0].price_ticks == 10002


def test_toxicity_does_not_recount_stale_trade_on_book_sequence_change() -> None:
    from agent import ToxicityDetector

    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    detector = ToxicityDetector(agent_cfg.toxicity)
    own = OwnState(
        owner_id="agent",
        step=1,
        cash=Decimal("100000.00"),
        position=0,
        open_orders=(),
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=(),
        mark_price_ticks=10000,
        equity=Decimal("100000.00"),
        peak_equity=Decimal("100000.00"),
        drawdown=Decimal("0.00"),
    )
    # One trade occurs (last_trade_id=1), then 30 book updates occur where sequence changes
    # (limit/cancel activity) without any new trade (last_trade_id stays 1).
    for seq in range(1, 31):
        snap = BookSnapshot(
            step=seq,
            timestamp_ms=seq * 100,
            tick_size=Decimal("0.01"),
            lot_size=1,
            bids=(BookLevel(9999, 10, 1),),
            asks=(BookLevel(10001, 10, 1),),
            last_trade_price_ticks=10001,
            last_trade_qty=5,
            sequence=seq,
            last_trade_id=1,
        )
        reading = detector.update(snap, replace(own, step=seq), sigma_ticks=0.5)
    assert reading.vpin_score == 0.0




def test_invariant_determinism_byte_identical_across_runs() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    agent_cfg = load_agent_config(AGENT_CFG_PATH)
    sc = scenarios["regime_shift"]

    r1 = run_episode(AdversarialMarketMaker(agent_cfg), "AdversarialMM", sc, seed=2026)
    r2 = run_episode(AdversarialMarketMaker(agent_cfg), "AdversarialMM", sc, seed=2026)

    # Compare serialized fields excluding wall-clock perf_counter latency measurements.
    d1 = {
        "final_pnl": r1.final_pnl,
        "sharpe_like": r1.sharpe_like,
        "max_drawdown": r1.max_drawdown,
        "mean_abs_inventory": r1.mean_abs_inventory,
        "max_abs_inventory": r1.max_abs_inventory,
        "total_fills": r1.total_fills,
        "maker_fills": r1.maker_fills,
        "filled_qty": r1.filled_qty,
        "quoted_qty": r1.quoted_qty,
        "fill_rate": r1.fill_rate,
        "avg_markout_1": r1.avg_markout_1,
        "avg_markout_5": r1.avg_markout_5,
        "avg_markout_20": r1.avg_markout_20,
    }
    d2 = {
        "final_pnl": r2.final_pnl,
        "sharpe_like": r2.sharpe_like,
        "max_drawdown": r2.max_drawdown,
        "mean_abs_inventory": r2.mean_abs_inventory,
        "max_abs_inventory": r2.max_abs_inventory,
        "total_fills": r2.total_fills,
        "maker_fills": r2.maker_fills,
        "filled_qty": r2.filled_qty,
        "quoted_qty": r2.quoted_qty,
        "fill_rate": r2.fill_rate,
        "avg_markout_1": r2.avg_markout_1,
        "avg_markout_5": r2.avg_markout_5,
        "avg_markout_20": r2.avg_markout_20,
    }
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)
