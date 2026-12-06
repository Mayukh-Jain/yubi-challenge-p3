"""Adversarial scenarios, degenerate book states, and edge-condition tests."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from agent import AdversarialMarketMaker, load_agent_config
from bench import run_episode
from exchange import (
    BookLevel,
    BookSnapshot,
    CancelAction,
    ExchangeConfig,
    Fill,
    MarketSimulator,
    OrderAction,
    OrderType,
    OwnOrder,
    OwnState,
    Side,
)
from flow import CompetingMarketMaker, load_scenarios_config

AGENT_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "agent.json"
SCENARIOS_PATH = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"


def _make_own(step: int, open_orders: tuple[OwnOrder, ...] = (), pos: int = 0) -> OwnState:
    return OwnState(
        owner_id="agent",
        step=step,
        cash=Decimal("100000.00"),
        position=pos,
        open_orders=open_orders,
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=(),
        mark_price_ticks=10000,
        equity=Decimal("100000.00"),
        peak_equity=Decimal("100000.00"),
        drawdown=Decimal("0.00"),
    )


def test_edge_empty_one_sided_wide_crossed_zero_liquidity_books() -> None:
    cfg = load_agent_config(AGENT_CFG_PATH)
    agent = AdversarialMarketMaker(cfg, lot_size=1)

    existing = (OwnOrder("ORD-1", "", Side.BUY, 9998, 2, 2, 0),)

    # 1. Empty book / zero liquidity -> cancels existing orders, emits no new orders.
    empty = BookSnapshot(1, 100, Decimal("0.01"), 1, (), (), None, 0, 1)
    acts_empty = agent.on_book_update(empty, _make_own(1, existing))
    assert [a.order_id for a in acts_empty if isinstance(a, CancelAction)] == ["ORD-1"]
    assert not any(isinstance(a, OrderAction) for a in acts_empty)

    # 2. One-sided bid-only book -> still safe, no crash, valid quotes if any.
    bid_only = BookSnapshot(2, 200, Decimal("0.01"), 1, (BookLevel(10000, 5, 1),), (), 10000, 1, 2)
    acts_bid = agent.on_book_update(bid_only, _make_own(2))
    for a in acts_bid:
        if isinstance(a, OrderAction):
            assert a.price_ticks > 0 and a.qty > 0

    # 3. One-sided ask-only book
    ask_only = BookSnapshot(3, 300, Decimal("0.01"), 1, (), (BookLevel(10010, 5, 1),), 10010, 1, 3)
    acts_ask = agent.on_book_update(ask_only, _make_own(3))
    for a in acts_ask:
        if isinstance(a, OrderAction):
            assert a.price_ticks > 0 and a.qty > 0

    # 4. Wide book (200-tick spread)
    wide = BookSnapshot(4, 400, Decimal("0.01"), 1, (BookLevel(9900, 5, 1),), (BookLevel(10100, 5, 1),), 10000, 1, 4)
    acts_wide = agent.on_book_update(wide, _make_own(4))
    bids = [a.price_ticks for a in acts_wide if isinstance(a, OrderAction) and a.side is Side.BUY]
    asks = [a.price_ticks for a in acts_wide if isinstance(a, OrderAction) and a.side is Side.SELL]
    if bids and asks:
        assert max(bids) < min(asks)

    # 5. Crossed book snapshot -> RiskGuard treats as invalid/stale and cancels all.
    crossed = BookSnapshot(5, 500, Decimal("0.01"), 1, (BookLevel(10005, 5, 1),), (BookLevel(10000, 5, 1),), 10000, 1, 5)
    acts_crossed = agent.on_book_update(crossed, _make_own(5, existing))
    assert [a.order_id for a in acts_crossed if isinstance(a, CancelAction)] == ["ORD-1"]
    assert not any(isinstance(a, OrderAction) for a in acts_crossed)


def test_edge_five_sigma_flash_jump_triggers_cooldown_and_stale_latency_cancels() -> None:
    cfg = load_agent_config(AGENT_CFG_PATH)
    risk_cfg = replace(cfg.risk, cooldown_steps=3, stale_data_max_age_ms=300)
    agent = AdversarialMarketMaker(replace(cfg, risk=risk_cfg), lot_size=1)

    open_orders = (OwnOrder("ORD-9", "", Side.BUY, 9998, 2, 2, 0),)

    # Establish baseline calm mid at 10000.
    s1 = BookSnapshot(1, 100, Decimal("0.01"), 1, (BookLevel(9999, 10, 1),), (BookLevel(10001, 10, 1),), 10000, 1, 1)
    agent.on_book_update(s1, _make_own(1))

    # Sudden +50 tick jump (> 5 sigma) -> triggers flash-move cooldown and cancels open orders.
    s2 = BookSnapshot(2, 200, Decimal("0.01"), 1, (BookLevel(10049, 10, 1),), (BookLevel(10051, 10, 1),), 10050, 5, 2)
    acts_jump = agent.on_book_update(s2, _make_own(2, open_orders))
    assert not any(isinstance(a, OrderAction) for a in acts_jump)
    assert [a.order_id for a in acts_jump if isinstance(a, CancelAction)] == ["ORD-9"]

    # Latency spike (> 300ms gap) triggers cancel-on-stale-data.
    s_spike = BookSnapshot(10, 1000, Decimal("0.01"), 1, (BookLevel(10049, 10, 1),), (BookLevel(10051, 10, 1),), 10050, 1, 10)
    acts_stale = agent.on_book_update(s_spike, _make_own(10, open_orders))
    assert agent.risk_status.stale_data is True
    assert not any(isinstance(a, OrderAction) for a in acts_stale)
    assert [a.order_id for a in acts_stale if isinstance(a, CancelAction)] == ["ORD-9"]


def test_edge_toxic_burst_raises_toxicity_and_widens_or_pulls_quotes() -> None:
    cfg = load_agent_config(AGENT_CFG_PATH)
    agent = AdversarialMarketMaker(cfg, lot_size=1)

    # Normal fill-free step to measure baseline half-spread.
    s0 = BookSnapshot(0, 100, Decimal("0.01"), 1, (BookLevel(9999, 10, 1),), (BookLevel(10001, 10, 1),), 10000, 1, 1)
    agent.on_book_update(s0, _make_own(0))
    base_spread = agent.strategy.last_target.half_spread_ticks if agent.strategy.last_target else 1.0

    # Simulate toxic sell fills followed by adverse upward price jump.
    toxic_fills = (
        Fill(1, 1, "ORD-1", "T-1", "agent", "toxic", Side.BUY, 10001, 5, Decimal("-0.05"), Decimal("0.10")),
        Fill(2, 1, "ORD-2", "T-2", "agent", "toxic", Side.BUY, 10001, 5, Decimal("-0.05"), Decimal("0.10")),
    )
    own_filled = OwnState(
        owner_id="agent",
        step=2,
        cash=Decimal("100000.00"),
        position=-10,
        open_orders=(),
        in_flight_buy_qty=0,
        in_flight_sell_qty=0,
        recent_fills=toxic_fills,
        mark_price_ticks=10006,
        equity=Decimal("99950.00"),
        peak_equity=Decimal("100000.00"),
        drawdown=Decimal("50.00"),
    )
    s2 = BookSnapshot(2, 200, Decimal("0.01"), 1, (BookLevel(10005, 10, 1),), (BookLevel(10007, 10, 1),), 10006, 10, 2)
    agent.on_book_update(s2, own_filled)
    s3 = BookSnapshot(3, 300, Decimal("0.01"), 1, (BookLevel(10007, 10, 1),), (BookLevel(10009, 10, 1),), 10008, 10, 3)
    agent.on_book_update(s3, _make_own(3, pos=-10))

    tox = agent.strategy.last_toxicity
    assert tox is not None
    assert tox.score > 0.3
    assert tox.ewma_markout_ticks < 0.0
    if agent.strategy.last_target and agent.strategy.last_target.half_spread_ticks > 0:
        assert agent.strategy.last_target.half_spread_ticks > base_spread


def test_edge_zero_or_negative_spread_config_and_max_inventory_one_side() -> None:
    cfg = load_agent_config(AGENT_CFG_PATH)
    zero_spread_q = replace(cfg.quoting, min_half_spread_ticks=0)
    tight_risk = replace(cfg.risk, max_inventory=5)
    agent = AdversarialMarketMaker(replace(cfg, quoting=zero_spread_q, risk=tight_risk), lot_size=1)

    snap = BookSnapshot(1, 100, Decimal("0.01"), 1, (BookLevel(10000, 10, 1),), (BookLevel(10000 + 1, 10, 1),), 10000, 1, 1)
    # Max long inventory = 5 -> agent must not submit any BUY orders.
    acts = agent.on_book_update(snap, _make_own(1, pos=5))
    buys = [a for a in acts if isinstance(a, OrderAction) and a.side is Side.BUY]
    sells = [a for a in acts if isinstance(a, OrderAction) and a.side is Side.SELL]
    assert buys == []
    assert len(sells) == 1


def test_edge_quote_sniping_under_latency_and_cancel_replace_storm() -> None:
    cfg = load_agent_config(AGENT_CFG_PATH)
    ex_cfg = ExchangeConfig(latency_steps=2, prevent_self_trade=True)
    sim = MarketSimulator(ex_cfg)
    agent = AdversarialMarketMaker(cfg, lot_size=1)

    # Rapid cancel/replace storm across 100 ticks of alternating book snapshots.
    for step in range(100):
        mid = 10000 + (3 if step % 2 == 0 else -3)
        sim.execute_immediate(
            "bg",
            [
                OrderAction(Side.BUY, mid - 2, 5, OrderType.LIMIT),
                OrderAction(Side.SELL, mid + 2, 5, OrderType.LIMIT),
            ],
        )
        snap = sim.get_snapshot()
        own = sim.get_own_state("agent", clear_recent_fills=True)
        actions = agent.on_book_update(snap, own)
        sim.submit_actions("agent", actions)

        # Sniper attempts to hit stale resting ask/bid during latency window.
        sim.step(
            exogenous_actions=[
                ("sniper", OrderAction(Side.BUY, mid + 1, 2, OrderType.LIMIT)),
                ("sniper", OrderAction(Side.SELL, mid - 1, 2, OrderType.LIMIT)),
            ]
        )
        assert abs(sim.accounts["agent"].position) <= cfg.risk.max_inventory


def test_head_to_head_against_competing_mm_and_toxic_flow() -> None:
    scenarios = load_scenarios_config(SCENARIOS_PATH)
    cfg = load_agent_config(AGENT_CFG_PATH)
    sc = scenarios["toxic_flow"]

    agent = AdversarialMarketMaker(cfg, lot_size=sc.exchange.lot_size)
    rival = CompetingMarketMaker(owner_id="rival_mm", half_spread_ticks=2, quote_size=3, max_inventory=24)
    metrics = run_episode(agent, "AdversarialMM", sc, seed=55, competing_mm=rival)
    assert metrics.num_updates == sc.horizon_steps
    assert metrics.max_abs_inventory <= cfg.risk.max_inventory


def test_edge_sparse_wide_book_does_not_explode_quotes() -> None:
    """Regression guard: wide/one-sided books must not trigger sigma^2 or AS-skew runaway."""
    cfg = load_agent_config(AGENT_CFG_PATH)
    agent = AdversarialMarketMaker(cfg, lot_size=1)

    for step in range(1, 30):
        # Alternate between normal tight book and extreme 1000-tick sparse wide book while holding short inventory.
        if step % 3 == 0:
            snap = BookSnapshot(step, step * 100, Decimal("0.01"), 1, (BookLevel(9500, 1, 1),), (BookLevel(10500, 1, 1),), 10000, 1, step)
        else:
            snap = BookSnapshot(step, step * 100, Decimal("0.01"), 1, (BookLevel(9999, 5, 1),), (BookLevel(10001, 5, 1),), 10000, 1, step)
        acts = agent.on_book_update(snap, _make_own(step, pos=-10))
        for a in acts:
            if isinstance(a, OrderAction):
                assert abs(a.price_ticks - 10000) <= cfg.risk.max_price_collar_ticks
                if a.side is Side.BUY:
                    assert a.price_ticks <= 10010

