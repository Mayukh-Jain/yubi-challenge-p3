"""Unit and seeded property-based tests for LimitOrderBook and MarketSimulator."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import random

import pytest

from exchange import (
    CancelAction,
    ExchangeConfig,
    LimitOrderBook,
    MarketSimulator,
    OrderAction,
    OrderType,
    Side,
)


def test_price_time_priority_fifo() -> None:
    book = LimitOrderBook(tick_size=Decimal("0.01"), lot_size=1)
    r1 = book.submit_order("m1", OrderAction(Side.SELL, 101, 5), step=1)
    r2 = book.submit_order("m2", OrderAction(Side.SELL, 101, 5), step=2)
    r3 = book.submit_order("m3", OrderAction(Side.SELL, 100, 3), step=3)
    assert r1.accepted and r2.accepted and r3.accepted

    # Incoming buy of 10 at 101 should sweep 100 first (3), then m1 at 101 (5), then m2 partial (2).
    taker = book.submit_order("t1", OrderAction(Side.BUY, 101, 10), step=4)
    assert len(taker.fills) == 3
    assert [(f.maker_owner_id, f.price_ticks, f.qty) for f in taker.fills] == [
        ("m3", 100, 3),
        ("m1", 101, 5),
        ("m2", 101, 2),
    ]
    assert taker.resting_qty == 0
    assert book.best_ask == 101
    snap = book.snapshot(step=4, timestamp_ms=400)
    assert snap.asks[0].qty == 3
    assert snap.asks[0].order_count == 1


def test_cancel_head_middle_tail_and_ownership() -> None:
    book = LimitOrderBook()
    o1 = book.submit_order("a", OrderAction(Side.BUY, 100, 2), step=1).order_id
    o2 = book.submit_order("b", OrderAction(Side.BUY, 100, 4), step=2).order_id
    o3 = book.submit_order("c", OrderAction(Side.BUY, 100, 6), step=3).order_id
    assert o1 and o2 and o3

    # Wrong owner cannot cancel.
    assert book.cancel_order(o2, owner_id="a") is False
    # Cancel middle.
    assert book.cancel_order(o2, owner_id="b") is True
    # Double cancel returns False.
    assert book.cancel_order(o2, owner_id="b") is False

    snap = book.snapshot(step=3, timestamp_ms=300)
    assert snap.bids[0].qty == 8
    assert snap.bids[0].order_count == 2

    # Sell 5 at 100 should hit o1 (2) then o3 (3), never hitting cancelled o2.
    res = book.submit_order("taker", OrderAction(Side.SELL, 100, 5), step=4)
    assert [(f.maker_order_id, f.qty) for f in res.fills] == [(o1, 2), (o3, 3)]
    assert book.cancel_order(o3, owner_id="c") is True
    assert book.best_bid is None


def test_validation_tick_lot_and_post_only() -> None:
    book = LimitOrderBook(tick_size=Decimal("0.05"), lot_size=10)
    book.submit_order("m", OrderAction(Side.SELL, 200, 10), step=0)

    # Off-lot qty
    assert book.submit_order("t", OrderAction(Side.BUY, 199, 15), step=1).reject_reason == "invalid_lot_size"
    # Non-positive qty / price
    assert book.submit_order("t", OrderAction(Side.BUY, 199, 0), step=1).reject_reason == "non_positive_qty"
    assert book.submit_order("t", OrderAction(Side.BUY, 0, 10), step=1).reject_reason == "non_positive_price"
    # Float price rejected (no float equality)
    bad_price = OrderAction(Side.BUY, 199.5, 10)  # type: ignore[arg-type]
    assert book.submit_order("t", bad_price, step=1).reject_reason == "invalid_price_type"
    # Post-only crossing rejected
    po = OrderAction(Side.BUY, 200, 10, post_only=True)
    assert book.submit_order("t", po, step=1).reject_reason == "post_only_would_cross"
    # Post-only non-crossing accepted
    po_ok = OrderAction(Side.BUY, 199, 10, post_only=True)
    res = book.submit_order("t", po_ok, step=1)
    assert res.accepted and res.resting_qty == 10


def test_self_trade_prevention() -> None:
    book = LimitOrderBook(prevent_self_trade=True)
    r_ask = book.submit_order("mm", OrderAction(Side.SELL, 105, 5), step=0)
    r_bid = book.submit_order("mm", OrderAction(Side.BUY, 105, 5), step=1)
    assert r_bid.fills == ()
    assert r_bid.resting_qty == 0
    assert r_bid.reject_reason == "self_trade_prevented"
    # Resting ask remains untouched.
    assert book.get_orders_for_owner("mm")[0].order_id == r_ask.order_id


def test_fees_rebates_and_exact_reconciliation() -> None:
    cfg = ExchangeConfig(
        tick_size=Decimal("0.01"),
        lot_size=1,
        initial_cash=Decimal("10000.00"),
        maker_fee_bps=Decimal("-1.0"),  # 1 bps rebate
        taker_fee_bps=Decimal("2.0"),    # 2 bps fee
        latency_steps=0,
    )
    sim = MarketSimulator(cfg)
    sim.submit_actions("mm", [OrderAction(Side.SELL, 10000, 10)])
    sim.step(exogenous_actions=[("taker", OrderAction(Side.BUY, 10000, 4))])

    mm_state = sim.get_own_state("mm")
    taker_state = sim.get_own_state("taker")

    # Notional = 10000 * 0.01 * 4 = 400.00
    # Maker rebate = 400.00 * (-1 / 10000) = -0.04 (cash increases by 400.04)
    # Taker fee = 400.00 * (2 / 10000) = 0.08 (cash decreases by 400.08)
    assert mm_state.position == -4
    assert mm_state.cash == Decimal("10400.04")
    assert taker_state.position == 4
    assert taker_state.cash == Decimal("9599.92")
    # Net cash across both minus fees paid = initial total cash (20000) - (0.08 - 0.04) = 19999.96
    assert mm_state.cash + taker_state.cash == Decimal("19999.96")


def test_latency_delay_and_in_flight_tracking() -> None:
    cfg = ExchangeConfig(latency_steps=2)
    sim = MarketSimulator(cfg)

    sim.submit_actions("mm", [OrderAction(Side.BUY, 100, 5)])
    # Step 0: order is in flight (arrives at step 2)
    own0 = sim.get_own_state("mm")
    assert own0.in_flight_buy_qty == 5
    assert len(own0.open_orders) == 0

    sim.step()  # step 0 executes; now step_index == 1
    assert sim.book.best_bid is None
    assert sim.get_own_state("mm").in_flight_buy_qty == 5

    sim.step()  # step 1 executes; now step_index == 2
    assert sim.book.best_bid is None
    assert sim.get_own_state("mm").in_flight_buy_qty == 5

    sim.step()  # step 2 executes: delayed order delivers!
    own3 = sim.get_own_state("mm")
    assert own3.in_flight_buy_qty == 0
    assert len(own3.open_orders) == 1
    assert sim.book.best_bid == 100


@pytest.mark.parametrize("seed", [7, 42, 999])
def test_randomized_book_property_invariants(seed: int) -> None:
    """Property-style test over 500 random operations checking book & ledger invariants."""
    rng = random.Random(seed)
    cfg = ExchangeConfig(
        tick_size=Decimal("0.05"),
        lot_size=2,
        initial_cash=Decimal("50000.00"),
        maker_fee_bps=Decimal("-0.5"),
        taker_fee_bps=Decimal("1.5"),
        latency_steps=1,
        prevent_self_trade=True,
    )
    sim = MarketSimulator(cfg)
    traders = ["t0", "t1", "t2", "t3"]

    for step in range(500):
        exogenous: list[tuple[str, OrderAction | CancelAction]] = []
        for _ in range(4):
            owner = rng.choice(traders)
            own_orders = sim.book.get_orders_for_owner(owner)
            if own_orders and rng.random() < 0.25:
                target = rng.choice(own_orders)
                exogenous.append((owner, CancelAction(order_id=target.order_id)))
                continue

            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            otype = OrderType.MARKET if rng.random() < 0.15 else OrderType.LIMIT
            price = rng.randint(990, 1010)
            qty = rng.randint(1, 5) * cfg.lot_size
            action = OrderAction(side=side, price_ticks=price, qty=qty, order_type=otype)
            if owner == "t0":
                sim.submit_actions(owner, [action])
            else:
                exogenous.append((owner, action))

        sim.step(exogenous_actions=exogenous)

        # Invariant 1: book is never crossed.
        if sim.book.best_bid is not None and sim.book.best_ask is not None:
            assert sim.book.best_bid < sim.book.best_ask

        # Invariant 2: internal level totals equal sum of active queue quantities.
        for price, lvl in sim.book._bids.items():
            active = [o for o in lvl.queue if o.remaining_qty > 0]
            assert lvl.total_qty == sum(o.remaining_qty for o in active)
            assert lvl.active_count == len(active)
            assert lvl.total_qty > 0
            assert price == lvl.price_ticks
        for price, lvl in sim.book._asks.items():
            active = [o for o in lvl.queue if o.remaining_qty > 0]
            assert lvl.total_qty == sum(o.remaining_qty for o in active)
            assert lvl.active_count == len(active)
            assert lvl.total_qty > 0
            assert price == lvl.price_ticks

    # Invariant 3: zero double-fills, unique fill IDs, cumulative fill <= order orig_qty.
    fill_ids = [f.fill_id for f in sim.all_fills]
    assert len(fill_ids) == len(set(fill_ids))

    filled_by_order: dict[str, int] = defaultdict(int)
    for f in sim.all_fills:
        assert f.maker_owner_id != f.taker_owner_id
        filled_by_order[f.maker_order_id] += f.qty
        filled_by_order[f.taker_order_id] += f.qty

    for oid, total_filled in filled_by_order.items():
        if oid in sim.book._orders:
            resting = sim.book._orders[oid]
            assert total_filled + resting.remaining_qty == resting.orig_qty

    # Invariant 4: zero-sum position across all traders and exact cash/equity conservation.
    total_pos = sum(acc.position for acc in sim.accounts.values())
    assert total_pos == 0

    mark_ticks = sim.current_mark_ticks()
    total_fees = sum(f.maker_fee + f.taker_fee for f in sim.all_fills)
    total_cash = sum(acc.cash for acc in sim.accounts.values())
    expected_cash = Decimal(len(sim.accounts)) * cfg.initial_cash - total_fees
    assert total_cash == expected_cash

    for acc in sim.accounts.values():
        replayed_cash = acc.initial_cash
        replayed_pos = 0
        for f in acc.fills:
            notional = Decimal(f.price_ticks) * cfg.tick_size * Decimal(f.qty)
            if f.maker_owner_id == acc.owner_id:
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
        if mark_ticks is not None:
            expected_eq = replayed_cash + Decimal(replayed_pos) * Decimal(mark_ticks) * cfg.tick_size
            assert acc.equity_at(mark_ticks, cfg.tick_size) == expected_eq


def test_empty_book_snapshot_and_cancel_all() -> None:
    sim = MarketSimulator()
    snap = sim.get_snapshot()
    assert snap.best_bid is None
    assert snap.best_ask is None
    assert snap.mid_ticks is None
    assert snap.spread_ticks is None

    sim.execute_immediate(
        "mm",
        [
            OrderAction(Side.BUY, 100, 2),
            OrderAction(Side.BUY, 99, 2),
            OrderAction(Side.SELL, 102, 2),
        ],
    )
    assert len(sim.get_own_state("mm").open_orders) == 3
    assert sim.book.cancel_all_for_owner("mm") == 3
    assert len(sim.get_own_state("mm").open_orders) == 0

