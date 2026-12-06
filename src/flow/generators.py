"""Adversarial order-flow generators: noise, informed toxic, momentum/sniper, and rival MM."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from exchange.simulator import MarketSimulator
from exchange.types import Action, BookSnapshot, CancelAction, OrderAction, OrderType, OwnState, Side
from flow.fundamental import FundamentalProcess
from flow.regime import RegimeParams, ScenarioConfig


def seed_initial_book(
    sim: MarketSimulator,
    mid_ticks: int,
    levels: int = 5,
    qty_per_level: int = 10,
    owner_id: str = "noise_bg",
) -> None:
    """Populate symmetric resting liquidity around initial mid_ticks."""
    actions: list[Action] = []
    for i in range(1, levels + 1):
        bid_p = max(1, mid_ticks - i)
        ask_p = mid_ticks + i
        actions.append(OrderAction(Side.BUY, bid_p, qty_per_level, OrderType.LIMIT))
        actions.append(OrderAction(Side.SELL, ask_p, qty_per_level, OrderType.LIMIT))
    sim.execute_immediate(owner_id, actions)


class NoiseTrader:
    """Uninformed liquidity provider & taker with bounded resting TTL."""

    def __init__(
        self,
        owner_id: str,
        rng: np.random.Generator,
        lot_size: int = 1,
    ) -> None:
        self.owner_id = owner_id
        self.rng = rng
        self.lot_size = lot_size

    def _round_lot(self, raw_qty: int) -> int:
        units = max(1, raw_qty // self.lot_size)
        return units * self.lot_size

    def generate(
        self,
        step: int,
        snapshot: BookSnapshot,
        fundamental_price: float,
        regime: RegimeParams,
        own_state: OwnState,
    ) -> list[tuple[str, Action]]:
        actions: list[tuple[str, Action]] = []

        # Cancel expired background orders so resting noise tracks the moving fundamental.
        for o in own_state.open_orders:
            if step - o.created_step >= regime.noise_ttl_steps:
                actions.append((self.owner_id, CancelAction(order_id=o.order_id)))

        ref_price = int(round(fundamental_price))
        # Ensure minimum two-sided background liquidity scaled by book_depth_mult.
        open_bids = sum(1 for o in own_state.open_orders if o.side is Side.BUY)
        open_asks = sum(1 for o in own_state.open_orders if o.side is Side.SELL)
        min_bg = max(1, int(round(2 * regime.book_depth_mult)))
        if open_bids < min_bg:
            for lvl in range(1, min_bg + 1):
                px = max(1, ref_price - regime.noise_spread_ticks - lvl)
                if snapshot.best_ask is not None and px >= snapshot.best_ask:
                    px = max(1, snapshot.best_ask - 1)
                actions.append((self.owner_id, OrderAction(Side.BUY, px, self._round_lot(regime.noise_order_qty), OrderType.LIMIT)))
        if open_asks < min_bg:
            for lvl in range(1, min_bg + 1):
                px = max(1, ref_price + regime.noise_spread_ticks + lvl)
                if snapshot.best_bid is not None and px <= snapshot.best_bid:
                    px = snapshot.best_bid + 1
                actions.append((self.owner_id, OrderAction(Side.SELL, px, self._round_lot(regime.noise_order_qty), OrderType.LIMIT)))

        n_limits = int(self.rng.poisson(max(0.0, regime.noise_limit_rate * regime.book_depth_mult)))
        for _ in range(n_limits):
            side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
            offset = int(self.rng.integers(1, max(2, regime.noise_spread_ticks + 1)))
            if side is Side.BUY:
                px = max(1, ref_price - offset)
                if snapshot.best_ask is not None and px >= snapshot.best_ask:
                    px = max(1, snapshot.best_ask - 1)
            else:
                px = max(1, ref_price + offset)
                if snapshot.best_bid is not None and px <= snapshot.best_bid:
                    px = snapshot.best_bid + 1
            qty = self._round_lot(regime.noise_order_qty)
            actions.append((self.owner_id, OrderAction(side, px, qty, OrderType.LIMIT)))

        n_markets = int(self.rng.poisson(max(0.0, regime.noise_market_rate)))
        buy_prob = min(0.9, max(0.1, 0.5 + 0.35 * regime.one_sided_bias))
        for _ in range(n_markets):
            side = Side.BUY if float(self.rng.random()) < buy_prob else Side.SELL
            qty = self._round_lot(regime.noise_order_qty)
            actions.append((self.owner_id, OrderAction(side, 0, qty, OrderType.MARKET)))

        return actions


class InformedToxicTrader:
    """Adversarial trader that trades ahead of latent jumps so maker fills are adverse."""

    def __init__(
        self,
        owner_id: str,
        rng: np.random.Generator,
        lot_size: int = 1,
    ) -> None:
        self.owner_id = owner_id
        self.rng = rng
        self.lot_size = lot_size

    def generate(
        self,
        snapshot: BookSnapshot,
        current_fundamental: float,
        future_fundamental: float,
        regime: RegimeParams,
    ) -> list[tuple[str, Action]]:
        mid = snapshot.mid_ticks
        if mid is None:
            mid = current_fundamental

        # Informed edge: upcoming jump plus existing mispricing vs latent fundamental.
        edge = future_fundamental - mid
        if abs(edge) < regime.toxic_trigger_ticks:
            return []

        n_orders = int(self.rng.poisson(max(0.0, regime.toxic_rate)))
        if n_orders == 0 and abs(edge) >= 2.0 * regime.toxic_trigger_ticks:
            n_orders = 1

        side = Side.BUY if edge > 0 else Side.SELL
        qty = max(1, regime.toxic_order_qty // self.lot_size) * self.lot_size
        actions: list[tuple[str, Action]] = []
        for _ in range(n_orders):
            if side is Side.BUY and snapshot.best_ask is not None:
                px = int(round(future_fundamental))
                if px >= snapshot.best_ask:
                    actions.append((self.owner_id, OrderAction(Side.BUY, px, qty, OrderType.LIMIT)))
                else:
                    actions.append((self.owner_id, OrderAction(Side.BUY, 0, qty, OrderType.MARKET)))
            elif side is Side.SELL and snapshot.best_bid is not None:
                px = max(1, int(round(future_fundamental)))
                if px <= snapshot.best_bid:
                    actions.append((self.owner_id, OrderAction(Side.SELL, px, qty, OrderType.LIMIT)))
                else:
                    actions.append((self.owner_id, OrderAction(Side.SELL, 0, qty, OrderType.MARKET)))
        return actions


class MomentumSniperBot:
    """Combines stale-quote sniping against latent fundamental with momentum chasing."""

    def __init__(
        self,
        owner_id: str,
        rng: np.random.Generator,
        lot_size: int = 1,
    ) -> None:
        self.owner_id = owner_id
        self.rng = rng
        self.lot_size = lot_size
        self._mid_history: deque[float] = deque(maxlen=64)

    def generate(
        self,
        snapshot: BookSnapshot,
        current_fundamental: float,
        regime: RegimeParams,
    ) -> list[tuple[str, Action]]:
        actions: list[tuple[str, Action]] = []
        mid = snapshot.mid_ticks
        if mid is not None:
            self._mid_history.append(mid)

        # 1. Stale-quote sniping against latent fundamental.
        if float(self.rng.random()) < regime.sniper_prob:
            sniper_qty = max(1, regime.sniper_order_qty // self.lot_size) * self.lot_size
            if (
                snapshot.best_ask is not None
                and float(snapshot.best_ask) < current_fundamental - regime.sniper_edge_ticks
            ):
                actions.append(
                    (
                        self.owner_id,
                        OrderAction(Side.BUY, snapshot.best_ask, sniper_qty, OrderType.LIMIT),
                    )
                )
            elif (
                snapshot.best_bid is not None
                and float(snapshot.best_bid) > current_fundamental + regime.sniper_edge_ticks
            ):
                actions.append(
                    (
                        self.owner_id,
                        OrderAction(Side.SELL, snapshot.best_bid, sniper_qty, OrderType.LIMIT),
                    )
                )

        # 2. Momentum flow on short-horizon breakout.
        w = max(1, regime.momentum_window)
        if len(self._mid_history) > w and float(self.rng.random()) < regime.momentum_prob:
            ret = self._mid_history[-1] - self._mid_history[-1 - w]
            if abs(ret) >= regime.momentum_threshold_ticks:
                mom_qty = max(1, regime.momentum_order_qty // self.lot_size) * self.lot_size
                side = Side.BUY if ret > 0 else Side.SELL
                actions.append((self.owner_id, OrderAction(side, 0, mom_qty, OrderType.MARKET)))

        return actions


class CompetingMarketMaker:
    """Rival market-making agent for head-to-head competitive evaluation."""

    def __init__(
        self,
        owner_id: str = "rival_mm",
        half_spread_ticks: int = 2,
        quote_size: int = 2,
        max_inventory: int = 30,
    ) -> None:
        self.owner_id = owner_id
        self.half_spread_ticks = max(1, half_spread_ticks)
        self.quote_size = max(1, quote_size)
        self.max_inventory = max(1, max_inventory)

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        actions: list[Action] = [CancelAction(o.order_id) for o in own_state.open_orders]
        mid = book_snapshot.mid_ticks
        if mid is None:
            if book_snapshot.last_trade_price_ticks is None:
                return actions
            mid = float(book_snapshot.last_trade_price_ticks)

        skew = int(round(0.1 * own_state.position))
        center = int(round(mid)) - skew
        bid_px = max(1, center - self.half_spread_ticks)
        ask_px = max(bid_px + 1, center + self.half_spread_ticks)

        if own_state.position + self.quote_size <= self.max_inventory:
            actions.append(OrderAction(Side.BUY, bid_px, self.quote_size, OrderType.LIMIT, post_only=True))
        if own_state.position - self.quote_size >= -self.max_inventory:
            actions.append(OrderAction(Side.SELL, ask_px, self.quote_size, OrderType.LIMIT, post_only=True))
        return actions


class FlowOrchestrator:
    """Coordinates regime transitions, fundamental evolution, and exogenous order flow."""

    def __init__(self, scenario: ScenarioConfig, seed: int) -> None:
        self.scenario = scenario
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.current_regime: RegimeParams = scenario.initial_regime
        max_lead = max(r.toxic_lead_steps for r in scenario.regime_pool)
        self.fundamental = FundamentalProcess(
            initial_price_ticks=scenario.initial_mid_ticks,
            rng=self.rng,
            max_lookahead=max_lead,
        )
        self.noise_trader = NoiseTrader("noise", self.rng, lot_size=scenario.exchange.lot_size)
        self.toxic_trader = InformedToxicTrader("toxic", self.rng, lot_size=scenario.exchange.lot_size)
        self.sniper_bot = MomentumSniperBot("sniper", self.rng, lot_size=scenario.exchange.lot_size)
        self.regime_history: list[str] = []

    def step_flow(self, sim: MarketSimulator) -> list[tuple[str, Action]]:
        """Advance regime & fundamental by one step and produce exogenous market actions."""
        if (
            self.scenario.regime_switch_prob > 0.0
            and len(self.scenario.regime_pool) > 1
            and float(self.rng.random()) < self.scenario.regime_switch_prob
        ):
            candidates = [r for r in self.scenario.regime_pool if r.name != self.current_regime.name]
            idx = int(self.rng.integers(0, len(candidates)))
            self.current_regime = candidates[idx]

        self.regime_history.append(self.current_regime.name)
        current_f = self.fundamental.advance(self.current_regime)
        future_f = self.fundamental.peek_ahead(self.current_regime, self.current_regime.toxic_lead_steps)

        snap = sim.get_snapshot()
        noise_own = sim.get_own_state("noise", clear_recent_fills=False)

        actions: list[tuple[str, Action]] = []
        actions.extend(
            self.noise_trader.generate(
                step=sim.step_index,
                snapshot=snap,
                fundamental_price=current_f,
                regime=self.current_regime,
                own_state=noise_own,
            )
        )
        actions.extend(
            self.toxic_trader.generate(
                snapshot=snap,
                current_fundamental=current_f,
                future_fundamental=future_f,
                regime=self.current_regime,
            )
        )
        actions.extend(
            self.sniper_bot.generate(
                snapshot=snap,
                current_fundamental=current_f,
                regime=self.current_regime,
            )
        )
        return actions
