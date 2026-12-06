"""External RiskGuard layer enforced strictly outside the quoting strategy."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Optional, Protocol

from agent.config import RiskConfig
from exchange.types import Action, BookSnapshot, CancelAction, OrderAction, OrderType, OwnOrder, OwnState, Side


class StrategyProtocol(Protocol):
    """Untrusted inner strategy wrapped by RiskGuard."""

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        ...


@dataclass(frozen=True, slots=True)
class RiskStatus:
    """Observable risk state for diagnostics and invariant checks."""

    killed: bool
    kill_reason: Optional[str]
    cooldown_remaining: int
    stale_data: bool


class RiskGuard:
    """Hard external risk override ensuring strategy bugs cannot breach limits.

    Enforces:
    - Drawdown kill switch (latches permanently, cancels all open orders, halts quoting)
    - Cancel-on-stale-data (timestamp freeze/gap or empty/invalid book)
    - Flash-move cooldown (cancels & pauses after extreme single-step price moves)
    - Hard max inventory including resting + in-flight exposure
    - Max quote size and max notional exposure
    - Tick/lot validity and no self-crossing across resting and new orders
    """

    def __init__(
        self,
        strategy: StrategyProtocol,
        config: RiskConfig,
        lot_size: int = 1,
    ) -> None:
        self.strategy = strategy
        self.config = config
        self.lot_size = max(1, lot_size)

        self.killed: bool = False
        self.kill_reason: Optional[str] = None
        self.cooldown_remaining: int = 0
        self.stale_data: bool = False

        self._last_ts_ms: Optional[int] = None
        self._last_mid: Optional[float] = None
        self._vol_var: float = 1.0

    @property
    def status(self) -> RiskStatus:
        return RiskStatus(
            killed=self.killed,
            kill_reason=self.kill_reason,
            cooldown_remaining=self.cooldown_remaining,
            stale_data=self.stale_data,
        )

    def _cancel_all(self, own_state: OwnState) -> list[Action]:
        return [CancelAction(o.order_id) for o in own_state.open_orders]

    def _check_stale(self, snap: BookSnapshot) -> bool:
        if snap.best_bid is None and snap.best_ask is None:
            return True
        if snap.best_bid is not None and snap.best_ask is not None and snap.best_bid >= snap.best_ask:
            return True
        if self._last_ts_ms is not None:
            delta_ms = snap.timestamp_ms - self._last_ts_ms
            if delta_ms <= 0 or delta_ms > self.config.stale_data_max_age_ms:
                return True
        return False

    def _check_flash_move(self, snap: BookSnapshot) -> bool:
        mid = snap.mid_ticks
        if mid is None:
            return False
        triggered = False
        if self._last_mid is not None:
            jump = abs(mid - self._last_mid)
            sigma = math.sqrt(max(0.25, self._vol_var))
            threshold = max(
                self.config.flash_move_min_ticks,
                self.config.flash_move_sigma_mult * sigma,
            )
            if jump >= threshold:
                triggered = True
            self._vol_var = 0.90 * self._vol_var + 0.10 * (jump * jump)
        self._last_mid = mid
        return triggered

    def _round_lot_down(self, qty: int) -> int:
        if qty <= 0:
            return 0
        return (qty // self.lot_size) * self.lot_size

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        # 1. Latched kill switch check (highest priority).
        if not self.killed and own_state.drawdown >= self.config.max_drawdown:
            self.killed = True
            self.kill_reason = f"drawdown_{own_state.drawdown}_ge_{self.config.max_drawdown}"

        if self.killed:
            self._last_ts_ms = book_snapshot.timestamp_ms
            return self._cancel_all(own_state)

        # 2. Stale or invalid book check.
        self.stale_data = self._check_stale(book_snapshot)
        self._last_ts_ms = book_snapshot.timestamp_ms
        if self.stale_data:
            return self._cancel_all(own_state)

        # 3. Flash-move cooldown check.
        if self._check_flash_move(book_snapshot):
            self.cooldown_remaining = max(self.cooldown_remaining, self.config.cooldown_steps)

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return self._cancel_all(own_state)

        # 4. Invoke inner strategy, then filter/clamp every action externally.
        raw_actions = self.strategy.on_book_update(book_snapshot, own_state)

        open_by_id: dict[str, OwnOrder] = {o.order_id: o for o in own_state.open_orders}
        cancels: list[CancelAction] = []
        cancelled_ids: set[str] = set()
        candidate_orders: list[OrderAction] = []

        for act in raw_actions:
            if isinstance(act, CancelAction):
                if act.order_id in open_by_id and act.order_id not in cancelled_ids:
                    cancels.append(act)
                    cancelled_ids.add(act.order_id)
            elif isinstance(act, OrderAction):
                candidate_orders.append(act)

        # Remaining resting orders after requested cancels.
        surviving_open: list[OwnOrder] = [
            o for oid, o in open_by_id.items() if oid not in cancelled_ids
        ]

        # Enforce hard inventory limits on existing resting orders first: cancel excess if needed.
        open_buy_qty = sum(o.remaining_qty for o in surviving_open if o.side is Side.BUY)
        open_sell_qty = sum(o.remaining_qty for o in surviving_open if o.side is Side.SELL)

        while own_state.position + open_buy_qty + own_state.in_flight_buy_qty > self.config.max_inventory:
            buy_orders = [o for o in surviving_open if o.side is Side.BUY]
            if not buy_orders:
                break
            victim = buy_orders[-1]
            surviving_open.remove(victim)
            cancels.append(CancelAction(victim.order_id))
            cancelled_ids.add(victim.order_id)
            open_buy_qty -= victim.remaining_qty

        while own_state.position - open_sell_qty - own_state.in_flight_sell_qty < -self.config.max_inventory:
            sell_orders = [o for o in surviving_open if o.side is Side.SELL]
            if not sell_orders:
                break
            victim = sell_orders[-1]
            surviving_open.remove(victim)
            cancels.append(CancelAction(victim.order_id))
            cancelled_ids.add(victim.order_id)
            open_sell_qty -= victim.remaining_qty

        # Track surviving bid/ask bounds to guarantee zero self-crossing.
        surviving_bids = [o.price_ticks for o in surviving_open if o.side is Side.BUY]
        surviving_asks = [o.price_ticks for o in surviving_open if o.side is Side.SELL]

        accepted_orders: list[OrderAction] = []
        tick_size = book_snapshot.tick_size

        for order in candidate_orders:
            if isinstance(order.qty, bool) or not isinstance(order.qty, int):
                continue
            if order.order_type is OrderType.LIMIT:
                if isinstance(order.price_ticks, bool) or not isinstance(order.price_ticks, int):
                    continue
                if order.price_ticks <= 0:
                    continue
                ref_px = (
                    int(round(book_snapshot.mid_ticks))
                    if book_snapshot.mid_ticks is not None
                    else (book_snapshot.last_trade_price_ticks or book_snapshot.best_bid or book_snapshot.best_ask)
                )
                if ref_px is not None and abs(order.price_ticks - ref_px) > self.config.max_price_collar_ticks:
                    continue

            # Clamp to max_quote_size and lot grid.
            qty = self._round_lot_down(min(order.qty, self.config.max_quote_size))
            if qty <= 0:
                continue

            # Enforce hard inventory headroom including open + in-flight + batch orders.
            if order.side is Side.BUY:
                headroom = self.config.max_inventory - (
                    own_state.position + open_buy_qty + own_state.in_flight_buy_qty
                )
            else:
                headroom = self.config.max_inventory + (
                    own_state.position - open_sell_qty - own_state.in_flight_sell_qty
                )
            qty = self._round_lot_down(min(qty, headroom))
            if qty <= 0:
                continue

            # Enforce max_notional on worst-case net projected position (never blocking risk reduction).
            ref_ticks = (
                order.price_ticks
                if order.order_type is OrderType.LIMIT
                else (book_snapshot.best_ask or book_snapshot.best_bid or book_snapshot.last_trade_price_ticks or 1)
            )
            unit_notional = Decimal(ref_ticks) * tick_size
            if unit_notional > Decimal("0"):
                max_pos_by_notional = int(self.config.max_notional // unit_notional)
                if order.side is Side.BUY:
                    cur_long = own_state.position + open_buy_qty + own_state.in_flight_buy_qty
                    notional_headroom = max_pos_by_notional - cur_long
                else:
                    cur_short = own_state.position - open_sell_qty - own_state.in_flight_sell_qty
                    notional_headroom = max_pos_by_notional + cur_short
                qty = self._round_lot_down(min(qty, notional_headroom))
                if qty <= 0:
                    continue

            # Enforce no self-crossing against surviving open orders and accepted batch orders.
            if order.order_type is OrderType.LIMIT:
                if order.side is Side.BUY and surviving_asks and order.price_ticks >= min(surviving_asks):
                    continue
                if order.side is Side.SELL and surviving_bids and order.price_ticks <= max(surviving_bids):
                    continue

                if order.side is Side.BUY:
                    surviving_bids.append(order.price_ticks)
                else:
                    surviving_asks.append(order.price_ticks)

            if order.side is Side.BUY:
                open_buy_qty += qty
            else:
                open_sell_qty += qty

            accepted_orders.append(
                OrderAction(
                    side=order.side,
                    price_ticks=order.price_ticks,
                    qty=qty,
                    order_type=order.order_type,
                    post_only=order.post_only,
                    client_order_id=order.client_order_id,
                )
            )

        return [*cancels, *accepted_orders]
