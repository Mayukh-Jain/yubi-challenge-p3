"""Deterministic discrete-step market simulator with latency and exact accounting."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable, Optional

from exchange.book import LimitOrderBook
from exchange.types import (
    Action,
    BookSnapshot,
    CancelAction,
    ExchangeConfig,
    FeeModel,
    Fill,
    OrderAction,
    OrderType,
    OwnState,
    Side,
)


@dataclass(slots=True)
class AccountState:
    """Mutable per-participant ledger reconciled directly from fills."""

    owner_id: str
    initial_cash: Decimal
    cash: Decimal
    position: int = 0
    peak_equity: Decimal = Decimal("0")
    max_drawdown: Decimal = Decimal("0")
    fills: list[Fill] = field(default_factory=list)
    total_fees: Decimal = Decimal("0")
    volume_traded: int = 0

    def __post_init__(self) -> None:
        if self.peak_equity == Decimal("0"):
            self.peak_equity = self.initial_cash

    def apply_fill(self, fill: Fill, tick_size: Decimal) -> None:
        notional = Decimal(fill.price_ticks) * tick_size * Decimal(fill.qty)
        if fill.maker_owner_id == self.owner_id:
            side = fill.taker_side.opposite
            fee = fill.maker_fee
        elif fill.taker_owner_id == self.owner_id:
            side = fill.taker_side
            fee = fill.taker_fee
        else:
            raise ValueError(f"Fill {fill.fill_id} does not belong to {self.owner_id}")

        if side is Side.BUY:
            self.cash -= notional + fee
            self.position += fill.qty
        else:
            self.cash += notional - fee
            self.position -= fill.qty

        self.total_fees += fee
        self.volume_traded += fill.qty
        self.fills.append(fill)

    def equity_at(self, mark_price_ticks: Optional[int], tick_size: Decimal) -> Decimal:
        if mark_price_ticks is None:
            return self.cash
        return self.cash + Decimal(self.position) * Decimal(mark_price_ticks) * tick_size

    def update_mark(self, mark_price_ticks: Optional[int], tick_size: Decimal) -> Decimal:
        equity = self.equity_at(mark_price_ticks, tick_size)
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = self.peak_equity - equity
        if dd > self.max_drawdown:
            self.max_drawdown = dd
        return equity


@dataclass(frozen=True, slots=True)
class _DelayedAction:
    deliver_step: int
    owner_id: str
    action: Action


class MarketSimulator:
    """Coordinates LimitOrderBook, delayed action queues, and exact account ledgers."""

    def __init__(self, config: Optional[ExchangeConfig] = None) -> None:
        self.config = config or ExchangeConfig()
        self.fee_model = FeeModel(
            maker_fee_bps=self.config.maker_fee_bps,
            taker_fee_bps=self.config.taker_fee_bps,
        )
        self.book = LimitOrderBook(
            tick_size=self.config.tick_size,
            lot_size=self.config.lot_size,
            fee_model=self.fee_model,
            prevent_self_trade=self.config.prevent_self_trade,
        )
        self.step_index: int = 0
        self.accounts: dict[str, AccountState] = {}
        self._delayed_queues: dict[int, deque[_DelayedAction]] = defaultdict(deque)
        self.all_fills: list[Fill] = []
        self._recent_fills_by_owner: dict[str, list[Fill]] = defaultdict(list)
        self._last_mark_ticks: Optional[int] = None
        self.rejected_actions: list[tuple[int, str, Action, str]] = []

    def register_account(
        self,
        owner_id: str,
        initial_cash: Optional[Decimal] = None,
    ) -> AccountState:
        if owner_id not in self.accounts:
            cash = initial_cash if initial_cash is not None else self.config.initial_cash
            self.accounts[owner_id] = AccountState(
                owner_id=owner_id,
                initial_cash=cash,
                cash=cash,
            )
        return self.accounts[owner_id]

    def submit_actions(
        self,
        owner_id: str,
        actions: Iterable[Action],
        latency_override: Optional[int] = None,
    ) -> None:
        """Queue agent actions for delivery after configured latency_steps."""
        self.register_account(owner_id)
        delay = self.config.latency_steps if latency_override is None else max(0, latency_override)
        deliver_step = self.step_index + delay
        queue = self._delayed_queues[deliver_step]
        for action in actions:
            queue.append(_DelayedAction(deliver_step=deliver_step, owner_id=owner_id, action=action))

    def execute_immediate(self, owner_id: str, actions: Iterable[Action]) -> list[Fill]:
        """Execute actions immediately at the current step (used for exogenous/immediate flow)."""
        self.register_account(owner_id)
        step_fills: list[Fill] = []
        for action in actions:
            step_fills.extend(self._apply_action(owner_id, action))
        return step_fills

    def _apply_action(self, owner_id: str, action: Action) -> list[Fill]:
        if isinstance(action, CancelAction):
            self.book.cancel_order(action.order_id, owner_id=owner_id)
            return []

        if isinstance(action, OrderAction):
            res = self.book.submit_order(owner_id=owner_id, action=action, step=self.step_index)
            if not res.accepted or res.reject_reason is not None:
                self.rejected_actions.append(
                    (self.step_index, owner_id, action, res.reject_reason or "unknown")
                )
            for fill in res.fills:
                self._record_fill(fill)
            return list(res.fills)

        raise TypeError(f"Unsupported action type: {type(action)!r}")

    def _record_fill(self, fill: Fill) -> None:
        self.all_fills.append(fill)
        maker_acc = self.register_account(fill.maker_owner_id)
        maker_acc.apply_fill(fill, self.config.tick_size)
        self._recent_fills_by_owner[fill.maker_owner_id].append(fill)

        if fill.taker_owner_id != fill.maker_owner_id:
            taker_acc = self.register_account(fill.taker_owner_id)
            taker_acc.apply_fill(fill, self.config.tick_size)
            self._recent_fills_by_owner[fill.taker_owner_id].append(fill)

    def _deliver_due_actions(self) -> list[Fill]:
        delivered_fills: list[Fill] = []
        due_steps = sorted(s for s in self._delayed_queues if s <= self.step_index)
        for s in due_steps:
            queue = self._delayed_queues.pop(s)
            while queue:
                item = queue.popleft()
                delivered_fills.extend(self._apply_action(item.owner_id, item.action))
        return delivered_fills

    def current_mark_ticks(self) -> Optional[int]:
        bid = self.book.best_bid
        ask = self.book.best_ask
        if bid is not None and ask is not None:
            self._last_mark_ticks = (bid + ask) // 2
        elif self.book.last_trade_price_ticks is not None:
            self._last_mark_ticks = self.book.last_trade_price_ticks
        elif bid is not None:
            self._last_mark_ticks = bid
        elif ask is not None:
            self._last_mark_ticks = ask
        return self._last_mark_ticks

    def step(
        self,
        exogenous_actions: Iterable[tuple[str, Action]] = (),
    ) -> list[Fill]:
        """Advance one simulation step: deliver delayed agent actions, apply flow, mark accounts."""
        step_fills: list[Fill] = []
        step_fills.extend(self._deliver_due_actions())
        for owner_id, action in exogenous_actions:
            self.register_account(owner_id)
            step_fills.extend(self._apply_action(owner_id, action))

        mark_ticks = self.current_mark_ticks()
        for acc in self.accounts.values():
            acc.update_mark(mark_ticks, self.config.tick_size)

        self.step_index += 1
        return step_fills

    def get_snapshot(self, timestamp_ms: Optional[int] = None) -> BookSnapshot:
        ts = self.step_index * self.config.step_ms if timestamp_ms is None else timestamp_ms
        return self.book.snapshot(
            step=self.step_index,
            timestamp_ms=ts,
            max_levels=self.config.max_depth_levels,
        )

    def get_own_state(self, owner_id: str, clear_recent_fills: bool = True) -> OwnState:
        acc = self.register_account(owner_id)
        open_orders = self.book.get_orders_for_owner(owner_id)

        in_flight_buy = 0
        in_flight_sell = 0
        for queue in self._delayed_queues.values():
            for item in queue:
                if item.owner_id == owner_id and isinstance(item.action, OrderAction):
                    if item.action.side is Side.BUY:
                        in_flight_buy += item.action.qty
                    else:
                        in_flight_sell += item.action.qty

        recent = tuple(self._recent_fills_by_owner.get(owner_id, ()))
        if clear_recent_fills:
            self._recent_fills_by_owner[owner_id] = []

        mark_ticks = self.current_mark_ticks()
        equity = acc.equity_at(mark_ticks, self.config.tick_size)
        dd = max(Decimal("0"), acc.peak_equity - equity)

        return OwnState(
            owner_id=owner_id,
            step=self.step_index,
            cash=acc.cash,
            position=acc.position,
            open_orders=open_orders,
            in_flight_buy_qty=in_flight_buy,
            in_flight_sell_qty=in_flight_sell,
            recent_fills=recent,
            mark_price_ticks=mark_ticks,
            equity=equity,
            peak_equity=acc.peak_equity,
            drawdown=dd,
        )
