"""Price-time priority Limit Order Book with exact integer-tick and lot validation."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from exchange.types import (
    BookLevel,
    BookSnapshot,
    FeeModel,
    Fill,
    OrderAction,
    OrderType,
    OwnOrder,
    Side,
)


@dataclass(slots=True)
class _RestingOrder:
    order_id: str
    client_order_id: str
    owner_id: str
    side: Side
    price_ticks: int
    orig_qty: int
    remaining_qty: int
    created_step: int


@dataclass(slots=True)
class _PriceLevel:
    price_ticks: int
    queue: deque[_RestingOrder]
    total_qty: int = 0
    active_count: int = 0


@dataclass(frozen=True, slots=True)
class OrderResult:
    """Outcome of submitting a single order to the book."""

    accepted: bool
    order_id: Optional[str]
    reject_reason: Optional[str]
    fills: tuple[Fill, ...]
    resting_qty: int


class LimitOrderBook:
    """Deterministic single-instrument limit order book with FIFO price-time priority."""

    def __init__(
        self,
        tick_size: Decimal = Decimal("0.01"),
        lot_size: int = 1,
        fee_model: Optional[FeeModel] = None,
        prevent_self_trade: bool = True,
    ) -> None:
        if tick_size <= Decimal("0"):
            raise ValueError("tick_size must be positive")
        if lot_size <= 0:
            raise ValueError("lot_size must be positive")

        self.tick_size = tick_size
        self.lot_size = lot_size
        self.fee_model = fee_model or FeeModel()
        self.prevent_self_trade = prevent_self_trade

        # Sorted ascending price lists; best bid is _bid_prices[-1], best ask is _ask_prices[0].
        self._bid_prices: list[int] = []
        self._ask_prices: list[int] = []
        self._bids: dict[int, _PriceLevel] = {}
        self._asks: dict[int, _PriceLevel] = {}
        self._orders: dict[str, _RestingOrder] = {}

        self._next_order_seq: int = 1
        self._next_fill_seq: int = 1
        self._sequence: int = 0
        self.last_trade_price_ticks: Optional[int] = None
        self.last_trade_qty: int = 0
        self.last_trade_id: int = 0

    @property
    def best_bid(self) -> Optional[int]:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask(self) -> Optional[int]:
        return self._ask_prices[0] if self._ask_prices else None

    def _validate_order(self, action: OrderAction) -> Optional[str]:
        if isinstance(action.qty, bool) or not isinstance(action.qty, int):
            return "invalid_qty_type"
        if action.qty <= 0:
            return "non_positive_qty"
        if action.qty % self.lot_size != 0:
            return "invalid_lot_size"
        if action.order_type is OrderType.LIMIT:
            if isinstance(action.price_ticks, bool) or not isinstance(action.price_ticks, int):
                return "invalid_price_type"
            if action.price_ticks <= 0:
                return "non_positive_price"
            if action.post_only:
                if action.side is Side.BUY and self.best_ask is not None and action.price_ticks >= self.best_ask:
                    return "post_only_would_cross"
                if action.side is Side.SELL and self.best_bid is not None and action.price_ticks <= self.best_bid:
                    return "post_only_would_cross"
        elif action.post_only:
            return "post_only_market_order"
        return None

    def submit_order(
        self,
        owner_id: str,
        action: OrderAction,
        step: int,
    ) -> OrderResult:
        """Validate, match, and optionally rest an incoming order."""
        reject_reason = self._validate_order(action)
        if reject_reason is not None:
            return OrderResult(
                accepted=False,
                order_id=None,
                reject_reason=reject_reason,
                fills=(),
                resting_qty=0,
            )

        order_id = f"ORD-{self._next_order_seq}"
        self._next_order_seq += 1
        self._sequence += 1

        remaining = action.qty
        fills: list[Fill] = []
        stp_triggered = False

        opp_prices = self._ask_prices if action.side is Side.BUY else self._bid_prices
        opp_levels = self._asks if action.side is Side.BUY else self._bids

        while remaining > 0 and opp_prices:
            best_opp_price = opp_prices[0] if action.side is Side.BUY else opp_prices[-1]
            if action.order_type is OrderType.LIMIT:
                if action.side is Side.BUY and action.price_ticks < best_opp_price:
                    break
                if action.side is Side.SELL and action.price_ticks > best_opp_price:
                    break

            level = opp_levels[best_opp_price]
            while remaining > 0 and level.queue:
                resting = level.queue[0]
                if resting.remaining_qty == 0:
                    level.queue.popleft()
                    continue

                if self.prevent_self_trade and resting.owner_id == owner_id:
                    stp_triggered = True
                    break

                fill_qty = min(remaining, resting.remaining_qty)
                notional = Decimal(best_opp_price) * self.tick_size * Decimal(fill_qty)
                maker_fee = self.fee_model.compute_fee(notional, is_maker=True)
                taker_fee = self.fee_model.compute_fee(notional, is_maker=False)

                fill = Fill(
                    fill_id=self._next_fill_seq,
                    step=step,
                    maker_order_id=resting.order_id,
                    taker_order_id=order_id,
                    maker_owner_id=resting.owner_id,
                    taker_owner_id=owner_id,
                    taker_side=action.side,
                    price_ticks=best_opp_price,
                    qty=fill_qty,
                    maker_fee=maker_fee,
                    taker_fee=taker_fee,
                )
                self._next_fill_seq += 1
                fills.append(fill)

                self.last_trade_price_ticks = best_opp_price
                self.last_trade_qty = fill_qty
                self.last_trade_id = fill.fill_id

                remaining -= fill_qty
                resting.remaining_qty -= fill_qty
                level.total_qty -= fill_qty

                if resting.remaining_qty == 0:
                    level.active_count -= 1
                    level.queue.popleft()
                    self._orders.pop(resting.order_id, None)

            if level.total_qty == 0:
                if action.side is Side.BUY:
                    opp_prices.pop(0)
                else:
                    opp_prices.pop()
                opp_levels.pop(best_opp_price, None)

            if stp_triggered:
                break

        resting_qty = 0
        if remaining > 0 and action.order_type is OrderType.LIMIT and not stp_triggered:
            resting_order = _RestingOrder(
                order_id=order_id,
                client_order_id=action.client_order_id,
                owner_id=owner_id,
                side=action.side,
                price_ticks=action.price_ticks,
                orig_qty=action.qty,
                remaining_qty=remaining,
                created_step=step,
            )
            self._insert_resting(resting_order)
            resting_qty = remaining

        return OrderResult(
            accepted=True,
            order_id=order_id,
            reject_reason="self_trade_prevented" if stp_triggered else None,
            fills=tuple(fills),
            resting_qty=resting_qty,
        )

    def _insert_resting(self, order: _RestingOrder) -> None:
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices
        levels = self._bids if order.side is Side.BUY else self._asks

        level = levels.get(order.price_ticks)
        if level is None:
            level = _PriceLevel(price_ticks=order.price_ticks, queue=deque())
            levels[order.price_ticks] = level
            insort(prices, order.price_ticks)

        level.queue.append(order)
        level.total_qty += order.remaining_qty
        level.active_count += 1
        self._orders[order.order_id] = order

    def cancel_order(self, order_id: str, owner_id: Optional[str] = None) -> bool:
        """Cancel a resting order if it exists (and matches owner_id if provided)."""
        order = self._orders.get(order_id)
        if order is None or order.remaining_qty == 0:
            return False
        if owner_id is not None and order.owner_id != owner_id:
            return False

        self._sequence += 1
        prices = self._bid_prices if order.side is Side.BUY else self._ask_prices
        levels = self._bids if order.side is Side.BUY else self._asks
        level = levels[order.price_ticks]

        level.total_qty -= order.remaining_qty
        level.active_count -= 1
        order.remaining_qty = 0
        self._orders.pop(order_id, None)

        if level.total_qty == 0:
            idx = bisect_left(prices, order.price_ticks)
            prices.pop(idx)
            levels.pop(order.price_ticks, None)
        else:
            while level.queue and level.queue[0].remaining_qty == 0:
                level.queue.popleft()

        return True

    def cancel_all_for_owner(self, owner_id: str) -> int:
        """Cancel all resting orders belonging to owner_id."""
        order_ids = [oid for oid, o in self._orders.items() if o.owner_id == owner_id]
        cancelled = 0
        for oid in order_ids:
            if self.cancel_order(oid, owner_id=owner_id):
                cancelled += 1
        return cancelled

    def get_orders_for_owner(self, owner_id: str) -> tuple[OwnOrder, ...]:
        """Return active resting orders for owner_id in deterministic order."""
        return tuple(
            OwnOrder(
                order_id=o.order_id,
                client_order_id=o.client_order_id,
                side=o.side,
                price_ticks=o.price_ticks,
                orig_qty=o.orig_qty,
                remaining_qty=o.remaining_qty,
                created_step=o.created_step,
            )
            for o in self._orders.values()
            if o.owner_id == owner_id and o.remaining_qty > 0
        )

    def snapshot(
        self,
        step: int,
        timestamp_ms: int,
        max_levels: int = 10,
    ) -> BookSnapshot:
        """Build an immutable L2 snapshot of the top max_levels per side."""
        bids: list[BookLevel] = []
        for price in reversed(self._bid_prices):
            level = self._bids[price]
            if level.total_qty > 0:
                bids.append(
                    BookLevel(
                        price_ticks=price,
                        qty=level.total_qty,
                        order_count=level.active_count,
                    )
                )
                if len(bids) >= max_levels:
                    break

        asks: list[BookLevel] = []
        for price in self._ask_prices:
            level = self._asks[price]
            if level.total_qty > 0:
                asks.append(
                    BookLevel(
                        price_ticks=price,
                        qty=level.total_qty,
                        order_count=level.active_count,
                    )
                )
                if len(asks) >= max_levels:
                    break

        return BookSnapshot(
            step=step,
            timestamp_ms=timestamp_ms,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
            bids=tuple(bids),
            asks=tuple(asks),
            last_trade_price_ticks=self.last_trade_price_ticks,
            last_trade_qty=self.last_trade_qty,
            sequence=self._sequence,
            last_trade_id=self.last_trade_id,
        )
