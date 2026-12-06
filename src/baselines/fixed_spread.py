"""Naive fixed-spread baseline market maker."""

from __future__ import annotations

from typing import Optional

from exchange.types import Action, BookSnapshot, CancelAction, OrderAction, OrderType, OwnState, Side


class NaiveFixedSpreadMaker:
    """Quotes a constant half-spread around mid, ignoring inventory, volatility, and toxicity."""

    def __init__(
        self,
        half_spread_ticks: int = 2,
        quote_size: int = 3,
        lot_size: int = 1,
    ) -> None:
        self.half_spread_ticks = max(1, half_spread_ticks)
        self.quote_size = max(lot_size, (quote_size // lot_size) * lot_size)
        self.lot_size = max(1, lot_size)

    def _reference_mid(self, snap: BookSnapshot) -> Optional[float]:
        if snap.mid_ticks is not None:
            return snap.mid_ticks
        if snap.last_trade_price_ticks is not None:
            return float(snap.last_trade_price_ticks)
        if snap.best_bid is not None:
            return float(snap.best_bid + self.half_spread_ticks)
        if snap.best_ask is not None:
            return float(max(1, snap.best_ask - self.half_spread_ticks))
        return None

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        ref = self._reference_mid(book_snapshot)
        if ref is None:
            return [CancelAction(o.order_id) for o in own_state.open_orders]

        center = int(round(ref))
        bid_px = max(1, center - self.half_spread_ticks)
        ask_px = max(bid_px + 1, center + self.half_spread_ticks)

        return _reconcile_two_sided_quotes(
            own_state=own_state,
            bid_px=bid_px,
            ask_px=ask_px,
            bid_qty=self.quote_size,
            ask_qty=self.quote_size,
        )


def _reconcile_two_sided_quotes(
    own_state: OwnState,
    bid_px: Optional[int],
    ask_px: Optional[int],
    bid_qty: int,
    ask_qty: int,
) -> list[Action]:
    actions: list[Action] = []
    open_bids = [o for o in own_state.open_orders if o.side is Side.BUY]
    open_asks = [o for o in own_state.open_orders if o.side is Side.SELL]

    bid_ok = (
        bid_px is not None
        and bid_qty > 0
        and len(open_bids) == 1
        and open_bids[0].price_ticks == bid_px
        and open_bids[0].remaining_qty == bid_qty
    )
    ask_ok = (
        ask_px is not None
        and ask_qty > 0
        and len(open_asks) == 1
        and open_asks[0].price_ticks == ask_px
        and open_asks[0].remaining_qty == ask_qty
    )

    if not bid_ok:
        for o in open_bids:
            actions.append(CancelAction(o.order_id))
        if bid_px is not None and bid_qty > 0 and own_state.in_flight_buy_qty == 0:
            actions.append(OrderAction(Side.BUY, bid_px, bid_qty, OrderType.LIMIT, post_only=True))

    if not ask_ok:
        for o in open_asks:
            actions.append(CancelAction(o.order_id))
        if ask_px is not None and ask_qty > 0 and own_state.in_flight_sell_qty == 0:
            actions.append(OrderAction(Side.SELL, ask_px, ask_qty, OrderType.LIMIT, post_only=True))

    return actions
