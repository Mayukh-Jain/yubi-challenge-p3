"""Volatility-adaptive, inventory-agnostic symmetric market maker baseline."""

from __future__ import annotations

import math
from typing import Optional

from baselines.fixed_spread import _reconcile_two_sided_quotes
from exchange.types import Action, BookSnapshot, CancelAction, OwnState


class SymmetricInventoryAgnosticMaker:
    """Adapts spread to EWMA volatility around mid without inventory skew or toxicity defense."""

    def __init__(
        self,
        min_half_spread_ticks: int = 1,
        vol_alpha: float = 0.10,
        vol_spread_mult: float = 2.0,
        quote_size: int = 3,
        lot_size: int = 1,
    ) -> None:
        self.min_half_spread_ticks = max(1, min_half_spread_ticks)
        self.vol_alpha = vol_alpha
        self.vol_spread_mult = vol_spread_mult
        self.quote_size = max(lot_size, (quote_size // lot_size) * lot_size)
        self.lot_size = max(1, lot_size)
        self._last_mid: Optional[float] = None
        self._var_est: float = 1.0

    def on_book_update(self, book_snapshot: BookSnapshot, own_state: OwnState) -> list[Action]:
        mid = book_snapshot.mid_ticks
        if mid is None:
            if book_snapshot.last_trade_price_ticks is None:
                return [CancelAction(o.order_id) for o in own_state.open_orders]
            mid = float(book_snapshot.last_trade_price_ticks)

        spread = book_snapshot.spread_ticks
        if book_snapshot.mid_ticks is not None and spread is not None and 0 < spread <= 25:
            if self._last_mid is not None:
                diff = mid - self._last_mid
                cur_sigma = math.sqrt(max(0.25, self._var_est))
                clipped = max(-4.0 * cur_sigma, min(4.0 * cur_sigma, diff))
                self._var_est = min(144.0, (1.0 - self.vol_alpha) * self._var_est + self.vol_alpha * (clipped * clipped))
            self._last_mid = mid

        sigma = math.sqrt(max(0.0, self._var_est))
        half_spread = min(16, max(self.min_half_spread_ticks, int(round(self.vol_spread_mult * sigma))))
        center = int(round(mid))
        bid_px = max(1, center - half_spread)
        ask_px = max(bid_px + 1, center + half_spread)

        return _reconcile_two_sided_quotes(
            own_state=own_state,
            bid_px=bid_px,
            ask_px=ask_px,
            bid_qty=self.quote_size,
            ask_qty=self.quote_size,
        )
