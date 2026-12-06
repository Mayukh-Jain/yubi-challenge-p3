"""Avellaneda-Stoikov quoting model with online kappa and toxicity skew/widening."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from agent.config import QuotingConfig
from agent.fair_value import FairValueEstimate
from agent.toxicity import ToxicityReading
from exchange.types import BookSnapshot, OwnState


@dataclass(frozen=True, slots=True)
class QuoteTarget:
    """Desired tick-aligned bid/ask prices and sizes."""

    bid_price_ticks: Optional[int]
    ask_price_ticks: Optional[int]
    bid_qty: int
    ask_qty: int
    reservation_price: float
    half_spread_ticks: float


class AvellanedaStoikovQuoter:
    """Computes inventory-skewed quotes from Avellaneda-Stoikov reservation & spread equations.

    Formulation:
        r = fv - q * gamma_eff * sigma^2 * tau
        delta_AS = 0.5 * gamma_eff * sigma^2 * tau + (1 / gamma_eff) * ln(1 + gamma_eff / kappa)
    where gamma_eff scales up with online toxicity, delta widens with toxicity,
    and quote sizes decay smoothly with toxicity and inventory utilization.
    """

    def __init__(self, config: QuotingConfig, lot_size: int = 1) -> None:
        self.config = config
        self.lot_size = max(1, lot_size)
        self._kappa_est: float = max(config.min_kappa, config.kappa_init)
        self._last_trade_id_seen: int = 0

    def _update_kappa(self, snap: BookSnapshot, own_state: OwnState) -> float:
        alpha = self.config.kappa_ewma_alpha
        trade_occured = 1.0 if (snap.last_trade_qty > 0 and snap.last_trade_id > self._last_trade_id_seen) else 0.0
        if trade_occured > 0.0:
            self._last_trade_id_seen = snap.last_trade_id
        spread = float(snap.spread_ticks) if (snap.spread_ticks is not None and snap.spread_ticks > 0) else 4.0
        tightness = min(2.0, 2.0 / max(1.0, spread))
        fill_boost = 0.5 * float(len(own_state.recent_fills))
        inst_kappa = max(self.config.min_kappa, self.config.min_kappa * tightness + 0.8 * trade_occured + fill_boost)
        self._kappa_est = max(
            self.config.min_kappa,
            (1.0 - alpha) * self._kappa_est + alpha * inst_kappa,
        )
        return self._kappa_est

    def _round_lot(self, raw_qty: float) -> int:
        if raw_qty <= 0.0:
            return 0
        lots = int(math.floor(raw_qty / self.lot_size))
        return max(0, lots * self.lot_size)

    def compute_quotes(
        self,
        snap: BookSnapshot,
        own_state: OwnState,
        fv: FairValueEstimate,
        tox: ToxicityReading,
        max_inventory: int,
    ) -> QuoteTarget:
        """Compute desired tick-aligned bid and ask quotes."""
        kappa = self._update_kappa(snap, own_state)

        if fv.fair_value_ticks is None:
            return QuoteTarget(None, None, 0, 0, 0.0, 0.0)

        if tox.score >= self.config.tox_pull_threshold:
            return QuoteTarget(None, None, 0, 0, fv.fair_value_ticks, 0.0)

        gamma_eff = max(1e-6, self.config.gamma * (1.0 + self.config.tox_gamma_mult * tox.score))
        sigma2 = fv.sigma_ticks * fv.sigma_ticks
        tau = self.config.horizon_tau

        # Reservation price shifts down when long (q > 0) and up when short (q < 0),
        # with bounded skew so extreme sigma never pushes passive quotes past fair value.
        q = float(own_state.position)
        raw_skew = q * gamma_eff * sigma2 * tau
        bounded_skew = max(-self.config.max_skew_ticks, min(self.config.max_skew_ticks, raw_skew))
        reservation = fv.fair_value_ticks - bounded_skew

        as_half_spread = 0.5 * gamma_eff * sigma2 * tau + (1.0 / gamma_eff) * math.log(
            1.0 + gamma_eff / kappa
        )
        base_half = max(float(self.config.min_half_spread_ticks), as_half_spread)
        widened_half = min(
            float(self.config.max_half_spread_ticks),
            base_half * (1.0 + self.config.tox_spread_mult * tox.score),
        )

        # Asymmetric extra widening on the side under directional toxic pressure.
        bid_extra = max(0.0, -tox.directional_pressure) * self.config.tox_side_skew_mult * widened_half * tox.score
        ask_extra = max(0.0, tox.directional_pressure) * self.config.tox_side_skew_mult * widened_half * tox.score

        bid_px = max(1, int(round(reservation - min(float(self.config.max_half_spread_ticks), widened_half + bid_extra))))
        ask_px = max(bid_px + 1, int(round(reservation + min(float(self.config.max_half_spread_ticks), widened_half + ask_extra))))

        # Keep passive quotes from crossing opposing top-of-book when two-sided.
        if snap.best_ask is not None and bid_px >= snap.best_ask:
            bid_px = max(1, snap.best_ask - 1)
        if snap.best_bid is not None and ask_px <= snap.best_bid:
            ask_px = snap.best_bid + 1
        if ask_px <= bid_px:
            ask_px = bid_px + 1

        size_scale = max(0.0, 1.0 - self.config.tox_size_decay * tox.score)
        inv_frac = abs(own_state.position) / float(max(1, max_inventory))
        buy_scale = size_scale * (1.0 - 0.7 * max(0.0, float(own_state.position)) / float(max(1, max_inventory)))
        sell_scale = size_scale * (1.0 - 0.7 * max(0.0, -float(own_state.position)) / float(max(1, max_inventory)))
        if inv_frac >= 1.0:
            if own_state.position > 0:
                buy_scale = 0.0
            elif own_state.position < 0:
                sell_scale = 0.0

        bid_qty = self._round_lot(float(self.config.base_quote_size) * buy_scale)
        ask_qty = self._round_lot(float(self.config.base_quote_size) * sell_scale)
        if bid_qty == 0 and own_state.position < max_inventory and size_scale > 0.2:
            bid_qty = self.lot_size
        if ask_qty == 0 and own_state.position > -max_inventory and size_scale > 0.2:
            ask_qty = self.lot_size

        return QuoteTarget(
            bid_price_ticks=bid_px if bid_qty > 0 else None,
            ask_price_ticks=ask_px if ask_qty > 0 else None,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            reservation_price=reservation,
            half_spread_ticks=widened_half,
        )
