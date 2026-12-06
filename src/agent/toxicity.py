"""Online adverse-selection / toxicity detector using post-fill markouts and VPIN."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from agent.config import ToxicityConfig
from exchange.types import BookSnapshot, Fill, OwnState, Side


@dataclass(slots=True)
class _PendingMarkout:
    fill_id: int
    step: int
    direction: float  # +1 if agent bought, -1 if agent sold
    price_ticks: float
    remaining_horizons: list[int]


@dataclass(frozen=True, slots=True)
class ToxicityReading:
    """Online toxicity telemetry in [0, 1] plus directional fill pressure."""

    score: float
    adverse_markout_score: float
    vpin_score: float
    fill_imbalance_score: float
    directional_pressure: float  # >0 means toxic buying pressure (asks threatened), <0 means toxic selling
    ewma_markout_ticks: float


class ToxicityDetector:
    """Combines post-fill markout decay, VPIN volume buckets, and fill-side imbalance."""

    def __init__(self, config: ToxicityConfig) -> None:
        self.config = config
        self._seen_fill_ids: set[int] = set()
        self._pending: deque[_PendingMarkout] = deque()
        self._ewma_markout: float = 0.0
        self._fill_imbalance: float = 0.0

        self._bucket_buy_vol: int = 0
        self._bucket_sell_vol: int = 0
        self._bucket_imb_history: deque[float] = deque(maxlen=max(1, config.vpin_window_buckets))

        self._last_trade_id_seen: int = 0
        self._last_trade_price: Optional[int] = None
        self._last_trade_is_buy: bool = True
        self._last_mid: Optional[float] = None
        self._last_score: float = 0.0

    def _record_vpin_volume(self, is_buy: bool, qty: int) -> None:
        if qty <= 0:
            return
        if is_buy:
            self._bucket_buy_vol += qty
        else:
            self._bucket_sell_vol += qty

        bucket_size = max(1, self.config.vpin_bucket_volume)
        while self._bucket_buy_vol + self._bucket_sell_vol >= bucket_size:
            total = self._bucket_buy_vol + self._bucket_sell_vol
            imb = abs(self._bucket_buy_vol - self._bucket_sell_vol) / float(total)
            self._bucket_imb_history.append(imb)
            # Carry overflow proportionally or reset cleanly.
            overflow = total - bucket_size
            if overflow > 0:
                buy_ratio = self._bucket_buy_vol / float(total)
                self._bucket_buy_vol = int(round(overflow * buy_ratio))
                self._bucket_sell_vol = overflow - self._bucket_buy_vol
            else:
                self._bucket_buy_vol = 0
                self._bucket_sell_vol = 0

    def _ingest_fill(self, fill: Fill, owner_id: str) -> None:
        if fill.fill_id in self._seen_fill_ids:
            return
        self._seen_fill_ids.add(fill.fill_id)
        if len(self._seen_fill_ids) > 10000:
            # Bound memory while preserving recent IDs.
            self._seen_fill_ids = set(list(self._seen_fill_ids)[-5000:])

        is_buy = (
            (fill.taker_owner_id == owner_id and fill.taker_side is Side.BUY)
            or (fill.maker_owner_id == owner_id and fill.taker_side is Side.SELL)
        )
        direction = 1.0 if is_buy else -1.0

        # Taker side tells us which direction aggressive market flow is moving:
        # if taker bought from our ask (we sold, direction=-1), toxic pressure is +1 (upward).
        taker_sign = 1.0 if fill.taker_side is Side.BUY else -1.0
        alpha_fi = self.config.fill_imbalance_alpha
        self._fill_imbalance = (1.0 - alpha_fi) * self._fill_imbalance + alpha_fi * taker_sign

        self._record_vpin_volume(is_buy=(fill.taker_side is Side.BUY), qty=fill.qty)

        horizons = sorted(h for h in self.config.markout_horizons if h > 0)
        if horizons:
            self._pending.append(
                _PendingMarkout(
                    fill_id=fill.fill_id,
                    step=fill.step,
                    direction=direction,
                    price_ticks=float(fill.price_ticks),
                    remaining_horizons=horizons,
                )
            )

    def update(
        self,
        snap: BookSnapshot,
        own_state: OwnState,
        sigma_ticks: float,
    ) -> ToxicityReading:
        """Update markout, VPIN, and fill-imbalance estimates for the current step."""
        mid = snap.mid_ticks
        had_new_fill = bool(own_state.recent_fills)

        for f in own_state.recent_fills:
            self._ingest_fill(f, own_state.owner_id)

        # Also classify new public trades via Lee-Ready midpoint + tick test, deduplicated by last_trade_id.
        if (
            snap.last_trade_id > self._last_trade_id_seen
            and snap.last_trade_price_ticks is not None
            and snap.last_trade_qty > 0
        ):
            self._last_trade_id_seen = snap.last_trade_id
            px = float(snap.last_trade_price_ticks)
            ref = self._last_mid if self._last_mid is not None else mid
            if ref is not None and px != ref:
                is_buy_trade = px > ref
            elif self._last_trade_price is not None and snap.last_trade_price_ticks != self._last_trade_price:
                is_buy_trade = snap.last_trade_price_ticks > self._last_trade_price
            else:
                is_buy_trade = self._last_trade_is_buy
            self._last_trade_price = snap.last_trade_price_ticks
            self._last_trade_is_buy = is_buy_trade
            if not any(f.fill_id == snap.last_trade_id for f in own_state.recent_fills):
                self._record_vpin_volume(is_buy=is_buy_trade, qty=snap.last_trade_qty)

        # Evaluate matured markout horizons.
        if mid is not None:
            still_pending: deque[_PendingMarkout] = deque()
            alpha_m = self.config.markout_ewma_alpha
            while self._pending:
                item = self._pending.popleft()
                while item.remaining_horizons and snap.step >= item.step + item.remaining_horizons[0]:
                    item.remaining_horizons.pop(0)
                    markout = item.direction * (mid - item.price_ticks)
                    self._ewma_markout = (1.0 - alpha_m) * self._ewma_markout + alpha_m * markout
                if item.remaining_horizons:
                    still_pending.append(item)
            self._pending = still_pending
            self._last_mid = mid

        # Decay fill imbalance slightly during quiet steps with no fills.
        if not had_new_fill:
            self._fill_imbalance *= max(0.0, 1.0 - self.config.toxicity_decay_per_quiet_step)
            self._ewma_markout *= max(0.0, 1.0 - self.config.toxicity_decay_per_quiet_step)

        scale = max(self.config.markout_scale_ticks, 0.5 * sigma_ticks, 0.25)
        adverse_score = min(1.0, max(0.0, -self._ewma_markout / scale))
        vpin_score = (
            min(1.0, max(0.0, sum(self._bucket_imb_history) / len(self._bucket_imb_history)))
            if self._bucket_imb_history
            else 0.0
        )
        fill_imb_score = min(1.0, abs(self._fill_imbalance))

        raw_score = (
            self.config.adverse_weight * adverse_score
            + self.config.vpin_weight * vpin_score
            + self.config.fill_imbalance_weight * fill_imb_score
        )
        score = min(1.0, max(0.0, raw_score))
        self._last_score = score

        return ToxicityReading(
            score=score,
            adverse_markout_score=adverse_score,
            vpin_score=vpin_score,
            fill_imbalance_score=fill_imb_score,
            directional_pressure=self._fill_imbalance,
            ewma_markout_ticks=self._ewma_markout,
        )
