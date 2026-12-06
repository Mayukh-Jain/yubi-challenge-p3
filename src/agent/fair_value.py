"""Microprice / OBI fair-value estimator with innovation-gated 1D Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from agent.config import FairValueConfig
from exchange.types import BookSnapshot


@dataclass(frozen=True, slots=True)
class FairValueEstimate:
    """Filtered fair value and online volatility estimate in tick units."""

    fair_value_ticks: Optional[float]
    raw_mid_ticks: Optional[float]
    microprice_ticks: Optional[float]
    obi: float
    sigma_ticks: float


class FairValueEstimator:
    """Combines multi-level OBI microprice with an adaptive 1D Kalman filter."""

    def __init__(self, config: FairValueConfig) -> None:
        self.config = config
        self._x_hat: Optional[float] = None
        self._p_var: float = config.kalman_obs_var
        self._last_clean_mid: Optional[float] = None
        self._vol_var: float = config.min_sigma_ticks ** 2

    def _compute_obi(self, snap: BookSnapshot) -> float:
        levels = max(1, self.config.obi_levels)
        bid_vol = 0.0
        ask_vol = 0.0
        for lvl in snap.bids[:levels]:
            bid_vol += float(lvl.qty)
        for lvl in snap.asks[:levels]:
            ask_vol += float(lvl.qty)
        total = bid_vol + ask_vol
        if total <= 0.0:
            return 0.0
        return (bid_vol - ask_vol) / total

    def update(self, snap: BookSnapshot) -> FairValueEstimate:
        """Update Kalman state and volatility from the latest BookSnapshot."""
        obi = self._compute_obi(snap)
        raw_mid = snap.mid_ticks
        spread = snap.spread_ticks
        is_tight_two_sided = (
            raw_mid is not None
            and spread is not None
            and 0 < spread <= self.config.max_vol_spread_ticks
        )

        obs_price: Optional[float] = None
        if is_tight_two_sided and raw_mid is not None and spread is not None:
            obs_price = raw_mid + self.config.obi_weight * 0.5 * float(spread) * obi
        elif snap.last_trade_price_ticks is not None:
            obs_price = float(snap.last_trade_price_ticks)
        elif raw_mid is not None:
            obs_price = raw_mid
        elif snap.best_bid is not None:
            obs_price = float(snap.best_bid)
        elif snap.best_ask is not None:
            obs_price = float(snap.best_ask)

        min_var = self.config.min_sigma_ticks ** 2
        max_var = self.config.max_sigma_ticks ** 2

        if obs_price is None:
            sigma = math.sqrt(min(max_var, max(min_var, self._vol_var)))
            return FairValueEstimate(
                fair_value_ticks=self._x_hat,
                raw_mid_ticks=raw_mid,
                microprice_ticks=None,
                obi=obi,
                sigma_ticks=sigma,
            )

        # Only update volatility from tight two-sided books (avoid sparse-book mid artifacts)
        # and Winsorize single-step innovations so one outlier cannot explode sigma^2.
        if is_tight_two_sided and raw_mid is not None:
            if self._last_clean_mid is not None:
                raw_diff = raw_mid - self._last_clean_mid
                cur_sigma = math.sqrt(max(min_var, self._vol_var))
                clip_lim = self.config.vol_clip_z * cur_sigma
                clipped_diff = max(-clip_lim, min(clip_lim, raw_diff))
                alpha = self.config.vol_ewma_alpha
                self._vol_var = min(
                    max_var,
                    max(min_var, (1.0 - alpha) * self._vol_var + alpha * (clipped_diff * clipped_diff)),
                )
            self._last_clean_mid = raw_mid

        if self._x_hat is None:
            self._x_hat = obs_price
            self._p_var = self.config.kalman_obs_var
        else:
            # Predict with innovation-gated jump adaptation.
            p_pred = self._p_var + self.config.kalman_process_var
            innov = obs_price - self._x_hat
            innov_std = math.sqrt(max(1e-9, p_pred + self.config.kalman_obs_var))
            if abs(innov) > self.config.innovation_jump_z * innov_std:
                p_pred += self.config.kalman_process_var * self.config.jump_var_mult

            # Update (downweight noisy one-sided/wide observations).
            r_obs = self.config.kalman_obs_var
            if not is_tight_two_sided:
                r_obs *= 6.0
            gain = p_pred / (p_pred + r_obs)
            self._x_hat = self._x_hat + gain * innov
            self._p_var = (1.0 - gain) * p_pred

        sigma = math.sqrt(min(max_var, max(min_var, self._vol_var)))
        return FairValueEstimate(
            fair_value_ticks=self._x_hat,
            raw_mid_ticks=raw_mid,
            microprice_ticks=obs_price,
            obi=obi,
            sigma_ticks=sigma,
        )
