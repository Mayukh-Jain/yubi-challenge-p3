"""Strongly typed agent configuration loaded from JSON (no magic numbers)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FairValueConfig:
    obi_levels: int
    obi_weight: float
    kalman_process_var: float
    kalman_obs_var: float
    innovation_jump_z: float
    jump_var_mult: float
    vol_ewma_alpha: float
    min_sigma_ticks: float
    max_sigma_ticks: float
    vol_clip_z: float
    max_vol_spread_ticks: int


@dataclass(frozen=True, slots=True)
class ToxicityConfig:
    markout_horizons: tuple[int, ...]
    markout_ewma_alpha: float
    markout_scale_ticks: float
    vpin_bucket_volume: int
    vpin_window_buckets: int
    fill_imbalance_alpha: float
    adverse_weight: float
    vpin_weight: float
    fill_imbalance_weight: float
    toxicity_decay_per_quiet_step: float


@dataclass(frozen=True, slots=True)
class QuotingConfig:
    gamma: float
    horizon_tau: float
    kappa_init: float
    kappa_ewma_alpha: float
    min_kappa: float
    min_half_spread_ticks: int
    max_half_spread_ticks: int
    max_skew_ticks: float
    base_quote_size: int
    tox_gamma_mult: float
    tox_spread_mult: float
    tox_size_decay: float
    tox_side_skew_mult: float
    tox_pull_threshold: float
    requote_threshold_ticks: int


@dataclass(frozen=True, slots=True)
class RiskConfig:
    max_inventory: int
    max_notional: Decimal
    max_quote_size: int
    max_drawdown: Decimal
    max_price_collar_ticks: int
    flash_move_sigma_mult: float
    flash_move_min_ticks: float
    cooldown_steps: int
    stale_data_max_age_ms: int


@dataclass(frozen=True, slots=True)
class AgentConfig:
    fair_value: FairValueConfig
    toxicity: ToxicityConfig
    quoting: QuotingConfig
    risk: RiskConfig


def load_agent_config(path: str | Path) -> AgentConfig:
    """Load AgentConfig from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    fv = raw["fair_value"]
    tx = raw["toxicity"]
    qt = raw["quoting"]
    rk = raw["risk"]
    return AgentConfig(
        fair_value=FairValueConfig(
            obi_levels=int(fv["obi_levels"]),
            obi_weight=float(fv["obi_weight"]),
            kalman_process_var=float(fv["kalman_process_var"]),
            kalman_obs_var=float(fv["kalman_obs_var"]),
            innovation_jump_z=float(fv["innovation_jump_z"]),
            jump_var_mult=float(fv["jump_var_mult"]),
            vol_ewma_alpha=float(fv["vol_ewma_alpha"]),
            min_sigma_ticks=float(fv["min_sigma_ticks"]),
            max_sigma_ticks=float(fv["max_sigma_ticks"]),
            vol_clip_z=float(fv["vol_clip_z"]),
            max_vol_spread_ticks=int(fv["max_vol_spread_ticks"]),
        ),
        toxicity=ToxicityConfig(
            markout_horizons=tuple(int(h) for h in tx["markout_horizons"]),
            markout_ewma_alpha=float(tx["markout_ewma_alpha"]),
            markout_scale_ticks=float(tx["markout_scale_ticks"]),
            vpin_bucket_volume=int(tx["vpin_bucket_volume"]),
            vpin_window_buckets=int(tx["vpin_window_buckets"]),
            fill_imbalance_alpha=float(tx["fill_imbalance_alpha"]),
            adverse_weight=float(tx["adverse_weight"]),
            vpin_weight=float(tx["vpin_weight"]),
            fill_imbalance_weight=float(tx["fill_imbalance_weight"]),
            toxicity_decay_per_quiet_step=float(tx["toxicity_decay_per_quiet_step"]),
        ),
        quoting=QuotingConfig(
            gamma=float(qt["gamma"]),
            horizon_tau=float(qt["horizon_tau"]),
            kappa_init=float(qt["kappa_init"]),
            kappa_ewma_alpha=float(qt["kappa_ewma_alpha"]),
            min_kappa=float(qt["min_kappa"]),
            min_half_spread_ticks=int(qt["min_half_spread_ticks"]),
            max_half_spread_ticks=int(qt["max_half_spread_ticks"]),
            max_skew_ticks=float(qt["max_skew_ticks"]),
            base_quote_size=int(qt["base_quote_size"]),
            tox_gamma_mult=float(qt["tox_gamma_mult"]),
            tox_spread_mult=float(qt["tox_spread_mult"]),
            tox_size_decay=float(qt["tox_size_decay"]),
            tox_side_skew_mult=float(qt["tox_side_skew_mult"]),
            tox_pull_threshold=float(qt["tox_pull_threshold"]),
            requote_threshold_ticks=int(qt["requote_threshold_ticks"]),
        ),
        risk=RiskConfig(
            max_inventory=int(rk["max_inventory"]),
            max_notional=Decimal(str(rk["max_notional"])),
            max_quote_size=int(rk["max_quote_size"]),
            max_drawdown=Decimal(str(rk["max_drawdown"])),
            max_price_collar_ticks=int(rk["max_price_collar_ticks"]),
            flash_move_sigma_mult=float(rk["flash_move_sigma_mult"]),
            flash_move_min_ticks=float(rk["flash_move_min_ticks"]),
            cooldown_steps=int(rk["cooldown_steps"]),
            stale_data_max_age_ms=int(rk["stale_data_max_age_ms"]),
        ),
    )
