"""Market regime specifications and scenario configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
from typing import Mapping

from exchange.types import ExchangeConfig


@dataclass(frozen=True, slots=True)
class RegimeParams:
    """Parameterized flow and volatility dynamics for a market regime."""

    name: str
    sigma_ticks: float
    jump_prob: float
    jump_size_ticks: float
    noise_market_rate: float
    noise_limit_rate: float
    noise_order_qty: int
    noise_spread_ticks: int
    noise_ttl_steps: int
    toxic_rate: float
    toxic_lead_steps: int
    toxic_trigger_ticks: float
    toxic_order_qty: int
    sniper_prob: float
    sniper_edge_ticks: float
    sniper_order_qty: int
    momentum_prob: float
    momentum_window: int
    momentum_threshold_ticks: float
    momentum_order_qty: int
    one_sided_bias: float
    book_depth_mult: float


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Full simulation scenario combining exchange settings and Markov regime pool."""

    name: str
    horizon_steps: int
    initial_mid_ticks: int
    exchange: ExchangeConfig
    initial_regime: RegimeParams
    regime_switch_prob: float
    regime_pool: tuple[RegimeParams, ...]


def _parse_regime(name: str, data: Mapping[str, object]) -> RegimeParams:
    return RegimeParams(
        name=name,
        sigma_ticks=float(data["sigma_ticks"]),  # type: ignore[arg-type]
        jump_prob=float(data["jump_prob"]),  # type: ignore[arg-type]
        jump_size_ticks=float(data["jump_size_ticks"]),  # type: ignore[arg-type]
        noise_market_rate=float(data["noise_market_rate"]),  # type: ignore[arg-type]
        noise_limit_rate=float(data["noise_limit_rate"]),  # type: ignore[arg-type]
        noise_order_qty=int(data["noise_order_qty"]),  # type: ignore[arg-type]
        noise_spread_ticks=int(data["noise_spread_ticks"]),  # type: ignore[arg-type]
        noise_ttl_steps=int(data["noise_ttl_steps"]),  # type: ignore[arg-type]
        toxic_rate=float(data["toxic_rate"]),  # type: ignore[arg-type]
        toxic_lead_steps=int(data["toxic_lead_steps"]),  # type: ignore[arg-type]
        toxic_trigger_ticks=float(data["toxic_trigger_ticks"]),  # type: ignore[arg-type]
        toxic_order_qty=int(data["toxic_order_qty"]),  # type: ignore[arg-type]
        sniper_prob=float(data["sniper_prob"]),  # type: ignore[arg-type]
        sniper_edge_ticks=float(data["sniper_edge_ticks"]),  # type: ignore[arg-type]
        sniper_order_qty=int(data["sniper_order_qty"]),  # type: ignore[arg-type]
        momentum_prob=float(data["momentum_prob"]),  # type: ignore[arg-type]
        momentum_window=int(data["momentum_window"]),  # type: ignore[arg-type]
        momentum_threshold_ticks=float(data["momentum_threshold_ticks"]),  # type: ignore[arg-type]
        momentum_order_qty=int(data["momentum_order_qty"]),  # type: ignore[arg-type]
        one_sided_bias=float(data["one_sided_bias"]),  # type: ignore[arg-type]
        book_depth_mult=float(data["book_depth_mult"]),  # type: ignore[arg-type]
    )


def load_scenarios_config(path: str | Path) -> dict[str, ScenarioConfig]:
    """Load named scenario configurations from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    ex_raw = raw["exchange"]
    exchange_cfg = ExchangeConfig(
        tick_size=Decimal(str(ex_raw["tick_size"])),
        lot_size=int(ex_raw["lot_size"]),
        initial_cash=Decimal(str(ex_raw["initial_cash"])),
        maker_fee_bps=Decimal(str(ex_raw["maker_fee_bps"])),
        taker_fee_bps=Decimal(str(ex_raw["taker_fee_bps"])),
        latency_steps=int(ex_raw["latency_steps"]),
        step_ms=int(ex_raw["step_ms"]),
        prevent_self_trade=bool(ex_raw["prevent_self_trade"]),
        max_depth_levels=int(ex_raw["max_depth_levels"]),
    )

    regimes = {name: _parse_regime(name, rdata) for name, rdata in raw["regimes"].items()}
    scenarios: dict[str, ScenarioConfig] = {}
    for sname, sdata in raw["scenarios"].items():
        pool = tuple(regimes[rname] for rname in sdata["regime_pool"])
        scenarios[sname] = ScenarioConfig(
            name=sname,
            horizon_steps=int(sdata["horizon_steps"]),
            initial_mid_ticks=int(sdata["initial_mid_ticks"]),
            exchange=exchange_cfg,
            initial_regime=regimes[str(sdata["initial_regime"])],
            regime_switch_prob=float(sdata["regime_switch_prob"]),
            regime_pool=pool,
        )
    return scenarios
