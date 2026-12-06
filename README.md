# Adversarial Market-Making Agent (Problem 3)

Automated, deterministic market-making system engineered for adverse-selection resilience, strict external risk enforcement, and exact tick-level accounting.

## Single Run Command

```bash
make run
```

This executes the full automated test suite (`pytest tests -v`) followed by the 20-seed, 4-scenario benchmark against both baselines in ~35 seconds with zero runtime network access.

In a clean container:

```bash
docker build -t yubi-mm .
docker run --rm yubi-mm
```

## Architecture & Execution Flow

```text
BookSnapshot + OwnState
        │
        ▼
┌──────────────────────────────────── RiskGuard (External Wrapper) ────────────────────────────────────┐
│  1. Latched Drawdown Kill Switch -> Cancel all + halt quoting                                         │
│  2. Stale-Data / Crossed-Book Guard -> Cancel all on timestamp freeze/gap or invalid book             │
│  3. Flash-Move Cooldown -> Cancel all + pause on >= max(min_ticks, k*sigma) single-step jump          │
│  4. Strategy Callback -> FairValueEstimator -> ToxicityDetector -> AvellanedaStoikovQuoter            │
│  5. Post-Strategy Filter -> Clamp quote size, enforce hard max_inventory & max_notional,              │
│     apply fat-finger price collar, prevent self-crossing, validate tick/lot grid                      │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
        │  list[OrderAction | CancelAction]
        ▼
  ExchangeAdapter (LocalSimulatorAdapter / TournamentApiAdapter stub)
        │
        ▼
  MarketSimulator (Latency Queue -> FIFO Price-Time LimitOrderBook -> Exact Decimal Ledger)
```

### Module Layout

- `src/exchange/`: `LimitOrderBook` (FIFO price-time priority, integer `price_ticks` and `qty`, lot/tick validation, `post_only`, self-trade prevention) and `MarketSimulator` (configurable `latency_steps` delay queue, maker rebate / taker fee schedule, exact `Decimal` ledger).
- `src/flow/`: Seeded `FundamentalProcess` (jump-diffusion with bounded lookahead) and adversarial flow generators (`NoiseTrader`, `InformedToxicTrader`, `MomentumSniperBot`, `CompetingMarketMaker`) driven by `configs/scenarios.json`.
- `src/agent/`:
  - `FairValueEstimator`: multi-level OBI microprice fed into an innovation-gated 1D Kalman filter with Winsorized volatility estimation (`sigma_ticks`).
  - `ToxicityDetector`: online post-fill markouts across horizons `[1, 5, 20]` combined with `last_trade_id`-deduplicated VPIN volume buckets and fill-side imbalance.
  - `AvellanedaStoikovQuoter`: reservation price `r = fv - clamp(q * gamma_eff * sigma^2 * tau)` and optimal half-spread `0.5 * gamma_eff * sigma^2 * tau + (1/gamma_eff) * ln(1 + gamma_eff / kappa)` with online `kappa` estimation, directional toxicity widening, and quote pulling.
  - `RiskGuard`: external override wrapping the strategy so strategy defects cannot breach risk invariants.
- `src/baselines/`: `NaiveFixedSpreadMaker` and `SymmetricInventoryAgnosticMaker`.
- `src/adapter/`: `ExchangeAdapter` ABC, `LocalSimulatorAdapter`, and `TournamentApiAdapter` stub.
- `src/bench/`: Multi-seed runner (`python -m bench`) reporting PnL, Sharpe-like ratio, max drawdown, inventory stats, fill rate, markouts, and `p50`/`p95`/`p99` decision latency.

## Tournament API Assumptions & Open Questions

`src/adapter/tournament_stub.py` (`TournamentApiAdapter`) intentionally raises `NotImplementedError` because the live tournament API is unspecified. Key open questions before wiring it:
1. **Transport & Auth**: WebSocket vs. REST polling vs. FIX, authentication header/signing scheme, and reconnect/heartbeat cadence.
2. **Order Identifiers & Replace Semantics**: Whether `client_order_id` is echoed on acks/fills and whether atomic cancel-replace is supported or requires separate cancel + new order.
3. **Precision & Units**: Wire representation of tick size, lot size, and fee currency (integer ticks vs. fixed-point strings).
4. **Risk & Matching Rules**: Venue-side self-trade prevention mode (`cancel_newest` vs. `cancel_oldest` vs. `reject`), post-only rejection codes, and rate-limit thresholds.
5. **Feed Staleness**: Exchange timestamp clock synchronization vs. local monotonic receipt timestamps.

## Recorded Benchmark Run

Command (run from repository root):

```bash
PYTHONPATH=src python -m bench --scenarios-config configs/scenarios.json --agent-config configs/agent.json --num-seeds 20 --seed-start 100
```

- **Environment**: Python `3.11.9`, NumPy `2.1.3`, `Windows-10-10.0.26300-SP0`, `Intel64 Family 6 Model 140 Stepping 2, GenuineIntel` (8 CPUs).
- **Exchange / Scenario Config** (`configs/scenarios.json`): `tick_size = 0.01`, `lot_size = 1`, `initial_cash = 100000.00`, `maker_fee_bps = -1.0`, `taker_fee_bps = 2.0`, `latency_steps = 1`, `horizon_steps = 1000`, `initial_mid_ticks = 10000`, seeds `100..119` (`N = 20`).

| Scenario | Agent | PnL (mean±std [95% CI]) | Sharpe | MaxDD | Mean\|q\| | Max\|q\| | FillRate | Markout5 | p50/p95/p99 (us) | Upd/s |
|---|---|---|---|---|---|---|---|---|---|---|
| calm | NaiveFixed | 0.75±1.27 [0.20,1.31] | 1.28 | 1.37 | 7.43 | 16.7 | 0.134 | 0.394 | 3.5/6.3/7.5 | 257216 |
| calm | SymmetricVol | 1.78±6.27 [-0.97,4.53] | 0.82 | 6.60 | 36.32 | 78.2 | 0.523 | 0.031 | 5.3/7.9/10.1 | 169376 |
| calm | AdversarialMM | 0.82±0.51 [0.59,1.04] | 2.51 | 0.35 | 2.16 | 6.2 | 0.175 | 0.371 | 27.9/43.0/53.9 | 32553 |
| volatile | NaiveFixed | -11.71±41.76 [-30.01,6.59] | -0.12 | 43.43 | 37.82 | 87.0 | 0.387 | -1.154 | 4.2/6.7/8.9 | 216576 |
| volatile | SymmetricVol | -9.91±30.31 [-23.19,3.38] | -0.19 | 33.19 | 32.86 | 73.5 | 0.336 | -1.220 | 6.2/8.3/11.0 | 152483 |
| volatile | AdversarialMM | -0.96±1.92 [-1.80,-0.12] | -0.32 | 2.78 | 1.64 | 7.2 | 0.244 | -1.406 | 39.6/70.5/110.1 | 25076 |
| toxic_flow | NaiveFixed | -9.56±26.78 [-21.30,2.18] | -0.25 | 25.65 | 18.97 | 46.1 | 0.347 | -1.992 | 4.1/7.4/10.7 | 216944 |
| toxic_flow | SymmetricVol | -1.77±33.00 [-16.24,12.69] | -0.01 | 30.46 | 21.30 | 49.3 | 0.271 | -1.579 | 6.2/9.0/13.1 | 150192 |
| toxic_flow | AdversarialMM | -1.43±2.52 [-2.53,-0.32] | -0.35 | 3.42 | 1.65 | 6.8 | 0.220 | -1.863 | 34.8/52.9/70.4 | 28382 |
| regime_shift | NaiveFixed | -1.15±38.59 [-18.06,15.77] | 0.36 | 57.00 | 27.58 | 59.8 | 0.413 | -0.136 | 4.1/6.6/8.2 | 224259 |
| regime_shift | SymmetricVol | 17.28±49.73 [-4.52,39.08] | 0.67 | 42.67 | 27.33 | 59.9 | 0.358 | 2.081 | 6.0/8.2/11.1 | 157070 |
| regime_shift | AdversarialMM | 18.44±13.37 [12.58,24.29] | 1.42 | 5.43 | 1.97 | 9.4 | 0.302 | 3.684 | 32.8/46.9/56.0 | 29865 |
