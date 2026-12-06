Problem 3, Adversarial Market-Making Agent | Candidate Name: Mayukh Jain | Institution & Roll Identifier: 23BSA10198 | GitHub Repository Link: https://github.com/Mayukh-Jain/yubi-challenge-p3 | Target Commit Hash: d21768a1416bcd2941d37ac6706cdd0e880012f1

## 1. Problem Definition
Market makers capture bid-ask spread by resting two-sided liquidity, but face adverse selection: informed traders and quote snipers hit stale quotes before price jumps, while inventory drift during regime shifts drives large drawdowns. We build a deterministic, latency-aware Python 3.11 agent with exact integer-tick/Decimal accounting, an unbypassable external risk layer, and reproducible multi-seed benchmarks.

## 2. Solution Approach with Usecase
**Usecase flow**: (1) Operator runs `make run` (or `docker run`); (2) `pytest` verifies 30 unit, invariant, and adversarial tests; (3) `bench` evaluates 20 seeds across `calm`, `volatile`, `toxic_flow`, and `regime_shift`, comparing `AdversarialMM` against `NaiveFixed` and `SymmetricVol`.
**Trade-offs**:
- *Integer ticks + Decimal ledger vs. floats*: eliminates rounding drift and guarantees exact fill-log reconciliation, at minor `Decimal` overhead.
- *External `RiskGuard` vs. internal checks*: isolates safety limits from strategy bugs by filtering every emitted action.
- *Innovation-gated Kalman filter vs. raw mid EWMA*: smooths microstructure bounce in calm periods while adapting fast on jumps.

## 3. User Interface Design
CLI-only (`make run`, `make test`, `make bench`): prints environment metadata, seed range, test pass status, and Markdown benchmark tables.

## 4. System Architecture & Technical Approach
**Simulator (`src/exchange/`)**: `LimitOrderBook` uses `bisect`-sorted price levels and per-level `deque` queues for FIFO matching and O(1) order-ID cancel lookup, enforcing tick/lot grids, `post_only`, and self-trade prevention. `MarketSimulator` models `latency_steps` delay queues and exact `Decimal` maker/taker fees.
**Fair Value (`src/agent/fair_value.py`)**: Multi-level $\text{OBI}=(V_b-V_a)/(V_b+V_a)$ shifts mid to microprice $z_t=m_t+w\frac{s_t}{2}\text{OBI}_t$, filtered by an innovation-gated 1D Kalman filter. Volatility $\sigma_t$ uses Winsorized EWMA on tight two-sided books.
**Toxicity (`src/agent/toxicity.py`)**: Combines EWMA post-fill markouts at `[1,5,20]` steps, `last_trade_id`-deduplicated VPIN buckets, and fill-side imbalance into $\tau_{\text{tox}}\in[0,1]$ plus directional pressure.
**Quoting (`src/agent/quoting.py`)**: Avellaneda-Stoikov model with bounded skew:
$$r=\hat{x}_t-\text{clip}(q\gamma_{\text{eff}}\sigma_t^2\tau),\quad \delta=\frac{1}{2}\gamma_{\text{eff}}\sigma_t^2\tau+\frac{1}{\gamma_{\text{eff}}}\ln\!\left(1+\frac{\gamma_{\text{eff}}}{\kappa}\right)$$
where $\gamma_{\text{eff}}=\gamma(1+c_\gamma\tau_{\text{tox}})$ and $\kappa$ adapts online from trade arrivals and spread tightness; quotes widen asymmetrically or pull above `tox_pull_threshold`.
**Adapter (`src/adapter/`)**: `ExchangeAdapter` decouples logic from transport (`LocalSimulatorAdapter` active; `TournamentApiAdapter` stubbed).

## 5. Invariants, Concurrency & Edge Conditions
Automated tests enforce: zero double-fills and `cum_fill <= orig_qty`; exact `PnL = cash + position*mark` reconciliation; hard `max_inventory` under rapid bursts (counting resting + in-flight exposure); non-crossing tick/lot-valid quotes; `RiskGuard` overrides over a buggy strategy (oversized, crossing, off-grid, fat-finger orders), directional `max_notional`, latched drawdown kill switch, flash-move cooldown, and cancel-on-stale-data; byte-identical determinism per seed; and edge cases (empty, one-sided, wide, crossed books, 5-sigma jumps, latency spikes, cancel/replace storms, head-to-head competition).

## 6. Empirical Benchmarks & Performance Metrics
Command: `PYTHONPATH=src python -m bench --scenarios-config configs/scenarios.json --agent-config configs/agent.json --num-seeds 20 --seed-start 100` (Python 3.11.9, NumPy 2.1.3, 8-CPU Intel64 Windows; `tick_size=0.01`, `lot_size=1`, `maker_fee_bps=-1.0`, `taker_fee_bps=2.0`, `latency_steps=1`, `horizon_steps=1000`, seeds `100..119`).

|Scenario|Agent|PnL (mean±std [95%CI])|Sharpe|MaxDD|Mean\|q\||FillRate|Markout5|p50/p95/p99(us)|Upd/s|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|calm|NaiveFixed|0.75±1.27 [0.20,1.31]|1.28|1.37|7.43|0.134|0.394|3.5/6.3/7.5|257216|
|calm|SymmetricVol|1.78±6.27 [-0.97,4.53]|0.82|6.60|36.32|0.523|0.031|5.3/7.9/10.1|169376|
|calm|AdversarialMM|0.82±0.51 [0.59,1.04]|2.51|0.35|2.16|0.175|0.371|27.9/43.0/53.9|32553|
|volatile|NaiveFixed|-11.71±41.76 [-30.01,6.59]|-0.12|43.43|37.82|0.387|-1.154|4.2/6.7/8.9|216576|
|volatile|SymmetricVol|-9.91±30.31 [-23.19,3.38]|-0.19|33.19|32.86|0.336|-1.220|6.2/8.3/11.0|152483|
|volatile|AdversarialMM|-0.96±1.92 [-1.80,-0.12]|-0.32|2.78|1.64|0.244|-1.406|39.6/70.5/110.1|25076|
|toxic_flow|NaiveFixed|-9.56±26.78 [-21.30,2.18]|-0.25|25.65|18.97|0.347|-1.992|4.1/7.4/10.7|216944|
|toxic_flow|SymmetricVol|-1.77±33.00 [-16.24,12.69]|-0.01|30.46|21.30|0.271|-1.579|6.2/9.0/13.1|150192|
|toxic_flow|AdversarialMM|-1.43±2.52 [-2.53,-0.32]|-0.35|3.42|1.65|0.220|-1.863|34.8/52.9/70.4|28382|
|regime_shift|NaiveFixed|-1.15±38.59 [-18.06,15.77]|0.36|57.00|27.58|0.413|-0.136|4.1/6.6/8.2|224259|
|regime_shift|SymmetricVol|17.28±49.73 [-4.52,39.08]|0.67|42.67|27.33|0.358|2.081|6.0/8.2/11.1|157070|
|regime_shift|AdversarialMM|18.44±13.37 [12.58,24.29]|1.42|5.43|1.97|0.302|3.684|32.8/46.9/56.0|29865|

`AdversarialMM` reduces `MaxDD` 8–12x across adverse regimes and leads `calm` Sharpe (`2.51`) and `regime_shift` PnL (`+18.44`, Sharpe `1.42`) at 25k–33k updates/sec.

## 7. Trade-Off Analysis & Scalability Limits
At 10x scale (multi-symbol, ~300k updates/sec, <10us latency), Python object allocation, `Decimal` math, and `bisect` level updates become bottlenecks. Remediation: port book/quoting hot paths to Cython/Rust using fixed-point `int64` sub-ticks, pre-allocated ring buffers for markout/VPIN windows, and lock-free SPSC queues separating feed ingestion from order entry.

## 8. AI Assistance Audit Log
Tool: **Antigravity (Gemini 4 Hydrogen)**. Genuine bugs resolved:
1. **`RiskGuard` blocked risk-reducing orders at `max_notional`**: Unsigned `abs(position)` dropped flattening sells at limit; fixed via signed directional headroom (`test_risk_guard_allows_risk_reducing_order_at_max_notional`).
2. **Quadratic `sigma^2` and AS skew runaway on sparse books**: One-sided sweeps spiked `raw_mid` and `vol_var`, pushing passive bids millions of ticks above fair value; fixed with tight-book Winsorized volatility, bounded skew/spread, and a `RiskGuard` price collar (`test_edge_sparse_wide_book_does_not_explode_quotes`).
3. **VPIN stale-trade double-counting**: Keying trades on `BookSnapshot.sequence` (which increments on cancels/limits) inflated calm VPIN to `0.892`; fixed with fill-only `last_trade_id` (`test_toxicity_does_not_recount_stale_trade_on_book_sequence_change`).
