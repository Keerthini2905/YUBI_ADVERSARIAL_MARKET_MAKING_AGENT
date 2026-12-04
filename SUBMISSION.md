# Problem 3 – Adversarial Market-Making Agent

Candidate Name: Keerthini E
Institution & Roll Identifier: Madras Institute of Technology (MIT), Anna University & 2023503703
GitHub Repository Link: https://github.com/Keerthini2905/YUBI_ADVERSARIAL_MARKET_MAKING_AGENT.git
Target Commit Hash: a051ad91a86d99a7d960428dc50b31f285371cfa

## 1. Problem Definition
Quote two-sided markets profitably while staying inside hard risk limits and surviving informed, momentum, sniping, and stuffing flow from adversaries.

## 2. Solution Approach with Usecase
- Run `make run`: invariant self-check, simulator, baselines, our agent, toxicity ablation, mini league, and report generation (`out/report.json`, `out/report.html`).
- Open `make ui` for the offline dark-ledger dashboard: live depth ladder, PnL/drawdown curve, inventory ruler, toxicity trace, Elo standings, and deterministic replay scrubber.
- Trade-off: the independent `RiskGate` + toxicity ladder limits `max |inventory|` to `10` (vs `43` on `fixed_mm`, which breaches `Q_max=40`) and cuts `mean max drawdown` to `524.1` (vs `32042.4` on `fixed_mm`), at the cost of lower raw fill rate (`0.0133` vs `0.2573` on `naive_as`).
- Trade-off: on informed-flow scenarios (`informed-burst`, `flash-crash`), toxicity defense raises mean PnL from `142.75` to `1454.25` and improves `+5`-event markout from `-0.092` to `+17.108`.

## 3. User Interface Design
Editorial dark-ledger UI (`#14120F` graphite, `#E3A13A` amber, `#7C9A72` moss bids, `#C9683A` copper asks, `#A23B3B` oxblood drawdown; zero blue, no card grids): asymmetric 38/62 split with Canvas depth ladder, Canvas PnL/drawdown hero, SVG inventory ruler (`-Q_max` to `+Q_max`), toxicity trace (`0.30`/`0.60`/`0.85` thresholds), single-line serif running figures, reason-coded decision tape, Elo table, and replay scrubber.

## 4. System Architecture & Technical Approach
Stationary Avellaneda-Stoikov quoting centered on volume-weighted micro-price:
`r = micro - q * gamma * sigma^2 * tau` and `delta = 0.5 * (gamma * sigma^2 * tau + (2/gamma) * ln(1 + gamma / k))`.
Online `sigma^2` via EWMA of mid returns; `k` via rolling log-linear fit of `lambda(delta) = A * exp(-k * delta)`. Logistic toxicity score `T in [0, 1]` from O(1) OFI, trade-sign EWMA, volume-bucket VPIN, and `+1/+5/+20` markouts drives a 4-level hysteresis ladder (`0.30`, `0.60`, `0.85`). Core uses integer ticks/lots, `SortedDict` + FIFO `deque` book with O(1) cancel, integer `Ledger`, non-bypassable `RiskGate`, and `ExchangeAdapter` ports (`SimAdapter`, `WsJsonAdapter`).

## 5. Invariants, Concurrency & Edge Conditions
- I1: `|position| + resting_exposure <= Q_max` enforced at `RiskGate`.
- I2: Unique `fill_id` / `trade_id`, cumulative fill `<= orig_qty`.
- I3: Exact integer accounting `cash + position * mark == initial_cash + realized + unrealized - fees_paid`.
- I4: Non-crossed book, FIFO price-time priority, exact level sums.
- I5: `bid < ask`, price band, no self-trade (STP + pre-trade gate).
- I6/I10: Instant `CANCEL_ALL` on drawdown, window loss, stale data, reject storm, dup ID, or reconcile mismatch.
- I7/I8/I9/I11: Deterministic replay hash, token-bucket rate limit, Pydantic atomic hot-reload, `p99 < 1 ms`.
Edge cases tested (`35 passed`, `88%` coverage): informed burst, latency sniper, stuffing storm, flash crash, empty/one-sided/crossed book, duplicate/out-of-order messages, and 20 unseen seeds with `±20%` parameter perturbation.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment**: Docker `python:3.12.7-slim-bookworm` on 4-core WSL2 Linux (`make run` pipeline `72.15s`, total with build `92.3s`).
- **Held-out CI Benchmark** (`8 scenarios × 5 seeds × 60s`):
  - Ours (`balanced`): PnL mean `728.48`, 95% bootstrap CI `[336.25, 1071.03]`, Sharpe `1.557`, max drawdown `524.1`, fill rate `0.0133`, markout(+5) `0.282`, max `|inv|` `10`.
  - Decision latency: `p50 = 51.3 us`, `p95 = 162.2 us`, `p99 = 761.1 us`.
  - Baselines: `fixed_mm` PnL `-26043.63` (Sharpe `-3.966`, max DD `32042.4`); `naive_as` PnL `24431.15` (Sharpe `5.585`, max DD `985.1`, markout `0.064`).
  - Train vs held-out risk-adjusted PnL: train `-848.00` vs held-out `+596.25`.

## 7. Trade-Off Analysis & Scalability Limits
Python 3.12 and a single-threaded event loop prioritize rapid iteration and deterministic testing over raw throughput. At 10x message rate, `OrderBook` matching and Python object dispatch become the bottleneck; remedy: port `OrderBook`/`MatchingEngine` to a Rust/Cython extension, shard instruments across processes, and batch signal updates.

## 8. AI Assistance Audit Log
Tools: Antigravity (Gemini) for scaffolding, test generation, and profiling. Flawed output found: (1) `ASCloneRival` in `src/mm/sim/rivals.py` had unbounded EWMA `sigma2` and reservation skew, causing a feedback loop when its own quote set the touch until `inf - inf` raised `ValueError: cannot convert float NaN to integer` in `test_adversaries.py`; fixed by clamping return updates, `sigma2`, and `delta`. (2) `KillSwitch.on_pnl` initially ran `max()` over a 10,000-item deque every 1 ms step (`70%` of runtime in `cProfile`); replaced with an `O(1)` monotonic deque.
