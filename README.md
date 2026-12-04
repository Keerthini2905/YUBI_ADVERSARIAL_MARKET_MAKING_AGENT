# Adversarial Market-Making Agent (Yubi Challenge — Problem 3)

## Quick Start (One Command)

```bash
make run
```

`make run` builds the `yubi-mm` Docker image (`python:3.12.7-slim-bookworm`) and runs `python -m mm.cli run-all`, executing the invariant self-check, 8-scenario CI benchmark against baselines, toxicity ablation, round-robin Elo league, and report generation (`out/report.json`, `out/report.html`, `out/league.json`, `out/replay_sample.json`) in **~92s** (`72.15s` pipeline runtime).

## Architecture Flow

```text
  Market Data (1 ms SimEngine / WsJsonAdapter)
       │
       ▼
  MarketMakerAgent (src/mm/strategy/)
   ├── Micro-price + Avellaneda-Stoikov quoting (quoting.py)
   ├── Online EWMA sigma^2 & fill-intensity k (estimators.py)
   ├── O(1) Toxicity Engine: OFI, VPIN, trade-sign, +1/+5/+20 markout, hysteresis ladder (toxicity.py)
   └── Regime Classifier: CALM / VOLATILE / TRENDING scaling (regime.py)
       │
       ▼  (Non-bypassable)
  Independent RiskGate & KillSwitch (src/mm/risk/)
   ├── I1: |pos| + resting <= Q_max, notional, order size
   ├── I5: price band, bid < ask, no self-cross
   ├── I6/I10: drawdown, window loss, stale data, reject storm, dup-ID, reconcile
   └── I8: token-bucket rate limit
       │
       ▼
  ExchangeAdapter Port (src/mm/adapters/)
   ├── SimAdapter -> MatchingEngine & Price-Time OrderBook -> Integer Ledger (I2, I3, I4)
   └── WsJsonAdapter -> config/protocol.json WebSocket JSON exchange
```

## Targets & CLI Commands

- **Run full test suite with coverage (inside Docker)**:
  ```bash
  make test
  ```
  Verified: **35 passed in 44.64s**, **88% coverage** on `src/`.
- **Run full 30-seed × 600s benchmark**:
  ```bash
  make bench
  ```
- **Launch offline Dark-Ledger Dashboard (`http://localhost:8000`)**:
  ```bash
  make ui
  ```
- **Calibrate parameters on training seeds & evaluate held-out**:
  ```bash
  docker run --rm -v "$(pwd)/config:/app/config" yubi-mm python -m mm.cli calibrate
  ```
- **Deterministic event-log replay**:
  ```bash
  docker run --rm -v "$(pwd)/out:/app/out" yubi-mm python -m mm.cli replay --log out/replay_sample.json
  ```
- **Live tournament WebSocket mode**:
  ```bash
  docker run --rm yubi-mm python -m mm.cli live --ws-url ws://host.docker.internal:9000/ws
  ```

## Verified CI Benchmark Snapshot (`out/report.json`)

| Metric | Ours (`balanced`) | `fixed_mm` | `naive_as` |
| :--- | :---: | :---: | :---: |
| PnL Mean [95% CI] | `728.48` `[336.25, 1071.03]` | `-26043.63` `[-50113.56, -5055.23]` | `24431.15` `[14754.68, 35550.01]` |
| Mean Max Drawdown | `524.1` | `32042.4` | `985.1` |
| Mean Sharpe | `1.557` | `-3.966` | `5.585` |
| Max `|Inventory|` (`Q_max=40`) | `10` | `43` (breach) | `27` |
| Mean Markout (+5) | `0.282` | `0.069` | `0.064` |

- **Ablation (informed-burst & flash-crash)**: Toxicity ON = `1454.25` mean PnL (`+17.108` markout) vs Toxicity OFF = `142.75` mean PnL (`-0.092` markout).
- **Decision Latency**: `p50 = 51.3 us`, `p95 = 162.2 us`, `p99 = 761.1 us` (< 1 ms target).
