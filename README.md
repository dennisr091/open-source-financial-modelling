# quant-loop

> **⚠️ RESEARCH ONLY. NOT FINANCIAL ADVICE.** quant-loop is an experimental research
> tool. It does not place orders, and nothing it produces is a recommendation to buy or
> sell any security. Backtests are not predictive of future results. Read
> [DISCLAIMER.md](DISCLAIMER.md) before using it.

**quant-loop** is a 100% open-source, autonomous quantitative research pipeline for
cross-sectional stock return forecasting. A local open-weights LLM proposes new
features. Each one is statically checked, run in a network-less sandbox, tested
for leakage and walk-forward evaluated, then judged by promotion gates it cannot edit.

Status: **v0.1 pre-alpha. Phase 1 (scaffold and CI) is done.** See the [roadmap](#roadmap).

## Why the trust boundary matters

Financial returns are non-stationary and have a very low signal-to-noise ratio. A naive
self-improving system *will* overfit, leak future information, or game its own metric.
quant-loop enforces a strict boundary between two zones:

| Zone | Paths | Who may change it |
|------|-------|-------------------|
| **Immutable core** | `src/quant_loop/core/`, `data/snapshots/`, `data/vault_holdout/` | Humans, via reviewed PRs only |
| **Mutable workspace** | `workspace/candidates/` | The autonomous loop |

- The core holds point-in-time data access, purged walk-forward splitting, cost-aware
  backtesting and promotion gates. Inside the sandbox it is mounted **read-only**, and the
  loop checks the core's hashes on every iteration.
- `data/vault_holdout/` is never mounted into the sandbox and never read by the loop.
- Candidate code must pass an **AST validator** that bans I/O, network, process and `os`
  imports, `eval`/`exec`/`open`, and look-ahead `.shift(-n)`. It then runs in a
  **rootless, `--network=none`, read-only container** with CPU, RAM, PID and wall-clock caps.
  See [SECURITY.md](SECURITY.md).

## Architecture

```text
               ┌──────────────── mutable workspace ────────────────┐
  memory.py ──▶│ proposer.py (local Ollama/vLLM)  ──▶  candidate.py │
     ▲         └───────────────────────────┬────────────────────────┘
     │                                     ▼
     │                         validator.py (AST checks)
     │                                     ▼
     │                 runner.py: podman --network=none --read-only
     │                (inputs prepared by host :ro, no snapshot, no vault)
     │                                     ▼  feature values only
     │   ┌──────────────────────── immutable core ────────────────────────┐
     └───│ data_pit → splitter (purged WF) → backtest (net of costs)      │
         │                → gatekeeper (IC, net Sharpe, DSR, corr, canary)│
         └───────────────────────────────┬────────────────────────────────┘
                                         ▼
                     registry/store.py (MLflow champion/challenger)
                                         ▼
                     production/inference.py (shadow) + monitor.py (IC, PSI)
                                         ▼
                     explain/ (plain-language model card) + ui/ (Streamlit)
```

### Data contract

Long-format Parquet, one row per `(symbol, date)`:

| column | type | meaning |
|---|---|---|
| `symbol` | str | identifier |
| `date` | date | trading session |
| `known_at` | datetime (UTC) | earliest time the row was observable. Every query filters `known_at <= as_of` |
| `open`, `high`, `low`, `close` | float64 | prices |
| `volume` | float64 | shares traded |
| `is_delisted` | bool | `true` on the symbol's final row |

### Evaluation protocol (defaults in `configs/`)

- **Target:** 5-day forward return minus the cross-sectional mean, ranked cross-sectionally.
- **Splits:** expanding or rolling walk-forward, with a purge gap of at least 5 days (the
  horizon) and an embargo. Scalers are fit strictly inside each training fold.
- **Costs:** 5–10 bps per side (commission plus slippage) on traded notional.
- **Promotion gate.** A candidate is promoted only if it meets all four conditions at once:
  1. Its OOS rank IC **and** net Sharpe beat the active baseline.
  2. Its Deflated Sharpe Ratio p-value is below 0.05, counting every trial in agent memory.
  3. Its prediction correlation with **every** active model is below 0.70.
  4. It has zero failures on the future-perturbation canary.

## Quickstart

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/dennisr091/open-source-financial-modelling.git quant-loop
cd quant-loop
uv sync                       # creates .venv with runtime + dev dependencies
uv run quant-loop doctor      # validates configs, detects podman/docker
uv run ruff check . && uv run mypy src/ && uv run pytest -v
```

The optional public-data hooks are **not** survivorship-bias-free, and using them emits a
`SurvivorshipBiasWarning`:

```bash
uv sync --extra public-data
```

### Local LLM (optional, for the autonomous loop)

```bash
ollama pull qwen2.5-coder:7b      # or any open-weights coding model
# then set proposer.kind: openai_compatible in configs/agent.yaml
```

CI uses a deterministic mock proposer and never needs an LLM.

### Run the pipeline

```bash
# 1. build the sandbox image once (rootless podman by default; docker also works)
podman build -f Containerfile.sandbox -t localhost/quant-loop-sandbox:0.1 .

uv run quant-loop baseline        # walk-forward Ridge + LightGBM, promote the champion
uv run quant-loop loop --iterations 7      # propose -> validate -> sandbox -> canary -> gate
uv run quant-loop shadow          # write the latest forecasts (no orders) + health check
```

Each run is logged to a local MLflow store under `artifacts/registry/` (telemetry disabled). Browse it with
`uv run mlflow ui --backend-store-uri sqlite:///artifacts/registry/mlflow.db`.

### Interface and plain-language explanations

```bash
uv sync --extra ui
uv run quant-loop ui              # opens http://127.0.0.1:8501 (local only)
```

The interface has four tabs:

- **Overview:** the champion's out-of-sample equity curve, rolling IC, the active models,
  and a plain-language explanation of what the model does.
- **Model lab:** pick signals and windows, choose Ridge or LightGBM, set costs and
  rebalancing, then run a purged walk-forward test against the real promotion gate. Each
  lab run counts as a trial for the deflated-Sharpe luck check, so a lab can't be used to
  p-hack. You can promote a model only if it passed the gate.
- **Research loop:** run the sandboxed loop and browse the experiment memory.
- **Shadow & monitoring:** the latest long/short buckets and a drift and IC health check.

The **interpreter** (`quant_loop.explain`) turns the model's maths (coefficients or
importances, IC, Sharpe, drawdown, turnover, cost drag and gate verdict) into plain
English. It uses a deterministic template by default. Turn on "Explain with local LLM" in
the sidebar to have your Ollama/vLLM model rewrite it. The interpreter gives the LLM only
the fact sheet, and falls back to the template if the rewrite contains any number that
isn't in the facts.

## Roadmap

- [x] **Phase 1:** open-source scaffold, CI, configs, governance docs
- [x] **Phase 2:** synthetic data generator, PIT loader, purged splitter, backtester,
  gatekeeper, plus leakage, splitter and gate tests
- [x] **Phase 3:** frozen baselines (momentum, volatility, liquidity; Ridge and
  LightGBM) and an MLflow registry
- [x] **Phase 4:** sandboxed autonomous loop (validator, memory, runner, proposer,
  `Containerfile.sandbox`)
- [x] **Phase 5:** shadow-mode inference, plus drift monitoring (rolling rank IC and PSI)
- [x] **Phase 6:** plain-language model interpreter (template, or an optional local LLM
  with a hallucination guard) and a local Streamlit interface
- [ ] Next: real-data adapters with delisting coverage, fundamentals with filing-date PIT,
  and multi-horizon targets

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every feature and model must pass the leakage
canary tests.

## License

[Apache-2.0](LICENSE)
