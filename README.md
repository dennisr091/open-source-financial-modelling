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

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs
the OpenMP runtime (`brew install libomp`). Without it, quant-loop warns and runs with Ridge
only.

Clone the repository, create `.venv` with all dependencies, check the setup, and run the
checks:

```bash
git clone https://github.com/dennisr091/open-source-financial-modelling.git quant-loop
cd quant-loop
uv sync --extra ui --extra public-data --extra openbb-screener
uv run quant-loop doctor
uv run ruff check . && uv run mypy src/ && uv run pytest -v
```

The command blocks in this README have no inline `#` comments, so they paste safely into
zsh, the default macOS shell.

Synthetic prices are controlled fake data: they let you test the data pipeline, leakage
checks, backtests, and research loop without network access or a paid market-data account.
They have no real ticker symbols and cannot show whether a strategy works in real markets.

The default config uses real tickers in Shadow & monitoring. OpenBB screens the current US
listings and selects up to 25 by market cap; Yahoo Finance provides historical daily prices.
The configured dates cover prices from 2015 through the latest completed data by default.

```yaml
source:
  kind: yfinance
  screener:
    kind: openbb_nasdaq
    exchange: all
    market_cap: all
    max_symbols: 25
  start_date: "2015-01-02"
  end_date: null
```

Set `screener.kind` to `manual` to use the configured `source.symbols` list instead.
Yahoo Finance is a free-data hook, not a point-in-time institutional dataset: it may omit
delisted companies and its adjusted prices reflect current information. OpenBB's screen
returns current listings, not historical membership. Backtests using these data are
exploratory and survivorship-biased. Use a **separate registry** for real-data baselines so
the app cannot accidentally reuse a champion trained on synthetic prices:

```bash
uv run quant-loop baseline --registry artifacts/registry-openbb
uv run quant-loop shadow --registry artifacts/registry-openbb
uv run quant-loop ui --registry artifacts/registry-openbb
```

Changing the configured symbols to a screener's current results does not make that
historical universe point-in-time. For unbiased historical evaluation, the screener must
provide dated historical membership, including removed and delisted tickers. The `tiingo`
source below does that.

### Delisted stocks with Tiingo (survivorship-bias-free universe)

Yahoo and the OpenBB screen only know today's listings, so a backtest on them never holds a
company that later went bankrupt or was taken over. That flatters the results. The `tiingo`
source fixes this:

- **Who is in the universe.** Tiingo's public listing table gives every US common stock's
  first and last trading day, including delisted ones. quant-loop samples `max_symbols` of
  every stock listed at any time in your date range, by hashing the ticker. The sample never
  looks at prices, size or whether a company survived, so dead companies are included in
  their natural proportion (about 40% of names since 2015). Each stock is in the panel only
  between its listing and delisting dates.
- **What happens at delisting.** A stock that delisted gets one final row (`is_delisted`
  true) on the next weekday after its last trade, so any open position takes the delisting
  return and is then closed. Tiingo has no delisting returns, so they are estimated: a last
  unadjusted close under $2 counts as a failure and loses another 30% (Shumway 1997); other
  delistings (mergers, SPAC liquidations) end at the last price. If you have exact returns
  (e.g. CRSP `DLRET`), put them in a CSV with columns `symbol,delisting_return` and set
  `tiingo.delisting_return.overrides_csv`.
- **Warnings.** No `SurvivorshipBiasWarning` is raised when every sampled stock has data
  through its listing or delisting. If some are missing or stop early, the warning names them.

Get a free API key at [tiingo.com](https://www.tiingo.com) (the free plan allows 500 unique
symbols a month, so `max_symbols` defaults to 450). Keep the key outside the repository,
never in `universe.yaml`: open `~/.config/quant-loop/tiingo.env` in an editor (so the key does
not land in your shell history), add the line `export TIINGO_API_KEY=your-key`, save it, and
make it private:

```bash
chmod 600 ~/.config/quant-loop/tiingo.env
```

Then set `source.kind: tiingo` in `configs/universe.yaml` (the `tiingo:` block holds the
settings) and use a fresh registry:

```bash
source ~/.config/quant-loop/tiingo.env
uv run quant-loop baseline --registry artifacts/registry-tiingo
```

The listing table and every stock's prices are cached under `data/raw/tiingo/` (git-ignored).
Delisted stocks are never downloaded again, and live ones are topped up with only the new
days, so later runs need few requests and a run that hits Tiingo's limit (HTTP 429) can
simply be repeated later. `data/raw/tiingo/membership.parquet` lists who was in the
universe and when. Known limits: a ticker that was later reused by another company is served
only for its current holder, so the older company is left out (a warning says how many);
prices are adjusted with current information, as with Yahoo; and the sample is random, not
the largest companies, because Tiingo has no historical market caps.

### Point-in-time fundamentals from SEC EDGAR (optional)

quant-loop can add five well-known accounting signals to the price features. They are built
from SEC EDGAR's free XBRL company facts, for US filers only:

| feature | what it measures |
|---|---|
| `earnings_yield` | the last 12 months' net income divided by market value |
| `book_to_market` | shareholders' equity divided by market value |
| `gross_profitability` | the last 12 months' gross profit divided by total assets |
| `asset_growth` | growth in total assets over the past year |
| `accruals` | net income minus operating cash flow (last 12 months), divided by total assets |

Every figure is dated by the day it was **filed**, never by the end of the quarter it
describes. A filing counts from the end of its `filed` day (UTC), so the first daily row that
can use it is the next trading day. When a company later restates a number, the original
stays in force until the day the correction is filed; earlier rows never change. Periods are
matched by their real start and end dates, so fiscal years that end in, say, September work
like calendar years. Income and cash-flow items are put on a trailing-twelve-month basis from
annual, year-to-date and quarterly figures. Market value is that day's close times the latest
reported share count; share counts are put on the same split basis as Yahoo's split-adjusted
prices. A ratio is left empty when its newest period ended more than `max_staleness_days`
ago, or when SEC has no US-GAAP facts for the company (foreign filers such as 20-F filers).
Delisted symbols (for example from the Tiingo source) get no fundamentals: SEC's ticker file
maps today's tickers, and a delisted ticker may since belong to another company.

SEC asks automated clients to identify themselves. Set `SEC_USER_AGENT` to a contact SEC can
reach you at (for example an email address); requests are sent as
`quant-loop research <contact>`. Keep it with your other settings, for example in
`~/.config/quant-loop/sur.env`, and quote the value if it contains spaces:

```bash
export SEC_USER_AGENT="you@example.org"
uv run quant-loop baseline --fundamentals --registry artifacts/registry-openbb
```

Requests stay under SEC's limit of 10 per second, and responses are cached under
`data/raw/sec/` (git-ignored) for a day, so later runs download almost nothing. Settings are in
`configs/fundamentals.yaml`; set `enabled: true` there to include fundamentals in every
`quant-loop baseline` run (`--no-fundamentals` turns them off for one run). Baselines with
fundamentals are logged as `baseline_ridge_fund` and `baseline_lightgbm_fund`. `shadow`,
`serve` and `publish` work unchanged; when the model in use was trained with fundamentals,
they fetch the same filings (so `SEC_USER_AGENT` must be set where they run).

`quant-loop loop --fundamentals` also offers the five columns to the research loop's
candidates as inputs. A candidate that lists one in `required_columns` gets it next to the
prices, and the leakage canary scrambles fundamentals after each cutoff as well as prices.

### Local LLM (optional, for the autonomous loop)

Pull any open-weights coding model, then set `proposer.kind: openai_compatible` in
`configs/agent.yaml`:

```bash
ollama pull qwen2.5-coder:7b
```

CI uses a deterministic mock proposer and never needs an LLM.

### Run the pipeline

Run the frozen baselines (a walk-forward test of Ridge and LightGBM; the better one
becomes champion), then write the latest shadow forecasts (no orders) and run a health
check:

```bash
uv run quant-loop baseline --registry artifacts/registry-openbb
uv run quant-loop shadow --registry artifacts/registry-openbb
```

The research loop (propose, validate, sandbox, canary, gate) needs a container engine.
Build the sandbox image once with rootless Podman (the default):

```bash
podman build -f Containerfile.sandbox -t localhost/quant-loop-sandbox:0.1 .
uv run quant-loop loop --iterations 7 --registry artifacts/registry-openbb
```

On macOS, install Podman with `brew install podman`, then run `podman machine init` and
`podman machine start`. With Docker Desktop instead, build with `docker build` (same
arguments) and run the loop with the engine set to Docker:

```bash
docker build -f Containerfile.sandbox -t localhost/quant-loop-sandbox:0.1 .
QUANT_LOOP_SANDBOX_ENGINE=docker uv run quant-loop loop --iterations 7 --registry artifacts/registry-openbb
```

Each run is logged to a local MLflow store under `artifacts/registry-openbb/` (telemetry
disabled). Browse it with
`uv run mlflow ui --backend-store-uri sqlite:///artifacts/registry-openbb/mlflow.db`.

### Interface and plain-language explanations

Start the interface. It opens http://127.0.0.1:8501 and is reachable only from your
machine:

```bash
uv sync --extra ui --extra public-data --extra openbb-screener
uv run quant-loop ui --registry artifacts/registry-openbb
```

The interface has five tabs:

- **Start here:** a short introduction to what quant-loop does, how the pipeline works
  (data, signals, model, honest test, gate), how to use it step by step, a progress
  checklist that tells you the next step, and a glossary of terms in plain language.
- **Overview:** the champion's out-of-sample equity curve, rolling IC, the active models,
  and a plain-language explanation of what the model does.
- **Model lab:** pick signals and windows, choose Ridge or LightGBM, set costs and
  rebalancing, then run a purged walk-forward test against the real promotion gate. Each
  lab run counts as a trial for the deflated-Sharpe luck check, so a lab can't be used to
  p-hack. You can promote a model only if it passed the gate.
- **Research loop:** run the sandboxed loop and browse the experiment memory.
- **Shadow & monitoring:** the latest long/short buckets and a drift and IC health check.

Every number and setting has a ? tooltip that explains it in plain words. Gate verdicts are
shown as a checklist (better, not luck, new, no peeking, within limits) so you can see
which check failed and why. The dark theme in `.streamlit/config.toml` follows the
ui-ux-pro-max guidance for data dashboards: high-contrast text, status shown with an icon
and a label as well as color, and chart lines that also differ in dash style.

The **interpreter** (`quant_loop.explain`) turns the model's maths (coefficients or
importances, IC, Sharpe, drawdown, turnover, cost drag and gate verdict) into plain
English. It uses a deterministic template by default. Turn on "Explain with local LLM" in
the sidebar to have your Ollama/vLLM model rewrite it. The interpreter gives the LLM only
the fact sheet, and falls back to the template if the rewrite contains any number that
isn't in the facts.

### Publish the ranking to Sur (optional)

`quant-loop publish` sends the champion's latest shadow ranking (symbols, scores, buckets)
and its out-of-sample health (IC, net Sharpe, drawdown, turnover) to
[Sur](https://github.com/dennisr091/atalaya), which shows it in its Ideas tab. Nothing else
leaves your machine. It refuses to publish rankings built on synthetic data.

```bash
export SUR_URL=https://sur.nina-labs.workers.dev
export SUR_SIGNALS_TOKEN=the-same-value-as-sur-SIGNALS_TOKEN
export SUR_ACCESS_CLIENT_ID=cloudflare-access-service-token-id
export SUR_ACCESS_CLIENT_SECRET=cloudflare-access-service-token-secret
uv run quant-loop shadow --registry artifacts/registry-openbb
uv run quant-loop publish --registry artifacts/registry-openbb --dry-run
uv run quant-loop publish --registry artifacts/registry-openbb
```

`--dry-run` prints the JSON without sending it. The two `SUR_ACCESS_*` variables are a
Cloudflare Access service token; they are needed only while Sur sits behind Access.

### Run a model for one ticker from Sur (optional)

`quant-loop serve` lets you tap "Correr modelo" on a stock in Sur and get the model's view of
it a minute later. It runs on your machine and polls Sur; Sur never reaches into your machine.

```bash
# same four variables as `publish`
export SUR_URL=https://sur.nina-labs.workers.dev
export SUR_SIGNALS_TOKEN=the-same-value-as-sur-SIGNALS_TOKEN
export SUR_ACCESS_CLIENT_ID=cloudflare-access-service-token-id
export SUR_ACCESS_CLIENT_SECRET=cloudflare-access-service-token-secret
uv run quant-loop serve --registry artifacts/registry-openbb            # poll every 60 s
uv run quant-loop serve --registry artifacts/registry-openbb --once     # one pass, then exit
uv run quant-loop serve --registry artifacts/registry-openbb --interval 30
```

Every `--interval` seconds it asks Sur for queued runs (`GET /api/model-runs/pending`), then
for each one:

- **champion** scores the ticker with the registry's current champion; **baseline** uses the
  frozen baseline from the last `quant-loop baseline` run (the one with the best net Sharpe).
- The ticker is scored on the latest date of the configured universe panel, together with
  every symbol in the universe that day. A ticker outside the universe is downloaded from
  Yahoo Finance and added for that run only, so it can be ranked against the universe.
- It posts back the score, rank, universe size, percentile (100 = best), bucket, the
  model's out-of-sample health and up to eight drivers: the features that pushed the score
  most (LightGBM SHAP contributions, or Ridge coefficient × standardized feature value).

If a run fails, Sur gets `"failed"` and a one-line reason, and the loop moves on. If Sur
can't be reached, results are kept and the loop retries with growing pauses (up to 15
minutes). It never crashes on a network error. The universe panel is downloaded once a day.
Ctrl-C stops it. It refuses to run on synthetic data.

**What the answer means.** It ranks one stock against the rest of the universe today,
by a research model's expected relative return over its horizon. It is not a price target,
not a forecast of the price, and not advice to buy or sell. No orders are placed and no
prices leave your machine.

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
- [x] Real-data adapter with delisted stocks, terminal delisting returns and point-in-time
  membership (Tiingo)
- [x] Fundamentals dated by filing date (point-in-time SEC EDGAR company facts)
- [ ] Next: multi-horizon targets

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every feature and model must pass the leakage
canary tests.

## License

[Apache-2.0](LICENSE)
