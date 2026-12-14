# Contributing to quant-loop

Thanks for helping. quant-loop is only useful if its results can be trusted, so the rules
below are strict on purpose.

## Ground rules

1. **Every feature and model must pass the leakage canary tests.** That means
   `tests/test_leakage.py`: future-perturbation over randomized cutoffs. New
   `FeaturePlugin`s are picked up automatically. A PR that weakens, skips or `xfail`s a
   leakage test will not be merged.
2. **The immutable core is a separate review class.** Changes under `src/quant_loop/core/`
   or to `configs/promotion_gates.yaml` / `configs/evaluation.yaml` need:
   - a clear rationale in the PR description,
   - tests that show the change does not loosen leakage protection, and
   - approval from a maintainer other than the author.
   Lowering a gate threshold or a cost assumption must be justified with evidence, never
   with "my model passes now".
3. **No proprietary dependencies.** Runtime and dev dependencies must use OSI-approved
   licenses compatible with Apache-2.0. No paid APIs are required by default.
4. **No real-money claims.** Do not post live P&L or "this makes money" claims in issues or
   PRs. See [DISCLAIMER.md](DISCLAIMER.md).
5. **Security issues** go through private reporting, as described in
   [SECURITY.md](SECURITY.md).

## Development setup

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest -v
```

CI runs exactly these commands on every PR, and all of them must pass.

## Writing a FeaturePlugin

A plugin implements the `FeaturePlugin` protocol from `quant_loop.core.schemas`:

```python
import polars as pl


class Momentum20:
    name = "mom_20"
    required_columns = ("close",)
    max_lookback_days = 20

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        # df is long-format, sorted by ["symbol", "date"], point-in-time columns only.
        return df.select(
            "symbol",
            "date",
            (pl.col("close") / pl.col("close").shift(20).over("symbol") - 1).alias(self.name),
        )
```

Rules for plugins:

- Use only trailing information: positive `shift(n)` and trailing `rolling_*` windows.
  Never use negative shifts, full-sample statistics, or cross-sectional operations that
  mix in rows from later dates.
- `max_lookback_days` must cover the longest trailing window you use.
- Return exactly `["symbol", "date", <feature columns>]`.
- No I/O, network, randomness without a fixed seed, or global state.

## Pull request checklist

- [ ] `ruff check`, `ruff format --check`, `mypy src/` and `pytest` pass locally
- [ ] New features/models are covered by the leakage canary tests
- [ ] No changes to the immutable core, or, if there are, a rationale plus a second approver
- [ ] Docs and configs updated where behaviour changed
- [ ] No new proprietary or non-OSI dependency

## Commit style

Use short imperative subject lines, such as `Add purged K-fold embargo test`, and reference
issues where relevant.

By contributing, you agree that your contributions are licensed under Apache-2.0.
