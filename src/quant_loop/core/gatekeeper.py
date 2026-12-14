"""Promotion gates, Deflated Sharpe Ratio, leakage canary and core-integrity checks.

IMMUTABLE CORE.

A candidate is promoted only if it *simultaneously*:

1. beats the active baseline on OOS mean rank IC **and** net Sharpe (after costs),
   and clears the absolute floors;
2. has a Deflated Sharpe Ratio p-value below the threshold, with the number of
   trials taken from the cumulative experiment count in agent memory;
3. has OOS prediction correlation below the limit against **every** active model;
4. has zero failures on the future-perturbation canary;
and stays within the turnover / drawdown risk limits.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

from quant_loop.core.backtest import StrategyMetrics
from quant_loop.core.schemas import (
    KEY_COLUMNS,
    PANEL_COLUMNS,
    TARGET_COLUMNS,
    EvaluationReport,
    FeaturePlugin,
    FloatArray,
    PromotionGatesConfig,
)

_N = NormalDist()
_EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- deflated Sharpe


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """E[max SR] over ``n_trials`` independent null strategies (Bailey & López de Prado)."""
    if n_trials <= 1:
        return 0.0
    z1 = _N.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)


def deflated_sharpe_pvalue(
    returns: FloatArray,
    n_trials: int,
    sr_variance: float | None = None,
) -> float:
    """p-value that the (per-period) Sharpe ratio is no better than the best of N null trials.

    ``1 - PSR(SR*)`` where ``SR*`` is the expected maximum Sharpe ratio across
    ``n_trials`` and PSR corrects for sample length, skewness and kurtosis.
    ``sr_variance`` is the cross-trial variance of per-period Sharpe estimates;
    if unknown it defaults to ``1/T``, the variance of the SR estimator under
    the null of i.i.d. normal returns.
    """
    x = np.asarray(returns, dtype=np.float64)
    x = x[np.isfinite(x)]
    t = x.size
    if t < 3:
        return 1.0
    sd = float(np.std(x, ddof=1))
    if sd < 1e-12:
        return 1.0
    sr = float(np.mean(x)) / sd
    z = (x - x.mean()) / x.std()
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    var = sr_variance if sr_variance is not None else 1.0 / t
    sr_star = expected_max_sharpe(max(1, n_trials), var)
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return 1.0
    stat = (sr - sr_star) * math.sqrt(t - 1) / math.sqrt(denom)
    return float(1.0 - _N.cdf(stat))


# --------------------------------------------------------------------------- canary


@dataclass(frozen=True)
class CanaryResult:
    plugin_name: str
    cutoffs: tuple[date, ...]
    failures: tuple[str, ...] = field(default=())

    @property
    def n_failures(self) -> int:
        return len(self.failures)

    @property
    def passed(self) -> bool:
        return not self.failures


def _plugin_input(panel: pl.DataFrame) -> pl.DataFrame:
    """Only point-in-time columns are visible to plugins — never targets."""
    cols = [c for c in PANEL_COLUMNS if c in panel.columns and c not in TARGET_COLUMNS]
    return panel.select(cols).sort(KEY_COLUMNS)


def plugin_input(panel: pl.DataFrame) -> pl.DataFrame:
    """Only point-in-time columns are visible to plugins, never targets."""
    return _plugin_input(panel)


def check_plugin_output(name: str, out: object) -> pl.DataFrame:
    """Enforce the FeaturePlugin output contract on (possibly untrusted) output."""
    if not isinstance(out, pl.DataFrame):
        raise TypeError(f"{name}: compute() must return a polars DataFrame")
    if tuple(out.columns[:2]) != KEY_COLUMNS or len(out.columns) < 3:
        raise ValueError(f"{name}: output must be ['symbol', 'date', <features>...]")
    forbidden = set(out.columns[2:]) & (set(PANEL_COLUMNS) | set(TARGET_COLUMNS))
    if forbidden:
        raise ValueError(f"{name}: output re-emits input/target columns {forbidden}")
    if out.select(pl.struct(KEY_COLUMNS).is_duplicated().any()).item():
        raise ValueError(f"{name}: duplicate (symbol, date) rows in output")
    numeric = [
        c for c in out.columns[2:] if out.schema[c].is_numeric() or out.schema[c] == pl.Boolean
    ]
    if len(numeric) != len(out.columns) - 2:
        raise TypeError(f"{name}: feature columns must be numeric")
    return out.sort(KEY_COLUMNS)


def run_plugin(plugin: FeaturePlugin, panel: pl.DataFrame) -> pl.DataFrame:
    """Run a plugin in-process on PIT columns and enforce its output contract."""
    return check_plugin_output(plugin.name, plugin.compute(_plugin_input(panel)))


def _perturb_after(panel: pl.DataFrame, cutoff: date, rng: np.random.Generator) -> pl.DataFrame:
    """Mutate every numeric/boolean value on rows strictly after ``cutoff``."""
    after = (panel["date"] > cutoff).to_numpy()
    n = panel.height
    updates: list[pl.Series] = []
    for col in ("open", "high", "low", "close", "volume"):
        if col in panel.columns:
            factor = np.where(after, np.exp(rng.normal(0.0, 0.5, n)), 1.0)
            updates.append(pl.Series(col, panel[col].to_numpy() * factor))
    if "is_delisted" in panel.columns:
        flip = after & (rng.random(n) < 0.02)
        updates.append(pl.Series("is_delisted", panel["is_delisted"].to_numpy() ^ flip))
    return panel.with_columns(updates)


def _frames_equal_upto(a: pl.DataFrame, b: pl.DataFrame, cutoff: date) -> list[str]:
    a = a.filter(pl.col("date") <= cutoff).sort(KEY_COLUMNS)
    b = b.filter(pl.col("date") <= cutoff).sort(KEY_COLUMNS)
    if a.height != b.height or a.select(KEY_COLUMNS).equals(b.select(KEY_COLUMNS)) is False:
        return ["row set on or before cutoff changed"]
    problems: list[str] = []
    for col in a.columns[2:]:
        if col not in b.columns:
            problems.append(f"column {col} missing after perturbation")
            continue
        x = a[col].cast(pl.Float64, strict=False).to_numpy()
        y = b[col].cast(pl.Float64, strict=False).to_numpy()
        nan_x, nan_y = np.isnan(x), np.isnan(y)
        if not np.array_equal(nan_x, nan_y):
            problems.append(f"{col}: null pattern changed")
            continue
        m = ~nan_x
        if not np.allclose(x[m], y[m], rtol=1e-9, atol=1e-12):
            k = int(np.argmax(~np.isclose(x[m], y[m], rtol=1e-9, atol=1e-12)))
            problems.append(f"{col}: value changed (e.g. {x[m][k]!r} -> {y[m][k]!r})")
    return problems


def canary_cutoffs(
    panel: pl.DataFrame, max_lookback_days: int, n_cutoffs: int, rng: np.random.Generator
) -> tuple[date, ...]:
    """Random interior cutoffs: after the lookback warm-up, before the final 5% of dates."""
    dates = panel["date"].unique().sort().to_list()
    lo = min(max(max_lookback_days, 1), max(len(dates) - 2, 0))
    hi = max(lo + 1, int(len(dates) * 0.95))
    pool = dates[lo:hi]
    if not pool:
        return ()
    k = min(n_cutoffs, len(pool))
    return tuple(sorted(pool[i] for i in rng.choice(len(pool), size=k, replace=False)))


def make_canary_inputs(
    panel: pl.DataFrame, max_lookback_days: int, n_cutoffs: int = 5, seed: int = 0
) -> tuple[tuple[date, ...], list[pl.DataFrame]]:
    """Cutoffs and the matching future-perturbed PIT panels (computed on the trusted host)."""
    rng = np.random.default_rng(seed)
    base = _plugin_input(panel)
    cutoffs = canary_cutoffs(base, max_lookback_days, n_cutoffs, rng)
    return cutoffs, [_perturb_after(base, c, rng) for c in cutoffs]


def canary_from_outputs(
    name: str,
    cutoffs: tuple[date, ...],
    base_output: pl.DataFrame,
    perturbed_outputs: list[pl.DataFrame | Exception],
) -> CanaryResult:
    """Compare base vs perturbed outputs (all comparisons run on the trusted host)."""
    if not cutoffs:
        return CanaryResult(name, (), ("not enough dates to run the canary",))
    failures: list[str] = []
    for cutoff, out in zip(cutoffs, perturbed_outputs, strict=True):
        if isinstance(out, Exception):
            failures.append(f"cutoff {cutoff}: compute() failed on perturbed data: {out!r}")
            continue
        failures.extend(
            f"cutoff {cutoff}: {p}" for p in _frames_equal_upto(base_output, out, cutoff)
        )
    return CanaryResult(name, cutoffs, tuple(failures))


def future_perturbation_canary(
    plugin: FeaturePlugin,
    panel: pl.DataFrame,
    n_cutoffs: int = 5,
    seed: int = 0,
) -> CanaryResult:
    """Fail if any output on or before a random cutoff ``t`` changes when rows after ``t`` mutate.

    In-process variant for trusted plugins and tests. The autonomous loop uses
    :func:`make_canary_inputs` / :func:`canary_from_outputs` around the sandbox.
    """
    cutoffs, perturbed = make_canary_inputs(panel, plugin.max_lookback_days, n_cutoffs, seed)
    if not cutoffs:
        return CanaryResult(plugin.name, (), ("not enough dates to run the canary",))
    try:
        base = run_plugin(plugin, panel)
    except Exception as exc:  # untrusted code: any failure is a canary failure
        return CanaryResult(plugin.name, cutoffs, (f"compute() raised: {exc!r}",))
    outs: list[pl.DataFrame | Exception] = []
    for p in perturbed:
        try:
            outs.append(run_plugin(plugin, p))
        except Exception as exc:
            outs.append(exc)
    return canary_from_outputs(plugin.name, cutoffs, base, outs)


# --------------------------------------------------------------------------- correlation


def prediction_correlation(a: pl.DataFrame, b: pl.DataFrame) -> float:
    """Mean per-date Spearman correlation of two ``[symbol, date, prediction]`` frames."""
    joined = a.select(*KEY_COLUMNS, pl.col("prediction").alias("_a")).join(
        b.select(*KEY_COLUMNS, pl.col("prediction").alias("_b")), on=KEY_COLUMNS
    )
    daily = (
        joined.group_by("date")
        .agg(pl.corr("_a", "_b", method="spearman").alias("c"), pl.len().alias("n"))
        .filter((pl.col("n") >= 5) & pl.col("c").is_not_nan() & pl.col("c").is_not_null())
    )
    if daily.height == 0:
        return 0.0
    return float(daily["c"].mean())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the gate


class PromotionGate:
    def __init__(self, cfg: PromotionGatesConfig | None = None) -> None:
        self.cfg = cfg or PromotionGatesConfig()

    def evaluate(
        self,
        candidate: StrategyMetrics,
        baseline: StrategyMetrics,
        live_predictions: Mapping[str, pl.DataFrame],
        canary_failures: int,
        n_trials: int,
        sr_variance: float | None = None,
    ) -> EvaluationReport:
        cfg = self.cfg
        reasons: list[str] = []

        # 1. beat the active baseline (and absolute floors)
        bb = cfg.beat_baseline
        if not candidate.mean_oos_ic > baseline.mean_oos_ic + bb.min_ic_improvement:
            reasons.append(
                f"OOS IC {candidate.mean_oos_ic:.4f} does not beat baseline "
                f"{baseline.mean_oos_ic:.4f} (+{bb.min_ic_improvement})"
            )
        if not candidate.net_sharpe > baseline.net_sharpe + bb.min_net_sharpe_improvement:
            reasons.append(
                f"net Sharpe {candidate.net_sharpe:.3f} does not beat baseline "
                f"{baseline.net_sharpe:.3f} (+{bb.min_net_sharpe_improvement})"
            )
        if candidate.mean_oos_ic < bb.min_mean_oos_ic:
            reasons.append(f"OOS IC {candidate.mean_oos_ic:.4f} < floor {bb.min_mean_oos_ic}")
        if candidate.net_sharpe < bb.min_net_sharpe:
            reasons.append(f"net Sharpe {candidate.net_sharpe:.3f} < floor {bb.min_net_sharpe}")

        # 2. deflated Sharpe, adjusted for all trials so far
        pval = deflated_sharpe_pvalue(candidate.net_returns, n_trials, sr_variance)
        if not pval < cfg.deflated_sharpe.max_pvalue:
            reasons.append(
                f"deflated Sharpe p-value {pval:.4f} >= {cfg.deflated_sharpe.max_pvalue} "
                f"(n_trials={n_trials})"
            )

        # 3. correlation against every active model
        corrs = {
            name: prediction_correlation(candidate.predictions, preds)
            for name, preds in live_predictions.items()
        }
        max_corr = max(corrs.values(), default=0.0)
        limit = cfg.correlation.max_prediction_corr_with_live
        for name, c in sorted(corrs.items()):
            if not c < limit:
                reasons.append(
                    f"prediction correlation {c:.3f} with live model {name!r} >= {limit}"
                )

        # 4. leakage canary
        if canary_failures > cfg.leakage.max_canary_failures:
            reasons.append(f"future-perturbation canary failed {canary_failures} time(s)")

        # risk limits
        if candidate.daily_turnover > cfg.risk.max_daily_turnover:
            reasons.append(
                f"daily turnover {candidate.daily_turnover:.3f} > {cfg.risk.max_daily_turnover}"
            )
        if candidate.max_drawdown > cfg.risk.max_drawdown:
            reasons.append(f"max drawdown {candidate.max_drawdown:.3f} > {cfg.risk.max_drawdown}")

        return EvaluationReport(
            experiment_id=candidate.experiment_id,
            mean_oos_ic=candidate.mean_oos_ic,
            ic_ir=candidate.ic_ir,
            net_sharpe=candidate.net_sharpe,
            deflated_sharpe_pvalue=pval,
            max_drawdown=candidate.max_drawdown,
            daily_turnover=candidate.daily_turnover,
            max_corr_with_live=max_corr,
            passed_gate=not reasons,
            rejection_reasons=reasons,
        )


# --------------------------------------------------------------------------- core integrity


def hash_tree(root: str | Path, pattern: str = "*.py") -> dict[str, str]:
    """SHA-256 of every file matching ``pattern`` under ``root`` (relative paths)."""
    base = Path(root)
    return {
        str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(base.rglob(pattern))
        if p.is_file()
    }


class CoreIntegrityError(RuntimeError):
    """The immutable core changed while the autonomous loop was running."""


def verify_core_integrity(expected: Mapping[str, str], root: str | Path | None = None) -> None:
    """Raise :class:`CoreIntegrityError` if any core file was added, removed or modified."""
    actual = hash_tree(root if root is not None else Path(__file__).parent)
    if dict(expected) != actual:
        changed = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
        raise CoreIntegrityError(f"immutable core modified: {changed}")
