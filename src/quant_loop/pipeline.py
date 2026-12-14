"""Experiment orchestration: panel -> features -> purged walk-forward -> metrics -> registry.

Uses only the trusted core for splitting, labelling, evaluation and gating.
"""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from quant_loop import SurvivorshipBiasWarning
from quant_loop.baselines.features import BASELINE_FEATURES, build_features
from quant_loop.baselines.models import (
    LIGHTGBM_HINT,
    ModelKind,
    describe_model,
    lightgbm_available,
    model_factory,
)
from quant_loop.core.backtest import (
    FoldPreprocessor,
    StrategyMetrics,
    evaluate_predictions,
    walk_forward_predict,
)
from quant_loop.core.data_pit import make_target, universe_mask, validate_panel
from quant_loop.core.schemas import (
    KEY_COLUMNS,
    EvaluationConfig,
    FeaturePlugin,
    PromotionGatesConfig,
    Regressor,
    UniverseConfig,
)
from quant_loop.core.splitter import walk_forward_splits
from quant_loop.data.synthetic import generate_panel
from quant_loop.fundamentals.features import fundamental_features
from quant_loop.fundamentals.pit import FundamentalsTable

#: Suffix of baseline runs that include the fundamental features.
FUNDAMENTALS_SUFFIX = "_fund"


@dataclass(frozen=True)
class Configs:
    universe: UniverseConfig
    evaluation: EvaluationConfig
    gates: PromotionGatesConfig

    @classmethod
    def load(cls, config_dir: str | Path = "configs") -> Configs:
        d = Path(config_dir)
        universe = UniverseConfig.from_yaml(d / "universe.yaml")
        if universe.source.kind == "tiingo":
            from quant_loop.data.tiingo import TiingoConfig

            TiingoConfig.model_validate(universe.tiingo)  # fail fast on a bad tiingo: block
        return cls(
            universe=universe,
            evaluation=EvaluationConfig.from_yaml(d / "evaluation.yaml"),
            gates=PromotionGatesConfig.from_yaml(d / "promotion_gates.yaml"),
        )


def load_panel(cfg: UniverseConfig) -> pl.DataFrame:
    """Load the research panel described by ``universe.yaml``."""
    if cfg.source.kind == "synthetic":
        return validate_panel(generate_panel(cfg.synthetic))
    if cfg.source.kind == "parquet":
        from quant_loop.data.adapters import load_byo_parquet

        return load_byo_parquet(cfg.source.parquet_glob, survivorship_free=True)
    if cfg.source.kind == "yfinance":
        from datetime import date, timedelta

        from quant_loop.data.adapters import fetch_yfinance, utc_now
        from quant_loop.data.screeners import openbb_nasdaq_symbols

        start = date.fromisoformat(cfg.source.start_date)
        end = (
            date.fromisoformat(cfg.source.end_date)
            if cfg.source.end_date is not None
            else utc_now().date()
        )
        if cfg.source.screener.kind == "openbb_nasdaq":
            symbols = openbb_nasdaq_symbols(cfg.source.screener)
            warnings.warn(
                "OpenBB Nasdaq screening uses today's listings and market caps. "
                "Historical backtests on this selected universe are survivorship-biased.",
                SurvivorshipBiasWarning,
                stacklevel=2,
            )
        else:
            symbols = list(cfg.source.symbols)
        panel = fetch_yfinance(symbols, start, end + timedelta(days=1))
        return panel.filter(pl.col("known_at") <= utc_now())
    if cfg.source.kind == "tiingo":
        from datetime import date

        from quant_loop.data.adapters import utc_now
        from quant_loop.data.tiingo import TiingoConfig, load_tiingo_panel

        now = utc_now()
        start = date.fromisoformat(cfg.source.start_date)
        end = (
            date.fromisoformat(cfg.source.end_date)
            if cfg.source.end_date is not None
            else now.date()
        )
        result = load_tiingo_panel(TiingoConfig.model_validate(cfg.tiingo), start, end, now=now)
        return result.panel.filter(pl.col("known_at") <= now)
    raise ValueError(f"unsupported data source: {cfg.source.kind}")


@dataclass
class FittedModel:
    """A model fit on all labelled history, used for shadow inference and interpretation."""

    feature_names: list[str]
    preprocessor: FoldPreprocessor
    model: Regressor
    model_kind: str

    def predict(self, frame: pl.DataFrame) -> pl.DataFrame:
        X = frame.select(self.feature_names).to_numpy().astype(np.float64)
        preds = np.asarray(self.model.predict(self.preprocessor.transform(X)), dtype=np.float64)
        return frame.select(KEY_COLUMNS).with_columns(pl.Series("prediction", preds))

    def explain(self) -> dict[str, float]:
        return describe_model(self.model, self.feature_names)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> FittedModel:
        # Only ever used on artifacts this process wrote itself, never on candidate output.
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)  # noqa: S301
        if not isinstance(obj, FittedModel):
            raise TypeError("not a FittedModel artifact")
        return obj


@dataclass
class ExperimentResult:
    name: str
    feature_names: list[str]
    model_kind: str
    metrics: StrategyMetrics
    fitted: FittedModel
    n_folds: int
    params: dict[str, Any] = field(default_factory=dict)

    def metric_dict(self) -> dict[str, float]:
        m = self.metrics
        return {
            "mean_oos_ic": m.mean_oos_ic,
            "ic_ir": m.ic_ir,
            "net_sharpe": m.net_sharpe,
            "gross_sharpe": m.gross_sharpe,
            "max_drawdown": m.max_drawdown,
            "daily_turnover": m.daily_turnover,
            "n_days": float(m.n_days),
            "n_folds": float(self.n_folds),
        }


def build_dataset(
    panel: pl.DataFrame, plugins: Sequence[FeaturePlugin], cfg: Configs
) -> tuple[pl.DataFrame, list[str]]:
    """Labelled, universe-flagged panel with feature columns."""
    labeled = universe_mask(make_target(panel, cfg.evaluation.target), cfg.universe.filters)
    return build_features(labeled, plugins)


def run_experiment(
    name: str,
    dataset: pl.DataFrame,
    feature_names: Sequence[str],
    cfg: Configs,
    model_kind: ModelKind = "ridge",
    factory: Callable[[], Regressor] | None = None,
    model_params: dict[str, Any] | None = None,
) -> ExperimentResult:
    """Purged walk-forward evaluation of one feature set + model on ``dataset``."""
    ev = cfg.evaluation
    factory = factory or model_factory(model_kind, **(model_params or {}))
    universe = dataset.filter(pl.col("in_universe"))
    folds = walk_forward_splits(dataset["date"], ev.walk_forward, ev.target)
    preds = walk_forward_predict(universe, feature_names, factory, folds, ev.preprocessing)
    metrics = evaluate_predictions(name, preds.select(*KEY_COLUMNS, "prediction"), dataset, ev)

    train = universe.filter(pl.col("target").is_not_null())
    X = train.select(list(feature_names)).to_numpy().astype(np.float64)
    prep = FoldPreprocessor(ev.preprocessing.winsorize_quantiles).fit(X)
    final = factory()
    set_dates = getattr(final, "set_fit_dates", None)
    if callable(set_dates):
        set_dates(train["date"].to_numpy())
    final.fit(prep.transform(X), train["target"].to_numpy().astype(np.float64))
    fitted = FittedModel(list(feature_names), prep, final, model_kind)
    return ExperimentResult(
        name=name,
        feature_names=list(feature_names),
        model_kind=model_kind,
        metrics=metrics,
        fitted=fitted,
        n_folds=len(folds),
        params={"model_kind": model_kind, **(model_params or {})},
    )


def log_and_register(
    result: ExperimentResult,
    registry: Any,
    promote_as: str | None = None,
    report: Any = None,
    texts: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Log to MLflow, persist the fitted model, optionally promote."""
    run_id: str = registry.log_experiment(
        result.name,
        params={**result.params, "features": ",".join(result.feature_names)},
        metrics=result.metric_dict(),
        predictions=result.metrics.predictions,
        report=report,
        tags={"quant_loop.model_kind": result.model_kind},
        texts=texts,
    )
    model_path = Path(registry.root) / "models" / f"{run_id}.pkl"
    result.fitted.save(model_path)
    if promote_as:
        registry.promote(
            result.name,
            run_id,
            result.feature_names,
            result.model_kind,
            role=promote_as,
            extra={"model_path": str(model_path), **result.metric_dict(), **(extra or {})},
        )
    return run_id


def run_baselines(
    cfg: Configs,
    registry: Any,
    panel: pl.DataFrame | None = None,
    model_kinds: Sequence[ModelKind] | None = None,
    fundamentals: FundamentalsTable | None = None,
) -> dict[str, ExperimentResult]:
    """Evaluate the frozen baselines; the best (by net Sharpe) becomes champion if none exists.

    By default Ridge and LightGBM; LightGBM is skipped with a warning if its native library
    cannot be loaded (e.g. macOS without ``libomp``). With ``fundamentals``, the point-in-time
    fundamental features are added to the price features and the runs are named
    ``baseline_<model>_fund``.
    """
    kinds: Sequence[ModelKind]
    if model_kinds is not None:
        kinds = model_kinds
    elif lightgbm_available():
        kinds = ("ridge", "lightgbm")
    else:
        warnings.warn(LIGHTGBM_HINT, RuntimeWarning, stacklevel=2)
        kinds = ("ridge",)
    panel = panel if panel is not None else load_panel(cfg.universe)
    plugins: list[FeaturePlugin] = list(BASELINE_FEATURES)
    suffix = ""
    if fundamentals is not None:
        plugins.extend(fundamental_features(fundamentals))
        suffix = FUNDAMENTALS_SUFFIX
    dataset, cols = build_dataset(panel, plugins, cfg)
    results = {
        f"baseline_{kind}{suffix}": run_experiment(
            f"baseline_{kind}{suffix}", dataset, cols, cfg, kind
        )
        for kind in kinds
    }
    best = max(results, key=lambda k: results[k].metrics.net_sharpe)
    has_champion = registry.champion() is not None
    for key, res in results.items():
        log_and_register(
            res, registry, promote_as="champion" if key == best and not has_champion else None
        )
    return results
