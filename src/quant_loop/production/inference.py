"""Daily shadow-mode forecast generation.

Produces point-in-time forecasts from the registry champion and writes them to
local Parquet files. **Shadow mode only**: there is no broker integration and
nothing here places orders.

Candidate (LLM-generated) features are recomputed inside the sandbox runner,
exactly as during research; baseline features are computed in-process.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from quant_loop.agent.runner import CandidateRunner
from quant_loop.baselines.features import BASELINE_FEATURES, build_features
from quant_loop.core.data_pit import universe_mask
from quant_loop.core.gatekeeper import check_plugin_output, plugin_input
from quant_loop.core.schemas import KEY_COLUMNS, FilterConfig
from quant_loop.pipeline import FittedModel
from quant_loop.registry.store import ActiveModel, ModelRegistry

CANDIDATE_PREFIX = "cand__"


class ShadowInferenceError(RuntimeError):
    pass


def compute_model_features(
    panel: pl.DataFrame,
    model: ActiveModel,
    runner: CandidateRunner | None = None,
) -> pl.DataFrame:
    """Compute exactly the feature columns ``model`` was trained on, PIT-only."""
    base = plugin_input(panel)
    out = base
    baseline_names = {p.name for p in BASELINE_FEATURES}
    wanted_baseline = [p for p in BASELINE_FEATURES if p.name in model.feature_names]
    if wanted_baseline:
        out, _ = build_features(out, wanted_baseline)
    cand_cols = [f for f in model.feature_names if f.startswith(CANDIDATE_PREFIX)]
    if cand_cols:
        path = model.extra.get("candidate_path")
        if not path or not Path(path).is_file():
            raise ShadowInferenceError(f"candidate source for {model.name} is missing")
        if runner is None:
            raise ShadowInferenceError("a sandbox runner is required for candidate features")
        res = runner.run(Path(path), {"base": base})
        if "base" not in res.outputs:
            raise ShadowInferenceError(f"sandbox failed: {res.failure_summary()[-500:]}")
        feats = check_plugin_output(model.name, res.outputs["base"])
        feats = feats.rename({c: f"{CANDIDATE_PREFIX}{c}" for c in feats.columns[2:]})
        out = out.join(feats, on=list(KEY_COLUMNS), how="left")
    unknown = set(model.feature_names) - baseline_names - set(cand_cols)
    if unknown:
        raise ShadowInferenceError(f"cannot compute features {sorted(unknown)}")
    return out


class ShadowInference:
    def __init__(
        self,
        registry: ModelRegistry,
        output_dir: str | Path,
        runner: CandidateRunner | None = None,
        filters: FilterConfig | None = None,
        quantile: float = 0.2,
    ) -> None:
        self.registry = registry
        self.output_dir = Path(output_dir)
        self.runner = runner
        self.filters = filters or FilterConfig()
        self.quantile = quantile

    def champion(self) -> tuple[ActiveModel, FittedModel]:
        """The registry champion and its fitted model."""
        return self._champion()

    def _champion(self) -> tuple[ActiveModel, FittedModel]:
        champ = self.registry.champion()
        if champ is None:
            raise ShadowInferenceError("no champion in the registry")
        model_path = champ.extra.get("model_path")
        if not model_path:
            raise ShadowInferenceError(f"champion {champ.name} has no stored model")
        return champ, FittedModel.load(model_path)

    def forecast(
        self, panel: pl.DataFrame, dates: Sequence[date] | None = None, write: bool = True
    ) -> pl.DataFrame:
        """Forecasts for ``dates`` (default: the latest date in ``panel``).

        ``panel`` must already be point-in-time (e.g. ``PointInTimeStore.load(as_of=...)``);
        features only use rows up to each forecast date (canary-verified).
        """
        champ, fitted = self._champion()
        feats = universe_mask(compute_model_features(panel, champ, self.runner), self.filters)
        targets = list(dates) if dates else [feats["date"].max()]
        rows = feats.filter(pl.col("date").is_in(targets) & pl.col("in_universe"))
        if rows.height == 0:
            raise ShadowInferenceError(f"no tradable rows on {targets}")
        preds = fitted.predict(rows)
        out = self._bucketed(preds).with_columns(
            pl.lit(champ.name).alias("model"),
            pl.lit(champ.run_id).alias("run_id"),
            pl.lit("shadow").alias("mode"),
            pl.lit(datetime.now(UTC)).alias("generated_at"),
        ).sort("date", "symbol")  # fmt: skip
        if write:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for d in out["date"].unique().sort().to_list():
                day = out.filter(pl.col("date") == d)
                day.write_parquet(self.output_dir / f"forecast_{d}_{champ.name}.parquet")
        return out

    def _bucketed(self, preds: pl.DataFrame) -> pl.DataFrame:
        """Add ``rank_pct`` (per date, 0..1, higher = better) and the long/short/flat bucket."""
        q = self.quantile
        pct = (pl.col("prediction").rank("average").over("date") - 0.5) / pl.len().over("date")
        return preds.with_columns(
            pct.alias("rank_pct"),
            pl.when(pct >= 1 - q).then(pl.lit("long"))
            .when(pct < q).then(pl.lit("short"))
            .otherwise(pl.lit("flat")).alias("bucket"),
        )  # fmt: skip

    def score_day(
        self,
        panel: pl.DataFrame,
        model: ActiveModel,
        fitted: FittedModel,
        day: date,
        include: Sequence[str] = (),
    ) -> pl.DataFrame:
        """Score every tradable symbol on ``day`` with ``model``, plus the ``include`` symbols.

        ``include`` symbols are scored even if the universe filters drop them that day, so a
        single ticker can be ranked against the universe. Returns one row per symbol with the
        model's feature columns, ``prediction``, ``rank_pct`` and ``bucket`` (no file is
        written). Rows with a non-finite prediction are dropped.
        """
        feats = universe_mask(compute_model_features(panel, model, self.runner), self.filters)
        keep = pl.col("in_universe") | pl.col("symbol").is_in(list(include))
        rows = feats.filter((pl.col("date") == day) & keep)
        if rows.height == 0:
            raise ShadowInferenceError(f"no tradable rows on {day}")
        preds = fitted.predict(rows)
        scored = rows.with_columns(preds["prediction"]).filter(pl.col("prediction").is_finite())
        return self._bucketed(scored)

    def load_forecasts(self, model: str | None = None) -> pl.DataFrame:
        files = sorted(self.output_dir.glob("forecast_*.parquet"))
        if not files:
            return pl.DataFrame()
        df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
        return df.filter(pl.col("model") == model) if model else df
