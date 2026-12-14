"""Automated future-perturbation canary tests.

Every registered FeaturePlugin is run through the canary with several random
seeds (=> randomized cutoffs). Known-leaky reference plugins must be caught.
The full walk-forward pipeline is also checked: perturbing the future must not
change a fold's fitted model or its out-of-sample predictions.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Ridge

from quant_loop.core.backtest import walk_forward_predict
from quant_loop.core.data_pit import make_target
from quant_loop.core.gatekeeper import _perturb_after, future_perturbation_canary, run_plugin
from quant_loop.core.schemas import FeaturePlugin, WalkForwardConfig
from quant_loop.core.splitter import walk_forward_splits

# --------------------------------------------------------------------------- reference plugins


class _Base:
    name = "x"
    required_columns: tuple[str, ...] = ("close",)
    max_lookback_days = 20
    expr: Callable[[], pl.Expr]

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select("symbol", "date", type(self).expr().alias(self.name))


class GoodMomentum(_Base):
    name = "good_mom"

    @staticmethod
    def expr() -> pl.Expr:
        return pl.col("close") / pl.col("close").shift(20).over("symbol") - 1


class GoodVolatility(_Base):
    name = "good_vol"

    @staticmethod
    def expr() -> pl.Expr:
        r = pl.col("close") / pl.col("close").shift(1).over("symbol") - 1
        return r.rolling_std(20).over("symbol")


class GoodCrossSectionalRank(_Base):
    """Cross-sectional ops are fine as long as they group by date."""

    name = "good_xs_rank"

    @staticmethod
    def expr() -> pl.Expr:
        mom = pl.col("close") / pl.col("close").shift(5).over("symbol") - 1
        return mom.rank().over("date")


class LeakyNegativeShift(_Base):
    name = "leaky_shift"

    @staticmethod
    def expr() -> pl.Expr:
        return pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1


class LeakyCenteredWindow(_Base):
    name = "leaky_center"

    @staticmethod
    def expr() -> pl.Expr:
        return pl.col("close").rolling_mean(11, center=True).over("symbol")


class LeakyFullSampleZscore(_Base):
    name = "leaky_zscore"

    @staticmethod
    def expr() -> pl.Expr:
        c = pl.col("close")
        return ((c - c.mean()) / c.std()).over("symbol")


class LeakyLastValue(_Base):
    name = "leaky_last"

    @staticmethod
    def expr() -> pl.Expr:
        return pl.col("close").last().over("symbol") / pl.col("close")


class LeakyDelistingFlag(_Base):
    """Knowing a symbol will delist later is look-ahead."""

    name = "leaky_will_delist"
    required_columns = ("is_delisted",)

    @staticmethod
    def expr() -> pl.Expr:
        return pl.col("is_delisted").any().over("symbol").cast(pl.Float64)


GOOD: list[type[_Base]] = [GoodMomentum, GoodVolatility, GoodCrossSectionalRank]
LEAKY: list[type[_Base]] = [
    LeakyNegativeShift,
    LeakyCenteredWindow,
    LeakyFullSampleZscore,
    LeakyLastValue,
    LeakyDelistingFlag,
]


def registered_plugins() -> list[FeaturePlugin]:
    """All plugins shipped by the project (auto-discovered as later phases add them)."""
    plugins: list[FeaturePlugin] = []
    try:
        mod: Any = importlib.import_module("quant_loop.baselines.features")
    except ModuleNotFoundError:
        return plugins
    plugins.extend(getattr(mod, "BASELINE_FEATURES", ()))
    return plugins


SEEDS = [0, 1, 2]


# --------------------------------------------------------------------------- plugin canaries


@pytest.mark.parametrize("plugin_cls", GOOD, ids=lambda c: c.name)
@pytest.mark.parametrize("seed", SEEDS)
def test_trailing_plugins_pass(
    plugin_cls: type[_Base], seed: int, small_panel: pl.DataFrame
) -> None:
    plugin = plugin_cls()
    assert isinstance(plugin, FeaturePlugin)
    res = future_perturbation_canary(plugin, small_panel, n_cutoffs=5, seed=seed)
    assert res.passed, res.failures
    assert len(res.cutoffs) == 5


@pytest.mark.parametrize("plugin_cls", LEAKY, ids=lambda c: c.name)
def test_leaky_plugins_are_caught(plugin_cls: type[_Base], small_panel: pl.DataFrame) -> None:
    res = future_perturbation_canary(plugin_cls(), small_panel, n_cutoffs=5, seed=0)
    assert not res.passed
    assert res.n_failures >= 1


def test_registered_plugins_pass_canary(small_panel: pl.DataFrame) -> None:
    for plugin in registered_plugins():
        assert isinstance(plugin, FeaturePlugin), plugin
        for seed in SEEDS:
            res = future_perturbation_canary(plugin, small_panel, n_cutoffs=5, seed=seed)
            assert res.passed, (plugin.name, res.failures)


def test_crashing_plugin_counts_as_failure(small_panel: pl.DataFrame) -> None:
    class Boom(_Base):
        name = "boom"

        def compute(self, df: pl.DataFrame) -> pl.DataFrame:
            raise RuntimeError("nope")

    assert not future_perturbation_canary(Boom(), small_panel).passed


def test_plugins_never_see_targets(small_panel: pl.DataFrame) -> None:
    seen: list[str] = []

    class Spy(GoodMomentum):
        def compute(self, df: pl.DataFrame) -> pl.DataFrame:
            seen.extend(df.columns)
            return super().compute(df)

    run_plugin(Spy(), make_target(small_panel))
    assert not {"fwd_ret", "fwd_excess_ret", "target"} & set(seen)
    assert seen[:2] == ["symbol", "date"]


def test_output_contract_enforced(small_panel: pl.DataFrame) -> None:
    class Reemit(_Base):
        name = "close"

        @staticmethod
        def expr() -> pl.Expr:
            return pl.col("close")

    with pytest.raises(ValueError, match="re-emits"):
        run_plugin(Reemit(), small_panel)


# --------------------------------------------------------------------------- pipeline canary


def _features(panel: pl.DataFrame) -> pl.DataFrame:
    labeled = make_target(panel)
    feats = [run_plugin(cls(), panel) for cls in GOOD]
    for f in feats:
        labeled = labeled.join(f, on=["symbol", "date"], how="left")
    return labeled


class RecordingRidge(Ridge):  # type: ignore[misc]
    fits: list[tuple[int, str]] = []  # noqa: RUF012

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> RecordingRidge:
        digest = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.asarray(y).tobytes())
        RecordingRidge.fits.append((len(y), digest.hexdigest()))
        return super().fit(X, y)  # type: ignore[no-any-return]


def test_walk_forward_fold_is_immune_to_future(small_panel: pl.DataFrame) -> None:
    wf = WalkForwardConfig(min_train_days=200, test_days=40, step_days=40, purge_days=5)
    folds = walk_forward_splits(small_panel["date"], wf)
    fold = folds[1]
    cols = [cls.name for cls in GOOD]

    def run(panel: pl.DataFrame) -> tuple[pl.DataFrame, tuple[int, str]]:
        RecordingRidge.fits = []
        preds = walk_forward_predict(_features(panel), cols, RecordingRidge, [fold])
        return preds, RecordingRidge.fits[0]

    base_preds, base_fit = run(small_panel)
    rng = np.random.default_rng(42)

    # (a) mutate everything from the first test date on: the fitted model must not change
    day_before_test = max(d for d in small_panel["date"].unique() if d < fold.test_start)
    _, fit_a = run(_perturb_after(small_panel, day_before_test, rng))
    assert fit_a == base_fit

    # (b) mutate everything after the test block: OOS predictions must not change
    preds_b, _ = run(_perturb_after(small_panel, fold.test_end, rng))
    assert preds_b.equals(base_preds)


def test_without_purge_future_leaks_into_training(small_panel: pl.DataFrame) -> None:
    """Sanity check of the test itself: with purge < horizon, labels reach the test block."""
    from quant_loop.core.splitter import Fold

    dates = small_panel["date"].unique().sort().to_list()
    leaky = Fold(0, tuple(dates[:200]), tuple(dates[201:240]))  # gap of 1 day only
    cols = [cls.name for cls in GOOD]
    RecordingRidge.fits = []
    walk_forward_predict(_features(small_panel), cols, RecordingRidge, [leaky])
    base = RecordingRidge.fits[0]
    RecordingRidge.fits = []
    perturbed = _perturb_after(small_panel, dates[200], np.random.default_rng(1))
    walk_forward_predict(_features(perturbed), cols, RecordingRidge, [leaky])
    assert RecordingRidge.fits[0] != base
