"""Reference models: Ridge and LightGBM, plus in-fold Optuna tuning on purged K-fold.

Every model is deterministic (fixed seeds, single-threaded LightGBM) so that
walk-forward results are reproducible run-to-run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import Ridge

from quant_loop.core.schemas import FloatArray, Regressor
from quant_loop.core.splitter import purged_kfold_splits

ModelKind = Literal["ridge", "lightgbm"]

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
}


def make_ridge(alpha: float = 10.0) -> Regressor:
    model: Regressor = Ridge(alpha=alpha)
    return model


LIGHTGBM_HINT = (
    "LightGBM could not be loaded. On macOS it needs the OpenMP runtime: `brew install libomp`. "
    "Without it quant-loop runs with Ridge only."
)


def lightgbm_available() -> bool:
    """True if LightGBM's native library loads (on macOS it needs ``libomp``)."""
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def make_lightgbm(params: dict[str, Any] | None = None, seed: int = 0) -> Regressor:
    try:
        from lightgbm import LGBMRegressor
    except (ImportError, OSError) as exc:
        raise RuntimeError(LIGHTGBM_HINT) from exc

    p = {**DEFAULT_LGBM_PARAMS, **(params or {})}
    model: Regressor = LGBMRegressor(
        **p, random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1
    )
    return model


def model_factory(kind: ModelKind, **kwargs: Any) -> Callable[[], Regressor]:
    """Zero-argument factory for ``walk_forward_predict``."""
    if kind == "ridge":
        return lambda: make_ridge(**kwargs)
    if kind == "lightgbm":
        return lambda: make_lightgbm(**kwargs)
    raise ValueError(f"unknown model kind: {kind}")


def _mean_daily_ic(pred: FloatArray, y: FloatArray, dates: npt.NDArray[Any]) -> float:
    ics: list[float] = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 5:
            continue
        a = np.argsort(np.argsort(pred[m])).astype(np.float64)
        b = np.argsort(np.argsort(y[m])).astype(np.float64)
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        ics.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(ics)) if ics else 0.0


@dataclass
class TunedRegressor:
    """Tunes hyper-parameters with Optuna on purged K-fold *inside* the training fold.

    ``walk_forward_predict`` passes the training dates via ``set_fit_dates`` so
    the inner split can be purged; the outer test block is never seen.
    """

    kind: ModelKind = "ridge"
    n_trials: int = 10
    n_splits: int = 3
    purge_days: int = 5
    embargo_days: int = 5
    seed: int = 0
    best_params_: dict[str, Any] = field(default_factory=dict)
    _dates: npt.NDArray[Any] | None = None
    _model: Regressor | None = None

    def set_fit_dates(self, dates: npt.NDArray[Any]) -> None:
        self._dates = np.asarray(dates)

    def _build(self, params: dict[str, Any]) -> Regressor:
        if self.kind == "ridge":
            return make_ridge(**params)
        return make_lightgbm(params, seed=self.seed)

    def _suggest(self, trial: Any) -> dict[str, Any]:
        if self.kind == "ridge":
            return {"alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True)}
        return {
            "num_leaves": trial.suggest_int("num_leaves", 4, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 500, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        }

    def fit(self, X: FloatArray, y: FloatArray) -> TunedRegressor:
        import optuna

        if self._dates is None or len(self._dates) != len(y):
            raise ValueError("TunedRegressor needs set_fit_dates() with one date per row")
        dates = self._dates
        folds = purged_kfold_splits(
            dates.tolist(), self.n_splits, self.purge_days, self.embargo_days, self.purge_days
        )
        masks = [
            (np.isin(dates, np.array(f.train_dates)), np.isin(dates, np.array(f.test_dates)))
            for f in folds
        ]

        def objective(trial: Any) -> float:
            params = self._suggest(trial)
            scores = []
            for tr, te in masks:
                m = self._build(params)
                m.fit(X[tr], y[tr])
                scores.append(_mean_daily_ic(np.asarray(m.predict(X[te])), y[te], dates[te]))
            return float(np.mean(scores))

        logging.getLogger("optuna").setLevel(logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed)
        )
        study.optimize(objective, n_trials=self.n_trials)
        self.best_params_ = dict(study.best_params)
        self._model = self._build(self.best_params_)
        self._model.fit(X, y)
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        if self._model is None:
            raise RuntimeError("TunedRegressor is not fitted")
        return np.asarray(self._model.predict(X), dtype=np.float64)


def describe_model(model: Any, feature_names: list[str]) -> dict[str, float]:
    """Feature -> coefficient (linear) or normalised gain importance (trees)."""
    inner = getattr(model, "_model", None) or model
    if hasattr(inner, "coef_"):
        return {f: float(c) for f, c in zip(feature_names, np.ravel(inner.coef_), strict=True)}
    if hasattr(inner, "booster_"):
        gain = np.asarray(inner.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = gain.sum() or 1.0
        return {f: float(g / total) for f, g in zip(feature_names, gain, strict=True)}
    return {}
