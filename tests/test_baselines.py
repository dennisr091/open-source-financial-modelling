from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from quant_loop.baselines.features import (
    BASELINE_FEATURES,
    Momentum,
    ShortTermReversal,
    Volatility,
    build_features,
)
from quant_loop.baselines.models import (
    LIGHTGBM_HINT,
    TunedRegressor,
    describe_model,
    lightgbm_available,
    make_lightgbm,
    make_ridge,
    model_factory,
)
from quant_loop.core.gatekeeper import run_plugin
from quant_loop.core.schemas import FeaturePlugin


def test_all_baselines_satisfy_protocol() -> None:
    names = [p.name for p in BASELINE_FEATURES]
    assert len(names) == len(set(names))
    for p in BASELINE_FEATURES:
        assert isinstance(p, FeaturePlugin)
        assert p.max_lookback_days > 0


def test_momentum_values(small_panel: pl.DataFrame) -> None:
    sym = small_panel["symbol"][0]
    s = small_panel.filter(pl.col("symbol") == sym)
    out = run_plugin(Momentum(20, 5), s)
    c = s["close"].to_numpy()
    expected = c[15:-5] / c[:-20] - 1
    np.testing.assert_allclose(out["mom_20_5"].to_numpy()[20:], expected)
    assert out["mom_20_5"].head(20).is_null().all()


def test_reversal_and_vol(small_panel: pl.DataFrame) -> None:
    sym = small_panel["symbol"][0]
    s = small_panel.filter(pl.col("symbol") == sym)
    c = s["close"].to_numpy()
    rev = run_plugin(ShortTermReversal(5), s)["rev_5"].to_numpy()
    np.testing.assert_allclose(rev[5:], -(c[5:] / c[:-5] - 1))
    vol = run_plugin(Volatility(10), s)["vol_10"].to_numpy()
    r = c[1:] / c[:-1] - 1
    np.testing.assert_allclose(vol[10], np.std(r[:10], ddof=1))


def test_build_features(small_panel: pl.DataFrame) -> None:
    df, cols = build_features(small_panel, BASELINE_FEATURES)
    assert cols == [p.name for p in BASELINE_FEATURES]
    assert df.height == small_panel.height
    with pytest.raises(ValueError, match="clash"):
        build_features(df, [Momentum(60, 5)])


def _xy(n: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(size=n)
    return X, y


def test_models_deterministic() -> None:
    X, y = _xy()
    factories = [model_factory("ridge")]
    if lightgbm_available():
        factories.append(model_factory("lightgbm", params={"n_estimators": 30}))
    for factory in factories:
        a = factory().fit(X, y).predict(X)
        b = factory().fit(X, y).predict(X)
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="unknown model"):
        model_factory("svm")  # type: ignore[arg-type]


def test_describe_model() -> None:
    X, y = _xy()
    names = ["a", "b", "c", "d"]
    coefs = describe_model(make_ridge(1.0).fit(X, y), names)
    assert coefs["a"] > 0.2
    assert coefs["b"] < -0.1
    if not lightgbm_available():
        pytest.skip(LIGHTGBM_HINT)
    imp = describe_model(make_lightgbm({"n_estimators": 30}).fit(X, y), names)
    assert sum(imp.values()) == pytest.approx(1.0)
    assert max(imp, key=lambda k: imp[k]) == "a"


def test_tuned_regressor_requires_dates_and_tunes() -> None:
    X, y = _xy(1500)
    dates = np.repeat(
        np.arange(
            np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + np.timedelta64(150, "D")
        ),
        10,
    )
    model = TunedRegressor(kind="ridge", n_trials=4)
    with pytest.raises(ValueError, match="set_fit_dates"):
        model.fit(X, y)
    model.set_fit_dates(dates)
    model.fit(X, y)
    assert "alpha" in model.best_params_
    assert model.predict(X).shape == (1500,)
    assert describe_model(model, ["a", "b", "c", "d"])["a"] > 0
