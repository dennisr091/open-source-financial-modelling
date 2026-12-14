from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from quant_loop.baselines.models import lightgbm_available
from quant_loop.core.schemas import (
    EvaluationConfig,
    PromotionGatesConfig,
    UniverseConfig,
    WalkForwardConfig,
)
from quant_loop.pipeline import Configs, FittedModel, run_baselines
from quant_loop.registry.store import ModelRegistry
from tests.conftest import MEDIUM


def _preds(v: float) -> pl.DataFrame:
    return pl.DataFrame(
        {"symbol": ["A", "B"], "date": [date(2020, 1, 1)] * 2, "prediction": [v, -v]}
    )


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    return ModelRegistry(tmp_path / "reg")


def test_log_and_read_run(registry: ModelRegistry) -> None:
    run_id = registry.log_experiment(
        "exp1",
        {"alpha": 1.0},
        {"mean_oos_ic": 0.02},
        predictions=_preds(1.0),
        texts={"explanation.md": "hello"},
    )
    run = registry.run(run_id)
    assert run["metrics"]["mean_oos_ic"] == pytest.approx(0.02)
    assert run["params"]["alpha"] == "1.0"
    runs = registry.list_runs()
    assert runs["run_id"].to_list() == [run_id]


def test_champion_challenger_and_rollback(registry: ModelRegistry) -> None:
    r1 = registry.log_experiment("m1", {}, {}, predictions=_preds(1.0))
    r2 = registry.log_experiment("m2", {}, {}, predictions=_preds(2.0))
    registry.promote("m1", r1, ["f"], "ridge")
    assert registry.champion() is not None
    assert registry.champion().name == "m1"  # type: ignore[union-attr]
    registry.promote("m2", r2, ["f", "g"], "ridge")
    state = registry.state()
    assert state.champion == "m2"
    assert state.active["m1"].role == "challenger"
    assert set(registry.active_predictions()) == {"m1", "m2"}

    restored = registry.rollback("live IC collapsed")
    assert restored == "m1"
    state = registry.state()
    assert state.champion == "m1"
    assert "m2" not in state.active
    assert [h["event"] for h in state.history] == [
        "promote_champion",
        "promote_champion",
        "retire",
        "rollback",
    ]
    assert registry.run(r2)["tags"]["quant_loop.role"] == "retired"


def test_promote_requires_predictions(registry: ModelRegistry) -> None:
    run_id = registry.log_experiment("nopreds", {}, {})
    with pytest.raises(FileNotFoundError):
        registry.promote("nopreds", run_id, [], "ridge")
    with pytest.raises(ValueError, match="role"):
        registry.promote("nopreds", run_id, [], "ridge", role="king")


def test_state_persists_across_instances(registry: ModelRegistry) -> None:
    r1 = registry.log_experiment("m1", {}, {}, predictions=_preds(1.0))
    registry.promote("m1", r1, ["f"], "ridge")
    again = ModelRegistry(registry.root)
    assert again.champion() is not None
    assert again.experiment_id == registry.experiment_id


def small_configs() -> Configs:
    return Configs(
        universe=UniverseConfig(synthetic=MEDIUM),
        evaluation=EvaluationConfig(
            walk_forward=WalkForwardConfig(min_train_days=252, test_days=63, step_days=126)
        ),
        gates=PromotionGatesConfig(),
    )


def test_end_to_end_baseline_logs_to_mlflow(
    medium_panel: pl.DataFrame, registry: ModelRegistry
) -> None:
    results = run_baselines(small_configs(), registry, panel=medium_panel)
    expected = (
        {"baseline_ridge", "baseline_lightgbm"} if lightgbm_available() else {"baseline_ridge"}
    )
    assert set(results) == expected
    for res in results.values():
        assert res.n_folds >= 5
        assert res.metrics.n_days > 200
        assert -1 < res.metrics.mean_oos_ic < 1
    champ = registry.champion()
    assert champ is not None
    assert champ.name == max(results, key=lambda k: results[k].metrics.net_sharpe)
    runs = registry.list_runs()
    assert runs.height == len(expected)
    assert "m.net_sharpe" in runs.columns
    fitted = FittedModel.load(champ.extra["model_path"])
    assert fitted.feature_names == champ.feature_names
    assert fitted.explain()
    # rerunning does not replace an existing champion
    run_baselines(small_configs(), registry, panel=medium_panel, model_kinds=("ridge",))
    assert registry.champion().run_id == champ.run_id  # type: ignore[union-attr]


def test_paths_survive_cwd_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    reg = ModelRegistry("relative/reg")
    run_id = reg.log_experiment("m", {}, {}, predictions=_preds(1.0))
    reg.promote("m", run_id, ["f"], "ridge")
    monkeypatch.chdir("/")
    again = ModelRegistry(tmp_path / "relative/reg")
    assert set(again.active_predictions()) == {"m"}
