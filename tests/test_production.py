"""Shadow-mode inference and drift monitoring."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_loop.agent.proposer import _MOCK
from quant_loop.agent.runner import UnsafeLocalRunner
from quant_loop.core.data_pit import make_target
from quant_loop.core.gatekeeper import run_plugin
from quant_loop.pipeline import build_dataset, log_and_register, run_baselines, run_experiment
from quant_loop.production.inference import (
    ShadowInference,
    ShadowInferenceError,
    compute_model_features,
)
from quant_loop.production.monitor import (
    DriftConfig,
    MonitoringConfig,
    RollbackConfig,
    RollingICConfig,
    assess_health,
    maybe_rollback,
    population_stability_index,
    record_alerts,
    rolling_rank_ic,
    run_monitoring,
)
from quant_loop.registry.store import ModelRegistry
from tests.test_registry import small_configs

SPLIT = date(2019, 12, 31)


# --------------------------------------------------------------------------- PSI / IC


def test_psi_behaviour() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert population_stability_index(ref, rng.normal(size=2000)) < 0.02
    assert population_stability_index(ref, rng.normal(0.3, 1, 2000)) > 0.05
    assert population_stability_index(ref, rng.normal(2.0, 1, 2000)) > 0.25
    assert np.isnan(population_stability_index(ref[:3], ref))
    assert population_stability_index(np.ones(100), np.ones(10)) == 0.0


def test_rolling_ic_and_alerts(medium_labeled: pl.DataFrame) -> None:
    dates = medium_labeled["date"].unique().sort()[600:700].to_list()
    rows = medium_labeled.filter(pl.col("date").is_in(dates))
    oracle = rows.select("symbol", "date", pl.col("fwd_excess_ret").alias("prediction"))
    good = rolling_rank_ic(oracle, medium_labeled, window=20)
    assert good["rolling_ic"].drop_nulls().min() > 0.99  # type: ignore[operator]

    cfg = MonitoringConfig(
        rolling_ic=RollingICConfig(window_days=20, floor=-0.02, consecutive_days=10)
    )
    assert assess_health("m", good, {"f": 0.01}, cfg).alerts == []

    bad = rolling_rank_ic(oracle.with_columns(-pl.col("prediction")), medium_labeled, 20)
    rep = assess_health("m", bad, {"f": 0.15, "g": 0.4}, cfg)
    kinds = {(a.kind, a.level) for a in rep.alerts}
    assert ("rolling_ic", "critical") in kinds
    assert ("psi", "warning") in kinds
    assert ("psi", "critical") in kinds
    assert rep.critical
    assert rep.days_below_floor >= 10
    assert rep.to_dict()["critical"] is True


def test_record_alerts(tmp_path: Path) -> None:
    rep = assess_health(
        "m",
        pl.DataFrame(schema={"date": pl.Date, "ic": pl.Float64, "rolling_ic": pl.Float64}),
        {"f": 0.5},
        MonitoringConfig(),
    )
    record_alerts(rep, tmp_path / "alerts.jsonl")
    lines = (tmp_path / "alerts.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert '"level": "critical"' in lines[0]


# --------------------------------------------------------------------------- shadow inference


@pytest.fixture(scope="module")
def shadow_setup(
    tmp_path_factory: pytest.TempPathFactory, medium_panel: pl.DataFrame
) -> tuple[ModelRegistry, Path]:
    """Champion trained on research data up to SPLIT; shadow period afterwards."""
    tmp = tmp_path_factory.mktemp("shadow")
    registry = ModelRegistry(tmp / "reg")
    research = medium_panel.filter(pl.col("date") <= SPLIT)
    run_baselines(small_configs(), registry, panel=research, model_kinds=("ridge",))
    return registry, tmp


def test_forecast_latest_day(
    shadow_setup: tuple[ModelRegistry, Path], medium_panel: pl.DataFrame
) -> None:
    registry, tmp = shadow_setup
    inf = ShadowInference(registry, tmp / "fc_latest")
    fc = inf.forecast(medium_panel)
    assert fc["date"].n_unique() == 1
    assert fc["date"][0] == medium_panel["date"].max()
    assert set(fc["bucket"].unique()) == {"long", "short", "flat"}
    assert (fc["mode"] == "shadow").all()
    assert len(list((tmp / "fc_latest").glob("forecast_*.parquet"))) == 1


def test_forecast_is_point_in_time(
    shadow_setup: tuple[ModelRegistry, Path], medium_panel: pl.DataFrame
) -> None:
    registry, tmp = shadow_setup
    inf = ShadowInference(registry, tmp / "fc_pit")
    d = medium_panel.filter(pl.col("date") > SPLIT)["date"].unique().sort()[30]
    full = inf.forecast(medium_panel, dates=[d], write=False)
    truncated = inf.forecast(medium_panel.filter(pl.col("date") <= d), dates=[d], write=False)
    assert full.select("symbol", "prediction").equals(truncated.select("symbol", "prediction"))


def test_monitoring_end_to_end_and_rollback(
    shadow_setup: tuple[ModelRegistry, Path], medium_panel: pl.DataFrame
) -> None:
    registry, tmp = shadow_setup
    inf = ShadowInference(registry, tmp / "fc_mon")
    shadow_dates = medium_panel.filter(pl.col("date") > SPLIT)["date"].unique().sort()[:120]
    inf.forecast(medium_panel, dates=shadow_dates.to_list())
    assert inf.load_forecasts().height > 0
    labeled = make_target(medium_panel)
    cfg = MonitoringConfig(drift=DriftConfig(reference_days=252, current_days=20))
    report = run_monitoring(registry, inf, medium_panel, labeled, SPLIT, cfg, tmp / "alerts.jsonl")
    assert report.rolling_ic_last is not None
    assert set(report.psi) == set(registry.champion().feature_names)  # type: ignore[union-attr]
    assert all(np.isfinite(v) for v in report.psi.values())

    # A degraded champion: promote a second model, then force a critical alert.
    first = registry.champion()
    assert first is not None
    run_id = registry.log_experiment("degraded", {}, {}, predictions=inf.load_forecasts())
    registry.promote("degraded", run_id, first.feature_names, "ridge",
                     extra={"model_path": first.extra["model_path"]})  # fmt: skip
    crit = assess_health(
        "degraded", rolling_rank_ic(inf.load_forecasts(), labeled), {"x": 9.9}, cfg
    )
    assert maybe_rollback(crit, registry, cfg) is None  # auto-rollback is off by default
    auto = cfg.model_copy(update={"rollback": RollbackConfig(auto_rollback=True)})
    assert maybe_rollback(crit, registry, auto) == first.name
    assert registry.champion().name == first.name  # type: ignore[union-attr]


def test_candidate_features_run_in_runner(tmp_path: Path, medium_panel: pl.DataFrame) -> None:
    cfg = small_configs()
    registry = ModelRegistry(tmp_path / "reg")
    research = medium_panel.filter(pl.col("date") <= SPLIT)
    cand = tmp_path / "abnormal_volume.py"
    cand.write_text(_MOCK[0].code)

    # evaluate the candidate in-process for the test (the loop would use the sandbox)
    ns: dict[str, object] = {}
    exec(compile(_MOCK[0].code, str(cand), "exec"), ns)  # trusted fixture
    plugin = ns["AbnormalVolume"]()  # type: ignore[operator]
    dataset, _ = build_dataset(research, [], cfg)
    feats = run_plugin(plugin, research)  # type: ignore[arg-type]
    feats = feats.rename({"abnormal_volume_20_60": "cand__abnormal_volume_20_60"})
    ds = dataset.join(feats, on=["symbol", "date"], how="left")
    res = run_experiment("cand_av", ds, ["cand__abnormal_volume_20_60"], cfg)
    log_and_register(res, registry, promote_as="champion", extra={"candidate_path": str(cand)})

    champ = registry.champion()
    assert champ is not None
    with pytest.raises(ShadowInferenceError, match="runner"):
        compute_model_features(medium_panel, champ, runner=None)
    runner = UnsafeLocalRunner(timeout_s=120, i_understand_this_is_not_a_sandbox=True)
    fc = ShadowInference(registry, tmp_path / "fc", runner=runner).forecast(medium_panel)
    assert fc.height > 0
    assert fc["model"][0] == "cand_av"
