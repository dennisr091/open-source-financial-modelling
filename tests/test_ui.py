"""Headless tests of the Streamlit interface (streamlit.testing.AppTest)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from quant_loop.ui.data import LabSpec, load_context, memory_frame, run_lab, save_lab

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src/quant_loop/ui/app.py"


@pytest.fixture(scope="module")
def env_dirs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("ui")
    cfg_dir = tmp / "configs"
    shutil.copytree(ROOT / "configs", cfg_dir)
    uni = yaml.safe_load((cfg_dir / "universe.yaml").read_text())
    uni["source"]["kind"] = "synthetic"
    uni["synthetic"].update(n_symbols=60, start_date="2017-01-02", end_date="2020-12-31")
    (cfg_dir / "universe.yaml").write_text(yaml.safe_dump(uni))
    ev = yaml.safe_load((cfg_dir / "evaluation.yaml").read_text())
    ev["walk_forward"].update(min_train_days=252, step_days=126, test_days=63)
    (cfg_dir / "evaluation.yaml").write_text(yaml.safe_dump(ev))
    return {"config": cfg_dir, "registry": tmp / "reg", "workspace": tmp / "ws"}


def _app(env_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("QUANT_LOOP_CONFIG_DIR", str(env_dirs["config"]))
    monkeypatch.setenv("QUANT_LOOP_REGISTRY", str(env_dirs["registry"]))
    monkeypatch.setenv("QUANT_LOOP_WORKSPACE", str(env_dirs["workspace"]))
    return AppTest.from_file(str(APP), default_timeout=300)


def test_lab_logic_records_trials(env_dirs: dict[str, Path]) -> None:
    ctx = load_context(env_dirs["config"], env_dirs["registry"], env_dirs["workspace"])
    before = ctx.memory.n_trials()
    lab = run_lab(ctx, LabSpec(momentum=None, reversal=None, amihud=None))
    assert lab.result.feature_names == ["vol_20", "log_dvol_20"]
    assert ctx.memory.n_trials() == before + 1
    assert memory_frame(ctx.memory)["candidate"][0].startswith("lab:")
    with pytest.raises(ValueError, match="at least one"):
        run_lab(ctx, LabSpec(None, None, None, None, None))
    outside = run_lab(ctx, LabSpec(cost_bps_per_side=1.0))
    assert not outside.report.passed_gate
    assert any("outside the gate" in r for r in outside.report.rejection_reasons)
    with pytest.raises(PermissionError):
        save_lab(ctx, outside, promote=True)
    assert save_lab(ctx, outside, promote=False)


def test_app_end_to_end(env_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    at = _app(env_dirs, monkeypatch)
    at.run()
    assert not at.exception, at.exception
    assert [t.label.split(": ", 1)[-1] for t in at.tabs] == [
        "Start here", "Overview", "Model lab", "Research loop", "Shadow & monitoring",
    ]  # fmt: skip
    # 0. start page: introduction, progress checklist pointing at the first step, glossary
    page = "\n".join(md.value for md in at.markdown)
    assert "research lab for stock-ranking ideas" in page
    assert "Your progress" in page
    assert any("Run baselines" in i.value for i in at.info)
    # 1. no champion yet -> run baselines from the overview tab
    next(b for b in at.button if b.label == "Run baselines").click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert {"OOS rank IC", "Net Sharpe", "Max drawdown", "Daily turnover"} <= set(labels)
    assert any("What it does" in md.value for md in at.markdown)
    assert any(md.value.startswith("_In plain words:") for md in at.markdown)
    # 2. model lab: run a walk-forward with default settings
    next(b for b in at.button if b.label == "Run test").click().run()
    assert not at.exception, at.exception
    assert any("promotion gate" in e.value for e in [*at.error, *at.success])
    gate_table = next(md.value for md in at.markdown if "| Status | Check |" in md.value)
    for check in ("Better", "Not luck", "New", "No peeking", "Within limits"):
        assert f"**{check}**" in gate_table
    # 3. shadow forecast + health check
    next(b for b in at.button if b.label == "Generate latest shadow forecast").click().run()
    assert not at.exception, at.exception
    assert any("forecasts for" in md.value for md in at.markdown)
    next(b for b in at.button if b.label == "Run health check").click().run()
    assert not at.exception, at.exception


def test_guide_gate_checklist_and_progress() -> None:
    from quant_loop.ui.guide import GLOSSARY, gate_checklist, next_step, setup_steps

    checks = {
        c.name: c
        for c in gate_checklist(
            [
                "OOS IC 0.0100 does not beat baseline 0.0200 (+0.0)",
                "deflated Sharpe p-value 0.4000 >= 0.05 (n_trials=7)",
                "costs of 1.0 bps/side are outside the gate's 5.0-10.0 range",
            ],
            canary_checked=False,
        )
    }
    assert checks["Better"].passed is False
    assert "did not beat the current model" in checks["Better"].detail
    assert checks["Not luck"].passed is False
    assert checks["New"].passed is True
    assert checks["No peeking"].passed is None
    assert "unrealistic trading costs" in checks["Within limits"].detail
    assert all(c.passed for c in gate_checklist([]))

    steps = setup_steps(True, False, "podman", lab_runs=2, loop_runs=0, has_forecasts=False)
    assert [s.done for s in steps] == [True, True, False, False, False]
    assert "podman build" in (next_step(steps) or "")
    assert next_step(setup_steps(True, True, "docker", 1, 1, True)) is None
    assert "Sharpe ratio" in GLOSSARY
