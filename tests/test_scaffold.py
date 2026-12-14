"""Phase 1 guard-rails: repository layout and configuration invariants.

These tests encode non-negotiable protocol settings so that a careless (or
autonomous) edit to ``configs/`` cannot silently weaken the evaluation.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from quant_loop import SurvivorshipBiasWarning, __version__
from quant_loop.cli import CONFIG_FILES, main

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load(name: str) -> dict[str, Any]:
    with (CONFIGS / name).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict)
    return data


@pytest.mark.parametrize("name", CONFIG_FILES)
def test_config_parses(name: str) -> None:
    assert _load(name)


def test_required_repository_files_exist() -> None:
    for rel in (
        "LICENSE",
        "README.md",
        "DISCLAIMER.md",
        "SECURITY.md",
        "CONTRIBUTING.md",
        "pyproject.toml",
        ".github/workflows/ci.yml",
        ".github/ISSUE_TEMPLATE/feature_hypothesis.md",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        "workspace/candidates/.gitkeep",
        "data/vault_holdout/.gitkeep",
        "src/quant_loop/py.typed",
    ):
        assert (ROOT / rel).is_file(), rel


def test_license_is_apache_2() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0" in text


def test_readme_has_research_only_warning() -> None:
    assert "RESEARCH ONLY" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_horizon_and_purge_gap() -> None:
    ev = _load("evaluation.yaml")
    horizon = ev["target"]["horizon_days"]
    assert horizon == 5
    assert ev["target"]["market_neutral"] is True
    assert ev["target"]["cross_sectional_rank"] is True
    assert ev["walk_forward"]["purge_days"] >= max(horizon, 5)
    assert ev["walk_forward"]["scheme"] in {"expanding", "rolling"}
    assert ev["preprocessing"]["fit_scope"] == "train_fold_only"
    assert ev["portfolio"]["execution_lag_days"] >= 1


def test_costs_within_gate_range() -> None:
    ev = _load("evaluation.yaml")
    gates = _load("promotion_gates.yaml")
    lo, hi = gates["costs_bps_per_side_range"]
    per_side = ev["costs"]["commission_bps"] + ev["costs"]["slippage_bps"]
    assert lo == 5.0
    assert hi == 10.0
    assert lo <= per_side <= hi


def test_promotion_gate_thresholds_not_weakened() -> None:
    gates = _load("promotion_gates.yaml")
    assert gates["deflated_sharpe"]["max_pvalue"] <= 0.05
    assert gates["correlation"]["max_prediction_corr_with_live"] <= 0.70
    assert gates["leakage"]["max_canary_failures"] == 0
    assert gates["leakage"]["n_random_cutoffs"] >= 1
    assert gates["beat_baseline"]["min_ic_improvement"] >= 0.0
    assert gates["beat_baseline"]["min_net_sharpe_improvement"] >= 0.0


def test_sandbox_defaults_are_locked_down() -> None:
    sandbox = _load("agent.yaml")["sandbox"]
    assert sandbox["engine"] in {"podman", "docker"}
    assert sandbox["network"] == "none"
    assert sandbox["read_only_rootfs"] is True
    assert sandbox["timeout_s"] > 0


def test_agent_never_points_at_vault() -> None:
    text = (CONFIGS / "agent.yaml").read_text(encoding="utf-8")
    paths = _load("agent.yaml")["paths"]
    assert all("vault_holdout" not in str(v) for v in paths.values())
    assert "workspace/candidates" in paths["candidates_dir"]
    # the only mention allowed is the explanatory comment
    assert text.count("vault_holdout") <= 1


def test_local_data_is_gitignored() -> None:
    probes = [
        "data/raw/x.parquet",
        "data/snapshots/x.parquet",
        "data/vault_holdout/x.parquet",
        "workspace/candidates/cand_001.py",
    ]
    proc = subprocess.run(
        ["git", "check-ignore", *probes],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sorted(proc.stdout.split()) == sorted(probes)


def test_cli_version_and_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
    assert main(["doctor", "--config-dir", str(CONFIGS)]) == 0


def test_survivorship_warning_is_escalated_in_tests() -> None:
    import warnings

    with pytest.raises(SurvivorshipBiasWarning):
        warnings.warn("non-survivorship-free data", SurvivorshipBiasWarning, stacklevel=1)
