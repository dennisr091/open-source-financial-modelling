"""End-to-end autonomous loop with the deterministic mock proposer.

Uses the unsafe local runner (trusted fixtures only) so it runs everywhere;
the container path is covered by tests/test_runner.py when an engine exists.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from quant_loop.agent import loop as loop_mod
from quant_loop.agent.config import AgentConfig, LoopConfig, PathsConfig
from quant_loop.agent.loop import ResearchLoop
from quant_loop.agent.memory import ExperimentMemory
from quant_loop.agent.proposer import _MOCK, MockProposer
from quant_loop.agent.runner import UnsafeLocalRunner
from quant_loop.core.gatekeeper import CoreIntegrityError, hash_tree
from quant_loop.data.synthetic import generate_panel
from quant_loop.pipeline import Configs
from quant_loop.registry.store import ModelRegistry
from tests.test_registry import small_configs


def _loop(tmp_path: Path, panel: pl.DataFrame) -> ResearchLoop:
    agent_cfg = AgentConfig(
        paths=PathsConfig(candidates_dir="workspace/candidates", memory_db="mem.sqlite"),
        loop=LoopConfig(max_iterations=len(_MOCK), stop_after_consecutive_failures=10),
    )
    return ResearchLoop(
        small_configs(),
        agent_cfg,
        ModelRegistry(tmp_path / "reg"),
        ExperimentMemory(tmp_path / "mem.sqlite"),
        UnsafeLocalRunner(timeout_s=120, i_understand_this_is_not_a_sandbox=True),
        MockProposer(),
        panel,
        workspace_root=tmp_path,
    )


@pytest.fixture(scope="module")
def loop_run(
    tmp_path_factory: pytest.TempPathFactory, medium_panel: pl.DataFrame
) -> tuple[ResearchLoop, dict[str, loop_mod.IterationOutcome]]:
    tmp = tmp_path_factory.mktemp("loop")
    lp = _loop(tmp, medium_panel)
    outcomes = lp.run()
    return lp, {o.candidate: o for o in outcomes}


def test_every_guard_fires(
    loop_run: tuple[ResearchLoop, dict[str, loop_mod.IterationOutcome]],
) -> None:
    _, out = loop_run
    assert out["lookahead_return"].status == "invalid"
    assert out["shell_escape"].status == "invalid"
    assert out["distance_to_final_high"].status == "rejected"
    assert out["distance_to_final_high"].stage == "canary"
    assert out["crashes_at_runtime"].status == "error"
    assert out["crashes_at_runtime"].stage == "sandbox"
    for name in ("abnormal_volume_20_60", "momentum_clone_60_5", "intraday_range_20"):
        o = out[name]
        assert o.stage == "gate"
        assert o.report is not None
        assert o.status == ("accepted" if o.report.passed_gate else "rejected")


def test_memory_and_registry_consistent(
    loop_run: tuple[ResearchLoop, dict[str, loop_mod.IterationOutcome]],
) -> None:
    lp, out = loop_run
    assert lp.memory.count() == len(_MOCK)
    assert lp.memory.n_trials() == 3  # only gate-stage candidates count as DSR trials
    accepted = [o for o in out.values() if o.status == "accepted"]
    state = lp.registry.state()
    for o in accepted:
        assert any(m.run_id == o.run_id for m in state.active.values())
    if accepted:
        champ = lp.registry.champion()
        assert champ is not None
        assert champ.run_id == accepted[-1].run_id
        assert Path(champ.extra["candidate_path"]).is_file()
    # candidate files only ever land in the workspace
    files = list(lp.candidates_dir.iterdir())
    assert files
    assert all(f.parent == lp.candidates_dir for f in files)


@pytest.mark.slow
def test_planted_signal_is_found_on_full_sample(tmp_path: Path) -> None:
    """On the default synthetic universe the planted abnormal-volume signal must pass every gate.

    (On the small test panel it is correctly rejected as not significant.)
    """
    cfg = Configs.load(Path(__file__).parents[1] / "configs")
    panel = generate_panel(cfg.universe.synthetic)
    lp = ResearchLoop(
        cfg,
        AgentConfig(),
        ModelRegistry(tmp_path / "reg"),
        ExperimentMemory(tmp_path / "mem.sqlite"),
        UnsafeLocalRunner(timeout_s=300, i_understand_this_is_not_a_sandbox=True),
        MockProposer(_MOCK[:1]),
        panel,
        workspace_root=tmp_path,
    )
    o = lp.step()
    assert o.status == "accepted", o.reasons
    assert o.report is not None
    assert o.report.deflated_sharpe_pvalue < 0.05
    assert o.report.max_corr_with_live < 0.70
    assert lp.registry.champion().name.endswith("abnormal_volume_20_60")  # type: ignore[union-attr]


def test_rerun_dedupes(loop_run: tuple[ResearchLoop, dict[str, loop_mod.IterationOutcome]]) -> None:
    lp, _ = loop_run
    o = lp.step()  # iteration wraps around to the first mock proposal
    assert o.status == "duplicate"


def test_core_tampering_aborts(tmp_path: Path, medium_panel: pl.DataFrame,
                               monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    fake_core = tmp_path / "core"
    fake_core.mkdir()
    (fake_core / "gate.py").write_text("THRESHOLD = 0.05\n")
    monkeypatch.setattr(loop_mod, "CORE_DIR", fake_core)
    lp = _loop(tmp_path, medium_panel)
    assert lp.core_hashes == hash_tree(fake_core)
    (fake_core / "gate.py").write_text("THRESHOLD = 1.0\n")  # "reward hacking"
    with pytest.raises(CoreIntegrityError):
        lp.step()
