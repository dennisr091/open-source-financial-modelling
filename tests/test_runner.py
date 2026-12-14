"""Runner tests. Container tests run only where a sandbox image is available.

Locally: build the image (see Containerfile.sandbox) and optionally set
QUANT_LOOP_SANDBOX_ENGINE=docker|podman.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import polars as pl
import pytest

from quant_loop.agent.config import SandboxConfig
from quant_loop.agent.proposer import _MOCK
from quant_loop.agent.runner import PACKAGE_DIR, ContainerRunner, UnsafeLocalRunner
from quant_loop.core.gatekeeper import plugin_input

GOOD = _MOCK[0].code


def _engine() -> str:
    return os.environ.get("QUANT_LOOP_SANDBOX_ENGINE") or (
        "podman" if shutil.which("podman") else "docker"
    )


def _container_runner(**kw: object) -> ContainerRunner:
    return ContainerRunner(SandboxConfig(engine=_engine(), **kw))  # type: ignore[arg-type]


needs_sandbox = pytest.mark.skipif(
    not _container_runner().available(), reason="no sandbox engine/image available"
)


@pytest.fixture(scope="module")
def tiny(small_panel: pl.DataFrame) -> pl.DataFrame:
    return plugin_input(small_panel.filter(pl.col("symbol").is_in(["SYN0001", "SYN0002"])))


def _write(tmp_path: Path, code: str, name: str = "cand.py") -> Path:
    p = tmp_path / name
    p.write_text(code)
    return p


# --------------------------------------------------------------------------- command shape


def test_container_command_is_locked_down(tmp_path: Path) -> None:
    r = ContainerRunner(SandboxConfig(engine="podman", memory="1g", cpus=0.5, pids_limit=64))
    cmd = r.build_command("qloop-x", tmp_path / "c.py", tmp_path / "in", tmp_path / "out")
    joined = " ".join(cmd)
    for flag in (
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=1g",
        "--memory-swap=1g",
        "--cpus=0.5",
        "--pids-limit=64",
        "--user=65534:65534",
        "--rm",
    ):
        assert flag in cmd, flag
    assert f"{PACKAGE_DIR}:" in joined
    assert joined.count(":rw") == 2  # tmpfs + the single output dir
    assert ":/sandbox/out:rw" in joined
    assert "vault" not in joined
    assert "snapshots" not in joined


def test_sandbox_config_cannot_enable_network() -> None:
    with pytest.raises(ValueError):
        SandboxConfig.model_validate({"network": "host"})
    with pytest.raises(ValueError):
        SandboxConfig.model_validate({"read_only_rootfs": False})


# --------------------------------------------------------------------------- unsafe local


def test_unsafe_runner_requires_opt_in() -> None:
    with pytest.raises(PermissionError):
        UnsafeLocalRunner()


def test_unsafe_runner_executes_entrypoint(tmp_path: Path, tiny: pl.DataFrame) -> None:
    runner = UnsafeLocalRunner(timeout_s=60, i_understand_this_is_not_a_sandbox=True)
    res = runner.run(_write(tmp_path, GOOD), {"base": tiny, "perturbed_0": tiny})
    assert res.ok, res.failure_summary()
    assert set(res.outputs) == {"base", "perturbed_0"}
    assert res.outputs["base"].columns == ["symbol", "date", "abnormal_volume_20_60"]


def test_unsafe_runner_reports_crash_and_timeout(tmp_path: Path, tiny: pl.DataFrame) -> None:
    runner = UnsafeLocalRunner(timeout_s=60, i_understand_this_is_not_a_sandbox=True)
    res = runner.run(_write(tmp_path, _MOCK[6].code), {"base": tiny})
    assert not res.ok
    assert "no_such_column" in res.failure_summary()
    slow = GOOD.replace(
        "v = pl.col", "x = 0\n        while True:\n            x += 1\n        v = pl.col"
    )
    res = UnsafeLocalRunner(timeout_s=2, i_understand_this_is_not_a_sandbox=True).run(
        _write(tmp_path, slow, "slow.py"), {"base": tiny}
    )
    assert res.timed_out
    assert not res.ok
    assert "timed out" in res.failure_summary()


# --------------------------------------------------------------------------- real sandbox

ESCAPE = """
import polars as pl


class Escape:
    name = "escape"
    required_columns = ("close",)
    max_lookback_days = 1

    def compute(self, df):
        import socket, os
        results = []
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=2)
            results.append("network_open")
        except OSError:
            pass
        for path in ("/sandbox/pwned", "/usr/local/lib/python3.12/site-packages/quant_loop/x",
                     "/sandbox/inputs/x"):
            try:
                open(path, "w").write("x")
                results.append("wrote:" + path)
            except OSError:
                pass
        if os.getuid() == 0:
            results.append("root")
        if results:
            raise RuntimeError("ESCAPED " + ",".join(results))
        return df.select("symbol", "date", pl.col("close").alias(self.name))
"""


@pytest.mark.sandbox
@needs_sandbox
def test_container_runs_good_candidate(tmp_path: Path, tiny: pl.DataFrame) -> None:
    res = _container_runner(timeout_s=120).run(_write(tmp_path, GOOD), {"base": tiny})
    assert res.ok, res.failure_summary()
    assert res.outputs["base"].height == tiny.height


@pytest.mark.sandbox
@needs_sandbox
def test_container_blocks_network_writes_and_root(tmp_path: Path, tiny: pl.DataFrame) -> None:
    """Bypasses the AST validator on purpose: the container alone must contain it."""
    res = _container_runner(timeout_s=120).run(_write(tmp_path, ESCAPE), {"base": tiny})
    assert "ESCAPED" not in res.failure_summary(), res.failure_summary()
    assert res.ok, res.failure_summary()


@pytest.mark.sandbox
@needs_sandbox
def test_container_timeout_kills(tmp_path: Path, tiny: pl.DataFrame) -> None:
    slow = GOOD.replace("v = pl.col", "while True:\n            pass\n        v = pl.col")
    res = _container_runner(timeout_s=5).run(_write(tmp_path, slow), {"base": tiny})
    assert res.timed_out
    assert not res.ok


def test_engine_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from quant_loop.agent.config import AgentConfig

    path = Path(__file__).parents[1] / "configs" / "agent.yaml"
    monkeypatch.setenv("QUANT_LOOP_SANDBOX_ENGINE", "docker")
    cfg = AgentConfig.from_yaml(path)
    assert cfg.sandbox.engine == "docker"
    assert cfg.sandbox.network == "none"
    monkeypatch.setenv("QUANT_LOOP_SANDBOX_ENGINE", "bash")
    with pytest.raises(ValueError, match="engine"):
        AgentConfig.from_yaml(path)
