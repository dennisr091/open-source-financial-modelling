"""Sandboxed execution of candidate plugins.

:class:`ContainerRunner` runs the candidate in a fresh rootless Podman (or
Docker) container with ``--network=none``, a read-only root filesystem, all
capabilities dropped, ``no-new-privileges``, memory/CPU/PID caps and a
host-side wall-clock timeout. The quant_loop package is mounted read-only; the
only writable mount is an empty output directory. The holdout vault and the
snapshot store are never mounted: the host writes exactly the PIT panels the
candidate may see into a temporary, read-only input directory.

:class:`UnsafeLocalRunner` executes the same entry point in a local
subprocess with rlimits. It provides NO isolation from the filesystem or
network and exists only for tests on trusted fixtures and machines without a
container engine; it refuses to run unless explicitly enabled.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import polars as pl

import quant_loop
from quant_loop.agent.config import SandboxConfig

PACKAGE_DIR = Path(quant_loop.__file__).resolve().parent
CONTAINER_PKG = "/usr/local/lib/python3.12/site-packages/quant_loop"
ENTRY = ["python", "-I", "-m", "quant_loop.agent.sandbox_entry"]


@dataclass
class RunResult:
    ok: bool
    returncode: int | None
    duration_s: float
    timed_out: bool = False
    stderr: str = ""
    outputs: dict[str, pl.DataFrame] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    fatal: str = ""

    def failure_summary(self) -> str:
        if self.timed_out:
            return f"timed out after {self.duration_s:.0f}s"
        parts = [self.fatal, *self.errors.values(), self.stderr]
        return "\n".join(p for p in parts if p)[-4000:] or f"exit code {self.returncode}"


class CandidateRunner(Protocol):
    def run(self, candidate_file: Path, inputs: dict[str, pl.DataFrame]) -> RunResult: ...


def _stage(inputs: dict[str, pl.DataFrame], root: Path) -> tuple[Path, Path]:
    in_dir, out_dir = root / "inputs", root / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    for name, df in inputs.items():
        if not name.replace("_", "").isalnum():
            raise ValueError(f"invalid input name {name!r}")
        df.write_parquet(in_dir / f"{name}.parquet")
    # the sandbox runs as an unprivileged UID; it may only write to out_dir
    in_dir.chmod(0o755)
    out_dir.chmod(0o777)
    return in_dir, out_dir


def _collect(out_dir: Path, inputs: dict[str, pl.DataFrame], result: RunResult) -> RunResult:
    status_file = out_dir / "status.json"
    if not status_file.exists():
        result.ok = False
        return result
    status = json.loads(status_file.read_text()[:1_000_000])
    result.fatal = str(status.get("fatal", ""))
    result.errors = {
        k.removesuffix(".parquet"): str(v) for k, v in status.get("errors", {}).items()
    }
    for name in inputs:
        path = out_dir / f"{name}.parquet"
        if path.exists() and name not in result.errors:
            try:
                result.outputs[name] = pl.read_parquet(path)
            except Exception as exc:  # malformed output from untrusted code
                result.errors[name] = f"unreadable output: {exc!r}"
    result.ok = (
        bool(status.get("ok"))
        and not result.errors
        and not result.timed_out
        and result.returncode == 0
    )
    return result


class ContainerRunner:
    def __init__(self, cfg: SandboxConfig, engine_path: str | None = None) -> None:
        self.cfg = cfg
        self.engine = engine_path or shutil.which(cfg.engine) or cfg.engine

    def available(self) -> bool:
        if shutil.which(self.engine) is None:
            return False
        probe = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [self.engine, "image", "inspect", self.cfg.image],
            capture_output=True,
            check=False,
            timeout=30,
        )
        return probe.returncode == 0

    def build_command(self, name: str, candidate: Path, in_dir: Path, out_dir: Path) -> list[str]:
        c = self.cfg
        return [
            self.engine, "run", "--rm", f"--name={name}",
            f"--network={c.network}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            f"--memory={c.memory}", f"--memory-swap={c.memory}",
            f"--cpus={c.cpus}",
            f"--pids-limit={c.pids_limit}",
            "--user=65534:65534",
            "--tmpfs=/tmp:rw,size=64m,noexec,nosuid,nodev",
            "--env=PYTHONDONTWRITEBYTECODE=1",
            "--env=POLARS_MAX_THREADS=1",
            "-v", f"{PACKAGE_DIR}:{CONTAINER_PKG}:ro",
            "-v", f"{candidate.resolve()}:/sandbox/candidate.py:ro",
            "-v", f"{in_dir}:/sandbox/inputs:ro",
            "-v", f"{out_dir}:/sandbox/out:rw",
            "--entrypoint=python",
            c.image,
            "-I", "-m", "quant_loop.agent.sandbox_entry",
            "--candidate", "/sandbox/candidate.py",
            "--inputs", "/sandbox/inputs",
            "--out", "/sandbox/out",
        ]  # fmt: skip

    def run(self, candidate_file: Path, inputs: dict[str, pl.DataFrame]) -> RunResult:
        with tempfile.TemporaryDirectory(prefix="qloop-sbx-") as tmp:
            in_dir, out_dir = _stage(inputs, Path(tmp))
            name = f"qloop-{uuid.uuid4().hex[:12]}"
            cmd = self.build_command(name, candidate_file, in_dir, out_dir)
            start = time.monotonic()
            try:
                proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    cmd, capture_output=True, text=True, timeout=self.cfg.timeout_s, check=False
                )
                res = RunResult(
                    ok=False,
                    returncode=proc.returncode,
                    duration_s=time.monotonic() - start,
                    stderr=proc.stderr[-4000:],
                )
            except subprocess.TimeoutExpired:
                subprocess.run(  # noqa: S603 - fixed argv, no shell
                    [self.engine, "kill", name], capture_output=True, check=False, timeout=30
                )
                res = RunResult(False, None, time.monotonic() - start, timed_out=True)
            return _collect(out_dir, inputs, res)


class UnsafeLocalRunner:
    """Local subprocess with rlimits. NO filesystem/network isolation. Tests only."""

    def __init__(
        self,
        timeout_s: float = 120.0,
        memory_bytes: int = 4 * 1024**3,
        *,
        i_understand_this_is_not_a_sandbox: bool = False,
    ) -> None:
        if not i_understand_this_is_not_a_sandbox:
            raise PermissionError(
                "UnsafeLocalRunner provides no isolation; pass "
                "i_understand_this_is_not_a_sandbox=True (tests / trusted code only)"
            )
        self.timeout_s = timeout_s
        self.memory_bytes = memory_bytes

    def _limits(self) -> None:  # pragma: no cover - runs in the child process
        import resource

        cpu = int(self.timeout_s) + 5
        # Best effort: macOS rejects RLIMIT_AS, so each limit is applied independently.
        # The wall-clock timeout in ``run`` always applies. This runner is not a sandbox.
        for limit, value in (
            (resource.RLIMIT_AS, self.memory_bytes),
            (resource.RLIMIT_CPU, cpu),
            (resource.RLIMIT_NOFILE, 256),
        ):
            try:
                _, hard = resource.getrlimit(limit)
                if hard != resource.RLIM_INFINITY:
                    value = min(value, hard)
                resource.setrlimit(limit, (value, value))
            except (ValueError, OSError):
                pass

    def run(self, candidate_file: Path, inputs: dict[str, pl.DataFrame]) -> RunResult:
        with tempfile.TemporaryDirectory(prefix="qloop-local-") as tmp:
            in_dir, out_dir = _stage(inputs, Path(tmp))
            cmd: Sequence[str] = [
                sys.executable, "-I", "-m", "quant_loop.agent.sandbox_entry",
                "--candidate", str(candidate_file.resolve()),
                "--inputs", str(in_dir), "--out", str(out_dir),
            ]  # fmt: skip
            env = {"PATH": os.environ.get("PATH", ""), "POLARS_MAX_THREADS": "1", "HOME": tmp}
            start = time.monotonic()
            try:
                proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    env=env,
                    cwd=tmp,
                    preexec_fn=self._limits if os.name == "posix" else None,
                    check=False,
                )
                res = RunResult(False, proc.returncode, time.monotonic() - start,
                                stderr=proc.stderr[-4000:])  # fmt: skip
            except subprocess.TimeoutExpired:
                res = RunResult(False, None, time.monotonic() - start, timed_out=True)
            return _collect(out_dir, inputs, res)
