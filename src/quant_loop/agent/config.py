"""Typed configuration for the autonomous loop (``configs/agent.yaml``)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ProposerConfig(_Model):
    kind: Literal["mock", "openai_compatible"] = "mock"
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5-coder:7b"
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64)
    request_timeout_s: float = Field(default=120.0, gt=0)


class SandboxConfig(_Model):
    engine: Literal["podman", "docker"] = "podman"
    image: str = "localhost/quant-loop-sandbox:0.1"
    network: Literal["none"] = "none"
    read_only_rootfs: Literal[True] = True
    memory: str = "2g"
    cpus: float = Field(default=1.0, gt=0)
    pids_limit: int = Field(default=128, ge=16)
    timeout_s: float = Field(default=300.0, gt=0)

    @field_validator("memory")
    @classmethod
    def _mem(cls, v: str) -> str:
        if not v[:-1].isdigit() or v[-1].lower() not in "kmg":
            raise ValueError("memory must look like '512m' or '2g'")
        return v


class PathsConfig(_Model):
    candidates_dir: str = "workspace/candidates"
    memory_db: str = "workspace/agent_memory.sqlite"

    @field_validator("candidates_dir", "memory_db")
    @classmethod
    def _no_vault(cls, v: str) -> str:
        if "vault_holdout" in v or "core" in Path(v).parts:
            raise ValueError("agent paths may not point at the vault or the core")
        return v


class LoopConfig(_Model):
    max_iterations: int = Field(default=10, ge=1)
    stop_after_consecutive_failures: int = Field(default=5, ge=1)


class AgentConfig(_Model):
    proposer: ProposerConfig = ProposerConfig()
    sandbox: SandboxConfig = SandboxConfig()
    paths: PathsConfig = PathsConfig()
    loop: LoopConfig = LoopConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load ``agent.yaml``. ``QUANT_LOOP_SANDBOX_ENGINE`` (podman|docker) overrides the engine;
        it is validated like the file, so it cannot weaken any other sandbox setting."""
        with Path(path).open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        engine = os.environ.get("QUANT_LOOP_SANDBOX_ENGINE")
        if engine:
            data.setdefault("sandbox", {})["engine"] = engine
        return cls.model_validate(data)
