"""MLflow wrapper for experiment artifacts and champion/challenger state.

Runs, parameters, metrics and artifacts go to a self-hosted MLflow store
(default: local SQLite). Which models are *active* (used by the correlation
gate) and which one is the champion is kept in a small JSON state file next to
the store, with an append-only history so every promotion can be audited and
rolled back.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from quant_loop.core.schemas import EvaluationReport

# Local-first: never phone home from a research tool.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

STATE_FILE = "registry_state.json"


@dataclass
class ActiveModel:
    name: str
    run_id: str
    role: str  # "champion" | "challenger"
    feature_names: list[str]
    model_kind: str
    predictions_path: str
    promoted_at: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegistryState:
    champion: str | None = None
    active: dict[str, ActiveModel] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "champion": self.champion,
                "active": {k: asdict(v) for k, v in self.active.items()},
                "history": self.history,
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> RegistryState:
        raw = json.loads(text)
        return cls(
            champion=raw.get("champion"),
            active={k: ActiveModel(**v) for k, v in raw.get("active", {}).items()},
            history=list(raw.get("history", [])),
        )


class ModelRegistry:
    """Thin, typed facade over MLflow plus a JSON champion/challenger state."""

    def __init__(
        self,
        root: str | Path = "artifacts/registry",
        tracking_uri: str | None = None,
        experiment: str = "quant-loop",
    ) -> None:
        import mlflow

        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = tracking_uri or f"sqlite:///{(self.root / 'mlflow.db').resolve()}"
        self.experiment = experiment
        self._mlflow = mlflow
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(experiment)
        self.experiment_id = (
            exp.experiment_id
            if exp is not None
            else mlflow.create_experiment(
                experiment, artifact_location=(self.root / "mlartifacts").resolve().as_uri()
            )
        )

    # ------------------------------------------------------------------ state

    @property
    def state_path(self) -> Path:
        return self.root / STATE_FILE

    def state(self) -> RegistryState:
        if not self.state_path.exists():
            return RegistryState()
        return RegistryState.from_json(self.state_path.read_text())

    def _save(self, state: RegistryState) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(state.to_json())
        tmp.replace(self.state_path)

    # ------------------------------------------------------------------ logging

    def log_experiment(
        self,
        name: str,
        params: Mapping[str, Any],
        metrics: Mapping[str, float],
        predictions: pl.DataFrame | None = None,
        report: EvaluationReport | None = None,
        tags: Mapping[str, str] | None = None,
        texts: Mapping[str, str] | None = None,
    ) -> str:
        """Log one experiment run; returns the MLflow run id."""
        mlflow = self._mlflow
        mlflow.set_tracking_uri(self.tracking_uri)
        with mlflow.start_run(experiment_id=self.experiment_id, run_name=name) as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.set_tags({"quant_loop.name": name, **(tags or {})})
            if report is not None:
                mlflow.log_dict(asdict(report), "evaluation_report.json")
                mlflow.set_tag("quant_loop.passed_gate", str(report.passed_gate))
            for fname, text in (texts or {}).items():
                mlflow.log_text(text, fname)
            run_id: str = run.info.run_id
            if predictions is not None:
                local = self._predictions_path(run_id)
                local.parent.mkdir(parents=True, exist_ok=True)
                predictions.write_parquet(local)
                mlflow.log_artifact(str(local), artifact_path="predictions")
        return run_id

    def _predictions_path(self, run_id: str) -> Path:
        return self.root / "predictions" / f"{run_id}.parquet"

    def run(self, run_id: str) -> dict[str, Any]:
        r = self._mlflow.get_run(run_id)
        return {
            "run_id": run_id,
            "params": dict(r.data.params),
            "metrics": dict(r.data.metrics),
            "tags": dict(r.data.tags),
        }

    def list_runs(self, max_results: int = 200) -> pl.DataFrame:
        client = self._mlflow.tracking.MlflowClient(self.tracking_uri)
        runs = client.search_runs(
            [self.experiment_id], order_by=["attributes.start_time DESC"], max_results=max_results
        )
        rows: list[dict[str, Any]] = []
        for r in runs:
            row: dict[str, Any] = {
                "run_id": r.info.run_id,
                "name": r.data.tags.get("quant_loop.name", r.info.run_name),
                "start_time": datetime.fromtimestamp(r.info.start_time / 1000, UTC),
                "passed_gate": r.data.tags.get("quant_loop.passed_gate", ""),
            }
            row.update({f"m.{k}": v for k, v in r.data.metrics.items()})
            rows.append(row)
        return pl.DataFrame(rows) if rows else pl.DataFrame()

    # ------------------------------------------------------------------ champion / challenger

    def promote(
        self,
        name: str,
        run_id: str,
        feature_names: list[str],
        model_kind: str,
        role: str = "champion",
        extra: Mapping[str, Any] | None = None,
    ) -> ActiveModel:
        """Mark a logged run as active. A new champion demotes the old one to challenger."""
        if role not in {"champion", "challenger"}:
            raise ValueError("role must be 'champion' or 'challenger'")
        preds = self._predictions_path(run_id)
        if not preds.exists():
            raise FileNotFoundError(f"run {run_id} has no stored predictions")
        state = self.state()
        now = datetime.now(UTC).isoformat()
        if role == "champion" and state.champion and state.champion in state.active:
            state.active[state.champion].role = "challenger"
        model = ActiveModel(
            name=name,
            run_id=run_id,
            role=role,
            feature_names=list(feature_names),
            model_kind=model_kind,
            predictions_path=str(preds),
            promoted_at=now,
            extra=dict(extra or {}),
        )
        state.active[name] = model
        previous = state.champion
        if role == "champion":
            state.champion = name
        state.history.append(
            {
                "at": now,
                "event": f"promote_{role}",
                "name": name,
                "run_id": run_id,
                "previous_champion": previous,
            }
        )
        self._save(state)
        self._tag(run_id, role)
        return model

    def retire(self, name: str, reason: str) -> None:
        state = self.state()
        if name not in state.active:
            raise KeyError(name)
        model = state.active.pop(name)
        if state.champion == name:
            state.champion = None
        state.history.append(
            {
                "at": datetime.now(UTC).isoformat(),
                "event": "retire",
                "name": name,
                "run_id": model.run_id,
                "reason": reason,
            }
        )
        self._save(state)
        self._tag(model.run_id, "retired")

    def rollback(self, reason: str) -> str | None:
        """Retire the current champion and reinstate the previous one, if still active."""
        state = self.state()
        current = state.champion
        if current is None:
            return None
        previous: str | None = next(
            (
                h.get("previous_champion")
                for h in reversed(state.history)
                if h["event"] == "promote_champion" and h["name"] == current
            ),
            None,
        )
        self.retire(current, reason=f"rollback: {reason}")
        state = self.state()
        if previous and previous in state.active:
            state.champion = previous
            state.active[previous].role = "champion"
            state.history.append(
                {
                    "at": datetime.now(UTC).isoformat(),
                    "event": "rollback",
                    "name": previous,
                    "replaced": current,
                    "reason": reason,
                }
            )
            self._save(state)
            self._tag(state.active[previous].run_id, "champion")
            return previous
        return None

    def champion(self) -> ActiveModel | None:
        state = self.state()
        return state.active.get(state.champion) if state.champion else None

    def active_predictions(self) -> dict[str, pl.DataFrame]:
        """OOS predictions of every active model (for the correlation gate)."""
        return {
            name: pl.read_parquet(m.predictions_path) for name, m in self.state().active.items()
        }

    def _tag(self, run_id: str, role: str) -> None:
        client = self._mlflow.tracking.MlflowClient(self.tracking_uri)
        client.set_tag(run_id, "quant_loop.role", role)


def scratch_registry() -> ModelRegistry:  # pragma: no cover - convenience for notebooks
    return ModelRegistry(tempfile.mkdtemp(prefix="quant-loop-registry-"))
