"""Live-model health: rolling rank IC, PSI feature drift, alerts and auto-rollback.

Alerts are appended to a local JSONL file (and returned); with
``rollback.auto_rollback`` enabled a critical alert retires the champion and
reinstates the previous one through the registry.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from quant_loop.core.backtest import daily_rank_ic
from quant_loop.core.schemas import KEY_COLUMNS, FloatArray

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- config


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ShadowConfig(_M):
    output_dir: str = "artifacts/shadow_forecasts"
    quantile: float = Field(default=0.2, gt=0, le=0.5)


class RollingICConfig(_M):
    window_days: int = Field(default=20, ge=2)
    floor: float = -0.02
    consecutive_days: int = Field(default=10, ge=1)


class DriftConfig(_M):
    psi_bins: int = Field(default=10, ge=2)
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    reference_days: int = Field(default=252, ge=20)
    current_days: int = Field(default=20, ge=5)


class RollbackConfig(_M):
    auto_rollback: bool = False


class MonitoringConfig(_M):
    shadow: ShadowConfig = ShadowConfig()
    rolling_ic: RollingICConfig = RollingICConfig()
    drift: DriftConfig = DriftConfig()
    rollback: RollbackConfig = RollbackConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        with Path(path).open(encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))


# --------------------------------------------------------------------------- metrics


def rolling_rank_ic(
    forecasts: pl.DataFrame, labeled_panel: pl.DataFrame, window: int = 20
) -> pl.DataFrame:
    """Daily rank IC of realised forecasts and its trailing ``window``-day mean.

    Only dates whose 5-day forward label is already known are included, so the
    series is naturally delayed by the label horizon.
    """
    ic = daily_rank_ic(forecasts.select(*KEY_COLUMNS, "prediction"), labeled_panel)
    return ic.with_columns(
        pl.col("ic").rolling_mean(window, min_samples=window).alias("rolling_ic")
    )


def population_stability_index(
    reference: FloatArray, current: FloatArray, bins: int = 10, eps: float = 1e-4
) -> float:
    """PSI with quantile bins from the reference distribution.

    Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size < bins or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:
        return 0.0 if np.allclose(cur, ref[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / ref.size
    q = np.histogram(cur, edges)[0] / cur.size
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def feature_psi(
    features: pl.DataFrame, columns: Sequence[str], reference_end: date, cfg: DriftConfig
) -> dict[str, float]:
    """PSI per feature: trailing reference window up to ``reference_end`` vs the latest days."""
    dates = features["date"].unique().sort()
    ref_dates = dates.filter(dates <= reference_end).tail(cfg.reference_days)
    cur_dates = dates.filter(dates > reference_end).tail(cfg.current_days)
    ref = features.filter(pl.col("date").is_in(ref_dates.to_list()))
    cur = features.filter(pl.col("date").is_in(cur_dates.to_list()))
    return {
        c: population_stability_index(ref[c].to_numpy(), cur[c].to_numpy(), cfg.psi_bins)
        for c in columns
    }


# --------------------------------------------------------------------------- health


@dataclass(frozen=True)
class Alert:
    level: Literal["warning", "critical"]
    kind: Literal["rolling_ic", "psi"]
    message: str
    value: float


@dataclass
class HealthReport:
    model: str
    as_of: str
    rolling_ic_last: float | None
    days_below_floor: int
    psi: dict[str, float]
    alerts: list[Alert] = field(default_factory=list)

    @property
    def critical(self) -> bool:
        return any(a.level == "critical" for a in self.alerts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["critical"] = self.critical
        return d


def _trailing_run_below(values: FloatArray, floor: float) -> int:
    n = 0
    for v in values[::-1]:
        if np.isfinite(v) and v < floor:
            n += 1
        else:
            break
    return n


def assess_health(
    model: str,
    ic_series: pl.DataFrame,
    psi: dict[str, float],
    cfg: MonitoringConfig,
) -> HealthReport:
    alerts: list[Alert] = []
    rolling = ic_series["rolling_ic"].drop_nulls().to_numpy() if ic_series.height else np.array([])
    last = float(rolling[-1]) if rolling.size else None
    below = _trailing_run_below(rolling, cfg.rolling_ic.floor)
    if below >= cfg.rolling_ic.consecutive_days:
        alerts.append(Alert("critical", "rolling_ic",
                            f"{cfg.rolling_ic.window_days}d rolling IC below "
                            f"{cfg.rolling_ic.floor} for {below} consecutive days",
                            last if last is not None else float("nan")))  # fmt: skip
    elif last is not None and last < cfg.rolling_ic.floor:
        msg = f"rolling IC {last:+.4f} below floor ({below} day(s))"
        alerts.append(Alert("warning", "rolling_ic", msg, last))
    for name, value in sorted(psi.items()):
        if not np.isfinite(value) or value >= cfg.drift.psi_alert:
            alerts.append(
                Alert("critical", "psi", f"major drift in {name}: PSI={value:.3f}", value)
            )
        elif value >= cfg.drift.psi_warn:
            alerts.append(
                Alert("warning", "psi", f"moderate drift in {name}: PSI={value:.3f}", value)
            )
    as_of = str(ic_series["date"].max()) if ic_series.height else ""
    return HealthReport(model, as_of, last, below, psi, alerts)


def record_alerts(report: HealthReport, path: str | Path) -> None:
    """Append the report's alerts to a JSONL log and emit them via logging."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        for a in report.alerts:
            rec = {"at": datetime.now(UTC).isoformat(), "model": report.model, **asdict(a)}
            fh.write(json.dumps(rec) + "\n")
            (log.error if a.level == "critical" else log.warning)(
                "[%s] %s", report.model, a.message
            )


def maybe_rollback(report: HealthReport, registry: Any, cfg: MonitoringConfig) -> str | None:
    """Roll the champion back on a critical alert if auto-rollback is enabled."""
    if not (report.critical and cfg.rollback.auto_rollback):
        return None
    reasons = "; ".join(a.message for a in report.alerts if a.level == "critical")
    restored: str | None = registry.rollback(reasons)
    return restored


def run_monitoring(
    registry: Any,
    inference: Any,
    panel: pl.DataFrame,
    labeled_panel: pl.DataFrame,
    reference_end: date,
    cfg: MonitoringConfig,
    alerts_path: str | Path | None = None,
) -> HealthReport:
    """Score the champion's stored shadow forecasts and its features' drift."""
    from quant_loop.production.inference import compute_model_features

    champ = registry.champion()
    if champ is None:
        raise RuntimeError("no champion to monitor")
    forecasts = inference.load_forecasts(champ.name)
    if forecasts.height:
        ic = rolling_rank_ic(forecasts, labeled_panel, cfg.rolling_ic.window_days)
    else:
        ic = pl.DataFrame(schema={"date": pl.Date, "ic": pl.Float64, "rolling_ic": pl.Float64})
    feats = compute_model_features(panel, champ, inference.runner, inference.fundamentals)
    psi = feature_psi(feats, champ.feature_names, reference_end, cfg.drift)
    report = assess_health(champ.name, ic, psi, cfg)
    if alerts_path is not None:
        record_alerts(report, alerts_path)
    return report
