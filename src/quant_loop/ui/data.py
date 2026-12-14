"""UI-independent logic for the web interface (unit-testable without Streamlit)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl

from quant_loop.agent.config import AgentConfig
from quant_loop.agent.memory import ExperimentMemory
from quant_loop.baselines.features import (
    Amihud,
    DollarVolume,
    Momentum,
    ShortTermReversal,
    Volatility,
    build_features,
)
from quant_loop.core.backtest import StrategyMetrics, evaluate_predictions
from quant_loop.core.data_pit import make_target, universe_mask
from quant_loop.core.gatekeeper import PromotionGate
from quant_loop.core.schemas import (
    CostConfig,
    EvaluationConfig,
    EvaluationReport,
    FeaturePlugin,
)
from quant_loop.explain.cards import card_from_result
from quant_loop.explain.interpreter import ModelCard
from quant_loop.pipeline import (
    Configs,
    ExperimentResult,
    load_panel,
    log_and_register,
    run_experiment,
)
from quant_loop.production.monitor import MonitoringConfig
from quant_loop.registry.store import ModelRegistry

# Palette slots (validated reference palette): 1 = blue, 2 = orange.
SERIES_1 = "#338ced"  # dark-mode step of slot 1 (validated on #020617 and #0E1223)
SERIES_2 = "#e76624"  # dark-mode step of slot 2


@dataclass
class AppContext:
    cfg: Configs
    agent_cfg: AgentConfig
    monitoring: MonitoringConfig
    registry: ModelRegistry
    memory: ExperimentMemory
    panel: pl.DataFrame
    labeled: pl.DataFrame  # targets + universe flag, no features
    workspace: Path


def load_context(
    config_dir: str | Path, registry_dir: str | Path, workspace: str | Path
) -> AppContext:
    cdir, ws = Path(config_dir), Path(workspace)
    cfg = Configs.load(cdir)
    agent_cfg = AgentConfig.from_yaml(cdir / "agent.yaml")
    monitoring = MonitoringConfig.from_yaml(cdir / "monitoring.yaml")
    panel = load_panel(cfg.universe)
    labeled = universe_mask(make_target(panel, cfg.evaluation.target), cfg.universe.filters)
    return AppContext(
        cfg=cfg,
        agent_cfg=agent_cfg,
        monitoring=monitoring,
        registry=ModelRegistry(registry_dir),
        memory=ExperimentMemory(ws / agent_cfg.paths.memory_db),
        panel=panel,
        labeled=labeled,
        workspace=ws,
    )


# --------------------------------------------------------------------------- model lab


@dataclass(frozen=True)
class LabSpec:
    """Everything the user can change in the model lab."""

    momentum: tuple[int, int] | None = (60, 5)
    reversal: int | None = 5
    volatility: int | None = 20
    dollar_volume: int | None = 20
    amihud: int | None = 20
    model_kind: Literal["ridge", "lightgbm"] = "ridge"
    alpha: float = 10.0
    n_estimators: int = 200
    num_leaves: int = 15
    learning_rate: float = 0.03
    cost_bps_per_side: float = 7.0
    quantile: float = 0.2
    rebalance_every_days: int = 5

    def plugins(self) -> list[FeaturePlugin]:
        out: list[FeaturePlugin] = []
        if self.momentum:
            out.append(Momentum(*self.momentum))
        if self.reversal:
            out.append(ShortTermReversal(self.reversal))
        if self.volatility:
            out.append(Volatility(self.volatility))
        if self.dollar_volume:
            out.append(DollarVolume(self.dollar_volume))
        if self.amihud:
            out.append(Amihud(self.amihud))
        return out

    def name(self) -> str:
        feats = "+".join(p.name for p in self.plugins())
        return f"lab_{self.model_kind}_{feats}"[:120]

    def model_params(self) -> dict[str, Any]:
        if self.model_kind == "ridge":
            return {"alpha": self.alpha}
        return {
            "params": {
                "n_estimators": self.n_estimators,
                "num_leaves": self.num_leaves,
                "learning_rate": self.learning_rate,
            }
        }

    def evaluation(self, base: EvaluationConfig) -> EvaluationConfig:
        commission = min(base.costs.commission_bps, self.cost_bps_per_side)
        return base.model_copy(
            update={
                "costs": CostConfig(
                    commission_bps=commission, slippage_bps=self.cost_bps_per_side - commission
                ),
                "portfolio": base.portfolio.model_copy(
                    update={
                        "quantile": self.quantile,
                        "rebalance_every_days": self.rebalance_every_days,
                    }
                ),
            }
        )


@dataclass
class LabResult:
    spec: LabSpec
    result: ExperimentResult
    report: EvaluationReport
    champion: StrategyMetrics | None
    card: ModelCard
    configs: Configs
    warnings: list[str] = field(default_factory=list)


def champion_metrics(ctx: AppContext, ev: EvaluationConfig | None = None) -> StrategyMetrics | None:
    champ = ctx.registry.champion()
    if champ is None:
        return None
    preds = pl.read_parquet(champ.predictions_path)
    return evaluate_predictions(champ.name, preds, ctx.labeled, ev or ctx.cfg.evaluation)


def run_lab(ctx: AppContext, spec: LabSpec) -> LabResult:
    """Walk-forward evaluate a lab spec and judge it with the real promotion gate.

    Every lab evaluation is recorded in agent memory as a trial, so manual
    tinkering is charged to the deflated-Sharpe multiple-testing budget too.
    """
    plugins = spec.plugins()
    if not plugins:
        raise ValueError("select at least one feature")
    ev = spec.evaluation(ctx.cfg.evaluation)
    cfg = Configs(universe=ctx.cfg.universe, evaluation=ev, gates=ctx.cfg.gates)
    dataset, cols = build_features(ctx.labeled, plugins)
    result = run_experiment(
        spec.name(), dataset, cols, cfg, spec.model_kind, model_params=spec.model_params()
    )
    champion = champion_metrics(ctx, ev)
    warnings: list[str] = []
    lo, hi = ctx.cfg.gates.costs_bps_per_side_range
    if not lo <= spec.cost_bps_per_side <= hi:
        warnings.append(
            f"costs of {spec.cost_bps_per_side} bps/side are outside the gate's {lo}-{hi} range; "
            "this run cannot be promoted"
        )
    baseline = champion if champion is not None else result.metrics
    report = PromotionGate(ctx.cfg.gates).evaluate(
        result.metrics,
        baseline,
        ctx.registry.active_predictions(),
        canary_failures=0,  # lab features are the frozen, canary-tested baselines
        n_trials=ctx.memory.n_trials() + 1,
        sr_variance=ctx.memory.sharpe_variance(),
    )
    if warnings:
        report = EvaluationReport(
            **{
                **asdict(report),
                "passed_gate": False,
                "rejection_reasons": [*report.rejection_reasons, *warnings],
            }
        )
    ctx.memory.record(
        f"lab:{spec.name()}",
        json.dumps(asdict(spec), sort_keys=True),
        "accepted" if report.passed_gate else "rejected",
        hypothesis="manual model-lab experiment",
        stage="gate",
        reasons=report.rejection_reasons,
        metrics=result.metric_dict(),
    )
    return LabResult(
        spec, result, report, champion, card_from_result(result, cfg, report), cfg, warnings
    )


def save_lab(ctx: AppContext, lab: LabResult, promote: bool) -> str:
    """Log a lab run to MLflow; promote only if it passed the gate."""
    if promote and not lab.report.passed_gate:
        raise PermissionError("only gate-approved models can be promoted")
    return log_and_register(
        lab.result,
        ctx.registry,
        promote_as="champion" if promote else None,
        report=lab.report,
        extra={
            "deflated_sharpe_pvalue": lab.report.deflated_sharpe_pvalue,
            "max_corr_with_live": lab.report.max_corr_with_live,
        },
    )


# --------------------------------------------------------------------------- frames for charts


def equity_frame(series: dict[str, StrategyMetrics], column: str = "net") -> pl.DataFrame:
    """Long frame (date, series, growth_of_1) of compounded daily returns."""
    frames = []
    for name, m in series.items():
        if m.daily is None:
            continue
        frames.append(
            m.daily.select(
                "date",
                pl.lit(name).alias("series"),
                (1.0 + pl.col(column)).cum_prod().alias("growth_of_1"),
            )
        )
    return pl.concat(frames) if frames else pl.DataFrame()


def gross_vs_net(m: StrategyMetrics) -> pl.DataFrame:
    if m.daily is None:
        return pl.DataFrame()
    return pl.concat(
        [
            m.daily.select(
                "date",
                pl.lit(label).alias("series"),
                (1.0 + pl.col(col)).cum_prod().alias("growth_of_1"),
            )
            for col, label in (("net", "after costs"), ("gross", "before costs"))
        ]
    )


def rolling_ic_frame(m: StrategyMetrics, labeled: pl.DataFrame, window: int = 63) -> pl.DataFrame:
    from quant_loop.core.backtest import daily_rank_ic

    ic = daily_rank_ic(m.predictions, labeled)
    return ic.with_columns(
        pl.col("ic").rolling_mean(window, min_samples=window).alias("rolling_ic")
    )


def weights_frame(card: ModelCard) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "feature": [f.name for f in card.features],
            "weight": [f.weight for f in card.features],
            "direction": ["positive" if f.weight >= 0 else "negative" for f in card.features],
            "meaning": [f.description for f in card.features],
        }
    )


def memory_frame(memory: ExperimentMemory, limit: int = 500) -> pl.DataFrame:
    rows = memory.rows(limit=limit)
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(
        [
            {
                "id": r["id"],
                "candidate": r["candidate"],
                "status": r["status"],
                "stage": r["stage"],
                "mean_oos_ic": r["metrics"].get("mean_oos_ic"),
                "net_sharpe": r["metrics"].get("net_sharpe"),
                "reasons": "; ".join(r["reasons"])[:300],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    )


def active_models_frame(registry: ModelRegistry) -> pl.DataFrame:
    state = registry.state()
    if not state.active:
        return pl.DataFrame()
    return pl.DataFrame(
        [
            {
                "model": m.name,
                "role": m.role,
                "features": ", ".join(m.feature_names),
                "mean_oos_ic": m.extra.get("mean_oos_ic"),
                "net_sharpe": m.extra.get("net_sharpe"),
                "promoted_at": m.promoted_at[:19],
            }
            for m in state.active.values()
        ]
    )


def run_counts(memory: ExperimentMemory) -> tuple[int, int]:
    """(model-lab runs, research-loop runs) recorded in the experiment memory."""
    rows = memory.rows()
    lab = sum(1 for r in rows if str(r["candidate"]).startswith("lab:"))
    return lab, len(rows) - lab


def has_forecasts(ctx: AppContext) -> bool:
    out = ctx.workspace / ctx.monitoring.shadow.output_dir
    return out.is_dir() and any(out.glob("forecast_*.parquet"))
