"""The autonomous research loop.

propose -> AST-validate -> write to workspace -> sandboxed compute (base + canary
panels) -> host-side contract and canary checks -> purged walk-forward
evaluation -> promotion gate -> MLflow + append-only memory.

Each candidate is evaluated as a *standalone* model on its own feature(s), so
the "< 0.70 correlation with every active model" gate selects genuinely new
signals. A promoted candidate becomes the champion and the previous champion
stays active as a challenger (the active set is what later candidates must be
uncorrelated with and must beat).
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from quant_loop.agent.config import AgentConfig
from quant_loop.agent.memory import ExperimentMemory, Status
from quant_loop.agent.proposer import Proposal, ProposalContext, Proposer
from quant_loop.agent.runner import CandidateRunner
from quant_loop.agent.validator import validate_source
from quant_loop.baselines.features import BASELINE_FEATURES
from quant_loop.core import gatekeeper
from quant_loop.core.backtest import StrategyMetrics, evaluate_predictions
from quant_loop.core.gatekeeper import (
    PromotionGate,
    canary_from_outputs,
    check_plugin_output,
    hash_tree,
    make_canary_inputs,
    plugin_input,
    verify_core_integrity,
)
from quant_loop.core.schemas import KEY_COLUMNS, EvaluationReport
from quant_loop.fundamentals.features import FUNDAMENTAL_FEATURE_NAMES, fundamental_columns
from quant_loop.fundamentals.pit import FundamentalsTable
from quant_loop.pipeline import (
    Configs,
    build_dataset,
    log_and_register,
    run_baselines,
    run_experiment,
)
from quant_loop.registry.store import ModelRegistry

CORE_DIR = Path(gatekeeper.__file__).resolve().parent
PRICE_INPUT_COLUMNS = ("open", "high", "low", "close", "volume", "is_delisted")


def scramble_after(frame: pl.DataFrame, cutoff: date, seed: int) -> pl.DataFrame:
    """Multiply every non-key numeric value dated after ``cutoff`` by random noise.

    Used on the fundamental input columns of the canary panels: the core canary perturbs
    prices after the cutoff, and this does the same for fundamentals, so a candidate that
    reads future fundamentals changes its past output and fails the canary.
    """
    rng = np.random.default_rng(seed)
    after = pl.col("date") > cutoff
    cols = [c for c in frame.columns if c not in KEY_COLUMNS]
    return frame.with_columns(
        pl.when(after)
        .then(pl.col(c) * pl.Series(np.exp(rng.normal(0.0, 0.5, frame.height))))
        .otherwise(pl.col(c))
        .alias(c)
        for c in cols
    )


@dataclass
class IterationOutcome:
    iteration: int
    candidate: str
    status: str
    stage: str
    reasons: list[str] = field(default_factory=list)
    report: EvaluationReport | None = None
    run_id: str | None = None


class ResearchLoop:
    def __init__(
        self,
        cfg: Configs,
        agent_cfg: AgentConfig,
        registry: ModelRegistry,
        memory: ExperimentMemory,
        runner: CandidateRunner,
        proposer: Proposer,
        panel: pl.DataFrame,
        workspace_root: str | Path = ".",
        canary_seed: int = 0,
        on_event: Callable[[IterationOutcome], None] | None = None,
        fundamentals: FundamentalsTable | None = None,
    ) -> None:
        self.cfg = cfg
        self.agent_cfg = agent_cfg
        self.registry = registry
        self.memory = memory
        self.runner = runner
        self.proposer = proposer
        self.panel = panel
        self.canary_seed = canary_seed
        self.on_event = on_event
        self.candidates_dir = (Path(workspace_root) / agent_cfg.paths.candidates_dir).resolve()
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.gate = PromotionGate(cfg.gates)
        # immutable-core fingerprint, re-verified on every iteration
        self.core_hashes = hash_tree(CORE_DIR)
        self.pit = plugin_input(panel)
        # Fundamentals are offered to candidates as extra PIT input columns when enabled.
        self.fundamentals = fundamentals
        self.fund_cols = (
            fundamental_columns(self.pit, fundamentals) if fundamentals is not None else None
        )
        self.dataset, _ = build_dataset(panel, BASELINE_FEATURES, cfg)
        if registry.champion() is None:
            run_baselines(cfg, registry, panel)
        self.baseline = self._champion_metrics()

    # ------------------------------------------------------------------ helpers

    def _champion_metrics(self) -> StrategyMetrics:
        champ = self.registry.champion()
        if champ is None:
            raise RuntimeError("registry has no champion")
        preds = pl.read_parquet(champ.predictions_path)
        return evaluate_predictions(champ.name, preds, self.dataset, self.cfg.evaluation)

    def _active_features(self) -> tuple[str, ...]:
        feats: list[str] = []
        for model in self.registry.state().active.values():
            feats.extend(f for f in model.feature_names if f not in feats)
        return tuple(feats)

    def _finish(self, outcome: IterationOutcome) -> IterationOutcome:
        if self.on_event:
            self.on_event(outcome)
        return outcome

    def _write_candidate(self, iteration: int, name: str, code: str) -> Path:
        path = (self.candidates_dir / f"{iteration:04d}_{name}.py").resolve()
        if path.parent != self.candidates_dir:
            raise PermissionError("candidate path escapes the workspace")
        path.write_text(code, encoding="utf-8")
        return path

    def _base_with_fundamentals(self) -> pl.DataFrame:
        assert self.fund_cols is not None
        return self.pit.join(self.fund_cols, on=list(KEY_COLUMNS), how="left")

    def _with_fundamentals(
        self, perturbed: list[pl.DataFrame], cutoffs: tuple[date, ...], iteration: int
    ) -> list[pl.DataFrame]:
        """Canary panels with fundamental columns recomputed and scrambled after each cutoff."""
        assert self.fundamentals is not None
        out: list[pl.DataFrame] = []
        for k, (df, cutoff) in enumerate(zip(perturbed, cutoffs, strict=True)):
            cols = fundamental_columns(df, self.fundamentals)
            seed = self.canary_seed + 7919 * (iteration + 1) + k
            scrambled = scramble_after(cols, cutoff, seed)
            out.append(df.join(scrambled, on=list(KEY_COLUMNS), how="left"))
        return out

    # ------------------------------------------------------------------ one iteration

    def step(self) -> IterationOutcome:
        verify_core_integrity(self.core_hashes, CORE_DIR)
        iteration = self.memory.count()
        ctx = ProposalContext(
            iteration=iteration,
            memory_summary=self.memory.summary_for_prompt(),
            active_features=self._active_features(),
            available_columns=PRICE_INPUT_COLUMNS
            + (FUNDAMENTAL_FEATURE_NAMES if self.fund_cols is not None else ()),
        )
        try:
            proposal = self.proposer.propose(ctx)
        except Exception:
            tb = traceback.format_exc(limit=3)
            self.memory.record("proposer_error", "", "error", stage="propose", traceback=tb)
            return self._finish(IterationOutcome(iteration, "proposer_error", "error", "propose",
                                                 [tb.splitlines()[-1]]))  # fmt: skip
        return self._finish(self._evaluate(iteration, proposal))

    def _evaluate(self, iteration: int, p: Proposal) -> IterationOutcome:
        mem = self.memory
        if mem.seen(p.code):
            mem.record(p.name, p.code, "duplicate", hypothesis=p.hypothesis, stage="dedupe")
            return IterationOutcome(iteration, p.name, "duplicate", "dedupe", ["already tried"])

        # 1. static validation
        check = validate_source(p.code)
        if not check.ok or check.spec is None:
            mem.record(p.name, p.code, "invalid", hypothesis=p.hypothesis, stage="validate",
                       reasons=check.errors)  # fmt: skip
            return IterationOutcome(iteration, p.name, "invalid", "validate", check.errors)
        spec = check.spec

        # 2. sandboxed execution on the base panel and the canary panels
        path = self._write_candidate(iteration, spec.name, p.code)
        n_cut = self.cfg.gates.leakage.n_random_cutoffs
        cutoffs, perturbed = make_canary_inputs(
            self.pit, spec.max_lookback_days, n_cut, seed=self.canary_seed + iteration
        )
        uses_fund = bool(set(spec.required_columns) & set(FUNDAMENTAL_FEATURE_NAMES))
        if uses_fund:
            if self.fundamentals is None:
                reasons = ["fundamental columns requested but fundamentals are not enabled"]
                mem.record(spec.name, p.code, "invalid", hypothesis=p.hypothesis,
                           stage="validate", reasons=reasons)  # fmt: skip
                return IterationOutcome(iteration, spec.name, "invalid", "validate", reasons)
            perturbed = self._with_fundamentals(perturbed, cutoffs, iteration)
        base_in = self._base_with_fundamentals() if uses_fund else self.pit
        inputs = {"base": base_in, **{f"perturbed_{k}": df for k, df in enumerate(perturbed)}}
        res = self.runner.run(path, inputs)
        if "base" not in res.outputs:
            why = res.failure_summary()
            last = why.splitlines()[-1] if why else "no output"
            mem.record(spec.name, p.code, "error", hypothesis=p.hypothesis, stage="sandbox",
                       reasons=[last], traceback=why)  # fmt: skip
            return IterationOutcome(iteration, spec.name, "error", "sandbox", [why[-300:]])

        # 3. host-side output contract + future-perturbation canary
        try:
            base_out = check_plugin_output(spec.name, res.outputs["base"])
        except (TypeError, ValueError) as exc:
            mem.record(spec.name, p.code, "error", hypothesis=p.hypothesis, stage="contract",
                       reasons=[str(exc)])  # fmt: skip
            return IterationOutcome(iteration, spec.name, "error", "contract", [str(exc)])
        outs: list[pl.DataFrame | Exception] = []
        for k in range(len(cutoffs)):
            key = f"perturbed_{k}"
            try:
                if key not in res.outputs:
                    raise RuntimeError(res.errors.get(key, "missing output")[-300:])
                outs.append(check_plugin_output(spec.name, res.outputs[key]))
            except Exception as exc:
                outs.append(exc)
        canary = canary_from_outputs(spec.name, cutoffs, base_out, outs)
        if not canary.passed:
            reasons = [f"future-perturbation canary failed {canary.n_failures} time(s)",
                       *canary.failures[:3]]  # fmt: skip
            mem.record(spec.name, p.code, "rejected", hypothesis=p.hypothesis, stage="canary",
                       reasons=reasons)  # fmt: skip
            return IterationOutcome(iteration, spec.name, "rejected", "canary", reasons)

        # 4. purged walk-forward evaluation of the candidate as a standalone model
        rename = {c: f"cand__{c}" for c in base_out.columns[2:]}
        feats = base_out.rename(rename)
        cols = list(rename.values())
        ds = self.dataset.join(feats, on=list(KEY_COLUMNS), how="left")
        exp_name = f"cand_{iteration:04d}_{spec.name}"
        try:
            result = run_experiment(exp_name, ds, cols, self.cfg, "ridge")
        except Exception:
            tb = traceback.format_exc(limit=3)
            mem.record(spec.name, p.code, "error", hypothesis=p.hypothesis, stage="evaluate",
                       traceback=tb, reasons=[tb.splitlines()[-1]])  # fmt: skip
            return IterationOutcome(iteration, spec.name, "error", "evaluate", [tb[-300:]])

        # 5. promotion gate (trials counted from the append-only memory)
        report = self.gate.evaluate(
            result.metrics,
            self.baseline,
            self.registry.active_predictions(),
            canary_failures=canary.n_failures,
            n_trials=mem.n_trials() + 1,
            sr_variance=mem.sharpe_variance(),
        )
        run_id = log_and_register(
            result,
            self.registry,
            promote_as="champion" if report.passed_gate else None,
            report=report,
            texts={"candidate.py": p.code, "hypothesis.txt": p.hypothesis},
            extra={
                "candidate_path": str(path),
                "hypothesis": p.hypothesis,
                "deflated_sharpe_pvalue": report.deflated_sharpe_pvalue,
                "max_corr_with_live": report.max_corr_with_live,
                "uses_fundamentals": uses_fund,
            },
        )
        status: Status = "accepted" if report.passed_gate else "rejected"
        mem.record(spec.name, p.code, status, hypothesis=p.hypothesis, stage="gate",
                   reasons=report.rejection_reasons, metrics=result.metric_dict())  # fmt: skip
        if report.passed_gate:
            self.baseline = result.metrics
        return IterationOutcome(iteration, spec.name, status, "gate",
                                report.rejection_reasons, report, run_id)  # fmt: skip

    # ------------------------------------------------------------------ run

    def run(self, max_iterations: int | None = None) -> list[IterationOutcome]:
        n = max_iterations or self.agent_cfg.loop.max_iterations
        limit = self.agent_cfg.loop.stop_after_consecutive_failures
        outcomes: list[IterationOutcome] = []
        consecutive = 0
        for _ in range(n):
            outcome = self.step()
            outcomes.append(outcome)
            # rejections are normal research outcomes; only errors/invalid code count
            consecutive = consecutive + 1 if outcome.status in {"error", "invalid"} else 0
            if consecutive >= limit:
                break
        return outcomes
