"""Promotion gate tests: overfit, leaky, correlated and cost-killed candidates are rejected."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_loop.core.backtest import StrategyMetrics
from quant_loop.core.gatekeeper import (
    CoreIntegrityError,
    PromotionGate,
    deflated_sharpe_pvalue,
    expected_max_sharpe,
    future_perturbation_canary,
    hash_tree,
    prediction_correlation,
    verify_core_integrity,
)
from quant_loop.core.schemas import PromotionGatesConfig
from tests.test_leakage import GoodMomentum, LeakyNegativeShift

RNG = np.random.default_rng(123)
N_DAYS = 750
SYMBOLS = [f"S{i:02d}" for i in range(30)]
DATES = [date(2020, 1, 1) + timedelta(days=i) for i in range(60)]


def _preds(values: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": SYMBOLS * len(DATES),
            "date": [d for d in DATES for _ in SYMBOLS],
            "prediction": values,
        }
    )


BASE_SIGNAL = RNG.normal(size=len(SYMBOLS) * len(DATES))


def _metrics(
    name: str,
    ic: float = 0.03,
    daily_mean: float = 0.0012,
    preds: pl.DataFrame | None = None,
    turnover: float = 0.2,
    mdd: float = 0.1,
) -> StrategyMetrics:
    rets = np.random.default_rng(abs(hash(name)) % 2**32).normal(0, 0.01, N_DAYS)
    rets = rets - rets.mean() + daily_mean
    sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))
    return StrategyMetrics(
        experiment_id=name,
        mean_oos_ic=ic,
        ic_ir=ic / 0.1,
        net_sharpe=sharpe,
        gross_sharpe=sharpe + 0.3,
        max_drawdown=mdd,
        daily_turnover=turnover,
        n_days=N_DAYS,
        net_returns=rets,
        predictions=preds if preds is not None else _preds(RNG.normal(size=BASE_SIGNAL.size)),
    )


BASELINE = _metrics("baseline", ic=0.015, daily_mean=0.0003, preds=_preds(BASE_SIGNAL))
GATE = PromotionGate(PromotionGatesConfig())


def _live() -> dict[str, pl.DataFrame]:
    return {"baseline": BASELINE.predictions}


# --------------------------------------------------------------------------- DSR


def test_expected_max_sharpe_grows_with_trials() -> None:
    vals = [expected_max_sharpe(n, 1 / 750) for n in (1, 2, 10, 100, 1000)]
    assert vals[0] == 0.0
    assert vals == sorted(vals)


def test_dsr_pvalue_monotone_in_trials() -> None:
    good = _metrics("good").net_returns
    ps = [deflated_sharpe_pvalue(good, n) for n in (1, 10, 100, 10_000)]
    assert ps == sorted(ps)
    assert ps[0] < 0.05 < ps[-1]


def test_dsr_rejects_noise() -> None:
    noise = np.random.default_rng(0).normal(0, 0.01, N_DAYS)
    noise -= noise.mean()
    assert deflated_sharpe_pvalue(noise, 1) > 0.4
    assert deflated_sharpe_pvalue(np.zeros(10), 1) == 1.0
    assert deflated_sharpe_pvalue(np.array([0.01]), 1) == 1.0


def test_dsr_penalises_negative_skew() -> None:
    rng = np.random.default_rng(5)
    sym = rng.normal(0.001, 0.01, 2000)
    crashy = np.where(rng.random(2000) < 0.02, -0.06, 0.0023)  # steady gains, rare crashes
    crashy = (crashy - crashy.mean()) / crashy.std() * sym.std() + sym.mean()
    assert deflated_sharpe_pvalue(crashy, 5) > deflated_sharpe_pvalue(sym, 5)


# --------------------------------------------------------------------------- gate decisions


def test_strong_independent_candidate_passes() -> None:
    cand = _metrics("strong")
    rep = GATE.evaluate(cand, BASELINE, _live(), canary_failures=0, n_trials=3)
    assert rep.passed_gate, rep.rejection_reasons
    assert rep.rejection_reasons == []
    assert rep.max_corr_with_live < 0.7
    assert rep.experiment_id == "strong"


def test_reject_not_beating_baseline() -> None:
    cand = _metrics("weak", ic=0.010)
    rep = GATE.evaluate(cand, BASELINE, _live(), 0, 3)
    assert not rep.passed_gate
    assert any("does not beat baseline" in r for r in rep.rejection_reasons)


def test_reject_overfit_many_trials() -> None:
    """Same Sharpe, but after thousands of trials it is no longer significant."""
    cand = _metrics("lucky", daily_mean=0.0008)
    assert GATE.evaluate(cand, BASELINE, _live(), 0, n_trials=1).passed_gate
    rep = GATE.evaluate(cand, BASELINE, _live(), 0, n_trials=5000)
    assert not rep.passed_gate
    assert any("deflated Sharpe" in r for r in rep.rejection_reasons)


def test_reject_leaky_candidate(small_panel: pl.DataFrame) -> None:
    canary = future_perturbation_canary(LeakyNegativeShift(), small_panel, n_cutoffs=3)
    rep = GATE.evaluate(_metrics("leaky"), BASELINE, _live(), canary.n_failures, 3)
    assert not rep.passed_gate
    assert any("canary" in r for r in rep.rejection_reasons)
    clean = future_perturbation_canary(GoodMomentum(), small_panel, n_cutoffs=3)
    assert GATE.evaluate(_metrics("clean"), BASELINE, _live(), clean.n_failures, 3).passed_gate


def test_reject_correlated_with_any_live_model() -> None:
    clone = _preds(BASE_SIGNAL + 0.3 * RNG.normal(size=BASE_SIGNAL.size))
    assert prediction_correlation(clone, BASELINE.predictions) > 0.7
    cand = _metrics("clone", preds=clone)
    other = _preds(RNG.normal(size=BASE_SIGNAL.size))
    rep = GATE.evaluate(cand, BASELINE, {"other": other, "baseline": BASELINE.predictions}, 0, 3)
    assert not rep.passed_gate
    assert any("'baseline'" in r for r in rep.rejection_reasons)
    assert rep.max_corr_with_live > 0.7


def test_reject_cost_killed_and_risky() -> None:
    cand = _metrics("churn", turnover=1.5, mdd=0.6)
    rep = GATE.evaluate(cand, BASELINE, _live(), 0, 3)
    assert not rep.passed_gate
    assert any("turnover" in r for r in rep.rejection_reasons)
    assert any("drawdown" in r for r in rep.rejection_reasons)


def test_all_reasons_reported_together() -> None:
    cand = replace(_metrics("bad", ic=-0.01, daily_mean=-0.001), predictions=BASELINE.predictions)
    rep = GATE.evaluate(cand, BASELINE, _live(), canary_failures=2, n_trials=10)
    assert not rep.passed_gate
    assert len(rep.rejection_reasons) >= 5


def test_report_is_frozen() -> None:
    rep = GATE.evaluate(_metrics("x"), BASELINE, _live(), 0, 1)
    with pytest.raises(AttributeError):
        rep.passed_gate = False  # type: ignore[misc]


def test_gate_config_cannot_be_loosened() -> None:
    with pytest.raises(ValueError):
        PromotionGatesConfig.model_validate({"deflated_sharpe": {"max_pvalue": 0.2}})
    with pytest.raises(ValueError):
        PromotionGatesConfig.model_validate({"correlation": {"max_prediction_corr_with_live": 0.9}})
    with pytest.raises(ValueError):
        PromotionGatesConfig.model_validate({"leakage": {"max_canary_failures": 1}})
    cfg = PromotionGatesConfig.from_yaml(Path(__file__).parents[1] / "configs/promotion_gates.yaml")
    assert cfg.deflated_sharpe.max_pvalue == 0.05


# --------------------------------------------------------------------------- core integrity


def test_core_integrity(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    expected = hash_tree(tmp_path)
    verify_core_integrity(expected, tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    with pytest.raises(CoreIntegrityError, match=r"a\.py"):
        verify_core_integrity(expected, tmp_path)
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("")
    with pytest.raises(CoreIntegrityError, match=r"b\.py"):
        verify_core_integrity(expected, tmp_path)


def test_real_core_hashes_stable() -> None:
    verify_core_integrity(hash_tree(Path(__file__).parents[1] / "src/quant_loop/core"))
