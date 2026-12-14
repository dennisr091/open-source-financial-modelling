from __future__ import annotations

import polars as pl
import pytest

from quant_loop.baselines.features import BASELINE_FEATURES
from quant_loop.core.gatekeeper import PromotionGate
from quant_loop.explain.cards import card_from_result
from quant_loop.explain.interpreter import (
    ModelCard,
    card_from_parts,
    describe_feature,
    explain,
    llm_explanation,
    plain_reason,
    template_explanation,
    unsupported_numbers,
)
from quant_loop.pipeline import build_dataset, run_experiment
from tests.test_registry import small_configs


@pytest.fixture(scope="module")
def card(medium_panel: pl.DataFrame) -> ModelCard:
    cfg = small_configs()
    ds, cols = build_dataset(medium_panel, BASELINE_FEATURES, cfg)
    res = run_experiment("baseline_ridge", ds, cols, cfg, "ridge")
    report = PromotionGate(cfg.gates).evaluate(res.metrics, res.metrics, {}, 0, 3)
    return card_from_result(res, cfg, report)


def test_card_facts(card: ModelCard) -> None:
    assert [f.name for f in card.features] == sorted(
        (f.name for f in card.features),
        key=lambda n: -abs(dict((f.name, f.weight) for f in card.features)[n]),
    )
    assert card.passed_gate is False  # cannot beat itself
    assert card.horizon_days == 5
    assert card.facts()["annual_cost_drag_pct"] > 0


def test_template_mentions_every_key_number(card: ModelCard) -> None:
    text = template_explanation(card)
    assert f"{card.mean_oos_ic:.3f}" in text
    assert f"{card.net_sharpe:.2f}" in text
    assert f"{card.max_drawdown * 100:.1f}%" in text
    assert "momentum" in text
    assert "Research only" in text
    assert "rejected" in text
    assert "did not beat the current model" in text
    assert unsupported_numbers(text, card, text) == []


def test_feature_glossary() -> None:
    assert "60 to 5 trading days" in describe_feature("mom_60_5")
    assert "volatility" in describe_feature("vol_20")
    assert "AI-proposed" in describe_feature("cand__abnormal_vol", "volume spikes lead")
    assert describe_feature("weird") == "signal 'weird'"


def test_plain_reasons() -> None:
    assert "luck" in plain_reason("deflated Sharpe p-value 0.2 >= 0.05 (n_trials=9)")
    assert "repeats" in plain_reason("prediction correlation 0.9 with live model 'x' >= 0.7")
    assert "future" in plain_reason("future-perturbation canary failed 2 time(s)")


def test_lightgbm_card_uses_importance() -> None:
    c = card_from_parts("m", "lightgbm", {"vol_20": 0.7, "mom_60_5": 0.3}, {"mean_oos_ic": 0.02})
    text = template_explanation(c)
    assert "about 70% of the model's decisions" in text
    assert "gradient-boosted" in text


def test_llm_explanation_accepts_faithful_reply(card: ModelCard) -> None:
    def fake(system: str, user: str) -> str:
        assert "Use ONLY the facts" in system
        assert '"mean_oos_ic"' in user
        return (
            f"The model's ranking skill is {card.mean_oos_ic:.3f} and its after-cost Sharpe is "
            f"{card.net_sharpe:.2f}. Research only, not advice."
        )

    exp = llm_explanation(card, fake)
    assert exp.source == "llm"
    assert exp.warnings == []


def test_llm_hallucinated_numbers_fall_back(card: ModelCard) -> None:
    exp = llm_explanation(card, lambda s, u: "This model returns 37.5% a year with Sharpe 4.2!")
    assert exp.source == "template"
    assert "unsupported numbers" in exp.warnings[0]
    assert exp.text == template_explanation(card)


def test_llm_failure_falls_back(card: ModelCard) -> None:
    def boom(system: str, user: str) -> str:
        raise ConnectionError("ollama not running")

    exp = explain(card, boom)
    assert exp.source == "template"
    assert "unavailable" in exp.warnings[0]
    assert explain(card).source == "template"
