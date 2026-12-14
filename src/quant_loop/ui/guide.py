"""Plain-language help for the interface: introduction, glossary, tooltips, gate checklist.

Everything a non-specialist reads in the UI lives here, so wording can be improved in one
place and tested without Streamlit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from quant_loop.explain.interpreter import ic_words, plain_reason, sharpe_words

INTRO = """\
**quant-loop is a research lab for stock-ranking ideas.** Each day it ranks a group of
stocks by how much they are expected to beat the average stock over the next week. Then it
checks honestly whether those rankings would have made money, *after* trading costs, on
data the model never saw.

An AI assistant (or you, in the **Model lab**) can suggest new signals. Every idea goes
through the same strict checks. Only ideas that are better, not explained by luck, new, and
free of "peeking at the future" are promoted.

All data here is **synthetic** (computer-generated), and nothing places real trades. Use
it to learn and experiment. It is not investment advice."""

PIPELINE: tuple[tuple[str, str], ...] = (
    ("1. Data", "Daily prices and volumes, used only as they were known on each day."),
    ("2. Signals", "Simple measurements per stock, e.g. recent return or trading activity."),
    ("3. Model", "Combines the signals into one score per stock, refitted over time."),
    ("4. Honest test", "Re-plays history: train on the past, test on the next, unseen months."),
    ("5. Gate", "Promotes a model only if it passes all four checks below."),
)

HOW_TO_USE: tuple[str, ...] = (
    "**Run the baselines** (Overview tab). This fits two simple reference models. The better "
    "one becomes the *champion* that every new idea must beat.",
    "**Read the explanation** under the champion: what it does and how well it did, "
    "in plain words.",
    "**Experiment in the Model lab.** Switch signals on or off, change their windows, pick a "
    "model, and press *Run test*. You see the result next to the champion and the gate's "
    "verdict.",
    "**Let the AI propose ideas** (Research loop tab). Each proposal is checked for unsafe "
    "code, run in a locked-down container, tested for peeking at the future, and then gated.",
    "**Watch it in shadow mode** (Shadow & monitoring tab). It writes today's forecasts to a "
    "file, with no orders, and checks later whether they held up.",
)

GLOSSARY: dict[str, str] = {
    "Rank IC (information coefficient)": "How well the model's ranking matched what actually "
    "happened, from -1 (exactly backwards) to +1 (perfect). For stocks, 0.02-0.05 is already "
    "useful; above 0.10 usually means something is wrong.",
    "Sharpe ratio": "Return divided by how bumpy that return was, per year. Higher is better. "
    "0.5 is modest, 1 is good, above 2 is suspicious for a simple strategy.",
    "Net vs gross": "*Net* is after paying trading costs; *gross* is before. Only net matters.",
    "Max drawdown": "The biggest fall from a peak before recovering: the worst losing streak.",
    "Turnover": "How much of the portfolio is traded each day. More trading means more costs.",
    "Basis point (bp)": "One hundredth of a percent (0.01%). Trading costs are quoted per trade.",
    "Long / short": "Buying the top-ranked stocks (long) and selling the bottom-ranked ones "
    "short, so the bet is on the ranking and not on the whole market going up or down.",
    "Walk-forward test": "Train on data up to a date, test on the following months, move "
    "forward, repeat. The model is always scored on data it has never seen.",
    "Purge gap": "A few days dropped between training and testing so the answer to a test "
    "question can't leak into training.",
    "Deflated Sharpe (luck check)": "Try enough random ideas and one will look good by chance. "
    "This test raises the bar the more ideas have been tried. Every lab run counts.",
    "Canary test (no peeking)": "Scramble all data after a date and recompute the signal. If "
    "any value *before* that date changes, the signal was using the future and is rejected.",
    "Champion / challenger": "The champion is the model in use. Previous champions stay as "
    "challengers, and a new idea must not just repeat any of them.",
    "Sandbox": "A sealed container with no internet, no write access, and time and memory "
    "limits, where AI-written code runs so it can't harm your computer or the data.",
    "Point-in-time fundamentals": "Company figures (profit, equity, assets) from SEC filings. "
    "Each number is used only from the day after it was filed, never from the end of the "
    "quarter it describes, and a later correction only counts from its own filing date.",
    "PSI (drift)": "Population stability index: how different recent data looks from the data "
    "the model learned on. Below 0.10 is stable, above 0.25 is a big change.",
}

METRIC_HELP: dict[str, str] = {
    "ic": "Rank IC: how well the daily ranking matched what really happened (0 = coin flip, "
    "1 = perfect). Measured only on data the model never saw.",
    "sharpe": "Net Sharpe: yearly return divided by its bumpiness, after trading costs. "
    "Higher is better.",
    "drawdown": "Worst fall from a peak in the paper portfolio. Lower is better.",
    "turnover": "Share of the portfolio traded per day. Lower means cheaper to run.",
}

INPUT_HELP: dict[str, str] = {
    "momentum": "Stocks that rose over the past months tend to keep rising. 'Lookback' is how "
    "far back to measure; 'skip' ignores the most recent days, which often reverse.",
    "reversal": "Stocks that jumped in the last few days tend to fall back a little, and "
    "vice versa.",
    "volatility": "How jumpy the price has been. Calmer stocks have historically done "
    "slightly better per unit of risk.",
    "dollar_volume": "How much money changes hands in the stock each day: a size and "
    "liquidity measure.",
    "amihud": "How much the price moves per dollar traded. Hard-to-trade stocks may pay a premium.",
    "model": "Ridge: a straight weighted sum of the signals, easy to explain. LightGBM: many "
    "small decision trees that can capture combinations, harder to explain and easier to "
    "overfit.",
    "alpha": "How strongly Ridge is held back from trusting any single signal too much. "
    "Higher means simpler and more cautious.",
    "trees": "Number of small trees LightGBM adds up. More can fit more patterns, including noise.",
    "leaves": "How detailed each tree can get. Smaller is more cautious.",
    "learning_rate": "How much each new tree corrects the previous ones. Smaller is slower "
    "but steadier.",
    "cost": "Assumed cost of each trade in basis points (0.01%). The gate only accepts tests "
    "run at a realistic 5-10.",
    "quantile": "Share of stocks bought (top) and sold short (bottom). 0.2 means the top 20% "
    "and the bottom 20%.",
    "rebalance": "How often the portfolio is updated. More often reacts faster but costs more.",
}

STATUS_HELP: dict[str, str] = {
    "accepted": "passed every check and was promoted",
    "rejected": "ran fine, but failed the leakage test or a gate check",
    "invalid": "blocked before running: the code broke a safety rule",
    "error": "crashed or timed out inside the sandbox",
    "duplicate": "the same idea was already tried, so it was skipped",
}

STAGE_HELP: dict[str, str] = {
    "validate": "code safety check",
    "sandbox": "running inside the container",
    "contract": "output format check",
    "canary": "peeking-at-the-future test",
    "evaluate": "walk-forward test",
    "gate": "promotion checks",
    "dedupe": "duplicate check",
    "propose": "asking the AI for an idea",
}

TAB_INTRO: dict[str, str] = {
    "overview": "The model currently in use (the champion): how it performed on unseen data, "
    "and what it does in plain words.",
    "lab": "Build your own model from the built-in signals and test it exactly like an AI "
    "proposal. Every run counts toward the luck check, so trying many variations makes "
    "promotion harder.",
    "loop": "The AI researcher. It proposes a new signal as code; the code is checked, run in "
    "a sealed container, tested for peeking at the future, and gated. Everything is logged "
    "and can't be edited afterwards.",
    "shadow": "Run the champion on the latest data as if it were live, without trading. "
    "Then check whether its forecasts held up and whether the data has drifted.",
}

CHART_HELP: dict[str, str] = {
    "growth": "What 1 unit of money would have grown to in the paper long/short portfolio, "
    "using only out-of-sample predictions. The gap between the lines is the trading cost.",
    "rolling_ic": "Ranking skill averaged over the previous ~3 months. Above the dashed zero "
    "line means it ranked better than chance; long stretches below zero are a warning.",
    "weights": "Which signals drive the model. For Ridge: the direction and strength of each "
    "signal. For LightGBM: how often each signal is used (direction not shown).",
    "compare": "This model and the champion under the same cost assumptions. Hover to compare "
    "values on any date.",
}


# --------------------------------------------------------------------------- verdicts


def verdict(metrics: Any) -> str:
    """One plain sentence summarising IC and net Sharpe."""
    return (
        f"In plain words: ranking skill is {ic_words(metrics.mean_oos_ic)}, "
        f"and after costs it shows {sharpe_words(metrics.net_sharpe)}."
    )


@dataclass(frozen=True)
class GateCheck:
    name: str
    question: str
    passed: bool | None  # None = not applicable
    detail: str


_CHECKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Better", "Does it beat the champion on ranking skill and after-cost return?",
     ("OOS IC", "net Sharpe")),
    ("Not luck", "Is the result still significant after counting every idea tried?",
     ("deflated Sharpe",)),
    ("New", "Is it different enough (correlation < 0.70) from every live model?",
     ("prediction correlation",)),
    ("No peeking", "Does it use only information available at the time?", ("canary",)),
    ("Within limits", "Are turnover, drawdown and cost assumptions acceptable?",
     ("turnover", "drawdown", "costs of")),
)  # fmt: skip


def gate_checklist(reasons: Sequence[str], canary_checked: bool = True) -> list[GateCheck]:
    """Map the gate's rejection reasons onto the checks, in plain language."""
    out: list[GateCheck] = []
    for name, question, keys in _CHECKS:
        hits = [r for r in reasons if any(k in r for k in keys)]
        if name == "No peeking" and not canary_checked:
            out.append(GateCheck(name, question, None, "built-in signals are leak-tested"))
            continue
        detail = "; ".join(dict.fromkeys(plain_reason(r) for r in hits)) if hits else "passed"
        out.append(GateCheck(name, question, not hits, detail))
    return out


# --------------------------------------------------------------------------- getting started


@dataclass(frozen=True)
class SetupStep:
    title: str
    done: bool
    todo: str


def setup_steps(
    has_champion: bool,
    sandbox_ready: bool,
    engine: str,
    lab_runs: int,
    loop_runs: int,
    has_forecasts: bool,
) -> list[SetupStep]:
    return [
        SetupStep("Baselines run, champion chosen", has_champion,
                  "Open the Overview tab and press *Run baselines* (about a minute)."),
        SetupStep("Tried your own model in the lab", lab_runs > 0,
                  "Open the Model lab, change a setting, and press *Run test*."),
        SetupStep("Sandbox ready for AI ideas", sandbox_ready,
                  f"Build the container once: `{engine} build -f Containerfile.sandbox "
                  "-t localhost/quant-loop-sandbox:0.1 .`"),
        SetupStep("Research loop has run", loop_runs > 0,
                  "Open the Research loop tab and press *Run research loop*."),
        SetupStep("Shadow forecast written", has_forecasts,
                  "Open Shadow & monitoring and press *Generate latest shadow forecast*."),
    ]  # fmt: skip


def next_step(steps: Sequence[SetupStep]) -> str | None:
    """The first unfinished step's instruction, or None when everything is done."""
    return next((s.todo for s in steps if not s.done), None)
