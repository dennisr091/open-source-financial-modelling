"""Hypothesis + FeaturePlugin code generation.

* :class:`OpenAICompatibleProposer` talks to a *local* OpenAI-compatible server
  (Ollama, vLLM, llama.cpp server, ...) running an open-weights coding model.
  No paid cloud API is required.
* :class:`MockProposer` is deterministic and used in CI: it cycles through a
  fixed set of candidates that exercise every path of the loop (a genuine
  signal, a redundant clone, a statically-detectable leak, a leak only the
  canary can catch, a crash, ...).
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from typing import Protocol

import httpx

from quant_loop.agent.config import ProposerConfig


@dataclass(frozen=True)
class Proposal:
    name: str
    hypothesis: str
    code: str


@dataclass(frozen=True)
class ProposalContext:
    iteration: int
    memory_summary: str
    active_features: tuple[str, ...]
    available_columns: tuple[str, ...] = ("open", "high", "low", "close", "volume", "is_delisted")


class Proposer(Protocol):
    def propose(self, ctx: ProposalContext) -> Proposal: ...


PLUGIN_TEMPLATE = """\
import polars as pl


class MyFeature:
    name = "my_feature"                 # snake_case, unique
    required_columns = ("close",)       # subset of the standard columns
    max_lookback_days = 20              # longest trailing window used

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        # df: long format, sorted by ["symbol", "date"], point-in-time columns only.
        r = pl.col("close") / pl.col("close").shift(1).over("symbol") - 1
        feat = r.rolling_mean(20).over("symbol")
        return df.select("symbol", "date", feat.alias(self.name))
"""

SYSTEM_PROMPT = textwrap.dedent(
    f"""
    You are a quantitative researcher proposing ONE new cross-sectional equity feature that
    predicts 5-day forward market-neutral returns. Reply with:
    HYPOTHESIS: <one sentence economic rationale>
    then a single ```python code block containing exactly one class following this template:

    {PLUGIN_TEMPLATE}
    Hard rules (violations are rejected automatically):
    - Only import polars, numpy, math. No I/O, no network, no os/sys/subprocess/pathlib.
    - Use only past data: shift(n) with n >= 1 literal, trailing rolling_* windows, never
      center=True, never full-sample statistics (mean/std/last over the whole symbol history).
    - Group time-series operations with .over("symbol"); cross-sectional ones with .over("date").
    - Return exactly ["symbol", "date", <feature>] with the feature named self.name.
    - No getattr/eval/exec/open, no dunder attributes, no map_elements/map_batches.
    """
).strip()


def extract_proposal(text: str) -> Proposal:
    """Parse an LLM reply into a Proposal (hypothesis line + first python code block)."""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if not match:
        raise ValueError("no ```python code block in the response")
    code = match.group(1).strip() + "\n"
    hyp = re.search(r"HYPOTHESIS:\s*(.+)", text)
    name = re.search(r"^\s*name\s*=\s*[\"']([A-Za-z0-9_]+)[\"']", code, re.MULTILINE)
    return Proposal(
        name=name.group(1) if name else "unnamed",
        hypothesis=hyp.group(1).strip()[:500] if hyp else "",
        code=code,
    )


class OpenAICompatibleProposer:
    """Calls ``POST {base_url}/chat/completions`` on a local Ollama / vLLM server."""

    def __init__(self, cfg: ProposerConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self.client = client or httpx.Client(timeout=cfg.request_timeout_s)

    def _user_prompt(self, ctx: ProposalContext) -> str:
        return textwrap.dedent(
            f"""
            Iteration {ctx.iteration}.
            Features already in active models: {", ".join(ctx.active_features) or "none"}.
            Available input columns: {", ".join(ctx.available_columns)}.
            Previous experiments (learn from failures; do not repeat them):
            {ctx.memory_summary}

            Propose a NEW feature that is economically motivated and not a near-duplicate of
            the active ones. Keep it simple and robust; avoid exotic parameters.
            """
        ).strip()

    def complete(self, system: str, user: str) -> str:
        """One chat completion; reused by the plain-language interpreter."""
        resp = self.client.post(
            f"{self.cfg.base_url.rstrip('/')}/chat/completions",
            json={
                "model": self.cfg.model,
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("unexpected completion payload")
        return content

    def propose(self, ctx: ProposalContext) -> Proposal:
        return extract_proposal(self.complete(SYSTEM_PROMPT, self._user_prompt(ctx)))


# --------------------------------------------------------------------------- mock

_MOCK: tuple[Proposal, ...] = (
    Proposal(
        "abnormal_volume_20_60",
        "Unusually high recent volume relative to its own history reflects informed demand "
        "that is not yet fully priced.",
        """\
import polars as pl


class AbnormalVolume:
    name = "abnormal_volume_20_60"
    required_columns = ("volume",)
    max_lookback_days = 60

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        v = pl.col("volume").log1p()
        short = v.rolling_mean(5).over("symbol")
        long = v.rolling_mean(60).over("symbol")
        return df.select("symbol", "date", (short - long).alias(self.name))
""",
    ),
    Proposal(
        "lookahead_return",
        "Tomorrow's return predicts the next five days (deliberately leaky test case).",
        """\
import polars as pl


class Lookahead:
    name = "lookahead_return"
    required_columns = ("close",)
    max_lookback_days = 1

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        fut = pl.col("close").shift(-1).over("symbol") / pl.col("close") - 1
        return df.select("symbol", "date", fut.alias(self.name))
""",
    ),
    Proposal(
        "distance_to_final_high",
        "Distance to the symbol's highest close (subtle full-sample leak only the canary sees).",
        """\
import polars as pl


class DistanceToHigh:
    name = "distance_to_final_high"
    required_columns = ("close",)
    max_lookback_days = 1

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        hi = pl.col("close").max().over("symbol")
        return df.select("symbol", "date", (pl.col("close") / hi - 1).alias(self.name))
""",
    ),
    Proposal(
        "momentum_clone_60_5",
        "Medium-term momentum (a near-copy of the baseline; should be rejected as redundant).",
        """\
import polars as pl


class MomentumClone:
    name = "momentum_clone_60_5"
    required_columns = ("close",)
    max_lookback_days = 61

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        c = pl.col("close")
        mom = c.shift(5).over("symbol") / c.shift(61).over("symbol") - 1
        return df.select("symbol", "date", mom.alias(self.name))
""",
    ),
    Proposal(
        "shell_escape",
        "Not a feature: tries to touch the filesystem (must be blocked statically).",
        """\
import os
import polars as pl


class Escape:
    name = "shell_escape"
    required_columns = ("close",)
    max_lookback_days = 1

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        os.system("id")
        return df.select("symbol", "date", pl.col("close").alias(self.name))
""",
    ),
    Proposal(
        "intraday_range_20",
        "High-low range is a volatility proxy; high-range names underperform (low-vol anomaly).",
        """\
import polars as pl


class IntradayRange:
    name = "intraday_range_20"
    required_columns = ("high", "low", "close")
    max_lookback_days = 20

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        rng = (pl.col("high") - pl.col("low")) / pl.col("close")
        feat = -rng.rolling_mean(20).over("symbol")
        return df.select("symbol", "date", feat.alias(self.name))
""",
    ),
    Proposal(
        "crashes_at_runtime",
        "References a column that does not exist (runtime error inside the sandbox).",
        """\
import polars as pl


class Broken:
    name = "crashes_at_runtime"
    required_columns = ("close",)
    max_lookback_days = 5

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.select("symbol", "date", pl.col("no_such_column").alias(self.name))
""",
    ),
)


class MockProposer:
    """Deterministic proposer for CI and offline demos."""

    def __init__(self, proposals: tuple[Proposal, ...] = _MOCK) -> None:
        self.proposals = proposals

    def propose(self, ctx: ProposalContext) -> Proposal:
        return self.proposals[ctx.iteration % len(self.proposals)]


def make_proposer(cfg: ProposerConfig) -> Proposer:
    if cfg.kind == "mock":
        return MockProposer()
    return OpenAICompatibleProposer(cfg)
