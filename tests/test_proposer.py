from __future__ import annotations

import json

import httpx
import pytest

from quant_loop.agent.config import ProposerConfig
from quant_loop.agent.proposer import (
    _MOCK,
    MockProposer,
    OpenAICompatibleProposer,
    ProposalContext,
    extract_proposal,
    make_proposer,
)
from quant_loop.agent.validator import validate_source

REPLY = """Sure!
HYPOTHESIS: Stocks with rising volume trends outperform as attention builds.

```python
import polars as pl


class VolumeTrend:
    name = "volume_trend_10"
    required_columns = ("volume",)
    max_lookback_days = 10

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        v = pl.col("volume").log1p()
        feat = v - v.shift(10).over("symbol")
        return df.select("symbol", "date", feat.alias(self.name))
```
"""


def _ctx(i: int = 0) -> ProposalContext:
    return ProposalContext(iteration=i, memory_summary="- x [rejected]", active_features=("mom",))


def test_extract_proposal() -> None:
    p = extract_proposal(REPLY)
    assert p.name == "volume_trend_10"
    assert p.hypothesis.startswith("Stocks with rising volume")
    assert validate_source(p.code).ok
    with pytest.raises(ValueError, match="code block"):
        extract_proposal("no code here")


def test_openai_compatible_proposer_against_mock_server() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": REPLY}}]})

    cfg = ProposerConfig(kind="openai_compatible", base_url="http://localhost:11434/v1/")
    proposer = OpenAICompatibleProposer(cfg, httpx.Client(transport=httpx.MockTransport(handler)))
    p = proposer.propose(_ctx(3))
    assert p.name == "volume_trend_10"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == cfg.model
    user_msg = body["messages"][1]["content"]
    assert "Iteration 3" in user_msg
    assert "- x [rejected]" in user_msg
    assert "shift(n) with n >= 1" in body["messages"][0]["content"]


def test_proposer_http_error_raises() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    proposer = OpenAICompatibleProposer(ProposerConfig(kind="openai_compatible"), client)
    with pytest.raises(httpx.HTTPStatusError):
        proposer.propose(_ctx())


def test_mock_proposer_is_deterministic() -> None:
    mp = MockProposer()
    assert [mp.propose(_ctx(i)).name for i in range(len(_MOCK))] == [p.name for p in _MOCK]
    assert mp.propose(_ctx(len(_MOCK))).name == _MOCK[0].name
    assert isinstance(make_proposer(ProposerConfig()), MockProposer)
    assert isinstance(
        make_proposer(ProposerConfig(kind="openai_compatible")), OpenAICompatibleProposer
    )
