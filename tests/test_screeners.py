from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import polars as pl
import pytest

from quant_loop.core.schemas import ScreenerConfig
from quant_loop.data.screeners import openbb_nasdaq_symbols


def test_openbb_nasdaq_symbols_ranks_by_market_cap_and_caps_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}
    result = SimpleNamespace(
        to_dataframe=lambda: pl.DataFrame(
            {
                "symbol": ["SMALL", "BIG", "BIG", "MID"],
                "market_cap": [10.0, 100.0, 90.0, 50.0],
            }
        )
    )

    def screener(**kwargs: object) -> SimpleNamespace:
        calls.update(kwargs)
        return result

    fake_openbb = ModuleType("openbb")
    fake_openbb.obb = SimpleNamespace(
        nasdaq=SimpleNamespace(equity=SimpleNamespace(screener=screener))
    )
    monkeypatch.setitem(sys.modules, "openbb", fake_openbb)
    config = ScreenerConfig(exchange="nasdaq", market_cap="large", max_symbols=2)

    symbols = openbb_nasdaq_symbols(config)

    assert symbols == ["BIG", "MID"]
    assert calls == {"exchange": "nasdaq", "mktcap": "large", "provider": "nasdaq"}
