from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest
from pydantic import ValidationError

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.schemas import ScreenerConfig, SourceConfig, UniverseConfig
from quant_loop.data import adapters, screeners
from quant_loop.pipeline import load_panel


def test_yfinance_source_uses_configured_symbols_and_inclusive_end(
    small_panel: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, object] = {}

    def fake_fetch(symbols: list[str], start: date, end: date) -> pl.DataFrame:
        calls.update(symbols=symbols, start=start, end=end)
        return small_panel

    monkeypatch.setattr(adapters, "fetch_yfinance", fake_fetch)
    monkeypatch.setattr(
        adapters, "utc_now", lambda: datetime(2021, 1, 1, tzinfo=UTC)
    )
    cfg = UniverseConfig(
        source=SourceConfig(
            kind="yfinance",
            screener=ScreenerConfig(kind="manual"),
            symbols=("AAPL", "MSFT"),
            start_date="2017-01-03",
            end_date="2020-12-30",
        )
    )

    panel = load_panel(cfg)

    assert calls == {
        "symbols": ["AAPL", "MSFT"],
        "start": date(2017, 1, 3),
        "end": date(2020, 12, 31),
    }
    assert panel.equals(small_panel)


def test_yfinance_source_uses_openbb_symbols(
    small_panel: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, object] = {}

    def fake_screen(config: ScreenerConfig) -> list[str]:
        calls["screen_config"] = config
        return ["AAPL", "MSFT"]

    def fake_fetch(symbols: list[str], start: date, end: date) -> pl.DataFrame:
        calls.update(symbols=symbols, start=start, end=end)
        return small_panel

    monkeypatch.setattr(screeners, "openbb_nasdaq_symbols", fake_screen)
    monkeypatch.setattr(adapters, "fetch_yfinance", fake_fetch)
    monkeypatch.setattr(
        adapters, "utc_now", lambda: datetime(2021, 1, 1, tzinfo=UTC)
    )
    cfg = UniverseConfig(
        source=SourceConfig(kind="yfinance", start_date="2017-01-03", end_date="2020-12-30")
    )

    with pytest.warns(SurvivorshipBiasWarning, match="today's listings"):
        panel = load_panel(cfg)

    assert calls["symbols"] == ["AAPL", "MSFT"]
    assert panel.equals(small_panel)


def test_yfinance_source_requires_symbols() -> None:
    with pytest.raises(ValidationError, match="requires at least one symbol"):
        SourceConfig(kind="yfinance", screener=ScreenerConfig(kind="manual"), symbols=())
