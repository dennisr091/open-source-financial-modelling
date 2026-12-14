from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.data_pit import DataValidationError
from quant_loop.data.adapters import (
    VendorDataWarning,
    _yfinance_symbol,
    from_daily_bars,
    load_byo_parquet,
    sec_edgar_companyfacts_url,
)


def test_byo_parquet_survivorship_free(small_panel: pl.DataFrame, tmp_path: Path) -> None:
    small_panel.write_parquet(tmp_path / "a.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = load_byo_parquet(tmp_path / "*.parquet", survivorship_free=True)
    assert df.equals(small_panel)


def test_byo_parquet_warns_when_not_survivorship_free(
    small_panel: pl.DataFrame, tmp_path: Path
) -> None:
    small_panel.write_parquet(tmp_path / "a.parquet")
    with pytest.warns(SurvivorshipBiasWarning):
        load_byo_parquet(tmp_path / "*.parquet", survivorship_free=False)
    with pytest.raises(FileNotFoundError):
        load_byo_parquet(tmp_path / "nothing*.parquet", survivorship_free=True)


def test_from_daily_bars(small_panel: pl.DataFrame) -> None:
    bars = small_panel.drop("known_at", "is_delisted")
    with pytest.warns(SurvivorshipBiasWarning, match="Yahoo"):
        out = from_daily_bars(bars, survivorship_free=False, source="Yahoo")
    assert (out["known_at"] == small_panel["known_at"]).all()
    assert not out["is_delisted"].any()
    with pytest.raises(DataValidationError):
        from_daily_bars(bars.drop("close"), survivorship_free=True)


def test_from_daily_bars_repairs_only_floating_point_ohlc_ties() -> None:
    bars = pl.DataFrame(
        {
            "symbol": ["TEST", "TEST"],
            "date": [date(2024, 1, 2), date(2024, 1, 3)],
            "open": [10.0, 10.0],
            "high": [10.5, 10.5],
            "low": [9.5, 9.5],
            "close": [10.5 + 1e-14, 10.6],
            "volume": [100.0, 100.0],
        }
    )
    with pytest.raises(DataValidationError, match="high/low inconsistent"):
        from_daily_bars(bars, survivorship_free=False)

    with pytest.warns(SurvivorshipBiasWarning):
        repaired = from_daily_bars(bars.head(1), survivorship_free=False)
    assert repaired["high"][0] == repaired["close"][0]


def test_from_daily_bars_repairs_vendor_bars_when_asked() -> None:
    nan = float("nan")
    bars = pl.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB", "BBB", "BBB"],
            "date": [date(2024, 1, d) for d in (2, 3, 2, 3, 4)],
            "open": [10.0, 10.0, 20.0, 20.0, 20.0],
            "high": [10.5, 10.2, 21.0, nan, 21.0],
            "low": [9.5, 9.5, 20.5, 19.0, 19.0],
            "close": [10.4, 10.6, 20.8, 20.1, 0.0],
            "volume": [100.0, 100.0, 50.0, 50.0, 50.0],
        }
    )
    with pytest.raises(DataValidationError, match="high/low inconsistent"):
        from_daily_bars(bars.head(3), survivorship_free=False)
    with (
        pytest.warns(SurvivorshipBiasWarning),
        pytest.warns(
            VendorDataWarning,
            match=r"dropped 2 unusable rows .* on 2 rows to cover open/close \(AAA, BBB\)",
        ),
    ):
        out = from_daily_bars(bars, survivorship_free=False, source="Yahoo", repair_ohlc=True)
    assert out.height == 3
    row = out.filter((pl.col("symbol") == "AAA") & (pl.col("date") == date(2024, 1, 3)))
    assert row["high"][0] == 10.6
    row = out.filter(pl.col("symbol") == "BBB")
    assert row["low"][0] == 20.0
    assert row["close"][0] == 20.8


def test_repair_is_silent_on_clean_bars(small_panel: pl.DataFrame) -> None:
    bars = small_panel.drop("known_at", "is_delisted")
    with warnings.catch_warnings():
        warnings.simplefilter("error", VendorDataWarning)
        with pytest.warns(SurvivorshipBiasWarning):
            out = from_daily_bars(bars, survivorship_free=False, repair_ohlc=True)
    assert out.height == small_panel.height


def test_edgar_url() -> None:
    assert sec_edgar_companyfacts_url(320193).endswith("CIK0000320193.json")


def test_yfinance_symbol_uses_yahoo_class_share_notation() -> None:
    assert _yfinance_symbol("BRK/A") == "BRK-A"
    assert _yfinance_symbol("AAPL") == "AAPL"
