from __future__ import annotations

import warnings
from pathlib import Path

import polars as pl
import pytest

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.data_pit import DataValidationError
from quant_loop.data.adapters import from_daily_bars, load_byo_parquet, sec_edgar_companyfacts_url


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


def test_edgar_url() -> None:
    assert sec_edgar_companyfacts_url(320193).endswith("CIK0000320193.json")
