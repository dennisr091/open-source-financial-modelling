from __future__ import annotations

import polars as pl
import pytest

from quant_loop.core.data_pit import make_target, validate_panel
from quant_loop.core.schemas import SyntheticConfig
from quant_loop.data.synthetic import generate_panel

SMALL = SyntheticConfig(
    seed=7,
    n_symbols=40,
    start_date="2018-01-01",
    end_date="2019-12-31",
    annual_delisting_rate=0.15,
)
MEDIUM = SyntheticConfig(
    seed=11,
    n_symbols=80,
    start_date="2016-01-01",
    end_date="2020-12-31",
)


@pytest.fixture(scope="session")
def small_panel() -> pl.DataFrame:
    return validate_panel(generate_panel(SMALL))


@pytest.fixture(scope="session")
def medium_panel() -> pl.DataFrame:
    return validate_panel(generate_panel(MEDIUM))


@pytest.fixture(scope="session")
def medium_labeled(medium_panel: pl.DataFrame) -> pl.DataFrame:
    return make_target(medium_panel)
