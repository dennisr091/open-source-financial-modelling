from __future__ import annotations

import numpy as np
import polars as pl

from quant_loop.core.data_pit import validate_panel
from quant_loop.core.schemas import PANEL_SCHEMA
from quant_loop.data.synthetic import generate_panel
from tests.conftest import SMALL


def test_deterministic() -> None:
    assert generate_panel(SMALL).equals(generate_panel(SMALL))


def test_seed_changes_output() -> None:
    other = SMALL.model_copy(update={"seed": SMALL.seed + 1})
    assert not generate_panel(SMALL).equals(generate_panel(other))


def test_schema_and_validation(small_panel: pl.DataFrame) -> None:
    assert dict(small_panel.schema) == PANEL_SCHEMA
    validate_panel(small_panel)  # raises on any violation


def test_known_at_after_close(small_panel: pl.DataFrame) -> None:
    assert (small_panel["known_at"].dt.date() == small_panel["date"]).all()
    assert (small_panel["known_at"].dt.hour() == 21).all()


def test_delistings_are_terminal(small_panel: pl.DataFrame) -> None:
    delisted = small_panel.filter(pl.col("is_delisted"))
    assert delisted.height > 0
    last = small_panel.group_by("symbol").agg(pl.col("date").max().alias("last"))
    chk = delisted.join(last, on="symbol")
    assert (chk["date"] == chk["last"]).all()
    # terminal returns are large losses
    r = small_panel.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("r")
    ).filter(pl.col("is_delisted"))
    assert (r["r"] <= -0.30 + 1e-9).all()


def test_staggered_listings(small_panel: pl.DataFrame) -> None:
    first = small_panel.group_by("symbol").agg(pl.col("date").min())["date"]
    assert first.n_unique() > 1


def test_volatility_clustering(medium_panel: pl.DataFrame) -> None:
    r = (
        medium_panel.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1).alias("r")
        )
        .filter(~pl.col("is_delisted"))
        .group_by("date")
        .agg(pl.col("r").mean())
        .sort("date")["r"]
        .drop_nulls()
        .abs()
        .to_numpy()
    )
    ac = np.corrcoef(r[:-1], r[1:])[0, 1]
    assert ac > 0.1, f"|market return| autocorrelation too low: {ac:.3f}"
