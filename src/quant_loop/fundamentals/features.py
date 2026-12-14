"""Fundamental feature plugins: earnings yield, book-to-market, gross profitability,
asset growth and accruals.

Each plugin holds a :class:`~quant_loop.fundamentals.pit.FundamentalsTable` and, for every
price row ``(symbol, date)``, uses only the fundamentals with ``known_at <= `` that row's
``known_at`` (the close of ``date``) and that day's close. They satisfy the
:class:`~quant_loop.core.schemas.FeaturePlugin` protocol, so they run through the same
``build_features`` path and future-perturbation canary as the price features.

Market capitalisation is ``close * shares * split_factor``: the latest reported share count,
put on the same split basis as Yahoo's split-adjusted close (see ``FundamentalsTable``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from quant_loop.core.schemas import KEY_COLUMNS, FeaturePlugin
from quant_loop.fundamentals.pit import FundamentalsTable


def _safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.is_not_null() & (den.abs() > 0)).then(num / den).otherwise(None)


def _market_cap() -> pl.Expr:
    mcap = pl.col("close") * pl.col("shares") * pl.col("split_factor")
    return pl.when(mcap > 0).then(mcap).otherwise(None)


#: name -> (formula over the as-of joined frame, plain-language description)
FUNDAMENTAL_FORMULAS: dict[str, tuple[Callable[[], pl.Expr], str]] = {
    "earnings_yield": (
        lambda: _safe_div(pl.col("net_income_ttm"), _market_cap()),
        "trailing 12-month net income divided by market value",
    ),
    "book_to_market": (
        lambda: _safe_div(pl.col("equity"), _market_cap()),
        "shareholders' equity divided by market value",
    ),
    "gross_profitability": (
        lambda: _safe_div(pl.col("gross_profit_ttm"), pl.col("assets")),
        "trailing 12-month gross profit divided by total assets",
    ),
    "asset_growth": (
        lambda: _safe_div(pl.col("assets"), pl.col("assets_prev_year")) - 1.0,
        "growth in total assets over the past year",
    ),
    "accruals": (
        lambda: _safe_div(pl.col("net_income_ttm") - pl.col("cfo_ttm"), pl.col("assets")),
        "earnings not backed by operating cash flow, divided by total assets",
    ),
}

#: Names of the registered fundamental features (also the input columns offered to the
#: autonomous loop's candidates when fundamentals are enabled).
FUNDAMENTAL_FEATURE_NAMES: tuple[str, ...] = tuple(FUNDAMENTAL_FORMULAS)


@dataclass(frozen=True, eq=False)
class FundamentalFeature:
    """One fundamental ratio, computed point-in-time from a :class:`FundamentalsTable`."""

    name: str
    table: FundamentalsTable
    required_columns: tuple[str, ...] = ("close", "known_at")
    max_lookback_days: int = 1

    def __post_init__(self) -> None:
        if self.name not in FUNDAMENTAL_FORMULAS:
            raise ValueError(f"unknown fundamental feature {self.name!r}")

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        formula, _ = FUNDAMENTAL_FORMULAS[self.name]
        joined = pl.concat(
            [df.select(*KEY_COLUMNS, "close"), self.table.asof(df)], how="horizontal"
        )
        return joined.select(*KEY_COLUMNS, formula().cast(pl.Float64).alias(self.name))


def fundamental_features(
    table: FundamentalsTable, names: tuple[str, ...] = FUNDAMENTAL_FEATURE_NAMES
) -> tuple[FeaturePlugin, ...]:
    """The registered fundamental feature plugins, bound to ``table``."""
    return tuple(FundamentalFeature(n, table) for n in names)


def fundamental_columns(df: pl.DataFrame, table: FundamentalsTable) -> pl.DataFrame:
    """``[symbol, date, <every fundamental feature>]`` for a PIT price frame."""
    joined = pl.concat([df.select(*KEY_COLUMNS, "close"), table.asof(df)], how="horizontal")
    return joined.select(
        *KEY_COLUMNS,
        *(f().cast(pl.Float64).alias(n) for n, (f, _) in FUNDAMENTAL_FORMULAS.items()),
    )
