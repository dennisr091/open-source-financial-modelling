"""Point-in-time universe membership and terminal delisting returns.

Vendor-neutral helpers used by survivorship-bias-free price adapters (see
:mod:`quant_loop.data.tiingo`). They work on a *listing table* with one row per
security:

``symbol`` (str), ``listed_from`` (date), ``listed_to`` (date)

* **Membership.** A symbol is a member on date ``d`` iff
  ``listed_from <= d <= listed_to``. Both facts are observable on ``d`` itself
  (the stock has listed and is still trading), so membership has no look-ahead.
* **Sampling.** :func:`sample_symbols` picks a fixed-size subset by hashing the
  ticker with a seed. The choice never depends on prices, market caps or whether
  a company survived, so delisted names enter in proportion to the population.
* **Terminal returns.** A symbol that delisted inside the sample gets one extra
  row on the next weekday after its final bar, priced at
  ``final_close * (1 + delisting_return)``, flagged ``is_delisted=True``. The
  backtest earns that return on any open position and then liquidates it, and
  ``make_target`` runs forward returns to it, so delisting losses are realised.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_loop.core.schemas import KEY_COLUMNS, PANEL_COLUMNS

LISTING_COLUMNS: tuple[str, ...] = ("symbol", "listed_from", "listed_to")
#: Same publication lag as :func:`quant_loop.data.adapters.from_daily_bars`.
PUBLICATION_LAG = timedelta(hours=21)


class DelistingReturnPolicy(BaseModel):
    """How to set the terminal return when the vendor does not provide one.

    Free vendors give the last traded price but not the delisting return (the
    value holders actually received). Following Shumway (1997), delistings that
    look performance-related get ``performance_return``; others (mergers, SPAC
    trust liquidations, going private) end near their last price and get
    ``other_return``. A final *unadjusted* close below ``low_price_threshold`` is
    the performance-related proxy. Exact returns, e.g. CRSP ``DLRET``, can be
    supplied per symbol in ``overrides_csv`` (columns ``symbol,delisting_return``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    low_price_threshold: float = Field(default=2.0, ge=0.0)
    performance_return: float = Field(default=-0.30, gt=-1.0, le=0.0)
    other_return: float = Field(default=0.0, gt=-1.0)
    overrides_csv: str | None = None

    def overrides(self) -> dict[str, float]:
        if self.overrides_csv is None:
            return {}
        frame = pl.read_csv(
            self.overrides_csv,
            schema_overrides={"symbol": pl.String, "delisting_return": pl.Float64},
        )
        missing = {"symbol", "delisting_return"} - set(frame.columns)
        if missing:
            raise ValueError(f"{self.overrides_csv}: missing columns {sorted(missing)}")
        bad = frame.filter(
            pl.col("delisting_return").is_null() | (pl.col("delisting_return") <= -1)
        )
        if bad.height:
            raise ValueError(f"{self.overrides_csv}: delisting_return must be > -1 for every row")
        return dict(
            zip(frame["symbol"].to_list(), frame["delisting_return"].to_list(), strict=True)
        )

    @model_validator(mode="after")
    def _check(self) -> DelistingReturnPolicy:
        if self.overrides_csv is not None and not Path(self.overrides_csv).is_file():
            raise ValueError(f"delisting_return.overrides_csv not found: {self.overrides_csv}")
        return self


def _require(frame: pl.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing columns: {missing}")


def classify_listings(
    listings: pl.DataFrame,
    start: date,
    end: date,
    market_last_date: date,
    grace_days: int = 7,
) -> pl.DataFrame:
    """Keep listings alive at some point in ``[start, end]`` and flag in-sample delistings.

    ``delisted`` is true when the listing ended on or before ``end`` and more than
    ``grace_days`` calendar days before ``market_last_date`` (the vendor's latest
    session), so a stock whose data is merely a day or two stale is not treated as
    dead. Returns ``symbol, listed_from, listed_to, delisted`` sorted by symbol;
    ``listed_to`` is clipped to ``end``.
    """
    _require(listings, LISTING_COLUMNS, "listing table")
    if listings["symbol"].is_duplicated().any():
        raise ValueError("listing table has duplicate symbols; resolve recycled tickers first")
    cutoff = market_last_date - timedelta(days=grace_days)
    return (
        listings.select(LISTING_COLUMNS)
        .filter(
            (pl.col("listed_from") <= end)
            & (pl.col("listed_to") >= start)
            & (pl.col("listed_from") <= pl.col("listed_to"))
        )
        .with_columns(
            ((pl.col("listed_to") <= end) & (pl.col("listed_to") < cutoff)).alias("delisted"),
            pl.min_horizontal(pl.col("listed_to"), pl.lit(end)).alias("listed_to"),
        )
        .sort("symbol")
    )


def members_on(membership: pl.DataFrame, on: date) -> list[str]:
    """Symbols listed on ``on``: ``listed_from <= on <= listed_to``."""
    _require(membership, LISTING_COLUMNS, "membership")
    return sorted(
        membership.filter((pl.col("listed_from") <= on) & (pl.col("listed_to") >= on))[
            "symbol"
        ].to_list()
    )


def _rank_key(symbol: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{symbol}".encode()).hexdigest()


def sample_symbols(symbols: list[str], n: int, seed: int) -> list[str]:
    """Deterministic, outcome-blind sample of ``n`` symbols (all of them if fewer)."""
    ranked = sorted(set(symbols), key=lambda s: _rank_key(s, seed))
    return sorted(ranked[:n])


def restrict_to_membership(bars: pl.DataFrame, membership: pl.DataFrame) -> pl.DataFrame:
    """Drop bars outside each symbol's listing interval (and symbols not in membership)."""
    _require(membership, LISTING_COLUMNS, "membership")
    return (
        bars.join(membership.select(LISTING_COLUMNS), on="symbol", how="inner")
        .filter((pl.col("date") >= pl.col("listed_from")) & (pl.col("date") <= pl.col("listed_to")))
        .drop("listed_from", "listed_to")
    )


def _next_weekday(d: date) -> date:
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def terminal_returns(final_bars: pl.DataFrame, policy: DelistingReturnPolicy) -> pl.DataFrame:
    """Delisting return per symbol from ``symbol, raw_close`` of each final bar.

    Returns ``symbol, delisting_return, delisting_return_source`` where the source is
    ``override``, ``performance_proxy`` or ``default``.
    """
    _require(final_bars, ("symbol", "raw_close"), "final bars")
    overrides = policy.overrides()
    rows = []
    for sym, raw_close in final_bars.select("symbol", "raw_close").iter_rows():
        if sym in overrides:
            rows.append((sym, float(overrides[sym]), "override"))
        elif raw_close is not None and raw_close < policy.low_price_threshold:
            rows.append((sym, policy.performance_return, "performance_proxy"))
        else:
            rows.append((sym, policy.other_return, "default"))
    return pl.DataFrame(
        rows,
        schema={
            "symbol": pl.String,
            "delisting_return": pl.Float64,
            "delisting_return_source": pl.String,
        },
        orient="row",
    )


def append_delisting_rows(panel: pl.DataFrame, returns: pl.DataFrame) -> pl.DataFrame:
    """Append a terminal ``is_delisted`` row after each listed symbol's final bar.

    ``panel`` is in the standard schema; ``returns`` has ``symbol, delisting_return``.
    The terminal row sits on the next weekday, with ``open=high=low=close`` equal to
    the final close times ``1 + delisting_return`` and zero volume.
    """
    _require(returns, ("symbol", "delisting_return"), "delisting returns")
    if returns.height == 0:
        return panel
    if returns.filter(pl.col("delisting_return") <= -1.0).height:
        raise ValueError("delisting_return must be > -1 (prices must stay positive)")
    last = (
        panel.sort(KEY_COLUMNS)
        .group_by("symbol", maintain_order=True)
        .agg(pl.col("date").last(), pl.col("close").last())
        .join(returns.select("symbol", "delisting_return"), on="symbol", how="inner")
    )
    if last.height != returns.height:
        missing = sorted(set(returns["symbol"]) - set(last["symbol"]))
        raise ValueError(f"no bars to delist for: {missing}")
    terminal_dates = [_next_weekday(d) for d in last["date"].to_list()]
    px = pl.col("close") * (1.0 + pl.col("delisting_return"))
    terminal = last.with_columns(pl.Series("date", terminal_dates, dtype=pl.Date)).select(
        "symbol",
        "date",
        (pl.col("date").cast(pl.Datetime("us")) + PUBLICATION_LAG)
        .dt.replace_time_zone("UTC")
        .alias("known_at"),
        px.alias("open"),
        px.alias("high"),
        px.alias("low"),
        px.alias("close"),
        pl.lit(0.0).alias("volume"),
        pl.lit(True).alias("is_delisted"),
    )
    return pl.concat([panel.select(PANEL_COLUMNS), terminal.cast(panel.schema)]).sort(KEY_COLUMNS)


@dataclass
class CoverageReport:
    """What was asked for versus what the vendor delivered."""

    sampled: int
    delisted_in_sample: int
    #: Sampled symbols for which the vendor returned no bars at all.
    no_data: list[str] = field(default_factory=list)
    #: Delisted symbols whose bars stop well before the listing end date.
    truncated: list[str] = field(default_factory=list)
    #: Older companies whose ticker was later reused; the vendor serves only the
    #: current holder, so these were excluded from the sampling pool.
    recycled_excluded: int = 0
    returns_by_source: dict[str, int] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """True when every sampled symbol has bars through its listing (or delisting) end."""
        return not self.no_data and not self.truncated

    def summary(self) -> str:
        parts = [
            f"{self.sampled} sampled symbols",
            f"{self.delisted_in_sample} delisted in sample",
            f"{len(self.no_data)} without data",
            f"{len(self.truncated)} truncated before delisting",
            f"{self.recycled_excluded} recycled-ticker companies excluded from the pool",
        ]
        if self.returns_by_source:
            src = ", ".join(f"{k}={v}" for k, v in sorted(self.returns_by_source.items()))
            parts.append(f"terminal returns: {src}")
        return "; ".join(parts)
