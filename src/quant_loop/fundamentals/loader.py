"""Assemble a :class:`FundamentalsTable` for a set of symbols (SEC facts + split history)."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from quant_loop.fundamentals.config import CONFIG_FILE, FundamentalsConfig
from quant_loop.fundamentals.pit import FundamentalsTable
from quant_loop.fundamentals.sec import SecClient

SplitFetcher = Callable[[Sequence[str]], pl.DataFrame]
SPLIT_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "date": pl.Date(),
    "ratio": pl.Float64(),
}


#: Price sources whose bars are split-adjusted to today's share basis.
SPLIT_ADJUSTED_SOURCES = frozenset({"yfinance", "tiingo"})


def fundamentals_symbols(panel: pl.DataFrame) -> list[str]:
    """Symbols to fetch fundamentals for: those without a delisting row in ``panel``.

    SEC's ticker file maps *today's* tickers to companies. A delisted ticker may since have
    been reused by another company, so mapping it would attach the wrong company's filings.
    Delisted symbols therefore get no fundamentals (their ratios stay empty).
    """
    delisted = set(panel.filter(pl.col("is_delisted"))["symbol"].to_list())
    return sorted(set(panel["symbol"].to_list()) - delisted)


class FundamentalsCoverageWarning(UserWarning):
    """Some symbols have no SEC US-GAAP facts (e.g. foreign filers); their ratios are null."""


def fetch_yfinance_splits(symbols: Sequence[str]) -> pl.DataFrame:  # pragma: no cover - network
    """Split history (ex-date, new shares per old share) from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("install the optional extra: uv sync --extra public-data") from exc
    rows: list[dict[str, Any]] = []
    for sym in symbols:
        series: Any = yf.Ticker(sym.replace("/", "-")).splits
        if series is None or len(series) == 0:
            continue
        for ts, ratio in series.items():
            rows.append({"symbol": sym, "date": ts.date(), "ratio": float(ratio)})
    return pl.DataFrame(rows, schema=SPLIT_SCHEMA)


def load_fundamentals(
    cfg: FundamentalsConfig,
    symbols: Sequence[str],
    *,
    client: SecClient | None = None,
    split_fetcher: SplitFetcher | None = None,
) -> FundamentalsTable:
    """Point-in-time fundamentals for ``symbols``.

    ``split_fetcher`` defaults to Yahoo Finance when ``cfg.adjust_shares_for_splits`` is set;
    pass ``None`` with the flag off for unadjusted price panels.
    """
    sec = client or SecClient(cfg.sec)
    raw, missing = sec.raw_facts(sorted(set(symbols)))
    if missing:
        warnings.warn(
            f"no SEC US-GAAP fundamentals for {len(missing)} symbol(s): {', '.join(missing)}; "
            "their fundamental features are left empty",
            FundamentalsCoverageWarning,
            stacklevel=2,
        )
    splits = pl.DataFrame(schema=SPLIT_SCHEMA)
    if cfg.adjust_shares_for_splits:
        fetch = split_fetcher or fetch_yfinance_splits
        splits = fetch(sorted(set(symbols))).cast(SPLIT_SCHEMA)  # type: ignore[arg-type]
    return FundamentalsTable.from_raw(
        raw, splits=splits, max_staleness_days=cfg.max_staleness_days, missing=tuple(missing)
    )


def fundamentals_for_symbols(
    config_dir: str | Path, symbols: Sequence[str], source_kind: str
) -> FundamentalsTable:
    """Load ``configs/fundamentals.yaml`` and the PIT fundamentals for ``symbols``.

    Refuses synthetic panels (their symbols are not real companies). Split alignment is only
    applied to Yahoo Finance panels, whose prices are split-adjusted.
    """
    if source_kind == "synthetic":
        raise ValueError("fundamentals need real tickers; the data source is synthetic")
    cfg = FundamentalsConfig.from_yaml(Path(config_dir) / CONFIG_FILE)
    adjust = cfg.adjust_shares_for_splits and source_kind in SPLIT_ADJUSTED_SOURCES
    return load_fundamentals(cfg.model_copy(update={"adjust_shares_for_splits": adjust}), symbols)


class FundamentalsProvider:
    """Loads fundamentals lazily for inference, cached per symbol set and UTC day."""

    def __init__(self, config_dir: str | Path, source_kind: str) -> None:
        self.config_dir = Path(config_dir)
        self.source_kind = source_kind
        self._key: tuple[date, frozenset[str]] | None = None
        self._table: FundamentalsTable | None = None

    def __call__(self, symbols: Sequence[str]) -> FundamentalsTable:
        key = (datetime.now(UTC).date(), frozenset(symbols))
        if self._table is None or self._key != key:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FundamentalsCoverageWarning)
                self._table = fundamentals_for_symbols(self.config_dir, symbols, self.source_kind)
            self._key = key
        return self._table
