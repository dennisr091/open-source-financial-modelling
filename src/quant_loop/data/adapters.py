"""Bring-your-own-Parquet validation and optional public data hooks.

The public hooks (yfinance, SEC EDGAR) are optional extras
(``uv sync --extra public-data``). Free price sources typically omit delisted
symbols, so every use emits a :class:`~quant_loop.SurvivorshipBiasWarning`.
"""

from __future__ import annotations

import glob
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.data_pit import DataValidationError, validate_panel
from quant_loop.core.schemas import PANEL_COLUMNS

SURVIVORSHIP_MESSAGE = (
    "{source} price data is NOT survivorship-bias-free: delisted symbols are missing, "
    "which inflates backtested returns. Use for exploration only."
)


def _yfinance_symbol(symbol: str) -> str:
    """Translate OpenBB class-share symbols to Yahoo Finance notation."""
    return symbol.replace("/", "-")


def load_byo_parquet(pattern: str | Path, *, survivorship_free: bool) -> pl.DataFrame:
    """Load and validate user-supplied Parquet files in the standard schema.

    ``survivorship_free`` must be stated explicitly; ``False`` emits a warning.
    """
    files = sorted(glob.glob(str(pattern)))
    if not files:
        raise FileNotFoundError(f"no parquet files match {pattern!r}")
    df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    panel = validate_panel(df)
    if not survivorship_free:
        warnings.warn(
            SURVIVORSHIP_MESSAGE.format(source="Bring-your-own"),
            SurvivorshipBiasWarning,
            stacklevel=2,
        )
    elif not panel["is_delisted"].any():
        warnings.warn(
            "data is declared survivorship-free but contains no delisting rows; double-check",
            SurvivorshipBiasWarning,
            stacklevel=2,
        )
    return panel


def from_daily_bars(
    bars: pl.DataFrame,
    *,
    publication_lag: timedelta = timedelta(hours=21),
    survivorship_free: bool,
    source: str = "external",
) -> pl.DataFrame:
    """Convert ``symbol, date, open, high, low, close, volume`` bars to the standard schema.

    ``known_at`` is set to ``date + publication_lag`` (UTC); the last row of each
    symbol is *not* marked delisted, since a missing future is not evidence of
    delisting.
    """
    required = ("symbol", "date", "open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in bars.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    high_bound = pl.max_horizontal("open", "close")
    low_bound = pl.min_horizontal("open", "close")
    tolerance = (
        pl.max_horizontal(
            pl.col("open").abs(),
            pl.col("high").abs(),
            pl.col("low").abs(),
            pl.col("close").abs(),
            pl.lit(1.0),
        )
        * 1e-12
    )
    # Adjusted vendor bars can differ by a few floating-point ULPs at OHLC ties.
    bars = bars.with_columns(
        pl.when((pl.col("high") < high_bound) & ((high_bound - pl.col("high")) <= tolerance))
        .then(high_bound)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when((pl.col("low") > low_bound) & ((pl.col("low") - low_bound) <= tolerance))
        .then(low_bound)
        .otherwise(pl.col("low"))
        .alias("low"),
    )
    out = bars.with_columns(
        (pl.col("date").cast(pl.Datetime("us")) + publication_lag)
        .dt.replace_time_zone("UTC")
        .alias("known_at"),
        pl.lit(False).alias("is_delisted"),
    ).select(PANEL_COLUMNS)
    panel = validate_panel(out)
    if not survivorship_free:
        warnings.warn(
            SURVIVORSHIP_MESSAGE.format(source=source), SurvivorshipBiasWarning, stacklevel=2
        )
    return panel


def fetch_yfinance(symbols: list[str], start: date, end: date) -> pl.DataFrame:  # pragma: no cover
    """Download daily bars from Yahoo Finance (requires the ``public-data`` extra).

    Always emits a SurvivorshipBiasWarning. Prices are split/dividend adjusted
    *as of today*, which is itself a mild form of look-ahead.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("install the optional extra: uv sync --extra public-data") from exc
    frames: list[pl.DataFrame] = []
    missing: list[str] = []
    for sym in symbols:
        raw: Any = yf.download(
            _yfinance_symbol(sym), start=start, end=end, auto_adjust=True, progress=False
        )
        if raw is None or len(raw) == 0:
            missing.append(sym)
            continue
        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        pdf = raw.reset_index()
        frames.append(
            pl.from_pandas(pdf).select(
                pl.lit(sym).alias("symbol"),
                pl.col("Date").cast(pl.Date).alias("date"),
                pl.col("Open").alias("open"),
                pl.col("High").alias("high"),
                pl.col("Low").alias("low"),
                pl.col("Close").alias("close"),
                pl.col("Volume").cast(pl.Float64).alias("volume"),
            )
        )
    if not frames:
        raise ValueError(f"Yahoo Finance returned no data for configured symbols: {symbols}")
    if missing:
        raise ValueError(f"Yahoo Finance returned no data for configured symbols: {missing}")
    return from_daily_bars(pl.concat(frames), survivorship_free=False, source="Yahoo Finance")


def sec_edgar_companyfacts_url(cik: int) -> str:
    """URL of the free SEC EDGAR XBRL company-facts JSON for a CIK.

    Hook for fundamentals. Fundamentals must be joined on their *filing*
    timestamp (``known_at`` = acceptance time), never on the fiscal period end.
    """
    return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def utc_now() -> datetime:
    return datetime.now(UTC)
