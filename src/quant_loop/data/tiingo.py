"""Tiingo end-of-day prices with delisted symbols and point-in-time membership.

``source.kind: tiingo`` in ``universe.yaml``. Settings live under the top-level
``tiingo:`` key and are validated by :class:`TiingoConfig`.

* **Listing history** comes from Tiingo's public ``supported_tickers.zip`` (no key
  needed): one row per security with exchange, asset type and first/last price
  dates, including delisted companies.
* **Prices** come from ``/tiingo/daily/<ticker>/prices`` (needs a free API key in
  the ``TIINGO_API_KEY`` environment variable). Split/dividend-adjusted OHLCV is
  used, as with Yahoo.
* **Universe.** The pool is every US common-stock listing alive at some point in
  ``[start_date, end_date]``. ``max_symbols`` of them are sampled by hash (see
  :func:`quant_loop.data.delisted.sample_symbols`), so the sample does not depend
  on who survived. Each symbol is in the panel only while it was listed.
* **Delistings** get a terminal row with a delisting return (see
  :class:`~quant_loop.data.delisted.DelistingReturnPolicy`).
* **Cache.** Everything is cached under ``cache_dir`` (``data/raw/tiingo`` by
  default, git-ignored). Bars of delisted symbols never change and are not
  fetched again; live symbols are topped up incrementally.

A :class:`~quant_loop.SurvivorshipBiasWarning` is emitted only when coverage is
incomplete: a sampled symbol had no bars, or a delisted symbol's bars stop well
before its delisting.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import warnings
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.data_pit import validate_panel
from quant_loop.data.adapters import VendorDataWarning, from_daily_bars
from quant_loop.data.delisted import (
    CoverageReport,
    DelistingReturnPolicy,
    append_delisting_rows,
    classify_listings,
    restrict_to_membership,
    sample_symbols,
    terminal_returns,
)

API_URL = "https://api.tiingo.com"
TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
TICKERS_FILE = "supported_tickers.csv"
MEMBERSHIP_FILE = "membership.parquet"
#: Common shares only: 1-5 letters, optionally a one-letter class suffix (BRK-B).
_COMMON_TICKER = re.compile(r"^[A-Z]{1,5}(-[A-Z])?$")
#: Units, warrants and rights: "-U"/"-W"/"-R" suffixes, or a 5-letter Nasdaq code ending in U/W/R.
_NON_COMMON = re.compile(r"(-[UWR]$)|(^[A-Z]{4}[UWR]$)")


class TiingoError(RuntimeError):
    """Raised when Tiingo cannot be reached or refuses a request."""


class TiingoConfig(BaseModel):
    """Settings under ``tiingo:`` in ``universe.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Name of the environment variable that holds the API key (never the key itself).
    api_key_env: str = "TIINGO_API_KEY"
    cache_dir: str = "data/raw/tiingo"
    exchanges: tuple[str, ...] = ("NYSE", "NASDAQ", "NYSE MKT", "AMEX", "NYSE ARCA")
    #: The free plan allows 500 unique symbols a month; keep a margin.
    max_symbols: int = Field(default=450, ge=1, le=25_000)
    sample_seed: int = 20240101
    #: A listing that ended within this many days of Tiingo's latest session is alive.
    delisting_grace_days: int = Field(default=7, ge=0, le=60)
    #: Re-download the listing table after this many hours.
    tickers_max_age_hours: float = Field(default=24.0, gt=0)
    #: Pause between price requests (seconds), to stay under hourly limits.
    request_pause_s: float = Field(default=0.0, ge=0.0)
    delisting_return: DelistingReturnPolicy = DelistingReturnPolicy()


@dataclass
class TiingoPanel:
    panel: pl.DataFrame
    membership: pl.DataFrame
    coverage: CoverageReport


# --------------------------------------------------------------------------- listings


def _parse_tickers_csv(data: bytes) -> pl.DataFrame:
    return pl.read_csv(io.BytesIO(data), infer_schema_length=0)


def load_supported_tickers(
    cfg: TiingoConfig, client: httpx.Client, now: datetime | None = None
) -> pl.DataFrame:
    """Tiingo's listing table, cached in ``cache_dir`` and refreshed when stale."""
    now = now or datetime.now(UTC)
    path = Path(cfg.cache_dir) / TICKERS_FILE
    if path.exists():
        age = now.timestamp() - path.stat().st_mtime
        if age < cfg.tickers_max_age_hours * 3600:
            return _parse_tickers_csv(path.read_bytes())
    try:
        resp = client.get(TICKERS_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            data = zf.read(name)
    except (httpx.HTTPError, zipfile.BadZipFile, StopIteration) as exc:
        if path.exists():
            warnings.warn(
                f"Tiingo listing table could not be refreshed ({exc}); using the cached copy",
                VendorDataWarning,
                stacklevel=2,
            )
            return _parse_tickers_csv(path.read_bytes())
        raise TiingoError(f"cannot download Tiingo's listing table: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return _parse_tickers_csv(data)


def us_common_listings(raw: pl.DataFrame, exchanges: tuple[str, ...]) -> tuple[pl.DataFrame, int]:
    """US common-stock listings, one row per ticker, plus the count of recycled ones dropped.

    When a ticker was reused, Tiingo serves prices only for its current holder, so
    the most recent listing is kept and older companies are counted as excluded.
    """
    needed = ("ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate")
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise TiingoError(f"Tiingo listing table is missing columns: {missing}")
    stocks = (
        raw.filter(
            (pl.col("assetType") == "Stock")
            & (pl.col("priceCurrency") == "USD")
            & pl.col("exchange").is_in(list(exchanges))
            & pl.col("ticker").str.contains(_COMMON_TICKER.pattern)
            & ~pl.col("ticker").str.contains(_NON_COMMON.pattern)
        )
        .with_columns(
            pl.col("startDate").str.to_date(strict=False).alias("listed_from"),
            pl.col("endDate").str.to_date(strict=False).alias("listed_to"),
        )
        .drop_nulls(["listed_from", "listed_to"])
        .rename({"ticker": "symbol"})
    )
    latest = stocks.sort("listed_to", "listed_from").unique("symbol", keep="last")
    return latest.select("symbol", "exchange", "listed_from", "listed_to").sort("symbol"), (
        stocks.height - latest.height
    )


# --------------------------------------------------------------------------- prices

_PRICE_SCHEMA = {
    "symbol": pl.String,
    "date": pl.Date,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "raw_close": pl.Float64,
}


def _bars_from_json(symbol: str, rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_PRICE_SCHEMA)
    frame = pl.DataFrame(rows)
    return frame.select(
        pl.lit(symbol).alias("symbol"),
        pl.col("date").str.slice(0, 10).str.to_date().alias("date"),
        pl.col("adjOpen").cast(pl.Float64).alias("open"),
        pl.col("adjHigh").cast(pl.Float64).alias("high"),
        pl.col("adjLow").cast(pl.Float64).alias("low"),
        pl.col("adjClose").cast(pl.Float64).alias("close"),
        pl.col("adjVolume").cast(pl.Float64).alias("volume"),
        pl.col("close").cast(pl.Float64).alias("raw_close"),
    )


class TiingoPrices:
    """Per-symbol daily bars with an on-disk cache."""

    def __init__(self, cfg: TiingoConfig, client: httpx.Client) -> None:
        self.cfg = cfg
        self.client = client
        self.dir = Path(cfg.cache_dir) / "prices"
        self.requests = 0

    def _api_key(self) -> str:
        key = os.environ.get(self.cfg.api_key_env, "").strip()
        if not key:
            raise TiingoError(
                f"set {self.cfg.api_key_env} to your Tiingo API key "
                "(free at https://www.tiingo.com, see README: 'Delisted stocks with Tiingo')"
            )
        return key

    def _paths(self, symbol: str) -> tuple[Path, Path]:
        return self.dir / f"{symbol}.parquet", self.dir / f"{symbol}.json"

    def _download(self, symbol: str, start: date, end: date) -> pl.DataFrame:
        if self.requests and self.cfg.request_pause_s:
            time.sleep(self.cfg.request_pause_s)
        self.requests += 1
        try:
            resp = self.client.get(
                f"{API_URL}/tiingo/daily/{symbol}/prices",
                params={"startDate": start.isoformat(), "endDate": end.isoformat()},
                headers={"Authorization": f"Token {self._api_key()}"},
                timeout=60,
            )
        except httpx.HTTPError as exc:
            raise TiingoError(f"{symbol}: request failed: {exc}") from exc
        if resp.status_code == 404:
            return _bars_from_json(symbol, [])
        if resp.status_code in (401, 403):
            raise TiingoError(f"Tiingo rejected the API key in {self.cfg.api_key_env}")
        if resp.status_code == 429:
            raise TiingoError(
                "Tiingo request limit reached. Bars fetched so far are cached; "
                "run again after the limit resets (or raise request_pause_s)."
            )
        if resp.status_code >= 400:
            raise TiingoError(f"{symbol}: HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        if not isinstance(body, list):
            raise TiingoError(f"{symbol}: unexpected response: {str(body)[:200]}")
        return _bars_from_json(symbol, body)

    def get(self, symbol: str, start: date, end: date, *, final: bool) -> pl.DataFrame:
        """Bars for ``[start, end]``. ``final`` marks a delisted symbol whose history is closed."""
        data_path, meta_path = self._paths(symbol)
        cached: pl.DataFrame | None = None
        meta: dict[str, str] = {}
        if data_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            cached = pl.read_parquet(data_path)
        if cached is not None and date.fromisoformat(meta["start"]) <= start:
            have_end = date.fromisoformat(meta["end"])
            if have_end >= end or meta.get("final") == "true":
                return cached.filter(pl.col("date").is_between(start, end))
            fresh = self._topup(symbol, cached, have_end, end)
            if fresh is not None:
                self._store(symbol, fresh, date.fromisoformat(meta["start"]), end, final)
                return fresh.filter(pl.col("date").is_between(start, end))
        bars = self._download(symbol, start, end)
        self._store(symbol, bars, start, end, final)
        return bars

    def _topup(
        self, symbol: str, cached: pl.DataFrame, have_end: date, end: date
    ) -> pl.DataFrame | None:
        """Append new bars, unless a split/dividend re-based the adjusted history."""
        if cached.height == 0:
            return None
        last_date = cached["date"].max()
        assert isinstance(last_date, date)
        new = self._download(symbol, last_date, end)
        overlap = new.filter(pl.col("date") == last_date)
        if overlap.height != 1:
            return None
        old_close = cached.filter(pl.col("date") == last_date)["close"].item()
        if abs(overlap["close"].item() / old_close - 1.0) > 1e-9:
            return None  # adjustment factors changed: refetch the full history
        return pl.concat([cached, new.filter(pl.col("date") > last_date)])

    def _store(self, symbol: str, bars: pl.DataFrame, start: date, end: date, final: bool) -> None:
        data_path, meta_path = self._paths(symbol)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        bars.write_parquet(data_path)
        meta_path.write_text(
            json.dumps(
                {
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "final": "true" if final else "false",
                    "fetched_at": datetime.now(UTC).isoformat(),
                }
            )
        )


# --------------------------------------------------------------------------- panel


def load_tiingo_panel(
    cfg: TiingoConfig,
    start: date,
    end: date,
    *,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> TiingoPanel:
    """Survivorship-bias-free panel in the standard schema, plus membership and coverage."""
    if start >= end:
        raise ValueError("tiingo start_date must precede end_date")
    own_client = client is None
    http = client or httpx.Client(follow_redirects=True)
    try:
        raw = load_supported_tickers(cfg, http, now=now)
        listings, recycled = us_common_listings(raw, cfg.exchanges)
        if listings.height == 0:
            raise TiingoError("Tiingo listing table has no US common stocks for these exchanges")
        market_last = listings["listed_to"].max()
        assert isinstance(market_last, date)
        pool = classify_listings(listings, start, end, market_last, cfg.delisting_grace_days)
        chosen = set(sample_symbols(pool["symbol"].to_list(), cfg.max_symbols, cfg.sample_seed))
        membership = pool.filter(pl.col("symbol").is_in(chosen))

        prices = TiingoPrices(cfg, http)
        frames: list[pl.DataFrame] = []
        no_data: list[str] = []
        truncated: list[str] = []
        grace = timedelta(days=cfg.delisting_grace_days)
        for sym, listed_from, listed_to, delisted in membership.iter_rows():
            bars = prices.get(sym, max(start, listed_from), listed_to, final=delisted)
            if bars.height == 0:
                no_data.append(sym)
                continue
            if delisted and bars["date"].max() < listed_to - grace:
                truncated.append(sym)
            frames.append(bars)
    finally:
        if own_client:
            http.close()

    if not frames:
        raise TiingoError("Tiingo returned no bars for any sampled symbol")
    bars = restrict_to_membership(pl.concat(frames), membership)
    final_raw = bars.sort("symbol", "date").group_by("symbol").agg(pl.col("raw_close").last())
    with warnings.catch_warnings():
        # from_daily_bars warns unless told the data is survivorship-free; the
        # coverage check below decides that instead.
        warnings.simplefilter("ignore", SurvivorshipBiasWarning)
        panel = from_daily_bars(
            bars.drop("raw_close"), survivorship_free=True, source="Tiingo", repair_ohlc=True
        )
    # Symbols whose bars stop early are not given a terminal return: we cannot tell
    # what happened to them, and they are reported as a coverage gap instead.
    delisted_syms = set(membership.filter(pl.col("delisted"))["symbol"]) - set(truncated)
    delisted_syms &= set(panel["symbol"].unique())
    returns = terminal_returns(
        final_raw.filter(pl.col("symbol").is_in(delisted_syms)), cfg.delisting_return
    )
    panel = validate_panel(append_delisting_rows(panel, returns))

    coverage = CoverageReport(
        sampled=membership.height,
        delisted_in_sample=int(membership["delisted"].sum()),
        no_data=sorted(no_data),
        truncated=sorted(truncated),
        recycled_excluded=recycled,
        returns_by_source={
            str(k): int(v) for k, v in returns.group_by("delisting_return_source").len().iter_rows()
        },
    )
    out_dir = Path(cfg.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    membership.write_parquet(out_dir / MEMBERSHIP_FILE)
    if not coverage.complete:
        shown = ", ".join((coverage.no_data + coverage.truncated)[:10])
        warnings.warn(
            "Tiingo coverage is incomplete, so this panel may still be survivorship-biased: "
            f"{coverage.summary()} ({shown})",
            SurvivorshipBiasWarning,
            stacklevel=2,
        )
    if recycled:
        warnings.warn(
            f"Tiingo: left {recycled} older listing(s) out of the sampling pool because "
            "their ticker was later reused (Tiingo serves prices only for the current holder)",
            VendorDataWarning,
            stacklevel=2,
        )
    return TiingoPanel(panel=panel, membership=membership, coverage=coverage)
