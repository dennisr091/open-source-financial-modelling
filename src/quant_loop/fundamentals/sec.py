"""SEC EDGAR client: ticker -> CIK map and XBRL company facts, cached and rate-limited.

* Every request carries ``User-Agent: quant-loop research <contact>``; the contact is read
  from the ``SEC_USER_AGENT`` environment variable (SEC asks automated clients to identify
  themselves and blocks anonymous ones). It is only needed when something must be downloaded.
* Requests are spaced to stay under SEC's fair-access limit of 10 per second.
* Responses are cached as JSON under ``data/raw/sec/`` (git-ignored) and reused until they
  are older than the configured age. If SEC is unreachable, a stale cache is used instead.
"""

from __future__ import annotations

import json
import os
import threading
import time
import warnings
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from quant_loop.data.adapters import sec_edgar_companyfacts_url
from quant_loop.fundamentals.config import SecConfig

USER_AGENT_ENV = "SEC_USER_AGENT"
USER_AGENT_PREFIX = "quant-loop research"
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

#: Forms whose XBRL facts we accept. Other forms (S-1, 8-K exhibits, ...) are ignored.
ACCEPTED_FORMS = frozenset(
    {"10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A"}
)

#: Canonical concept -> ordered (taxonomy, tag, unit) fallbacks. Earlier entries win when
#: several tags report the same period (companies switch tags over time, e.g. ASC 606).
CONCEPTS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "revenue": (
        ("us-gaap", "Revenues", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
        ("us-gaap", "SalesRevenueNet", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax", "USD"),
        ("us-gaap", "SalesRevenueGoodsNet", "USD"),
    ),
    "cost_of_revenue": (
        ("us-gaap", "CostOfRevenue", "USD"),
        ("us-gaap", "CostOfGoodsAndServicesSold", "USD"),
        ("us-gaap", "CostOfGoodsSold", "USD"),
    ),
    "gross_profit": (("us-gaap", "GrossProfit", "USD"),),
    "net_income": (
        ("us-gaap", "NetIncomeLoss", "USD"),
        ("us-gaap", "ProfitLoss", "USD"),
    ),
    "cfo": (
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", "USD"),
    ),
    "assets": (("us-gaap", "Assets", "USD"),),
    "equity": (
        ("us-gaap", "StockholdersEquity", "USD"),
        (
            "us-gaap",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "USD",
        ),
    ),
    "shares": (
        ("dei", "EntityCommonStockSharesOutstanding", "shares"),
        ("us-gaap", "CommonStockSharesOutstanding", "shares"),
    ),
}

#: Schema of the raw (one row per reported fact version) table.
RAW_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "concept": pl.String(),
    "priority": pl.Int32(),
    "start": pl.Date(),
    "end": pl.Date(),
    "value": pl.Float64(),
    "accn": pl.String(),
    "form": pl.String(),
    "filed": pl.Date(),
    "known_at": pl.Datetime("us", "UTC"),
}


class SecError(RuntimeError):
    """SEC data could not be obtained (no contact configured, unknown ticker, HTTP error)."""


def filed_known_at(filed: date) -> datetime:
    """When a fact filed on ``filed`` is treated as known: the end of that day, UTC.

    EDGAR's ``filed`` field has no time of day, and filings accepted after the close still
    carry that day's date. Treating them as known only at 23:59:59 UTC means a daily
    feature dated ``filed`` (observed at the close, ~21:00 UTC) cannot see them; the first
    trading day that can is the next one.
    """
    return datetime.combine(filed, dtime(23, 59, 59), tzinfo=UTC)


def user_agent(env: Mapping[str, str] | None = None) -> str:
    """``quant-loop research <contact>`` with the contact from ``SEC_USER_AGENT``."""
    contact = (env if env is not None else os.environ).get(USER_AGENT_ENV, "").strip()
    contact = contact.removeprefix(USER_AGENT_PREFIX).strip()
    if not contact:
        raise SecError(
            f"set {USER_AGENT_ENV} to a contact SEC can reach you at (for example an email "
            f"address); requests are sent as '{USER_AGENT_PREFIX} <contact>'"
        )
    return f"{USER_AGENT_PREFIX} {contact}"


def normalize_ticker(symbol: str) -> str:
    """SEC writes class shares with a dash (BRK-B); OpenBB and others use '/' or '.'."""
    return symbol.strip().upper().replace("/", "-").replace(".", "-")


class RateLimiter:
    """Spaces calls at least ``1 / per_second`` seconds apart (thread-safe)."""

    def __init__(self, per_second: float) -> None:
        self.interval = 1.0 / per_second
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
                now = self._next
            self._next = now + self.interval


class SecClient:
    """Cached, rate-limited access to ``company_tickers.json`` and company facts."""

    def __init__(
        self,
        cfg: SecConfig | None = None,
        client: httpx.Client | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.cfg = cfg or SecConfig()
        self.cache = Path(self.cfg.cache_dir)
        self._client = client
        self._env = env
        self._limiter = RateLimiter(self.cfg.max_requests_per_second)
        self._tickers: dict[str, int] | None = None

    # ------------------------------------------------------------------ http + cache

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.cfg.timeout_s, follow_redirects=True)
        return self._client

    def _get_json(self, url: str) -> Any:
        headers = {"User-Agent": user_agent(self._env), "Accept-Encoding": "gzip, deflate"}
        last: Exception | None = None
        for attempt in range(4):
            self._limiter.wait()
            try:
                resp = self._http().get(url, headers=headers)
            except httpx.HTTPError as exc:
                last = exc
            else:
                if resp.status_code == 404:
                    raise SecError(f"SEC has no data at {url}")
                if resp.status_code in (429, 500, 502, 503, 504):
                    last = SecError(f"SEC returned HTTP {resp.status_code} for {url}")
                else:
                    resp.raise_for_status()
                    return resp.json()
            time.sleep(min(2.0**attempt, 10.0))
        raise SecError(f"SEC request failed: {last}")

    def _cached(self, path: Path, url: str, max_age_hours: float) -> Any:
        fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
        if fresh:
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            data = self._get_json(url)
        except SecError as exc:
            if path.exists() and "no data" not in str(exc):
                warnings.warn(f"{exc}; using cached {path.name}", RuntimeWarning, stacklevel=3)
                return json.loads(path.read_text(encoding="utf-8"))
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
        return data

    # ------------------------------------------------------------------ public

    def ticker_map(self) -> dict[str, int]:
        """Normalized ticker -> CIK, from SEC's ``company_tickers.json``."""
        if self._tickers is None:
            raw = self._cached(
                self.cache / "company_tickers.json",
                COMPANY_TICKERS_URL,
                self.cfg.tickers_max_age_hours,
            )
            self._tickers = parse_ticker_map(raw)
        return self._tickers

    def cik(self, symbol: str) -> int | None:
        return self.ticker_map().get(normalize_ticker(symbol))

    def companyfacts(self, cik: int) -> dict[str, Any]:
        data = self._cached(
            self.cache / "companyfacts" / f"CIK{cik:010d}.json",
            sec_edgar_companyfacts_url(cik),
            self.cfg.companyfacts_max_age_hours,
        )
        if not isinstance(data, dict):
            raise SecError(f"unexpected companyfacts payload for CIK {cik}")
        return data

    def raw_facts(self, symbols: Iterable[str]) -> tuple[pl.DataFrame, list[str]]:
        """Raw fact versions for ``symbols`` and the symbols SEC has no US-GAAP facts for."""
        frames: list[pl.DataFrame] = []
        missing: list[str] = []
        for sym in symbols:
            cik = self.cik(sym)
            if cik is None:
                missing.append(sym)
                continue
            try:
                facts = facts_from_companyfacts(self.companyfacts(cik), sym)
            except SecError:
                missing.append(sym)
                continue
            if facts.height == 0:
                missing.append(sym)
                continue
            frames.append(facts)
        if not frames:
            return pl.DataFrame(schema=RAW_SCHEMA), missing
        return pl.concat(frames), missing


def parse_ticker_map(raw: Any) -> dict[str, int]:
    """Parse ``company_tickers.json`` (``{"0": {"cik_str": .., "ticker": ..}, ...}``)."""
    rows = raw.values() if isinstance(raw, dict) else raw
    out: dict[str, int] = {}
    for row in rows:
        ticker, cik = row.get("ticker"), row.get("cik_str")
        if isinstance(ticker, str) and cik is not None:
            # first entry wins: SEC lists a company's primary ticker first
            out.setdefault(normalize_ticker(ticker), int(cik))
    return out


def facts_from_companyfacts(data: Mapping[str, Any], symbol: str) -> pl.DataFrame:
    """Flatten a companyfacts JSON into one row per reported fact version (``RAW_SCHEMA``).

    The same fiscal period is usually reported several times (the original 10-Q, then as a
    comparative in later filings, sometimes restated or amended). Every version is kept with
    its own ``filed`` date; :func:`quant_loop.fundamentals.pit.build_pit_table` decides what
    was known when.
    """
    facts = data.get("facts", {})
    rows: list[dict[str, Any]] = []
    for concept, sources in CONCEPTS.items():
        for priority, (taxonomy, tag, unit) in enumerate(sources):
            entries = facts.get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
            for e in entries:
                form = str(e.get("form", ""))
                if form not in ACCEPTED_FORMS:
                    continue
                try:
                    filed = date.fromisoformat(e["filed"])
                    end = date.fromisoformat(e["end"])
                    start = date.fromisoformat(e["start"]) if e.get("start") else None
                    value = float(e["val"])
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append(
                    {
                        "symbol": symbol,
                        "concept": concept,
                        "priority": priority,
                        "start": start,
                        "end": end,
                        "value": value,
                        "accn": str(e.get("accn", "")),
                        "form": form,
                        "filed": filed,
                        "known_at": filed_known_at(filed),
                    }
                )
    df = pl.DataFrame(rows, schema=RAW_SCHEMA)
    if df.height == 0:
        return df
    # The same fact can appear twice in one filing (e.g. under different frames).
    df = df.unique(["concept", "priority", "start", "end", "accn", "value"], maintain_order=True)
    # Multi-class issuers report one cover-page share count per class: add them up.
    shares = df.filter(pl.col("concept") == "shares")
    if shares.height:
        summed = shares.group_by(
            ["symbol", "concept", "priority", "start", "end", "accn", "form", "filed", "known_at"]
        ).agg(pl.col("value").sum())
        df = pl.concat([df.filter(pl.col("concept") != "shares"), summed.select(df.columns)])
    return df.sort(
        "known_at", "concept", "priority", "end", "start", "accn", "value", nulls_last=False
    )
