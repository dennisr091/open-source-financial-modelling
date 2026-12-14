"""Tiingo adapter: delisted symbols, terminal returns and point-in-time membership.

Tiingo is replaced by an ``httpx.MockTransport`` that serves a small listing table
and deterministic daily bars, so these tests never touch the network.
"""

from __future__ import annotations

import io
import warnings
import zipfile
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from quant_loop import SurvivorshipBiasWarning
from quant_loop.core.data_pit import make_target, universe_mask
from quant_loop.core.schemas import FilterConfig, SourceConfig, UniverseConfig
from quant_loop.data import tiingo
from quant_loop.data.adapters import VendorDataWarning
from quant_loop.data.delisted import (
    DelistingReturnPolicy,
    append_delisting_rows,
    classify_listings,
    members_on,
    sample_symbols,
)
from quant_loop.data.tiingo import TiingoConfig, TiingoError, load_tiingo_panel

START, END = date(2018, 1, 2), date(2020, 12, 31)
MARKET_LAST = "2020-12-31"
NOW = datetime(2021, 1, 4, tzinfo=UTC)

# ticker, exchange, assetType, priceCurrency, startDate, endDate
LISTINGS = [
    ("ALIVE", "NYSE", "Stock", "USD", "2010-01-04", MARKET_LAST),
    ("DEAD", "NASDAQ", "Stock", "USD", "2012-05-01", "2019-06-28"),  # bankrupt at $1.50
    ("MERG", "NYSE", "Stock", "USD", "2011-03-01", "2019-03-29"),  # acquired at $40
    ("LATE", "NASDAQ", "Stock", "USD", "2019-09-03", MARKET_LAST),  # IPO mid-sample
    ("OLD", "NYSE", "Stock", "USD", "2005-01-03", "2016-12-30"),  # gone before START
    ("AAC", "NYSE", "Stock", "USD", "2014-10-02", "2018-04-19"),  # recycled ticker: older
    ("AAC", "NYSE", "Stock", "USD", "2019-03-25", MARKET_LAST),  # ... and current holder
    ("ABCDW", "NASDAQ", "Stock", "USD", "2018-01-02", MARKET_LAST),  # warrant
    ("XX-P-A", "NYSE", "Stock", "USD", "2018-01-02", MARKET_LAST),  # preferred
    ("SPY", "NYSE ARCA", "ETF", "USD", "1993-01-29", MARKET_LAST),
    ("PNKY", "PINK", "Stock", "USD", "2010-01-04", MARKET_LAST),
    ("0001", "SHE", "Stock", "CNY", "2010-01-04", MARKET_LAST),
]
FINAL_RAW_CLOSE = {"DEAD": 1.5, "MERG": 40.0}


def _listing_zip(rows: list[tuple[str, ...]]) -> bytes:
    csv = "ticker,exchange,assetType,priceCurrency,startDate,endDate\n" + "\n".join(
        ",".join(r) for r in rows
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("supported_tickers.csv", csv)
    return buf.getvalue()


def _weekdays(a: date, b: date) -> Iterator[date]:
    d = a
    while d <= b:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


class FakeTiingo:
    """Minimal Tiingo: listing zip plus /tiingo/daily/<t>/prices."""

    def __init__(self, rows: list[tuple[str, ...]] | None = None) -> None:
        self.rows = rows or LISTINGS
        self.price_calls: list[tuple[str, str, str]] = []
        self.missing: set[str] = set()
        self.truncate: dict[str, date] = {}
        self.adjust: dict[str, float] = {}
        self.status: int | None = None
        self.auth: list[str] = []

    def bounds(self, ticker: str) -> tuple[date, date]:
        rows = [r for r in self.rows if r[0] == ticker]
        latest = max(rows, key=lambda r: r[5])
        return date.fromisoformat(latest[4]), date.fromisoformat(latest[5])

    def bars(self, ticker: str, start: date, end: date) -> list[dict[str, Any]]:
        lo, hi = self.bounds(ticker)
        hi = min(hi, self.truncate.get(ticker, hi))
        days = list(_weekdays(max(start, lo), min(end, hi)))
        out = []
        n_all = len(list(_weekdays(lo, hi)))
        offset = len(list(_weekdays(lo, max(start, lo)))) - 1
        for i, d in enumerate(days):
            k = offset + i
            if ticker in FINAL_RAW_CLOSE:
                # glide linearly from 30 to the final close
                close = 30.0 + (FINAL_RAW_CLOSE[ticker] - 30.0) * k / max(n_all - 1, 1)
            else:
                close = 50.0 * (1.0 + 0.0004 * k) * (1.0 + 0.01 * ((k % 7) - 3) / 3)
            adj = self.adjust.get(ticker, 1.0)
            out.append(
                {
                    "date": f"{d.isoformat()}T00:00:00.000Z",
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": 2_000_000,
                    "adjOpen": close * adj,
                    "adjHigh": close * 1.01 * adj,
                    "adjLow": close * 0.99 * adj,
                    "adjClose": close * adj,
                    "adjVolume": 2_000_000 / adj,
                    "divCash": 0.0,
                    "splitFactor": 1.0,
                }
            )
        return out

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "apimedia.tiingo.com":
            return httpx.Response(200, content=_listing_zip(self.rows))
        if self.status is not None:
            return httpx.Response(self.status, json={"detail": "nope"})
        self.auth.append(request.headers.get("Authorization", ""))
        parts = request.url.path.split("/")
        ticker = parts[3]
        start = request.url.params["startDate"]
        end = request.url.params["endDate"]
        self.price_calls.append((ticker, start, end))
        if ticker in self.missing:
            return httpx.Response(404, json={"detail": f"Error: Ticker '{ticker}' not found"})
        return httpx.Response(
            200, json=self.bars(ticker, date.fromisoformat(start), date.fromisoformat(end))
        )

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def fake() -> FakeTiingo:
    return FakeTiingo()


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TiingoConfig:
    monkeypatch.setenv("TIINGO_API_KEY", "test-key")
    return TiingoConfig(cache_dir=str(tmp_path / "tiingo"), max_symbols=100)


def _load(cfg: TiingoConfig, fake: FakeTiingo, end: date = END) -> tiingo.TiingoPanel:
    with fake.client() as client:
        return load_tiingo_panel(cfg, START, end, client=client, now=NOW)


def _rows(panel: pl.DataFrame, sym: str) -> pl.DataFrame:
    return panel.filter(pl.col("symbol") == sym).sort("date")


# --------------------------------------------------------------------------- universe


def test_pool_keeps_us_common_stock_and_current_holder_of_recycled_tickers(
    cfg: TiingoConfig, fake: FakeTiingo
) -> None:
    with pytest.warns(VendorDataWarning, match="left 1 older listing"):
        result = _load(cfg, fake)
    assert sorted(result.membership["symbol"]) == ["AAC", "ALIVE", "DEAD", "LATE", "MERG"]
    aac = result.membership.filter(pl.col("symbol") == "AAC").row(0, named=True)
    assert aac["listed_from"] == date(2019, 3, 25)
    assert result.coverage.recycled_excluded == 1
    # membership is persisted next to the cache for inspection
    saved = pl.read_parquet(Path(cfg.cache_dir) / tiingo.MEMBERSHIP_FILE)
    assert saved.equals(result.membership)


def test_delisted_stock_appears_before_and_disappears_after(
    cfg: TiingoConfig, fake: FakeTiingo
) -> None:
    panel = _load(cfg, fake).panel
    dead = _rows(panel, "DEAD")
    assert dead["date"].min() == START
    real = dead.filter(~pl.col("is_delisted"))
    assert real["date"].max() == date(2019, 6, 28)
    terminal = dead.filter(pl.col("is_delisted"))
    assert terminal.height == 1
    assert terminal["date"].item() == date(2019, 7, 1)  # next weekday after Fri 2019-06-28
    assert dead["date"].max() == date(2019, 7, 1)  # nothing after the delisting row
    # still alive names run to the end of the sample, IPOs start at listing
    assert _rows(panel, "ALIVE")["date"].max() == END
    assert _rows(panel, "LATE")["date"].min() == date(2019, 9, 3)
    assert not _rows(panel, "ALIVE")["is_delisted"].any()


def test_terminal_delisting_return_is_applied(cfg: TiingoConfig, fake: FakeTiingo) -> None:
    result = _load(cfg, fake)
    panel = result.panel
    dead = _rows(panel, "DEAD")
    last_close, terminal_close = dead["close"][-2], dead["close"][-1]
    assert terminal_close == pytest.approx(last_close * 0.70)  # $1.50 < $2: performance
    merg = _rows(panel, "MERG")
    assert merg["close"][-1] == pytest.approx(merg["close"][-2])  # $40: merger, 0%
    assert result.coverage.returns_by_source == {"performance_proxy": 1, "default": 1}

    # forward returns that span the delisting run to the terminal price
    labeled = make_target(panel)
    last_real = labeled.filter((pl.col("symbol") == "DEAD") & (pl.col("date") == date(2019, 6, 28)))
    assert last_real["fwd_ret"].item() == pytest.approx(-0.30)
    # and the terminal row is never in the tradable universe
    flagged = universe_mask(labeled, FilterConfig(min_price=0.5, min_history_days=5))
    assert not flagged.filter(pl.col("is_delisted"))["in_universe"].any()


def test_override_csv_sets_exact_delisting_returns(
    cfg: TiingoConfig, fake: FakeTiingo, tmp_path: Path
) -> None:
    csv = tmp_path / "dlret.csv"
    csv.write_text("symbol,delisting_return\nMERG,0.12\n")
    cfg = cfg.model_copy(update={"delisting_return": DelistingReturnPolicy(overrides_csv=str(csv))})
    merg = _rows(_load(cfg, fake).panel, "MERG")
    assert merg["close"][-1] == pytest.approx(merg["close"][-2] * 1.12)


def test_no_survivorship_warning_when_coverage_is_complete(
    cfg: TiingoConfig, fake: FakeTiingo
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", SurvivorshipBiasWarning)
        result = _load(cfg, fake)
    assert result.coverage.complete
    assert result.coverage.delisted_in_sample == 2


def test_missing_or_truncated_data_warns(cfg: TiingoConfig, fake: FakeTiingo) -> None:
    fake.missing.add("LATE")
    fake.truncate["DEAD"] = date(2019, 2, 1)
    with pytest.warns(SurvivorshipBiasWarning, match="coverage is incomplete"):
        result = _load(cfg, fake)
    assert result.coverage.no_data == ["LATE"]
    assert result.coverage.truncated == ["DEAD"]
    # an unexplained stop gets no invented terminal return
    assert not _rows(result.panel, "DEAD")["is_delisted"].any()


# --------------------------------------------------------------------------- look-ahead


def test_membership_has_no_look_ahead(cfg: TiingoConfig, fake: FakeTiingo) -> None:
    membership = _load(cfg, fake).membership
    assert "LATE" not in members_on(membership, date(2019, 8, 30))
    assert "LATE" in members_on(membership, date(2019, 9, 3))
    assert "DEAD" in members_on(membership, date(2019, 6, 28))
    assert "DEAD" not in members_on(membership, date(2019, 7, 1))
    assert "OLD" not in members_on(membership, START)


def test_history_before_a_cutoff_does_not_depend_on_later_data(
    cfg: TiingoConfig, fake: FakeTiingo, tmp_path: Path
) -> None:
    """A researcher stopping on 2019-03-01 sees DEAD alive, exactly as it was then."""
    cutoff = date(2019, 3, 1)
    full = _load(cfg, fake).panel
    early_cfg = cfg.model_copy(update={"cache_dir": str(tmp_path / "early")})
    early = _load(early_cfg, fake, end=cutoff).panel
    assert not early["is_delisted"].any()
    assert early.equals(full.filter(pl.col("date") <= cutoff))


def test_sample_is_outcome_blind_and_stable() -> None:
    pool = [f"S{i:03d}" for i in range(300)]
    a = sample_symbols(pool, 50, seed=1)
    assert a == sample_symbols(list(reversed(pool)), 50, seed=1)
    assert len(a) == 50
    # a symbol's rank depends only on its own ticker and the seed, never on prices or
    # survival: a bigger sample extends a smaller one, and extra names only displace
    assert set(a) <= set(sample_symbols(pool, 80, seed=1))
    b = sample_symbols([*pool, *[f"X{i}" for i in range(30)]], 50, seed=1)
    assert {s for s in b if s.startswith("S")} <= set(a)
    assert sample_symbols(pool, 50, seed=2) != a


def test_classify_listings_grace_window() -> None:
    listings = pl.DataFrame(
        {
            "symbol": ["STALE", "GONE", "AFTER"],
            "listed_from": [date(2015, 1, 2)] * 3,
            "listed_to": [date(2020, 12, 28), date(2020, 6, 1), date(2021, 6, 1)],
        }
    )
    out = classify_listings(listings, START, END, date(2020, 12, 31), grace_days=7)
    flags = dict(zip(out["symbol"], out["delisted"], strict=True))
    assert flags == {"AFTER": False, "GONE": True, "STALE": False}
    after = out.filter(pl.col("symbol") == "AFTER")["listed_to"].item()
    assert after == END  # delisting after the sample end is not visible inside it


def test_append_delisting_rows_rejects_total_loss(small_panel: pl.DataFrame) -> None:
    sym = small_panel["symbol"][0]
    with pytest.raises(ValueError, match="> -1"):
        append_delisting_rows(
            small_panel, pl.DataFrame({"symbol": [sym], "delisting_return": [-1.0]})
        )


# --------------------------------------------------------------------------- cache / keys


def test_cache_avoids_refetching_and_needs_no_key(
    cfg: TiingoConfig, fake: FakeTiingo, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _load(cfg, fake).panel
    assert len(fake.price_calls) == 5
    assert set(fake.auth) == {"Token test-key"}
    monkeypatch.delenv("TIINGO_API_KEY")
    second = _load(cfg, fake).panel
    assert len(fake.price_calls) == 5
    assert second.equals(first)


def test_live_symbols_are_topped_up_incrementally(cfg: TiingoConfig, fake: FakeTiingo) -> None:
    _load(cfg, fake, end=date(2020, 6, 30))
    fake.price_calls.clear()
    _load(cfg, fake, end=END)
    by_symbol = {t: (s, e) for t, s, e in fake.price_calls}
    assert "DEAD" not in by_symbol  # closed histories are never fetched again
    assert "MERG" not in by_symbol
    assert by_symbol["ALIVE"] == ("2020-06-30", "2020-12-31")


def test_adjustment_change_triggers_full_refetch(cfg: TiingoConfig, fake: FakeTiingo) -> None:
    _load(cfg, fake, end=date(2020, 6, 30))
    fake.price_calls.clear()
    fake.adjust["ALIVE"] = 0.5  # e.g. a 2:1 split re-based the adjusted history
    panel = _load(cfg, fake, end=END).panel
    calls = [c for c in fake.price_calls if c[0] == "ALIVE"]
    assert calls[-1] == ("ALIVE", START.isoformat(), END.isoformat())
    alive = _rows(panel, "ALIVE")
    assert alive["close"][0] == pytest.approx(fake.bars("ALIVE", START, START)[0]["adjClose"])


def test_missing_key_and_rate_limit_errors(
    cfg: TiingoConfig, fake: FakeTiingo, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TIINGO_API_KEY")
    with pytest.raises(TiingoError, match="TIINGO_API_KEY"):
        _load(cfg, fake)
    monkeypatch.setenv("TIINGO_API_KEY", "k")
    fake.status = 429
    with pytest.raises(TiingoError, match="limit"):
        _load(cfg, fake)


# --------------------------------------------------------------------------- wiring


def test_load_panel_tiingo_source(
    cfg: TiingoConfig, fake: FakeTiingo, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant_loop.data import adapters
    from quant_loop.pipeline import load_panel

    real_client = httpx.Client
    monkeypatch.setattr(
        tiingo.httpx, "Client", lambda **_: real_client(transport=httpx.MockTransport(fake.handler))
    )
    monkeypatch.setattr(adapters, "utc_now", lambda: NOW)
    universe = UniverseConfig(
        source=SourceConfig(kind="tiingo", start_date=START.isoformat(), end_date=END.isoformat()),
        tiingo=cfg.model_dump(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", SurvivorshipBiasWarning)
        panel = load_panel(universe)
    assert panel["is_delisted"].sum() == 2
    assert set(panel["symbol"]) == {"AAC", "ALIVE", "DEAD", "LATE", "MERG"}


def test_core_schema_accepts_tiingo_and_keeps_defaults() -> None:
    assert UniverseConfig().tiingo == {}
    assert UniverseConfig().source.kind == "synthetic"
    assert SourceConfig(kind="tiingo").kind == "tiingo"
    with pytest.raises(ValueError, match="kind"):
        SourceConfig(kind="crsp")  # type: ignore[arg-type]


def test_configs_load_rejects_bad_tiingo_block(tmp_path: Path) -> None:
    import shutil

    from pydantic import ValidationError

    from quant_loop.pipeline import Configs

    shutil.copytree("configs", tmp_path / "configs")
    path = tmp_path / "configs" / "universe.yaml"
    text = path.read_text().replace("kind: yfinance", "kind: tiingo", 1)
    path.write_text(text.replace("max_symbols: 450", "max_symbols: 0"))
    with pytest.raises(ValidationError, match="max_symbols"):
        Configs.load(tmp_path / "configs")
