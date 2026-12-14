"""Point-in-time fundamentals: SEC client, PIT table, features and leakage guarantees."""

from __future__ import annotations

import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest

from quant_loop.agent.loop import scramble_after
from quant_loop.agent.validator import validate_source
from quant_loop.core.gatekeeper import future_perturbation_canary, run_plugin
from quant_loop.core.schemas import FeaturePlugin
from quant_loop.explain.interpreter import describe_feature
from quant_loop.fundamentals.config import FundamentalsConfig, SecConfig
from quant_loop.fundamentals.features import (
    FUNDAMENTAL_FEATURE_NAMES,
    FundamentalFeature,
    fundamental_columns,
    fundamental_features,
)
from quant_loop.fundamentals.loader import load_fundamentals
from quant_loop.fundamentals.pit import (
    FundamentalsTable,
    build_pit_table,
    ttm_from_durations,
)
from quant_loop.fundamentals.sec import (
    RAW_SCHEMA,
    RateLimiter,
    SecClient,
    SecError,
    facts_from_companyfacts,
    filed_known_at,
    normalize_ticker,
    parse_ticker_map,
    user_agent,
)
from quant_loop.pipeline import run_baselines
from quant_loop.registry.store import ModelRegistry
from tests.test_registry import small_configs

# --------------------------------------------------------------------------- fixtures


def _fact(
    val: float, end: date, filed: date, form: str, start: date | None = None, accn: str = ""
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "end": end.isoformat(),
        "val": val,
        "accn": accn or f"0000-{filed.isoformat()}",
        "fy": end.year,
        "fp": "Q",
        "form": form,
        "filed": filed.isoformat(),
    }
    if start is not None:
        out["start"] = start.isoformat()
    return out


def synthetic_companyfacts(seed: int, years: range = range(2015, 2021)) -> dict[str, Any]:
    """Companyfacts-shaped JSON for a company whose fiscal year ends on 30 September.

    Each 10-Q (filed 40 days after quarter end) reports the 3-month and year-to-date income
    and cash-flow figures plus balance-sheet instants; each 10-K (filed 60 days after year
    end) reports the annual figures. The prior-year comparatives are repeated in every
    filing, as real filers do.
    """
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(1e9, 5e10))
    concepts: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("Revenues", "CostOfRevenue", "NetIncomeLoss", "OpCF", "Assets", "Equity")
    }
    shares: list[dict[str, Any]] = []
    quarter_vals: dict[tuple[str, date], float] = {}
    for fy in years:
        fy_start = date(fy - 1, 10, 1)
        q_ends = [date(fy - 1, 12, 31), date(fy, 3, 31), date(fy, 6, 30), date(fy, 9, 30)]
        for q, q_end in enumerate(q_ends):
            for c in ("Revenues", "CostOfRevenue", "NetIncomeLoss", "OpCF"):
                base = {"Revenues": 1.0, "CostOfRevenue": 0.6, "NetIncomeLoss": 0.1, "OpCF": 0.12}
                quarter_vals[(c, q_end)] = scale * base[c] * float(rng.uniform(0.8, 1.2))
            is_annual = q == 3
            filed = q_end + timedelta(days=60 if is_annual else 40)
            form = "10-K" if is_annual else "10-Q"
            q_start = date(fy - 1, 10, 1) if q == 0 else q_ends[q - 1] + timedelta(days=1)
            for c in ("Revenues", "CostOfRevenue", "NetIncomeLoss", "OpCF"):
                ytd = sum(quarter_vals[(c, e)] for e in q_ends[: q + 1])
                concepts[c].append(_fact(ytd, q_end, filed, form, start=fy_start))
                if c != "OpCF" and not is_annual:
                    concepts[c].append(
                        _fact(quarter_vals[(c, q_end)], q_end, filed, form, start=q_start)
                    )
                prev = [e.replace(year=e.year - 1) for e in q_ends[: q + 1]]
                if all((c, e) in quarter_vals for e in prev):
                    p_ytd = sum(quarter_vals[(c, e)] for e in prev)
                    concepts[c].append(
                        _fact(p_ytd, prev[-1], filed, form, start=fy_start.replace(year=fy - 2))
                    )
            assets = scale * 4 * (1.0 + 0.02 * (fy - 2015) + 0.005 * q)
            concepts["Assets"].append(_fact(assets, q_end, filed, form))
            concepts["Equity"].append(_fact(assets * 0.4, q_end, filed, form))
            shares.append(_fact(scale / 50.0, filed - timedelta(days=5), filed, form))
    tag = {"OpCF": "NetCashProvidedByUsedInOperatingActivities", "Equity": "StockholdersEquity"}
    us_gaap = {tag.get(c, c): {"units": {"USD": v}} for c, v in concepts.items()}
    return {
        "cik": seed,
        "facts": {
            "us-gaap": us_gaap,
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}},
        },
    }


def raw_for(symbols: list[str]) -> pl.DataFrame:
    return pl.concat(
        [facts_from_companyfacts(synthetic_companyfacts(i + 1), s) for i, s in enumerate(symbols)]
    )


@pytest.fixture(scope="module")
def table(small_panel: pl.DataFrame) -> FundamentalsTable:
    symbols = sorted(set(small_panel["symbol"].to_list()))
    return FundamentalsTable.from_raw(raw_for(symbols))


def _price_rows(symbol: str, days: list[date], close: float = 50.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": [symbol] * len(days),
            "date": days,
            "known_at": [datetime(d.year, d.month, d.day, 21, tzinfo=UTC) for d in days],
            "close": [close] * len(days),
        }
    )


# --------------------------------------------------------------------------- SEC client


def test_user_agent_reads_contact_from_env() -> None:
    with pytest.raises(SecError, match="SEC_USER_AGENT"):
        user_agent({})
    assert user_agent({"SEC_USER_AGENT": "me@example.org"}) == "quant-loop research me@example.org"
    full = {"SEC_USER_AGENT": "quant-loop research me@example.org"}
    assert user_agent(full) == "quant-loop research me@example.org"


def test_ticker_normalization_and_map() -> None:
    assert normalize_ticker("brk/b") == normalize_ticker("BRK.B") == "BRK-B"
    raw = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"},
        "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire"},
        "2": {"cik_str": 999, "ticker": "AAPL", "title": "duplicate listing"},
    }
    m = parse_ticker_map(raw)
    assert m["AAPL"] == 320193
    assert m["BRK-B"] == 1067983


def test_rate_limiter_spaces_requests() -> None:
    limiter = RateLimiter(per_second=50.0)
    t0 = time.monotonic()
    for _ in range(4):
        limiter.wait()
    assert time.monotonic() - t0 >= 3 / 50.0 - 1e-3


def _mock_sec(calls: list[httpx.Request], facts: dict[str, Any]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 42, "ticker": "ACME", "title": "A"}})
        if request.url.path.endswith("CIK0000000042.json"):
            return httpx.Response(200, json=facts)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_sec_client_sends_user_agent_and_caches(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    cfg = SecConfig(cache_dir=str(tmp_path / "sec"), max_requests_per_second=10.0)
    env = {"SEC_USER_AGENT": "me@example.org"}
    client = SecClient(cfg, client=_mock_sec(calls, synthetic_companyfacts(1)), env=env)
    raw, missing = client.raw_facts(["ACME", "NOPE"])
    assert missing == ["NOPE"]
    assert raw.height > 0
    assert set(raw["symbol"].unique()) == {"ACME"}
    assert all(r.headers["User-Agent"] == "quant-loop research me@example.org" for r in calls)
    assert (tmp_path / "sec" / "company_tickers.json").exists()
    assert (tmp_path / "sec" / "companyfacts" / "CIK0000000042.json").exists()
    # a fresh client reuses the cache: no request and no contact needed
    calls.clear()
    again = SecClient(cfg, client=_mock_sec(calls, {}), env={})
    raw2, _ = again.raw_facts(["ACME"])
    assert calls == []
    assert raw2.equals(raw)


def test_load_fundamentals_warns_on_missing(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    cfg = FundamentalsConfig(sec=SecConfig(cache_dir=str(tmp_path)), adjust_shares_for_splits=False)
    env = {"SEC_USER_AGENT": "me@example.org"}
    client = SecClient(cfg.sec, client=_mock_sec(calls, synthetic_companyfacts(3)), env=env)
    with pytest.warns(UserWarning, match="ZZZ"):
        t = load_fundamentals(cfg, ["ACME", "ZZZ"], client=client)
    assert t.symbols() == {"ACME"}
    assert t.missing == ("ZZZ",)


# --------------------------------------------------------------------------- parsing


def test_facts_dated_by_filing_and_forms_filtered() -> None:
    data = synthetic_companyfacts(1)
    data["facts"]["us-gaap"]["Assets"]["units"]["USD"].append(
        _fact(1.0, date(2016, 1, 1), date(2016, 2, 1), "S-1")
    )
    raw = facts_from_companyfacts(data, "X")
    assert "S-1" not in raw["form"].to_list()
    assert raw.schema == pl.Schema(RAW_SCHEMA)
    row = raw.row(0, named=True)
    assert row["known_at"] == filed_known_at(row["filed"])
    assert row["known_at"] == datetime.combine(row["filed"], datetime.min.time(), UTC) + timedelta(
        hours=23, minutes=59, seconds=59
    )


def test_multiclass_share_counts_are_summed() -> None:
    filed, end = date(2020, 2, 1), date(2020, 1, 25)
    data = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            _fact(100.0, end, filed, "10-Q", accn="A1"),
                            _fact(30.0, end, filed, "10-Q", accn="A1"),
                        ]
                    }
                }
            }
        }
    }
    raw = facts_from_companyfacts(data, "X")
    assert raw.height == 1
    assert raw["value"][0] == 130.0


# --------------------------------------------------------------------------- TTM


def test_ttm_annual_ytd_and_quarters() -> None:
    d = date
    # annual period wins when it is the latest
    assert ttm_from_durations({(d(2019, 10, 1), d(2020, 9, 30)): 100.0}) == (d(2020, 9, 30), 100.0)
    # fiscal year Oct-Sep: FY2020 + 6M FY2021 - 6M FY2020
    durs = {
        (d(2019, 10, 1), d(2020, 9, 30)): 100.0,
        (d(2020, 10, 1), d(2021, 3, 31)): 60.0,
        (d(2019, 10, 1), d(2020, 3, 31)): 45.0,
    }
    assert ttm_from_durations(durs) == (d(2021, 3, 31), 115.0)
    # four discrete calendar quarters (no annual figure available)
    q = {
        (d(2020, 4, 1), d(2020, 6, 30)): 1.0,
        (d(2020, 7, 1), d(2020, 9, 30)): 2.0,
        (d(2020, 10, 1), d(2020, 12, 31)): 3.0,
        (d(2021, 1, 1), d(2021, 3, 31)): 4.0,
    }
    assert ttm_from_durations(q) == (d(2021, 3, 31), 10.0)
    # not enough history: no TTM
    assert ttm_from_durations({(d(2021, 1, 1), d(2021, 3, 31)): 4.0}) is None


def test_ttm_matches_sum_of_last_four_quarters() -> None:
    raw = facts_from_companyfacts(synthetic_companyfacts(5), "X")
    pit = build_pit_table(raw)
    row = pit.filter(pl.col("net_income_ttm_end") == date(2019, 3, 31)).row(0, named=True)
    q = raw.filter(
        (pl.col("concept") == "net_income")
        & pl.col("start").is_not_null()
        & ((pl.col("end") - pl.col("start")).dt.total_days() < 100)
        & (pl.col("end") > date(2018, 3, 31))
        & (pl.col("end") <= date(2019, 3, 31))
    ).unique(["start", "end"])
    # the Q4 (Jul-Sep) quarter is only in the 10-K's annual figure: derive it
    fy = raw.filter(
        (pl.col("concept") == "net_income")
        & (pl.col("start") == date(2017, 10, 1))
        & (pl.col("end") == date(2018, 9, 30))
    )["value"][0]
    nine_m = raw.filter(
        (pl.col("concept") == "net_income")
        & (pl.col("start") == date(2017, 10, 1))
        & (pl.col("end") == date(2018, 6, 30))
    )["value"][0]
    expected = float(q["value"].sum()) + (fy - nine_m)
    assert row["net_income_ttm"] == pytest.approx(expected)


# --------------------------------------------------------------------------- leakage


def test_value_never_visible_before_filing_date() -> None:
    raw = facts_from_companyfacts(synthetic_companyfacts(2), "X")
    table = FundamentalsTable.from_raw(raw)
    # the 10-K for FY ending 2018-09-30 is filed on 2018-11-29
    filed = date(2018, 9, 30) + timedelta(days=60)
    days = [date(2018, 9, 30), date(2018, 10, 15), filed, filed + timedelta(days=1)]
    got = table.asof(_price_rows("X", days))
    ends = got["net_income_ttm"].to_list()
    known = got["fund_known_at"].to_list()
    fy_value = raw.filter(
        (pl.col("concept") == "net_income")
        & (pl.col("start") == date(2017, 10, 1))
        & (pl.col("end") == date(2018, 9, 30))
    )["value"][0]
    # at period end, two weeks later and on the filing day itself (close is before the
    # end-of-day known_at), the annual figure is not yet visible
    for i in range(3):
        assert ends[i] != pytest.approx(fy_value)
        assert known[i] < filed_known_at(filed)
    # the next trading day it is
    assert ends[3] == pytest.approx(fy_value)
    assert known[3] == filed_known_at(filed)


def test_features_use_only_known_data(table: FundamentalsTable, small_panel: pl.DataFrame) -> None:
    got = pl.concat(
        [small_panel.select("known_at", "date"), table.asof(small_panel)], how="horizontal"
    )
    seen = got.filter(pl.col("fund_known_at").is_not_null())
    assert seen.height > 0.5 * got.height
    assert (seen["fund_known_at"] <= seen["known_at"]).all()
    # every metric's fiscal period ended before the row (no period-end look-ahead either)
    assert (
        table.pit.filter(
            pl.col("net_income_ttm_end").dt.combine(pl.time(0)).dt.replace_time_zone("UTC")
            > pl.col("known_at")
        ).height
        == 0
    )


def _with_restatement(raw: pl.DataFrame, filed: date, factor: float) -> pl.DataFrame:
    """A 10-K/A filed on ``filed`` restating every net-income figure filed before it."""
    old = raw.filter((pl.col("concept") == "net_income") & (pl.col("filed") < filed))
    amended = old.unique(["start", "end"], keep="last").with_columns(
        (pl.col("value") * factor).alias("value"),
        pl.lit("10-K/A").alias("form"),
        pl.lit("AMEND-1").alias("accn"),
        pl.lit(filed).alias("filed"),
        pl.lit(filed_known_at(filed)).alias("known_at"),
    )
    return pl.concat([raw, amended])


def test_restatement_does_not_change_past_rows() -> None:
    raw = facts_from_companyfacts(synthetic_companyfacts(4), "X")
    amend = date(2019, 3, 3)
    before = build_pit_table(raw)
    after = build_pit_table(_with_restatement(raw, amend, 0.5))
    cut = filed_known_at(amend)
    old_rows = before.filter(pl.col("known_at") < cut)
    assert old_rows.height > 5
    assert after.filter(pl.col("known_at") < cut).equals(old_rows)
    # the amendment is its own event and takes effect only from its filing date
    restated = after.filter(pl.col("known_at") == cut).row(0, named=True)
    last_old = old_rows.row(-1, named=True)
    assert restated["net_income_ttm"] == pytest.approx(0.5 * last_old["net_income_ttm"])
    # features on dates before the amendment are identical, after it they change
    days = [amend - timedelta(days=10), amend, amend + timedelta(days=1)]
    f_before = fundamental_columns(_price_rows("X", days), FundamentalsTable(before))
    f_after = fundamental_columns(_price_rows("X", days), FundamentalsTable(after))
    assert f_before.head(2).equals(f_after.head(2))
    assert f_before["earnings_yield"][2] != pytest.approx(f_after["earnings_yield"][2])


def test_first_filed_value_is_what_was_known() -> None:
    """A comparative restated in a later 10-Q replaces the original only from then on."""
    end = date(2019, 12, 31)
    rows = [
        ("assets", None, end, 100.0, date(2020, 2, 10)),
        ("assets", None, end, 90.0, date(2021, 2, 10)),  # restated comparative a year later
    ]
    raw = pl.DataFrame(
        [
            {"symbol": "X", "concept": c, "priority": 0, "start": s, "end": e, "value": v,
             "accn": f.isoformat(), "form": "10-Q", "filed": f, "known_at": filed_known_at(f)}
            for c, s, e, v, f in rows
        ],
        schema=RAW_SCHEMA,
    )  # fmt: skip
    t = FundamentalsTable(build_pit_table(raw), max_staleness_days=730)
    got = t.asof(_price_rows("X", [date(2020, 2, 11), date(2021, 2, 9), date(2021, 2, 11)]))
    assert got["assets"].to_list() == [100.0, 100.0, 90.0]


def test_future_filings_do_not_change_past_features(
    small_panel: pl.DataFrame, table: FundamentalsTable
) -> None:
    """Adding (or scrambling) filings after a cutoff never changes features up to it."""
    symbols = sorted(set(small_panel["symbol"].to_list()))
    raw = raw_for(symbols)
    rng = np.random.default_rng(0)
    for cutoff in (date(2018, 6, 29), date(2019, 3, 15)):
        cut = filed_known_at(cutoff)
        future = raw.filter(pl.col("known_at") > cut)
        noisy = future.with_columns(
            pl.col("value") * pl.Series(np.exp(rng.normal(0.0, 1.0, future.height)))
        )
        mutated = FundamentalsTable.from_raw(
            pl.concat([raw.filter(pl.col("known_at") <= cut), noisy])
        )
        a = fundamental_columns(small_panel, table).filter(pl.col("date") <= cutoff)
        b = fundamental_columns(small_panel, mutated).filter(pl.col("date") <= cutoff)
        assert a.equals(b)
        later = fundamental_columns(small_panel, table).filter(pl.col("date") > cutoff)
        later_b = fundamental_columns(small_panel, mutated).filter(pl.col("date") > cutoff)
        assert not later.equals(later_b)


@pytest.mark.parametrize("name", FUNDAMENTAL_FEATURE_NAMES)
def test_fundamental_features_pass_core_canary(
    name: str, small_panel: pl.DataFrame, table: FundamentalsTable
) -> None:
    plugin = FundamentalFeature(name, table)
    assert isinstance(plugin, FeaturePlugin)
    for seed in (0, 1, 2):
        res = future_perturbation_canary(plugin, small_panel, n_cutoffs=5, seed=seed)
        assert res.passed, res.failures


def test_staleness_and_splits() -> None:
    raw = facts_from_companyfacts(synthetic_companyfacts(6, years=range(2015, 2018)), "X")
    splits = pl.DataFrame(
        {"symbol": ["X"], "date": [date(2017, 6, 1)], "ratio": [4.0]},
        schema={"symbol": pl.String(), "date": pl.Date(), "ratio": pl.Float64()},
    )
    t = FundamentalsTable.from_raw(raw, splits=splits, max_staleness_days=270)
    got = t.asof(_price_rows("X", [date(2017, 3, 1), date(2017, 7, 1), date(2019, 6, 1)]))
    # shares reported before the split are scaled to the post-split (Yahoo-adjusted) basis
    assert got["split_factor"].to_list()[:2] == [4.0, 4.0]
    # 2019: the last filing is for FY2017; everything is stale and dropped
    assert got.row(2, named=True)["net_income_ttm"] is None
    assert got.row(2, named=True)["assets"] is None


# --------------------------------------------------------------------------- integration


def test_features_registered_and_described(
    table: FundamentalsTable, small_panel: pl.DataFrame
) -> None:
    plugins = fundamental_features(table)
    assert [p.name for p in plugins] == list(FUNDAMENTAL_FEATURE_NAMES)
    out = run_plugin(plugins[0], small_panel)
    assert out.columns == ["symbol", "date", "earnings_yield"]
    for name in FUNDAMENTAL_FEATURE_NAMES:
        assert not describe_feature(name).startswith("signal '"), name
        assert not describe_feature(f"cand__{name}").startswith("signal '"), name


def test_validator_accepts_fundamental_inputs() -> None:
    code = (
        "import polars as pl\n\n\nclass Cheap:\n    name = 'cheap'\n"
        "    required_columns = ('close', 'earnings_yield')\n    max_lookback_days = 1\n\n"
        "    def compute(self, df: pl.DataFrame) -> pl.DataFrame:\n"
        "        return df.select('symbol', 'date', pl.col('earnings_yield').alias(self.name))\n"
    )
    assert validate_source(code).ok
    assert not validate_source(code.replace("earnings_yield", "future_eps")).ok


def test_scramble_after_keeps_past_and_nulls() -> None:
    df = pl.DataFrame(
        {"symbol": ["A"] * 4, "date": [date(2020, 1, d) for d in (1, 2, 3, 4)],
         "x": [1.0, None, 3.0, None]}
    )  # fmt: skip
    out = scramble_after(df, date(2020, 1, 2), seed=0)
    assert out.head(2).equals(df.head(2))
    assert out["x"][2] != 3.0
    assert out["x"][3] is None


@pytest.mark.slow
def test_baselines_with_fundamentals(tmp_path: Path, medium_panel: pl.DataFrame) -> None:
    symbols = sorted(set(medium_panel["symbol"].to_list()))
    t = FundamentalsTable.from_raw(raw_for(symbols))
    reg = ModelRegistry(tmp_path / "reg")
    res = run_baselines(small_configs(), reg, medium_panel, model_kinds=("ridge",), fundamentals=t)
    assert list(res) == ["baseline_ridge_fund"]
    assert set(FUNDAMENTAL_FEATURE_NAMES) <= set(res["baseline_ridge_fund"].feature_names)
    champ = reg.champion()
    assert champ is not None

    from quant_loop.production.inference import (
        ShadowInference,
        ShadowInferenceError,
        compute_model_features,
    )

    with pytest.raises(ShadowInferenceError, match="fundamentals"):
        compute_model_features(medium_panel, champ)
    fc = ShadowInference(reg, tmp_path / "fc", fundamentals=lambda _s: t).forecast(
        medium_panel, write=False
    )
    assert fc.height > 0


def test_loop_offers_fundamental_columns(tmp_path: Path, small_panel: pl.DataFrame) -> None:
    from quant_loop.agent.config import AgentConfig, LoopConfig, PathsConfig
    from quant_loop.agent.loop import ResearchLoop
    from quant_loop.agent.memory import ExperimentMemory
    from quant_loop.agent.proposer import Proposal, ProposalContext
    from quant_loop.agent.runner import UnsafeLocalRunner

    good = (
        "import polars as pl\n\n\nclass Cheap:\n    name = 'cheap'\n"
        "    required_columns = ('earnings_yield',)\n    max_lookback_days = 1\n\n"
        "    def compute(self, df: pl.DataFrame) -> pl.DataFrame:\n"
        "        return df.select('symbol', 'date', pl.col('earnings_yield').alias(self.name))\n"
    )
    leaky = good.replace("'cheap'", "'next_ey'").replace(
        "pl.col('earnings_yield')", "pl.col('earnings_yield').last().over('symbol')"
    )
    seen: list[ProposalContext] = []

    class Two:
        def __init__(self) -> None:
            self.queue = [Proposal("cheap", "value", good), Proposal("next_ey", "leak", leaky)]

        def propose(self, ctx: ProposalContext) -> Proposal:
            seen.append(ctx)
            return self.queue.pop(0)

    symbols = sorted(set(small_panel["symbol"].to_list()))
    t = FundamentalsTable.from_raw(raw_for(symbols))
    agent_cfg = AgentConfig(
        paths=PathsConfig(candidates_dir="workspace/candidates", memory_db="mem.sqlite"),
        loop=LoopConfig(max_iterations=2, stop_after_consecutive_failures=10),
    )
    lp = ResearchLoop(
        small_configs(),
        agent_cfg,
        ModelRegistry(tmp_path / "reg"),
        ExperimentMemory(tmp_path / "mem.sqlite"),
        UnsafeLocalRunner(timeout_s=120, i_understand_this_is_not_a_sandbox=True),
        Two(),
        small_panel,
        workspace_root=tmp_path,
        fundamentals=t,
    )
    first, second = lp.run(2)
    assert "earnings_yield" in seen[0].available_columns
    assert first.stage == "gate", first.reasons
    assert second.status == "rejected"
    assert second.stage == "canary"


def test_json_roundtrip_of_cached_facts(tmp_path: Path) -> None:
    """The cache stores the SEC JSON verbatim, so parsing a cached copy gives the same facts."""
    data = synthetic_companyfacts(9)
    p = tmp_path / "f.json"
    p.write_text(json.dumps(data))
    a = facts_from_companyfacts(json.loads(p.read_text()), "X")
    assert a.equals(facts_from_companyfacts(data, "X"))


def test_delisted_symbols_get_no_fundamentals() -> None:
    from quant_loop.fundamentals.loader import fundamentals_symbols

    panel = pl.DataFrame(
        {"symbol": ["A", "A", "B", "B"], "is_delisted": [False, False, False, True]}
    )
    assert fundamentals_symbols(panel) == ["A"]
