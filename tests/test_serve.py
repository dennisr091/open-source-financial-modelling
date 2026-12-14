"""`quant-loop serve`: answer model runs queued in Sur (HTTP mocked)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest

from quant_loop.baselines.models import lightgbm_available, make_lightgbm
from quant_loop.core.backtest import FoldPreprocessor
from quant_loop.pipeline import FittedModel, run_baselines
from quant_loop.production import serve as srv
from quant_loop.production.inference import ShadowInference
from quant_loop.production.publish import SurTarget
from quant_loop.production.serve import (
    MAX_BODY_BYTES,
    ModelRunner,
    ModelRunServer,
    PendingRun,
    RunError,
    SurClient,
    driver_contributions,
    encode_body,
    failed_body,
)
from quant_loop.registry.store import ModelRegistry
from tests.test_registry import small_configs

TARGET = SurTarget("https://sur.example", "tok", "id", "sec")
RUN_ID = "4f1c2b8e-0000-4000-8000-000000000001"
RESULT_KEYS = {
    "symbol", "asof", "model", "source", "score", "rank", "universe_size", "percentile",
    "bucket", "drivers", "health",
}  # fmt: skip


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory, medium_panel: pl.DataFrame) -> ModelRegistry:
    reg = ModelRegistry(tmp_path_factory.mktemp("serve") / "reg")
    research = medium_panel.filter(pl.col("date") <= date(2019, 12, 31))
    run_baselines(small_configs(), reg, panel=research, model_kinds=("ridge",))
    return reg


def _no_fetch(symbols: list[str], start: date, end: date) -> pl.DataFrame:
    raise AssertionError(f"unexpected Yahoo fetch for {symbols}")


def _runner(
    registry: ModelRegistry,
    panel: pl.DataFrame,
    tmp_path: Path,
    fetch: srv.BarFetcher = _no_fetch,
) -> ModelRunner:
    inference = ShadowInference(registry, tmp_path / "fc")
    return ModelRunner(registry, inference, lambda: panel, fetch, source="yahoo")


class FakeSur:
    """Stands in for httpx.get/post; records every call."""

    def __init__(self, runs: list[dict[str, Any]] | None = None) -> None:
        self.runs = runs or []
        self.gets: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []
        self.get_error: Exception | None = None
        self.post_error: Exception | None = None
        self.post_status = 200

    def get(self, url: str, **kw: Any) -> httpx.Response:
        self.gets.append({"url": url, **kw})
        if self.get_error:
            raise self.get_error
        runs, self.runs = self.runs, []
        return httpx.Response(200, json={"runs": runs})

    def post(self, url: str, **kw: Any) -> httpx.Response:
        if self.post_error:
            raise self.post_error
        self.posts.append({"url": url, **kw, "body": json.loads(kw["content"])})
        return httpx.Response(self.post_status, json={"ok": self.post_status == 200})


@pytest.fixture
def sur(monkeypatch: pytest.MonkeyPatch) -> FakeSur:
    fake = FakeSur()
    monkeypatch.setattr(srv.httpx, "get", fake.get)
    monkeypatch.setattr(srv.httpx, "post", fake.post)
    return fake


def _server(runner: Any, logs: list[str] | None = None) -> ModelRunServer:
    out = logs if logs is not None else []
    return ModelRunServer(SurClient(TARGET), runner, interval=60, log=out.append)


class StubRunner:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def run(self, symbol: str, kind: str) -> dict[str, Any]:
        self.calls.append((symbol, kind))
        if self.error:
            raise self.error
        return {"symbol": symbol, "rank": 1, "universe_size": 2, "bucket": "long", "score": 0.1}


# --------------------------------------------------------------------------- claiming


def test_pending_claims_runs_with_machine_auth(sur: FakeSur) -> None:
    sur.runs = [
        {"id": RUN_ID, "symbol": " aapl ", "model": "champion", "requested_at": "x"},
        {"id": "../../etc", "symbol": "MSFT", "model": "champion"},
        "garbage",
        {"symbol": "NVDA", "model": "baseline"},
    ]
    runs = SurClient(TARGET).pending()
    assert runs == [PendingRun(RUN_ID, "AAPL", "champion")]
    call = sur.gets[0]
    assert call["url"] == "https://sur.example/api/model-runs/pending"
    assert call["headers"]["authorization"] == "Bearer tok"
    assert call["headers"]["cf-access-client-id"] == "id"
    assert call["headers"]["cf-access-client-secret"] == "sec"


def test_pending_reports_access_block(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(url: str, **kw: Any) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://t.cloudflareaccess.com/x"})

    monkeypatch.setattr(srv.httpx, "get", blocked)
    with pytest.raises(srv.SurUnavailable, match="Cloudflare Access"):
        SurClient(TARGET).pending()


# --------------------------------------------------------------------------- success


@pytest.mark.parametrize("kind", ["champion", "baseline"])
def test_success_payload_shape(
    kind: str, sur: FakeSur, registry: ModelRegistry, medium_panel: pl.DataFrame, tmp_path: Path
) -> None:
    symbol = medium_panel.filter(pl.col("date") == pl.col("date").max())["symbol"][0]
    sur.runs = [{"id": RUN_ID, "symbol": symbol, "model": kind, "requested_at": "x"}]
    assert _server(_runner(registry, medium_panel, tmp_path)).cycle()

    post = sur.posts[0]
    assert post["url"] == f"https://sur.example/api/model-runs/{RUN_ID}/result"
    assert post["headers"]["authorization"] == "Bearer tok"
    assert len(post["content"]) <= MAX_BODY_BYTES
    body = post["body"]
    assert body["version"] == 1
    assert body["status"] == "done"
    assert "error" not in body
    res = body["result"]
    assert set(res) == RESULT_KEYS
    assert res["symbol"] == symbol
    assert res["asof"] == str(medium_panel["date"].max())
    assert res["model"] == "baseline_ridge"
    assert res["source"] == "yahoo"
    assert 1 <= res["rank"] <= res["universe_size"] <= medium_panel["symbol"].n_unique()
    assert 0 <= res["percentile"] <= 100
    assert res["bucket"] in {"long", "short", "flat"}
    assert set(res["health"]) == {"ic", "net_sharpe", "max_drawdown", "turnover"}
    assert res["health"]["net_sharpe"] is not None
    drivers = res["drivers"]
    assert 0 < len(drivers) <= 8
    assert all(set(d) == {"name", "value", "contribution"} for d in drivers)
    mags = [abs(d["contribution"]) for d in drivers]
    assert mags == sorted(mags, reverse=True)
    # Ridge: contributions add up to the score minus the intercept.
    fitted = FittedModel.load(Path(registry.root) / "models" / f"{registry.champion().run_id}.pkl")  # type: ignore[union-attr]
    if len(fitted.feature_names) <= 8:
        intercept = float(fitted.model.intercept_)  # type: ignore[attr-defined]
        assert sum(d["contribution"] for d in drivers) + intercept == pytest.approx(res["score"])


def test_best_symbol_gets_rank_one_and_percentile_100(
    registry: ModelRegistry, medium_panel: pl.DataFrame, tmp_path: Path
) -> None:
    runner = _runner(registry, medium_panel, tmp_path)
    champ, fitted = runner.inference.champion()
    day = medium_panel["date"].max()
    scored = runner.inference.score_day(medium_panel, champ, fitted, day)  # type: ignore[arg-type]
    best = scored.sort("prediction", descending=True)["symbol"][0]
    res = runner.run(best, "champion")
    assert (res["rank"], res["percentile"]) == (1, 100.0)
    assert res["universe_size"] == scored.height


# --------------------------------------------------------------------------- failures


def test_failure_posts_short_message_and_keeps_going(sur: FakeSur) -> None:
    boom = RuntimeError("disk exploded\nTraceback (most recent call last):\n  File x")
    sur.runs = [
        {"id": RUN_ID, "symbol": "AAPL", "model": "champion"},
        {"id": RUN_ID.replace("1", "2"), "symbol": "MSFT", "model": "baseline"},
    ]
    runner = StubRunner(boom)
    assert _server(runner).cycle()
    assert runner.calls == [("AAPL", "champion"), ("MSFT", "baseline")]
    assert len(sur.posts) == 2
    for p in sur.posts:
        assert p["body"] == {
            "version": 1,
            "status": "failed",
            "error": "RuntimeError: disk exploded",
        }
        assert "Traceback" not in p["content"].decode()


def test_invalid_requests_fail_cleanly(
    sur: FakeSur, registry: ModelRegistry, medium_panel: pl.DataFrame, tmp_path: Path
) -> None:
    sur.runs = [
        {"id": RUN_ID, "symbol": "NOT A TICKER", "model": "champion"},
        {"id": RUN_ID.replace("1", "3"), "symbol": "SYN0001", "model": "oracle"},
    ]
    assert _server(_runner(registry, medium_panel, tmp_path)).cycle()
    errors = [p["body"]["error"] for p in sur.posts]
    assert "is not a US ticker" in errors[0]
    assert "unknown model" in errors[1]
    assert all(len(e) <= 200 for e in errors)


def test_unreachable_sur_never_crashes_and_backs_off(sur: FakeSur) -> None:
    logs: list[str] = []
    server = _server(StubRunner(), logs)
    sur.get_error = httpx.ConnectError("no route to host")
    assert server.cycle() is False
    assert [server.next_delay(False) for _ in range(6)] == [120, 240, 480, 900, 900, 900]
    assert server.next_delay(True) == 60
    assert any("Sur unavailable" in line for line in logs)


def test_result_kept_when_post_fails_and_retried(sur: FakeSur) -> None:
    sur.runs = [{"id": RUN_ID, "symbol": "AAPL", "model": "champion"}]
    runner = StubRunner()
    server = _server(runner)
    sur.post_error = httpx.ReadTimeout("slow")
    assert server.cycle() is False
    assert RUN_ID in server.unsent
    assert sur.posts == []
    sur.post_error = None
    assert server.cycle() is True
    assert server.unsent == {}
    assert sur.posts[0]["body"]["status"] == "done"
    assert runner.calls == [("AAPL", "champion")]  # not recomputed


def test_rejected_done_result_becomes_failed(sur: FakeSur) -> None:
    sur.runs = [{"id": RUN_ID, "symbol": "AAPL", "model": "champion"}]
    sur.post_status = 400
    assert _server(StubRunner()).cycle()
    assert [p["body"]["status"] for p in sur.posts] == ["done", "failed"]
    assert "Sur rejected the result" in sur.posts[1]["body"]["error"]


def test_gone_run_is_dropped(sur: FakeSur) -> None:
    sur.runs = [{"id": RUN_ID, "symbol": "AAPL", "model": "champion"}]
    sur.post_status = 409
    server = _server(StubRunner())
    assert server.cycle()
    assert len(sur.posts) == 1
    assert server.unsent == {}


# --------------------------------------------------------------------------- outside the universe


def test_ticker_outside_universe_is_fetched_and_ranked(
    sur: FakeSur, registry: ModelRegistry, medium_panel: pl.DataFrame, tmp_path: Path
) -> None:
    last = medium_panel["date"].max()
    alive = medium_panel.filter(pl.col("date") == last)["symbol"].to_list()
    outsider = alive[0]
    universe = medium_panel.filter(pl.col("symbol") != outsider)
    fetched: list[tuple[list[str], date, date]] = []

    def fetch(symbols: list[str], start: date, end: date) -> pl.DataFrame:
        fetched.append((symbols, start, end))
        bars = medium_panel.filter(pl.col("symbol") == outsider).with_columns(
            pl.lit("ZZZZ").alias("symbol")
        )
        return bars.filter((pl.col("date") >= start) & (pl.col("date") < end))

    runner = _runner(registry, universe, tmp_path, fetch)
    sur.runs = [{"id": RUN_ID, "symbol": "zzzz", "model": "champion"}]
    assert _server(runner).cycle()
    res = sur.posts[0]["body"]["result"]
    assert fetched[0][0] == ["ZZZZ"]
    assert fetched[0][2] > last
    assert res["symbol"] == "ZZZZ"
    assert res["asof"] == str(last)
    in_universe = runner.inference.score_day(
        universe,
        *runner.inference.champion(),
        last,  # type: ignore[arg-type]
    ).height
    assert res["universe_size"] == in_universe + 1
    assert runner.panel()["symbol"].n_unique() == universe["symbol"].n_unique()  # not added


def test_unknown_ticker_fails(
    sur: FakeSur, registry: ModelRegistry, medium_panel: pl.DataFrame, tmp_path: Path
) -> None:
    def fetch(symbols: list[str], start: date, end: date) -> pl.DataFrame:
        raise ValueError(f"Yahoo Finance returned no data for configured symbols: {symbols}")

    sur.runs = [{"id": RUN_ID, "symbol": "QQQQQ", "model": "baseline"}]
    assert _server(_runner(registry, medium_panel, tmp_path, fetch)).cycle()
    assert sur.posts[0]["body"] == {
        "version": 1,
        "status": "failed",
        "error": "Yahoo Finance has no daily bars for QQQQQ",
    }


# --------------------------------------------------------------------------- payload size


def _result(model: str = "baseline_ridge", n_drivers: int = 8) -> dict[str, Any]:
    return {
        "symbol": "AAPL",
        "model": model,
        "drivers": [
            {"name": f"feature_{i}_" + "x" * 5000, "value": 1.0, "contribution": 1.0 / (i + 1)}
            for i in range(n_drivers)
        ],
    }


def test_payload_cap_trims_drivers_then_fails() -> None:
    body = {"version": 1, "status": "done", "result": _result()}
    data = encode_body(body)
    assert len(data) <= MAX_BODY_BYTES
    kept = json.loads(data)["result"]["drivers"]
    assert 0 < len(kept) < 8
    assert [d["name"][:9] for d in kept] == [f"feature_{i}" for i in range(len(kept))]
    with pytest.raises(RunError, match="32 KB"):
        encode_body({"version": 1, "status": "done", "result": _result("m" * 40_000, 0)})
    assert len(encode_body(failed_body("e" * 5000))) < 400


def test_oversized_result_is_reported_as_failed(sur: FakeSur) -> None:
    class Huge(StubRunner):
        def run(self, symbol: str, kind: str) -> dict[str, Any]:
            return {**super().run(symbol, kind), "model": "m" * 40_000}

    sur.runs = [{"id": RUN_ID, "symbol": "AAPL", "model": "champion"}]
    assert _server(Huge()).cycle()
    assert sur.posts[0]["body"]["status"] == "failed"
    assert "32 KB" in sur.posts[0]["body"]["error"]


# --------------------------------------------------------------------------- drivers


@pytest.mark.skipif(not lightgbm_available(), reason="LightGBM native library not loadable")
def test_lightgbm_drivers_are_shap_contributions() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 10))
    y = X[:, 0] - 0.5 * X[:, 3] + rng.normal(scale=0.1, size=600)
    prep = FoldPreprocessor().fit(X)
    model = make_lightgbm({"min_child_samples": 20, "n_estimators": 50})
    model.fit(prep.transform(X), y)
    names = [f"f{i}" for i in range(10)]
    fitted = FittedModel(names, prep, model, "lightgbm")
    row = dict(zip(names, X[0].tolist(), strict=True))
    drivers = driver_contributions(fitted, row)
    assert len(drivers) == 8
    full = driver_contributions(fitted, row, limit=10)
    pred = float(model.predict(prep.transform(X[:1]))[0])
    base = float(model.booster_.predict(prep.transform(X[:1]), pred_contrib=True)[0, -1])  # type: ignore[attr-defined]
    assert sum(d["contribution"] for d in full) + base == pytest.approx(pred, abs=1e-9)
    assert drivers[0]["name"] in {"f0", "f3"}
