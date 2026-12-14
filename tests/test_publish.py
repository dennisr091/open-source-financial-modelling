from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import httpx
import polars as pl
import pytest

from quant_loop.production import publish as pub
from quant_loop.production.publish import (
    PublishError,
    SurTarget,
    build_payload,
    latest_ranking,
    publish,
)

METRICS = {"mean_oos_ic": 0.021, "net_sharpe": 0.8, "max_drawdown": 0.12, "daily_turnover": 0.2}


def _forecasts() -> pl.DataFrame:
    rows = []
    for d, shift in ((date(2026, 12, 10), 0.0), (date(2026, 12, 11), 1.0)):
        for i, sym in enumerate(["AAPL", "MSFT", "NVDA", "XOM"]):
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "prediction": (i - shift) * 0.1,
                    "bucket": "long" if i == 3 else "short" if i == 0 else "flat",
                    "model": "baseline_ridge",
                }
            )
    return pl.DataFrame(rows)


def test_latest_ranking_takes_last_date_best_first() -> None:
    r = latest_ranking(_forecasts(), "baseline_ridge")
    assert r["date"].unique().to_list() == [date(2026, 12, 11)]
    assert r["symbol"].to_list() == ["XOM", "NVDA", "MSFT", "AAPL"]


def test_latest_ranking_errors() -> None:
    with pytest.raises(PublishError, match="quant-loop shadow"):
        latest_ranking(pl.DataFrame())
    with pytest.raises(PublishError, match="other"):
        latest_ranking(_forecasts(), "other")


def test_build_payload_shape() -> None:
    at = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
    p = build_payload(
        latest_ranking(_forecasts()), "baseline_ridge", METRICS, source="yfinance", generated_at=at
    )
    assert p["version"] == 1
    assert p["asof"] == "2026-12-11"
    assert p["universe"] == 4
    assert p["generated_at"] == "2026-12-12T09:00:00+00:00"
    assert p["health"] == {"ic": 0.021, "net_sharpe": 0.8, "max_drawdown": 0.12, "turnover": 0.2}
    assert [i["rank"] for i in p["items"]] == [1, 2, 3, 4]
    assert p["items"][0] == {
        "symbol": "XOM",
        "rank": 1,
        "score": pytest.approx(0.2),
        "bucket": "long",
    }
    json.dumps(p, allow_nan=False)


def test_build_payload_drops_non_finite_and_missing_metrics() -> None:
    r = latest_ranking(_forecasts()).with_columns(
        pl.when(pl.col("symbol") == "MSFT").then(float("nan")).otherwise(pl.col("prediction"))
        .alias("prediction")
    )  # fmt: skip
    p = build_payload(r, "m", {"net_sharpe": float("inf")}, source="yfinance")
    assert "MSFT" not in [i["symbol"] for i in p["items"]]
    assert p["health"]["net_sharpe"] is None
    assert p["health"]["ic"] is None
    json.dumps(p, allow_nan=False)


def test_target_from_env() -> None:
    with pytest.raises(PublishError, match="SUR_URL"):
        SurTarget.from_env({})
    with pytest.raises(PublishError, match="https"):
        SurTarget.from_env({"SUR_URL": "http://sur.example", "SUR_SIGNALS_TOKEN": "t"})
    with pytest.raises(PublishError, match="both"):
        SurTarget.from_env(
            {
                "SUR_URL": "https://sur.example",
                "SUR_SIGNALS_TOKEN": "t",
                "SUR_ACCESS_CLIENT_ID": "x",
            }
        )
    t = SurTarget.from_env(
        {
            "SUR_URL": "https://sur.example/",
            "SUR_SIGNALS_TOKEN": "tok",
            "SUR_ACCESS_CLIENT_ID": "id",
            "SUR_ACCESS_CLIENT_SECRET": "sec",
        }
    )
    assert t.url == "https://sur.example"
    h = t.headers()
    assert h["authorization"] == "Bearer tok"
    assert h["cf-access-client-id"] == "id"
    assert h["cf-access-client-secret"] == "sec"
    assert "cf-access-client-id" not in SurTarget("https://s", "tok").headers()


def _fake_post(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake(url: str, **kw: Any) -> httpx.Response:
        calls.append({"url": url, **kw})
        return response

    monkeypatch.setattr(pub.httpx, "post", fake)
    return calls


def test_publish_posts_to_sur(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_post(monkeypatch, httpx.Response(200, json={"ok": True, "stored": 4}))
    payload = build_payload(latest_ranking(_forecasts()), "m", METRICS, source="yfinance")
    assert publish(payload, SurTarget("https://sur.example", "tok")) == {"ok": True, "stored": 4}
    assert calls[0]["url"] == "https://sur.example/api/signals/publish"
    assert calls[0]["headers"]["authorization"] == "Bearer tok"
    assert calls[0]["json"]["asof"] == "2026-12-11"


def test_publish_reports_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    target = SurTarget("https://sur.example", "tok")
    _fake_post(monkeypatch, httpx.Response(401, json={"error": "Token no válido"}))
    with pytest.raises(PublishError, match="401: Token no válido"):
        publish({}, target)
    _fake_post(
        monkeypatch,
        httpx.Response(302, headers={"location": "https://team.cloudflareaccess.com/login"}),
    )
    with pytest.raises(PublishError, match="Cloudflare Access"):
        publish({}, target)
