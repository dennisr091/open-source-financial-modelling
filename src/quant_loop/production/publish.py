"""Publish the latest shadow ranking to Sur (a personal stock watcher on Cloudflare Workers).

Only the ranking and the champion's out-of-sample health leave the machine: symbols, scores,
buckets and four metrics. No orders, no prices, no model internals. Sur stores the payload and
shows it in its Ideas tab; its own code writes the plain-language text (in Spanish).

Environment:
    SUR_URL                   base URL, e.g. https://sur.example.workers.dev
    SUR_SIGNALS_TOKEN         shared secret; Sur keeps the same value as its SIGNALS_TOKEN secret
    SUR_ACCESS_CLIENT_ID      optional Cloudflare Access service-token id
    SUR_ACCESS_CLIENT_SECRET  optional Cloudflare Access service-token secret
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import polars as pl

PAYLOAD_VERSION = 1
MAX_ITEMS = 500
ENDPOINT = "/api/signals/publish"
HEALTH_KEYS = {
    "ic": "mean_oos_ic",
    "net_sharpe": "net_sharpe",
    "max_drawdown": "max_drawdown",
    "turnover": "daily_turnover",
}


class PublishError(RuntimeError):
    pass


@dataclass(frozen=True)
class SurTarget:
    url: str
    token: str
    access_id: str | None = None
    access_secret: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SurTarget:
        env = os.environ if env is None else env
        url = env.get("SUR_URL", "").strip().rstrip("/")
        token = env.get("SUR_SIGNALS_TOKEN", "").strip()
        if not url or not token:
            raise PublishError("set SUR_URL and SUR_SIGNALS_TOKEN to publish to Sur")
        if not url.startswith("https://") and not url.startswith("http://127.0.0.1"):
            raise PublishError("SUR_URL must use https (or http://127.0.0.1 for local tests)")
        access_id = env.get("SUR_ACCESS_CLIENT_ID", "").strip() or None
        access_secret = env.get("SUR_ACCESS_CLIENT_SECRET", "").strip() or None
        if (access_id is None) != (access_secret is None):
            raise PublishError(
                "set both SUR_ACCESS_CLIENT_ID and SUR_ACCESS_CLIENT_SECRET, or neither"
            )
        return cls(url, token, access_id, access_secret)

    def headers(self) -> dict[str, str]:
        h = {"authorization": f"Bearer {self.token}", "content-type": "application/json"}
        if self.access_id and self.access_secret:
            h["cf-access-client-id"] = self.access_id
            h["cf-access-client-secret"] = self.access_secret
        return h


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def latest_ranking(forecasts: pl.DataFrame, model: str | None = None) -> pl.DataFrame:
    """The champion's forecasts for its most recent date, best first."""
    if forecasts.height == 0:
        raise PublishError("no shadow forecasts yet: run `quant-loop shadow` first")
    df = forecasts.filter(pl.col("model") == model) if model else forecasts
    if df.height == 0:
        raise PublishError(f"no shadow forecasts from model {model!r}")
    last = df["date"].max()
    day = df.filter(pl.col("date") == last).unique(subset="symbol", keep="last")
    return day.sort("prediction", descending=True)


def build_payload(
    ranking: pl.DataFrame,
    model: str,
    metrics: Mapping[str, Any],
    *,
    source: str,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """The JSON body Sur accepts (see Sur's ``src/lib/signals.ts``)."""
    if ranking.height == 0:
        raise PublishError("the ranking is empty")
    if ranking.height > MAX_ITEMS:
        raise PublishError(f"too many symbols ({ranking.height}); Sur accepts up to {MAX_ITEMS}")
    items = []
    for i, row in enumerate(ranking.iter_rows(named=True), start=1):
        score = _finite(row.get("prediction"))
        if score is None:
            continue
        items.append(
            {
                "symbol": str(row["symbol"]).strip().upper(),
                "rank": i,
                "score": score,
                "bucket": str(row.get("bucket") or "flat"),
            }
        )
    health = {k: _finite(metrics.get(v)) for k, v in HEALTH_KEYS.items()}
    return {
        "version": PAYLOAD_VERSION,
        "asof": str(ranking["date"].max()),
        "model": model,
        "source": source,
        "generated_at": (generated_at or datetime.now(UTC)).isoformat(timespec="seconds"),
        "universe": len(items),
        "health": health,
        "items": items,
    }


def publish(
    payload: Mapping[str, Any], target: SurTarget, *, timeout: float = 20.0
) -> dict[str, Any]:
    """POST the payload to Sur; returns Sur's JSON answer."""
    try:
        r = httpx.post(
            target.url + ENDPOINT, json=dict(payload), headers=target.headers(), timeout=timeout
        )
    except httpx.HTTPError as exc:
        raise PublishError(f"could not reach Sur: {exc}") from exc
    if (
        r.status_code in (302, 401, 403)
        and "cloudflareaccess" in r.headers.get("location", "") + r.text[:2000]
    ):
        raise PublishError(
            "Cloudflare Access blocked the request: set SUR_ACCESS_CLIENT_ID and "
            "SUR_ACCESS_CLIENT_SECRET to a service token allowed by Sur's Access policy"
        )
    if r.status_code != 200:
        try:
            detail = r.json().get("error", r.text[:200])
        except ValueError:
            detail = r.text[:200]
        raise PublishError(f"Sur answered {r.status_code}: {detail}")
    answer: dict[str, Any] = r.json()
    return answer
