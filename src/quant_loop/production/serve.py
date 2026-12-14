"""Answer on-demand model runs requested from Sur (``quant-loop serve``).

The owner taps "Correr modelo" on a stock in Sur; Sur queues a run. This module polls Sur
for queued runs, scores that one ticker against today's universe with the registry champion
(or the frozen baseline) and posts the result back.

What leaves the machine per run: the symbol, the date scored, the model's registry name, its
score, rank, universe size, percentile and bucket, up to eight named feature contributions
("drivers") and the model's out-of-sample health. No orders, no prices, no other model
internals. It ranks one stock against the universe today; it is not a price target or advice.

Uses the same environment and auth headers as ``quant-loop publish`` (see ``publish.py``).
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from quant_loop.pipeline import FittedModel
from quant_loop.production.inference import ShadowInference, ShadowInferenceError
from quant_loop.production.publish import HEALTH_KEYS, PAYLOAD_VERSION, SurTarget, _finite
from quant_loop.registry.store import ActiveModel, ModelRegistry

PENDING_ENDPOINT = "/api/model-runs/pending"
RESULT_ENDPOINT = "/api/model-runs/{run_id}/result"
MAX_BODY_BYTES = 32 * 1024
MAX_DRIVERS = 8
MAX_ERROR_CHARS = 200
MODELS = ("champion", "baseline")
# History fetched for a ticker outside the universe: enough for 12-month momentum and the
# universe filters, with room for holidays.
EXTRA_HISTORY_DAYS = 3 * 365
MAX_BACKOFF_S = 15 * 60

_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9\-]{1,64}$")

BarFetcher = Callable[[list[str], date, date], pl.DataFrame]


class RunError(RuntimeError):
    """A run failed for a reason worth showing the owner (short, no internals)."""


class SurUnavailable(RuntimeError):
    """Sur could not be reached or refused the credentials; try again next cycle."""


class SurRejected(RuntimeError):
    """Sur answered a result with a 4xx (unknown run, not running, bad payload)."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"Sur answered {status}: {detail}")
        self.status = status


@dataclass(frozen=True)
class PendingRun:
    id: str
    symbol: str
    model: str


# --------------------------------------------------------------------------- HTTP


def _detail(r: httpx.Response) -> str:
    try:
        body = r.json()
        detail = body.get("error", r.text[:200]) if isinstance(body, dict) else r.text[:200]
    except ValueError:
        detail = r.text[:200]
    return str(detail)[:200]


def _access_blocked(r: httpx.Response) -> bool:
    return (
        r.status_code in (302, 401, 403)
        and "cloudflareaccess" in r.headers.get("location", "") + r.text[:2000]
    )


class SurClient:
    """The two machine endpoints of Sur's model-runs API."""

    def __init__(self, target: SurTarget, timeout: float = 20.0) -> None:
        self.target = target
        self.timeout = timeout

    def pending(self) -> list[PendingRun]:
        """Claim up to 10 queued runs (Sur marks them running). Malformed entries are skipped."""
        try:
            r = httpx.get(
                self.target.url + PENDING_ENDPOINT,
                headers=self.target.headers(),
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise SurUnavailable(f"could not reach Sur: {exc}") from exc
        if _access_blocked(r):
            raise SurUnavailable(
                "Cloudflare Access blocked the request: set SUR_ACCESS_CLIENT_ID and "
                "SUR_ACCESS_CLIENT_SECRET to a service token allowed by Sur's Access policy"
            )
        if r.status_code != 200:
            raise SurUnavailable(f"Sur answered {r.status_code}: {_detail(r)}")
        try:
            raw = r.json().get("runs", [])
        except (ValueError, AttributeError) as exc:
            raise SurUnavailable("Sur sent an unreadable list of pending runs") from exc
        runs: list[PendingRun] = []
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            run_id = str(item.get("id", ""))
            if not _RUN_ID_RE.match(run_id):
                continue
            runs.append(
                PendingRun(
                    run_id,
                    str(item.get("symbol", "")).strip().upper(),
                    str(item.get("model", "")).strip(),
                )
            )
        return runs

    def post_result(self, run_id: str, body: bytes) -> None:
        url = self.target.url + RESULT_ENDPOINT.format(run_id=run_id)
        try:
            r = httpx.post(url, content=body, headers=self.target.headers(), timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise SurUnavailable(f"could not reach Sur: {exc}") from exc
        if _access_blocked(r) or r.status_code in (401, 403, 429) or r.status_code >= 500:
            raise SurUnavailable(f"Sur answered {r.status_code}: {_detail(r)}")
        if r.status_code >= 300:
            raise SurRejected(r.status_code, _detail(r))


# --------------------------------------------------------------------------- payloads


def short_error(exc: BaseException) -> str:
    """One line, no traceback, no more than MAX_ERROR_CHARS."""
    if isinstance(exc, RunError | ShadowInferenceError):
        text = str(exc)
    else:
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        text = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    text = " ".join(text.split())
    return text[: MAX_ERROR_CHARS - 1] + "…" if len(text) > MAX_ERROR_CHARS else text


def failed_body(message: str) -> dict[str, Any]:
    return {"version": PAYLOAD_VERSION, "status": "failed", "error": message[:MAX_ERROR_CHARS]}


def done_body(result: Mapping[str, Any]) -> dict[str, Any]:
    return {"version": PAYLOAD_VERSION, "status": "done", "result": dict(result)}


def encode_body(body: Mapping[str, Any]) -> bytes:
    """JSON-encode a result body within Sur's 32 KB cap, dropping drivers first if needed."""

    def dump(b: Mapping[str, Any]) -> bytes:
        return json.dumps(b, allow_nan=False, separators=(",", ":")).encode()

    data = dump(body)
    result = body.get("result")
    if len(data) > MAX_BODY_BYTES and isinstance(result, dict) and result.get("drivers"):
        trimmed = dict(result)
        drivers = list(trimmed["drivers"])
        while drivers and len(data) > MAX_BODY_BYTES:
            drivers.pop()
            trimmed["drivers"] = drivers
            data = dump({**body, "result": trimmed})
    if len(data) > MAX_BODY_BYTES:
        raise RunError(f"the result is larger than Sur's {MAX_BODY_BYTES // 1024} KB limit")
    return data


def driver_contributions(
    fitted: FittedModel, row: Mapping[str, Any], limit: int = MAX_DRIVERS
) -> list[dict[str, Any]]:
    """Per-feature contributions to one prediction, largest |contribution| first.

    LightGBM: SHAP values from ``pred_contrib``. Linear models: coefficient times the
    standardized (winsorized) feature value. ``value`` is the raw feature value.
    """
    names = fitted.feature_names
    vals = [_finite(row.get(f)) for f in names]
    raw = np.array([[np.nan if v is None else v for v in vals]], dtype=np.float64)
    z = fitted.preprocessor.transform(raw)
    inner: Any = getattr(fitted.model, "_model", None) or fitted.model
    if hasattr(inner, "booster_"):
        contrib = np.asarray(inner.predict(z, pred_contrib=True), dtype=np.float64)[0, : len(names)]
    elif hasattr(inner, "coef_"):
        contrib = np.ravel(inner.coef_).astype(np.float64) * z[0]
    else:
        return []
    drivers: list[dict[str, Any]] = []
    for name, value, c in zip(names, raw[0], contrib, strict=True):
        v, cv = _finite(value), _finite(c)
        if v is None or cv is None:
            continue
        drivers.append({"name": name, "value": v, "contribution": cv})
    drivers.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return drivers[:limit]


# --------------------------------------------------------------------------- models


def frozen_baseline(registry: ModelRegistry) -> tuple[ActiveModel, FittedModel]:
    """The frozen baseline from the most recent ``quant-loop baseline`` run.

    Among the newest run of each ``baseline_*`` model with a stored fit, the one with the best
    out-of-sample net Sharpe (the same rule ``run_baselines`` uses to pick a champion).
    """
    runs = registry.list_runs()
    if runs.height == 0 or "name" not in runs.columns:
        raise RunError("no baseline in the registry: run `quant-loop baseline` first")
    sharpe = "m.net_sharpe"
    if sharpe not in runs.columns:
        runs = runs.with_columns(pl.lit(None, dtype=pl.Float64).alias(sharpe))
    candidates: list[tuple[float, str, str, Path]] = []
    for row in runs.filter(pl.col("name").str.starts_with("baseline_")).iter_rows(named=True):
        if any(c[1] == row["name"] for c in candidates):
            continue  # list_runs is newest first; keep the newest run per baseline
        path = Path(registry.root) / "models" / f"{row['run_id']}.pkl"
        if path.is_file():
            candidates.append((_finite(row[sharpe]) or -np.inf, row["name"], row["run_id"], path))
    if not candidates:
        raise RunError("no baseline in the registry: run `quant-loop baseline` first")
    _, name, run_id, path = max(candidates, key=lambda c: c[0])
    fitted = FittedModel.load(path)
    model = ActiveModel(
        name=name,
        run_id=run_id,
        role="baseline",
        feature_names=list(fitted.feature_names),
        model_kind=fitted.model_kind,
        predictions_path="",
        promoted_at="",
        extra={"model_path": str(path)},
    )
    return model, fitted


@dataclass
class ModelRunner:
    """Scores one ticker against the universe panel with the champion or the baseline."""

    registry: ModelRegistry
    inference: ShadowInference
    load_panel: Callable[[], pl.DataFrame]
    fetch_bars: BarFetcher
    source: str = "yahoo"
    _panel: pl.DataFrame | None = field(default=None, init=False, repr=False)
    _panel_day: date | None = field(default=None, init=False, repr=False)

    def panel(self) -> pl.DataFrame:
        """The universe panel, reloaded once per UTC day."""
        today = datetime.now(UTC).date()
        if self._panel is None or self._panel_day != today:
            self._panel = self.load_panel()
            self._panel_day = today
        return self._panel

    def _model(self, kind: str) -> tuple[ActiveModel, FittedModel]:
        if kind == "champion":
            return self.inference.champion()
        return frozen_baseline(self.registry)

    def _with_ticker(self, panel: pl.DataFrame, symbol: str, asof: date) -> pl.DataFrame:
        start = asof - timedelta(days=EXTRA_HISTORY_DAYS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # survivorship / vendor-repair notices
            try:
                bars = self.fetch_bars([symbol], start, asof + timedelta(days=1))
            except ValueError as exc:
                raise RunError(f"Yahoo Finance has no daily bars for {symbol}") from exc
        bars = bars.filter(
            (pl.col("symbol") == symbol)
            & (pl.col("date") <= asof)
            & (pl.col("known_at") <= datetime.now(UTC))
        )
        if bars.height == 0:
            raise RunError(f"Yahoo Finance has no daily bars for {symbol} up to {asof}")
        return pl.concat([panel, bars.select(panel.columns)], how="vertical_relaxed")

    def run(self, symbol: str, kind: str) -> dict[str, Any]:
        if not _SYMBOL_RE.match(symbol):
            raise RunError(f"{symbol!r} is not a US ticker")
        if kind not in MODELS:
            raise RunError(f"unknown model {kind!r}; expected champion or baseline")
        model, fitted = self._model(kind)
        panel = self.panel()
        if panel.height == 0:
            raise RunError("the universe panel is empty")
        asof: date = panel["date"].max()  # type: ignore[assignment]
        if symbol not in set(panel["symbol"].unique().to_list()):
            panel = self._with_ticker(panel, symbol, asof)
        scored = self.inference.score_day(panel, model, fitted, asof, include=[symbol])
        ranked = scored.sort(["prediction", "symbol"], descending=[True, False])
        symbols = ranked["symbol"].to_list()
        if symbol not in symbols:
            raise RunError(f"not enough history to score {symbol} on {asof}")
        rank = symbols.index(symbol) + 1
        n = ranked.height
        row = ranked.row(rank - 1, named=True)
        percentile = 100.0 if n == 1 else round(100.0 * (n - rank) / (n - 1), 1)
        try:
            metrics: Mapping[str, Any] = self.registry.run(model.run_id)["metrics"]
        except Exception:  # health is optional; an MLflow hiccup must not fail
            metrics = {}
        return {
            "symbol": symbol,
            "asof": str(asof),
            "model": model.name,
            "source": self.source,
            "score": float(row["prediction"]),
            "rank": rank,
            "universe_size": n,
            "percentile": percentile,
            "bucket": str(row["bucket"]),
            "drivers": driver_contributions(fitted, row),
            "health": {k: _finite(metrics.get(v)) for k, v in HEALTH_KEYS.items()},
        }


# --------------------------------------------------------------------------- loop


@dataclass
class ModelRunServer:
    """Poll Sur, run each claimed request, post the result. Never raises from ``cycle``."""

    client: SurClient
    runner: ModelRunner
    interval: float = 60.0
    log: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    max_backoff: float = MAX_BACKOFF_S
    # Results Sur could not take yet (network down): run id -> (body, status). Retried at the
    # start of the next cycle; Sur re-queues a run left "running" for 15 minutes anyway.
    unsent: dict[str, tuple[bytes, str]] = field(default_factory=dict)
    failures: int = 0

    def _send(self, run_id: str, body: bytes, status: str) -> bool:
        """Deliver one result. False means Sur was unreachable and the body is kept."""
        try:
            self.client.post_result(run_id, body)
        except SurUnavailable as exc:
            self.unsent[run_id] = (body, status)
            self.log(f"[serve] {run_id}: result kept for the next cycle ({exc})")
            return False
        except SurRejected as exc:
            self.unsent.pop(run_id, None)
            if status == "done" and exc.status not in (404, 409):
                # Sur refused the payload itself: tell the owner instead of leaving it running.
                message = short_error(RunError(f"Sur rejected the result: {exc}"))
                return self._send(run_id, encode_body(failed_body(message)), "failed")
            self.log(f"[serve] {run_id}: {exc}; dropped")
            return True
        self.unsent.pop(run_id, None)
        return True

    def handle(self, run: PendingRun) -> bool:
        started = time.monotonic()
        try:
            result = self.runner.run(run.symbol, run.model)
            body, status = encode_body(done_body(result)), "done"
            summary = (
                f"{result['symbol']} rank {result['rank']}/{result['universe_size']} "
                f"({result['bucket']})"
            )
        except Exception as exc:  # every failure goes to Sur; the loop goes on
            message = short_error(exc)
            body, status, summary = encode_body(failed_body(message)), "failed", message
        self.log(
            f"[serve] {run.id} {run.symbol or '?'} {run.model or '?'}: {status} - {summary} "
            f"({time.monotonic() - started:.1f}s)"
        )
        return self._send(run.id, body, status)

    def cycle(self) -> bool:
        """One pass; never raises. Returns False if Sur was unreachable (the caller backs off)."""
        ok = True
        for run_id, (body, status) in list(self.unsent.items()):
            ok = self._send(run_id, body, status) and ok
        if not ok:
            self.log("[serve] Sur still unavailable; not claiming new runs")
            return False
        try:
            runs = self.client.pending()
        except SurUnavailable as exc:
            self.log(f"[serve] Sur unavailable: {exc}")
            return False
        for run in runs:
            ok = self.handle(run) and ok
        return ok

    def next_delay(self, ok: bool) -> float:
        self.failures = 0 if ok else self.failures + 1
        if ok:
            return self.interval
        return float(min(self.interval * 2**self.failures, max(self.max_backoff, self.interval)))

    def serve(self, once: bool = False) -> None:
        while True:
            ok = self.cycle()
            if once:
                return
            self.sleep(self.next_delay(ok))


__all__: Sequence[str] = (
    "ModelRunServer",
    "ModelRunner",
    "PendingRun",
    "RunError",
    "SurClient",
    "SurRejected",
    "SurUnavailable",
    "driver_contributions",
    "encode_body",
    "frozen_baseline",
)
