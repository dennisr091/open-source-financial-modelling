"""Point-in-time fundamentals table built from raw SEC fact versions.

Rules (each one is covered by ``tests/test_fundamentals.py``):

* **Filing date, never period end.** A fact becomes known at the end of its ``filed`` day
  (UTC). A 10-K for the year ending 31 December that is filed on 25 February is invisible
  until then, however long ago the year ended.
* **Restatements.** The same period is reported again in later filings (comparatives,
  10-K/A, 10-Q/A). At any moment the value in force is the newest version filed *up to that
  moment*; a later amendment only takes effect from its own filing date and never rewrites
  earlier rows.
* **Fiscal vs calendar periods.** Periods are identified by their actual start and end dates,
  never by the ``fy``/``fp`` labels (which describe the filing, not the fact) or by calendar
  quarters, so a fiscal year ending in September is handled like any other.
* **Trailing twelve months.** Flow items (revenue, earnings, cash flow) are put on a TTM basis:
  the annual figure when the latest period is a fiscal year, otherwise last fiscal year plus
  this year-to-date minus the same year-to-date a year earlier, or else the sum of four
  consecutive quarters.

The output has one row per ``(symbol, known_at)`` filing event with the metrics that were
known right after it, each with the end date of the fiscal period it describes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from quant_loop.fundamentals.sec import RAW_SCHEMA

FLOW_CONCEPTS: tuple[str, ...] = ("revenue", "cost_of_revenue", "gross_profit", "net_income", "cfo")
STOCK_CONCEPTS: tuple[str, ...] = ("assets", "equity", "shares")

#: Metric columns of the PIT table (each also has a ``<metric>_end`` period-end column).
METRICS: tuple[str, ...] = (
    "revenue_ttm",
    "cost_of_revenue_ttm",
    "gross_profit_ttm",
    "net_income_ttm",
    "cfo_ttm",
    "assets",
    "assets_prev_year",
    "equity",
    "shares",
)

PIT_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "known_at": pl.Datetime("us", "UTC"),
    **{c: t for m in METRICS for c, t in ((m, pl.Float64()), (f"{m}_end", pl.Date()))},
}

ANNUAL_DAYS = (350, 380)
QUARTER_DAYS = (80, 100)
_TOL = timedelta(days=7)
_YEAR = timedelta(days=365)

Period = tuple[date | None, date]


def _days(start: date, end: date) -> int:
    return (end - start).days + 1


def _near(a: date, b: date, tol: timedelta = _TOL) -> bool:
    return abs(a - b) <= tol


def ttm_from_durations(durs: dict[tuple[date, date], float]) -> tuple[date, float] | None:
    """Trailing-twelve-month value at the latest period end it can be computed for.

    ``durs`` maps ``(start, end)`` of duration facts to values (already PIT-resolved).
    """
    if not durs:
        return None
    annual = {k: v for k, v in durs.items() if ANNUAL_DAYS[0] <= _days(*k) <= ANNUAL_DAYS[1]}
    quarters = {k: v for k, v in durs.items() if QUARTER_DAYS[0] <= _days(*k) <= QUARTER_DAYS[1]}
    for end in sorted({e for _, e in durs}, reverse=True)[:8]:
        for (_s, e), v in annual.items():
            if e == end:
                return end, v
        # last fiscal year + year-to-date - same year-to-date a year earlier
        for (s, e), v in durs.items():
            if e != end or not QUARTER_DAYS[0] <= _days(s, e) < ANNUAL_DAYS[0]:
                continue
            prev_fy = next(
                ((a, av) for a, av in annual.items() if _near(a[1], s - timedelta(days=1))), None
            )
            if prev_fy is None:
                continue
            (fy_start, _), fy_val = prev_fy
            prior = next(
                (
                    pv
                    for (ps, pe), pv in durs.items()
                    if _near(ps, fy_start)
                    and _near(pe, end - _YEAR, timedelta(days=10))
                    and abs(_days(ps, pe) - _days(s, e)) <= 10
                ),
                None,
            )
            if prior is not None:
                return end, fy_val + v - prior
        # four consecutive discrete quarters
        chain: list[float] = []
        cursor = end
        for _ in range(4):
            q = next(((k, v) for k, v in quarters.items() if _near(k[1], cursor)), None)
            if q is None:
                break
            chain.append(q[1])
            cursor = q[0][0] - timedelta(days=1)
        if len(chain) == 4:
            return end, sum(chain)
    return None


def _snapshot_metrics(
    latest: dict[tuple[str, date | None, date], tuple[int, Any, float]],
) -> dict[str, Any]:
    durs: dict[str, dict[tuple[date, date], float]] = defaultdict(dict)
    insts: dict[str, dict[date, float]] = defaultdict(dict)
    for (concept, start, end), (_, _, value) in latest.items():
        if start is None:
            insts[concept][end] = value
        else:
            durs[concept][(start, end)] = value
    row: dict[str, Any] = {}
    for concept in FLOW_CONCEPTS:
        res = ttm_from_durations(durs.get(concept, {}))
        row[f"{concept}_ttm"], row[f"{concept}_ttm_end"] = (res[1], res[0]) if res else (None, None)
    for concept in STOCK_CONCEPTS:
        points = insts.get(concept, {})
        if points:
            end = max(points)
            row[concept], row[f"{concept}_end"] = points[end], end
        else:
            row[concept], row[f"{concept}_end"] = None, None
    assets = insts.get("assets", {})
    row["assets_prev_year"], row["assets_prev_year_end"] = None, None
    if assets:
        end = max(assets)
        target = end - _YEAR
        near = [d for d in assets if _near(d, target, timedelta(days=45))]
        if near:
            prev = min(near, key=lambda d: abs(d - target))
            row["assets_prev_year"], row["assets_prev_year_end"] = assets[prev], prev
    if (
        row["gross_profit_ttm"] is None
        and row["revenue_ttm"] is not None
        and row["cost_of_revenue_ttm"] is not None
        and row["revenue_ttm_end"] == row["cost_of_revenue_ttm_end"]
    ):
        row["gross_profit_ttm"] = row["revenue_ttm"] - row["cost_of_revenue_ttm"]
        row["gross_profit_ttm_end"] = row["revenue_ttm_end"]
    return row


def build_pit_table(raw: pl.DataFrame) -> pl.DataFrame:
    """One row per ``(symbol, known_at)`` filing event with the metrics known after it.

    ``raw`` has :data:`~quant_loop.fundamentals.sec.RAW_SCHEMA`. For every period, the
    version in force at an event is the newest one with ``known_at <= event`` (preferring
    the higher-priority XBRL tag). Rows only ever depend on facts known at their own
    ``known_at``, so adding later filings (including restatements) never changes them.
    """
    raw = raw.select(list(RAW_SCHEMA)).cast(RAW_SCHEMA)  # type: ignore[arg-type]
    rows: list[dict[str, Any]] = []
    for (symbol,), facts in raw.sort("symbol", "known_at", "accn").group_by(
        ["symbol"], maintain_order=True
    ):
        latest: dict[tuple[str, date | None, date], tuple[int, datetime, float]] = {}
        for (known_at,), batch in facts.group_by(["known_at"], maintain_order=True):
            for f in batch.iter_rows(named=True):
                key = (f["concept"], f["start"], f["end"])
                cur = latest.get(key)
                if (
                    cur is None
                    or f["priority"] < cur[0]
                    or (f["priority"] == cur[0] and f["known_at"] >= cur[1])
                ):
                    latest[key] = (f["priority"], f["known_at"], f["value"])
            rows.append({"symbol": symbol, "known_at": known_at, **_snapshot_metrics(latest)})
    return pl.DataFrame(rows, schema=PIT_SCHEMA).sort("symbol", "known_at")


#: Staleness is judged on the newest period: last year's assets are as fresh as this year's.
_STALENESS_REF = {"assets_prev_year": "assets_end"}


def _fresh(end_col: str, stale: timedelta) -> pl.Expr:
    return pl.col(end_col).is_not_null() & (pl.col("date") - pl.col(end_col) <= stale)


@dataclass(frozen=True, eq=False)
class FundamentalsTable:
    """A PIT fundamentals table plus the split history used to align share counts.

    ``splits`` has ``symbol, date, ratio`` (new shares per old share, ex-date). It is only a
    unit conversion: Yahoo's prices are split-adjusted to today's share basis, so reported
    share counts are put on the same basis before computing market capitalisation.
    """

    pit: pl.DataFrame
    splits: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(
            schema={"symbol": pl.String(), "date": pl.Date(), "ratio": pl.Float64()}
        )
    )
    max_staleness_days: int = 270
    missing: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, raw: pl.DataFrame, **kwargs: Any) -> FundamentalsTable:
        return cls(build_pit_table(raw), **kwargs)

    def symbols(self) -> set[str]:
        return set(self.pit["symbol"].unique().to_list())

    def _split_factors(self, keys: pl.DataFrame) -> pl.DataFrame:
        """``split_factor`` for each ``(symbol, shares_end)``: product of later split ratios."""
        by_sym: dict[str, list[tuple[date, float]]] = defaultdict(list)
        for sym, d, r in self.splits.iter_rows():
            if r is not None and r > 0:
                by_sym[sym].append((d, float(r)))
        factors: list[float] = []
        for sym, end in keys.iter_rows():
            f = 1.0
            if end is not None:
                for d, r in by_sym.get(sym, ()):
                    if d > end:
                        f *= r
            factors.append(f)
        return keys.with_columns(pl.Series("split_factor", factors, dtype=pl.Float64))

    def asof(self, df: pl.DataFrame) -> pl.DataFrame:
        """Attach to each ``(symbol, date, known_at)`` row the metrics known at its ``known_at``.

        Adds the :data:`METRICS` columns (nulled when older than ``max_staleness_days``),
        ``fund_known_at`` (the filing event used) and ``split_factor``. Keeps the input order.
        """
        left = df.select("symbol", "date", "known_at").with_row_index("_row")
        right = self.pit.rename({"known_at": "fund_known_at"})
        joined = left.sort("known_at").join_asof(
            right.sort("fund_known_at"),
            left_on="known_at",
            right_on="fund_known_at",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        stale = timedelta(days=self.max_staleness_days)
        joined = joined.with_columns(
            pl.when(_fresh(_STALENESS_REF.get(m, f"{m}_end"), stale))
            .then(pl.col(m))
            .otherwise(None)
            .alias(m)
            for m in METRICS
        )
        keys = joined.select("symbol", "shares_end").unique()
        joined = joined.join(
            self._split_factors(keys), on=["symbol", "shares_end"], how="left", nulls_equal=True
        )
        return joined.sort("_row").select("fund_known_at", "split_factor", *METRICS)
