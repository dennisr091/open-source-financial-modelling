"""Point-in-time (PIT) data access, immutable snapshots, sealed holdout and targets.

IMMUTABLE CORE.

* Every read is filtered by ``known_at <= as_of``, so rows that were not yet
  observable (late prints, restatements) can never leak into research.
* Snapshots are write-once Parquet files with a SHA-256 manifest; loading
  verifies the hash, so silent edits are detected.
* The holdout vault is split off once and is readable only with an explicit
  confirmation flag; every access is appended to an audit log.
* Targets (forward returns) are built here and nowhere else.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import polars as pl

from quant_loop.core.schemas import (
    KEY_COLUMNS,
    PANEL_COLUMNS,
    PANEL_SCHEMA,
    FilterConfig,
    TargetConfig,
)

PANEL_FILE = "panel.parquet"
MANIFEST_FILE = "manifest.json"
VAULT_AUDIT_LOG = "ACCESS_LOG.jsonl"


class DataValidationError(ValueError):
    """Raised when a panel violates the standard schema or PIT invariants."""


class SnapshotIntegrityError(RuntimeError):
    """Raised when a snapshot's content no longer matches its manifest."""


class VaultAccessError(PermissionError):
    """Raised on any unconfirmed attempt to read the sealed holdout."""


# --------------------------------------------------------------------------- validation


def validate_panel(df: pl.DataFrame) -> pl.DataFrame:
    """Validate and canonicalise a panel. Returns it cast and sorted by symbol, date."""
    missing = [c for c in PANEL_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    try:
        out = df.select(PANEL_COLUMNS).cast(PANEL_SCHEMA)  # type: ignore[arg-type]
    except pl.exceptions.PolarsError as exc:
        raise DataValidationError(f"cannot cast to standard schema: {exc}") from exc

    problems: list[str] = []
    if out.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        problems.append("null values present")
    if out.select(pl.struct(KEY_COLUMNS).is_duplicated().any()).item():
        problems.append("duplicate (symbol, date) rows")
    if out.filter(pl.col("close") <= 0).height:
        problems.append("non-positive close prices")
    if out.filter(pl.col("volume") < 0).height:
        problems.append("negative volume")
    if out.filter(
        (pl.col("high") < pl.max_horizontal("open", "close"))
        | (pl.col("low") > pl.min_horizontal("open", "close"))
    ).height:
        problems.append("high/low inconsistent with open/close")
    if out.filter(pl.col("known_at").dt.date() < pl.col("date")).height:
        problems.append("known_at earlier than the row's own date")
    out = out.sort(KEY_COLUMNS)
    after_delist = out.filter(
        pl.col("is_delisted").cum_sum().shift(1).over("symbol").fill_null(0) > 0
    )
    if after_delist.height:
        problems.append("rows present after a symbol's delisting row")
    if problems:
        raise DataValidationError("; ".join(problems))
    return out


# --------------------------------------------------------------------------- snapshots


@dataclass(frozen=True)
class SnapshotManifest:
    name: str
    sha256: str
    n_rows: int
    n_symbols: int
    min_date: str
    max_date: str
    created_at: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PointInTimeStore:
    """Write-once Parquet snapshots with PIT-filtered DuckDB reads."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, name: str) -> Path:
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"invalid snapshot name: {name!r}")
        return self.root / name

    def write_snapshot(self, df: pl.DataFrame, name: str) -> SnapshotManifest:
        """Persist a validated panel. Refuses to overwrite: snapshots are immutable."""
        target = self._dir(name)
        if target.exists():
            raise FileExistsError(f"snapshot {name!r} already exists and is immutable")
        panel = validate_panel(df)
        target.mkdir(parents=True)
        path = target / PANEL_FILE
        panel.write_parquet(path, statistics=True)
        manifest = SnapshotManifest(
            name=name,
            sha256=_sha256(path),
            n_rows=panel.height,
            n_symbols=panel["symbol"].n_unique(),
            min_date=str(panel["date"].min()),
            max_date=str(panel["date"].max()),
            created_at=datetime.now(UTC).isoformat(),
        )
        (target / MANIFEST_FILE).write_text(json.dumps(asdict(manifest), indent=2))
        path.chmod(0o444)
        return manifest

    def manifest(self, name: str) -> SnapshotManifest:
        data = json.loads((self._dir(name) / MANIFEST_FILE).read_text())
        return SnapshotManifest(**data)

    def verify(self, name: str) -> SnapshotManifest:
        manifest = self.manifest(name)
        actual = _sha256(self._dir(name) / PANEL_FILE)
        if actual != manifest.sha256:
            raise SnapshotIntegrityError(
                f"snapshot {name!r} hash mismatch: manifest={manifest.sha256} actual={actual}"
            )
        return manifest

    def load(
        self,
        name: str,
        as_of: datetime | None = None,
        start: date | None = None,
        end: date | None = None,
        symbols: list[str] | None = None,
    ) -> pl.DataFrame:
        """Load a snapshot with only rows observable at ``as_of`` (UTC)."""
        self.verify(name)
        return load_parquet_pit(self._dir(name) / PANEL_FILE, as_of, start, end, symbols)


def load_parquet_pit(
    path: str | Path,
    as_of: datetime | None = None,
    start: date | None = None,
    end: date | None = None,
    symbols: list[str] | None = None,
) -> pl.DataFrame:
    """PIT read of any standard-schema Parquet file via DuckDB."""
    clauses: list[str] = []
    params: list[object] = [str(path)]
    if as_of is not None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        clauses.append("known_at <= ?")
        params.append(as_of.astimezone(UTC))
    if start is not None:
        clauses.append("date >= ?")
        params.append(start)
    if end is not None:
        clauses.append("date <= ?")
        params.append(end)
    if symbols is not None:
        clauses.append("list_contains(?, symbol)")
        params.append(symbols)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    cols = ", ".join(PANEL_COLUMNS)
    sql = f"SELECT {cols} FROM read_parquet(?) {where} ORDER BY symbol, date"  # noqa: S608
    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone = 'UTC'")
        table = con.sql(sql, params=params).to_arrow_table()
    df = pl.from_arrow(table)
    assert isinstance(df, pl.DataFrame)
    return df.cast(PANEL_SCHEMA)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- holdout vault


def seal_holdout(df: pl.DataFrame, cutoff: date, vault_dir: str | Path) -> pl.DataFrame:
    """Move all rows with ``date > cutoff`` into the vault; return the research part.

    The vault is write-once. The research part ends at ``cutoff``; any symbol
    whose delisting happens inside the vault simply looks alive at ``cutoff``,
    exactly as it would have to a researcher at that time.
    """
    vault = Path(vault_dir)
    if (vault / PANEL_FILE).exists():
        raise FileExistsError("holdout vault is already sealed")
    panel = validate_panel(df)
    held = panel.filter(pl.col("date") > cutoff)
    if held.height == 0:
        raise ValueError("cutoff leaves no rows for the holdout vault")
    vault.mkdir(parents=True, exist_ok=True)
    path = vault / PANEL_FILE
    held.write_parquet(path)
    (vault / MANIFEST_FILE).write_text(
        json.dumps({"cutoff": str(cutoff), "sha256": _sha256(path), "n_rows": held.height})
    )
    path.chmod(0o444)
    return panel.filter(pl.col("date") <= cutoff)


def load_vault(vault_dir: str | Path, *, confirm: bool = False, reason: str = "") -> pl.DataFrame:
    """Read the sealed holdout. Requires ``confirm=True`` and a reason; access is logged.

    The autonomous loop never calls this and the sandbox never mounts the vault.
    """
    if not confirm or not reason.strip():
        raise VaultAccessError(
            "the holdout vault is sealed; pass confirm=True and a reason (this burns the holdout)"
        )
    vault = Path(vault_dir)
    meta = json.loads((vault / MANIFEST_FILE).read_text())
    if _sha256(vault / PANEL_FILE) != meta["sha256"]:
        raise SnapshotIntegrityError("holdout vault hash mismatch")
    with (vault / VAULT_AUDIT_LOG).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": datetime.now(UTC).isoformat(), "reason": reason}) + "\n")
    return load_parquet_pit(vault / PANEL_FILE)


def vault_access_count(vault_dir: str | Path) -> int:
    log = Path(vault_dir) / VAULT_AUDIT_LOG
    if not log.exists():
        return 0
    return sum(1 for line in log.read_text().splitlines() if line.strip())


# --------------------------------------------------------------------------- derived columns


def add_daily_returns(panel: pl.DataFrame) -> pl.DataFrame:
    """Add ``ret_1d`` = close_t / close_{t-1} - 1 (null on each symbol's first row)."""
    return panel.sort(KEY_COLUMNS).with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret_1d")
    )


def make_target(panel: pl.DataFrame, cfg: TargetConfig | None = None) -> pl.DataFrame:
    """Build forward-looking labels: ``fwd_ret``, ``fwd_excess_ret`` and ``target``.

    * ``fwd_ret``: close_{t+h} / close_t - 1 per symbol. If the symbol delists
      within the horizon, the return runs to its final (delisting) close, so the
      terminal loss is included rather than silently dropped.
    * ``fwd_excess_ret``: ``fwd_ret`` minus the equal-weight cross-sectional mean
      on date t (market-neutral) when ``cfg.market_neutral``.
    * ``target``: cross-sectional percentile rank of the excess return in (0, 1]
      when ``cfg.cross_sectional_rank``, else the excess return itself.

    Rows whose horizon runs past the end of the data get null labels. These
    labels look into the future by construction; they must only be consumed by
    the trusted evaluation code, after purged splitting.
    """
    cfg = cfg or TargetConfig()
    h = cfg.horizon_days
    df = panel.sort(KEY_COLUMNS).with_columns(
        pl.col("close").shift(-h).over("symbol").alias("_close_fwd"),
        pl.col("close").last().over("symbol").alias("_close_last"),
        pl.col("is_delisted").any().over("symbol").alias("_delists"),
        pl.int_range(pl.len()).reverse().over("symbol").alias("_rows_left"),
    )
    fwd_close = (
        pl.when(pl.col("_close_fwd").is_not_null())
        .then(pl.col("_close_fwd"))
        .when(pl.col("_delists") & (pl.col("_rows_left") > 0))
        .then(pl.col("_close_last"))
        .otherwise(None)
    )
    df = df.with_columns((fwd_close / pl.col("close") - 1.0).alias("fwd_ret"))
    excess = (
        pl.col("fwd_ret") - pl.col("fwd_ret").mean().over("date")
        if cfg.market_neutral
        else pl.col("fwd_ret")
    )
    df = df.with_columns(excess.alias("fwd_excess_ret"))
    target = (
        pl.col("fwd_excess_ret").rank("average").over("date")
        / pl.col("fwd_excess_ret").count().over("date")
        if cfg.cross_sectional_rank
        else pl.col("fwd_excess_ret")
    )
    return df.with_columns(target.alias("target")).drop(
        "_close_fwd", "_close_last", "_delists", "_rows_left"
    )


def universe_mask(panel: pl.DataFrame, cfg: FilterConfig | None = None) -> pl.DataFrame:
    """Add a point-in-time ``in_universe`` flag computed from trailing data only."""
    cfg = cfg or FilterConfig()
    dollar_vol = pl.col("close") * pl.col("volume")
    df = panel.sort(KEY_COLUMNS).with_columns(
        dollar_vol.rolling_median(20, min_samples=20).over("symbol").alias("_med_dv"),
        pl.int_range(1, pl.len() + 1).over("symbol").alias("_hist"),
    )
    flag = (
        (pl.col("close") >= cfg.min_price)
        & (pl.col("_med_dv") >= cfg.min_median_dollar_volume_20d)
        & (pl.col("_hist") >= cfg.min_history_days)
        & ~pl.col("is_delisted")
    ).fill_null(False)
    return df.with_columns(flag.alias("in_universe")).drop("_med_dv", "_hist")
