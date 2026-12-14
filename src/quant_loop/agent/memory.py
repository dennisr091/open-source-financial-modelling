"""Append-only SQLite log of every proposal: wins, failures and tracebacks.

The table is protected by triggers that abort any ``UPDATE`` or ``DELETE``, so
the history used for multiple-testing correction (Deflated Sharpe trial count)
cannot be rewritten by the loop.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Status = Literal["accepted", "rejected", "invalid", "error", "duplicate"]
EVALUATED: tuple[Status, ...] = ("accepted", "rejected")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    candidate     TEXT NOT NULL,
    hypothesis    TEXT NOT NULL DEFAULT '',
    code_sha256   TEXT NOT NULL,
    code          TEXT NOT NULL,
    status        TEXT NOT NULL
                  CHECK (status IN ('accepted','rejected','invalid','error','duplicate')),
    stage         TEXT NOT NULL DEFAULT '',
    reasons_json  TEXT NOT NULL DEFAULT '[]',
    metrics_json  TEXT NOT NULL DEFAULT '{}',
    traceback     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_experiments_sha ON experiments(code_sha256);
CREATE TRIGGER IF NOT EXISTS experiments_no_update BEFORE UPDATE ON experiments
BEGIN SELECT RAISE(ABORT, 'experiments log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS experiments_no_delete BEFORE DELETE ON experiments
BEGIN SELECT RAISE(ABORT, 'experiments log is append-only'); END;
"""


def code_hash(code: str) -> str:
    normalised = "\n".join(line.rstrip() for line in code.strip().splitlines())
    return hashlib.sha256(normalised.encode()).hexdigest()


class ExperimentMemory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def record(
        self,
        candidate: str,
        code: str,
        status: Status,
        *,
        hypothesis: str = "",
        stage: str = "",
        reasons: list[str] | None = None,
        metrics: Mapping[str, float] | None = None,
        traceback: str = "",
    ) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO experiments (created_at, candidate, hypothesis, code_sha256, code,"
                " status, stage, reasons_json, metrics_json, traceback)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(UTC).isoformat(),
                    candidate,
                    hypothesis,
                    code_hash(code),
                    code,
                    status,
                    stage,
                    json.dumps(reasons or []),
                    json.dumps({k: float(v) for k, v in (metrics or {}).items()}),
                    traceback[-8000:],
                ),
            )
            row_id = cur.lastrowid
        assert row_id is not None
        return row_id

    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])

    def n_trials(self) -> int:
        """Number of strategies that reached the backtest/gate (for the Deflated Sharpe Ratio)."""
        with self._connect() as con:
            q = "SELECT COUNT(*) FROM experiments WHERE stage = 'gate'"
            return int(con.execute(q).fetchone()[0])

    def sharpe_variance(self, min_trials: int = 5) -> float | None:
        """Cross-trial variance of per-period net Sharpe ratios, if enough trials exist."""
        srs: list[float] = []
        for row in self.rows(statuses=EVALUATED):
            if row["stage"] != "gate":
                continue
            sr = row["metrics"].get("net_sharpe")
            if sr is not None and math.isfinite(sr):
                srs.append(sr / math.sqrt(252.0))
        if len(srs) < min_trials:
            return None
        mean = sum(srs) / len(srs)
        return sum((s - mean) ** 2 for s in srs) / (len(srs) - 1)

    def seen(self, code: str) -> bool:
        with self._connect() as con:
            row = con.execute(
                "SELECT 1 FROM experiments WHERE code_sha256 = ? LIMIT 1", (code_hash(code),)
            ).fetchone()
        return row is not None

    def rows(
        self, statuses: tuple[Status, ...] | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM experiments"
        params: list[Any] = []
        if statuses:
            sql += f" WHERE status IN ({','.join('?' * len(statuses))})"
            params.extend(statuses)
        sql += " ORDER BY id DESC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self._connect() as con:
            out = []
            for r in con.execute(sql, params).fetchall():
                d = dict(r)
                d["reasons"] = json.loads(d.pop("reasons_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                out.append(d)
        return out

    def summary_for_prompt(self, limit: int = 12) -> str:
        """Compact history so the proposer learns from wins and failures."""
        lines: list[str] = []
        for r in self.rows(limit=limit):
            m = r["metrics"]
            perf = (
                f" IC={m['mean_oos_ic']:+.4f} netSR={m['net_sharpe']:+.2f}"
                if "mean_oos_ic" in m and "net_sharpe" in m
                else ""
            )
            why = "; ".join(r["reasons"][:2])[:200]
            lines.append(f"- {r['candidate']} [{r['status']}]{perf} {why}".rstrip())
        return "\n".join(lines) if lines else "(no previous experiments)"
