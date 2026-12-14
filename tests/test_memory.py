from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from quant_loop.agent.memory import ExperimentMemory, code_hash


@pytest.fixture
def mem(tmp_path: Path) -> ExperimentMemory:
    return ExperimentMemory(tmp_path / "m.sqlite")


def test_record_and_query(mem: ExperimentMemory) -> None:
    mem.record("a", "code a", "invalid", stage="validate", reasons=["bad import"])
    mem.record("b", "code b", "rejected", stage="canary", reasons=["leak"])
    mem.record(
        "c", "code c", "rejected", stage="gate", metrics={"mean_oos_ic": 0.01, "net_sharpe": 0.3}
    )
    mem.record(
        "d", "code d", "accepted", stage="gate", metrics={"mean_oos_ic": 0.03, "net_sharpe": 0.9}
    )
    assert mem.count() == 4
    # only strategies that reached the backtest count as DSR trials
    assert mem.n_trials() == 2
    rows = mem.rows(statuses=("accepted",))
    assert [r["candidate"] for r in rows] == ["d"]
    assert rows[0]["metrics"]["net_sharpe"] == 0.9
    summary = mem.summary_for_prompt()
    assert "d [accepted] IC=+0.0300" in summary
    assert "bad import" in summary


def test_append_only(mem: ExperimentMemory) -> None:
    mem.record("a", "code", "rejected", stage="gate")
    con = sqlite3.connect(mem.path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("UPDATE experiments SET status = 'accepted'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("DELETE FROM experiments")
    con.close()
    assert mem.rows()[0]["status"] == "rejected"


def test_status_constraint(mem: ExperimentMemory) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        mem.record("a", "code", "promoted_by_me", stage="gate")  # type: ignore[arg-type]


def test_dedupe_ignores_trailing_whitespace(mem: ExperimentMemory) -> None:
    mem.record("a", "x = 1\n", "invalid")
    assert mem.seen("x = 1   \n\n")
    assert not mem.seen("x = 2")
    assert code_hash("a\n") == code_hash("a")


def test_sharpe_variance(mem: ExperimentMemory) -> None:
    assert mem.sharpe_variance() is None
    for i, sr in enumerate([0.1, 0.5, -0.2, 0.8, 0.3]):
        mem.record(f"c{i}", f"code{i}", "rejected", stage="gate", metrics={"net_sharpe": sr})
    var = mem.sharpe_variance()
    assert var is not None
    assert var > 0
    assert mem.summary_for_prompt(limit=2).count("\n") == 1


def test_persistence(tmp_path: Path) -> None:
    ExperimentMemory(tmp_path / "m.sqlite").record("a", "c", "error", traceback="boom")
    again = ExperimentMemory(tmp_path / "m.sqlite")
    assert again.count() == 1
    assert again.rows()[0]["traceback"] == "boom"
