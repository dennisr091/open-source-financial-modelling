from __future__ import annotations

import itertools
from datetime import date

import pytest
from pydantic import ValidationError

from quant_loop.core.schemas import EvaluationConfig, TargetConfig, WalkForwardConfig
from quant_loop.core.splitter import (
    Fold,
    LeakageError,
    assert_purged,
    purged_kfold_splits,
    walk_forward_splits,
)
from quant_loop.data.synthetic import business_days

DATES = business_days(date(2015, 1, 1), date(2020, 12, 31))
IDX = {d: i for i, d in enumerate(DATES)}
WF = WalkForwardConfig(min_train_days=252, test_days=63, step_days=63, purge_days=5)
H = TargetConfig(horizon_days=5)


@pytest.mark.parametrize("scheme", ["expanding", "rolling"])
def test_zero_overlap_and_purge_gap(scheme: str) -> None:
    wf = WF.model_copy(update={"scheme": scheme, "rolling_train_days": 300})
    folds = walk_forward_splits(DATES, wf, H)
    assert len(folds) > 10
    for f in folds:
        assert not set(f.train_dates) & set(f.test_dates)
        assert max(f.train_dates) < min(f.test_dates)
        gap = IDX[f.test_start] - IDX[f.train_end] - 1
        assert gap == wf.purge_days >= H.horizon_days
        # the label of the last training row ends strictly before the test block
        assert IDX[f.train_end] + H.horizon_days < IDX[f.test_start]


def test_expanding_vs_rolling_train_size() -> None:
    exp = walk_forward_splits(DATES, WF, H)
    roll = walk_forward_splits(
        DATES, WF.model_copy(update={"scheme": "rolling", "rolling_train_days": 300}), H
    )
    assert [len(f.train_dates) for f in exp] == sorted(len(f.train_dates) for f in exp)
    assert len(exp[-1].train_dates) > len(exp[0].train_dates)
    assert all(len(f.train_dates) <= 300 for f in roll)
    assert {len(f.train_dates) for f in roll[1:]} == {300}


def test_test_blocks_are_chronological_and_disjoint() -> None:
    folds = walk_forward_splits(DATES, WF, H)
    for a, b in itertools.pairwise(folds):
        assert a.test_end < b.test_start
    covered = [d for f in folds for d in f.test_dates]
    assert covered[-1] == DATES[-1]
    assert len(covered) == len(set(covered))


def test_unsorted_and_duplicate_dates_are_handled() -> None:
    noisy = list(reversed(DATES)) + DATES[:100]
    assert walk_forward_splits(noisy, WF, H) == walk_forward_splits(DATES, WF, H)


def test_purge_shorter_than_horizon_rejected() -> None:
    with pytest.raises(LeakageError):
        walk_forward_splits(DATES, WF.model_copy(update={"purge_days": 3}), H)
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate({"walk_forward": {"purge_days": 2}})


def test_assert_purged_detects_leaks() -> None:
    leaky = Fold(0, tuple(DATES[:100]), tuple(DATES[102:150]))
    with pytest.raises(LeakageError, match="reaches test start"):
        assert_purged(leaky, DATES, horizon_days=5)
    overlap = Fold(1, tuple(DATES[:100]), tuple(DATES[99:150]))
    with pytest.raises(LeakageError, match="overlap"):
        assert_purged(overlap, DATES, horizon_days=5)
    inside = Fold(2, (*DATES[:50], DATES[120]), (*DATES[100:110], *DATES[130:150]))
    with pytest.raises(LeakageError, match="inside the test block"):
        assert_purged(inside, DATES, horizon_days=5)


@pytest.mark.parametrize("k", [3, 5])
def test_purged_kfold(k: int) -> None:
    dates = DATES[:600]
    folds = purged_kfold_splits(dates, k, purge_days=5, embargo_days=10, horizon_days=5)
    assert len(folds) == k
    all_test = [d for f in folds for d in f.test_dates]
    assert sorted(all_test) == dates
    for f in folds:
        t0, t1 = IDX[f.test_start], IDX[f.test_end]
        for d in f.train_dates:
            i = IDX[d]
            assert i + 5 < t0 or i > t1 + 10


def test_purged_kfold_rejects_short_purge() -> None:
    with pytest.raises(LeakageError):
        purged_kfold_splits(DATES, 5, purge_days=2, embargo_days=0, horizon_days=5)
