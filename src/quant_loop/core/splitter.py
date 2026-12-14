"""Walk-forward and purged/embargoed cross-validation splits on trading dates.

IMMUTABLE CORE.

All gaps are measured in *trading days* on the sorted unique date index. A label
built on date ``t`` with horizon ``h`` covers ``(t, t+h]``, so a training date
``t`` overlaps a test block starting at ``s`` iff ``t + h >= s``. Purging with
``purge_days >= horizon_days`` therefore guarantees that no training label
window touches any test observation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from quant_loop.core.schemas import TargetConfig, WalkForwardConfig


class LeakageError(AssertionError):
    """Raised when a split violates the purge/overlap invariants."""


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_dates: tuple[date, ...]
    test_dates: tuple[date, ...]

    @property
    def train_end(self) -> date:
        return self.train_dates[-1]

    @property
    def test_start(self) -> date:
        return self.test_dates[0]

    @property
    def test_end(self) -> date:
        return self.test_dates[-1]


def _unique_sorted(dates: Iterable[date]) -> list[date]:
    return sorted(set(dates))


def walk_forward_splits(
    dates: Iterable[date],
    wf: WalkForwardConfig | None = None,
    target: TargetConfig | None = None,
) -> list[Fold]:
    """Expanding or rolling walk-forward folds with a purge gap before each test block.

    Fold ``k`` tests on ``[s_k, s_k + test_days)`` where
    ``s_k = min_train_days + purge_days + k * step_days``; it trains on the
    ``min_train_days + k*step_days`` (expanding) or last ``rolling_train_days``
    (rolling) dates that end exactly ``purge_days`` trading days before ``s_k``.
    A final partial test block is kept if it has at least one date.
    """
    wf = wf or WalkForwardConfig()
    target = target or TargetConfig()
    if wf.purge_days < target.horizon_days:
        raise LeakageError(
            f"purge_days={wf.purge_days} < horizon_days={target.horizon_days}: labels would overlap"
        )
    uniq = _unique_sorted(dates)
    n = len(uniq)
    folds: list[Fold] = []
    k = 0
    while True:
        train_end_excl = wf.min_train_days + k * wf.step_days  # exclusive index
        test_start = train_end_excl + wf.purge_days
        if test_start >= n:
            break
        test_end_excl = min(test_start + wf.test_days, n)
        if wf.scheme == "expanding":
            train_start = 0
        else:
            train_start = max(0, train_end_excl - wf.rolling_train_days)
        fold = Fold(
            fold_id=k,
            train_dates=tuple(uniq[train_start:train_end_excl]),
            test_dates=tuple(uniq[test_start:test_end_excl]),
        )
        assert_purged(fold, uniq, target.horizon_days)
        folds.append(fold)
        k += 1
    return folds


def purged_kfold_splits(
    dates: Iterable[date],
    n_splits: int,
    purge_days: int,
    embargo_days: int,
    horizon_days: int = 5,
) -> list[Fold]:
    """Purged K-fold with embargo (López de Prado) for in-fold hyper-parameter search.

    Test blocks are contiguous. Training excludes the ``purge_days`` dates before
    each test block (labels would overlap the test) and the ``embargo_days`` dates
    after it (serial correlation leaking back from the test period).
    Use this **only inside a walk-forward training window**, never across the
    whole sample, so that the outer out-of-sample evaluation stays clean.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if purge_days < horizon_days:
        raise LeakageError(f"purge_days={purge_days} < horizon_days={horizon_days}")
    uniq = _unique_sorted(dates)
    n = len(uniq)
    if n < n_splits:
        raise ValueError("fewer dates than splits")
    bounds = [round(i * n / n_splits) for i in range(n_splits + 1)]
    folds: list[Fold] = []
    for k in range(n_splits):
        lo, hi = bounds[k], bounds[k + 1]
        excl_lo, excl_hi = max(0, lo - purge_days), min(n, hi + embargo_days)
        train = tuple(uniq[:excl_lo] + uniq[excl_hi:])
        fold = Fold(fold_id=k, train_dates=train, test_dates=tuple(uniq[lo:hi]))
        assert_purged(fold, uniq, horizon_days, embargo_days=embargo_days)
        folds.append(fold)
    return folds


def assert_purged(
    fold: Fold,
    all_dates: Sequence[date],
    horizon_days: int,
    embargo_days: int = 0,
) -> None:
    """Raise :class:`LeakageError` unless the fold is purged and non-overlapping.

    Checks: (1) train and test share no dates; (2) every training date ``t``
    before the test block satisfies ``idx(t) + horizon < idx(test_start)``;
    (3) every training date after the test block is at least ``embargo_days``
    trading days after ``test_end`` (and its own label cannot reach back).
    """
    if not fold.train_dates or not fold.test_dates:
        raise LeakageError(f"fold {fold.fold_id} has an empty train or test set")
    index = {d: i for i, d in enumerate(all_dates)}
    train_idx = [index[d] for d in fold.train_dates]
    test_idx = [index[d] for d in fold.test_dates]
    if set(train_idx) & set(test_idx):
        raise LeakageError(f"fold {fold.fold_id}: train/test date overlap")
    t0, t1 = min(test_idx), max(test_idx)
    if any(t0 <= i <= t1 for i in train_idx):
        raise LeakageError(f"fold {fold.fold_id}: training date inside the test block")
    before = [i for i in train_idx if i < t0]
    if before and max(before) + horizon_days >= t0:
        raise LeakageError(
            f"fold {fold.fold_id}: label of training index {max(before)} (h={horizon_days}) "
            f"reaches test start index {t0}"
        )
    after = [i for i in train_idx if i > t1]
    if after and min(after) - t1 <= embargo_days:
        raise LeakageError(f"fold {fold.fold_id}: embargo of {embargo_days} days violated")
