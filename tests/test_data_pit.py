from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_loop.core.data_pit import (
    DataValidationError,
    PointInTimeStore,
    SnapshotIntegrityError,
    VaultAccessError,
    load_vault,
    make_target,
    seal_holdout,
    universe_mask,
    validate_panel,
    vault_access_count,
)
from quant_loop.core.schemas import TargetConfig


def test_snapshot_roundtrip_and_immutability(small_panel: pl.DataFrame, tmp_path: Path) -> None:
    store = PointInTimeStore(tmp_path)
    m = store.write_snapshot(small_panel, "v1")
    assert m.n_rows == small_panel.height
    assert store.load("v1").equals(small_panel)
    with pytest.raises(FileExistsError):
        store.write_snapshot(small_panel, "v1")


def test_snapshot_tamper_detected(small_panel: pl.DataFrame, tmp_path: Path) -> None:
    store = PointInTimeStore(tmp_path)
    store.write_snapshot(small_panel, "v1")
    path = tmp_path / "v1" / "panel.parquet"
    os.chmod(path, 0o644)
    small_panel.with_columns(pl.col("close") * 1.01).write_parquet(path)
    with pytest.raises(SnapshotIntegrityError):
        store.load("v1")


def test_invalid_snapshot_name(tmp_path: Path, small_panel: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="invalid snapshot name"):
        PointInTimeStore(tmp_path).write_snapshot(small_panel, "../escape")


def test_as_of_filter_excludes_unobservable_rows(small_panel: pl.DataFrame, tmp_path: Path) -> None:
    # make one row a late print: observable only 10 days after its date
    d = small_panel["date"].unique().sort()[100]
    late = small_panel.with_columns(
        pl.when((pl.col("symbol") == "SYN0001") & (pl.col("date") == d))
        .then(pl.col("known_at") + timedelta(days=10))
        .otherwise(pl.col("known_at"))
        .alias("known_at")
    )
    store = PointInTimeStore(tmp_path)
    store.write_snapshot(late, "v1")
    as_of = datetime(d.year, d.month, d.day, 22, tzinfo=UTC)
    df = store.load("v1", as_of=as_of)
    assert df["date"].max() == d
    assert df.filter((pl.col("symbol") == "SYN0001") & (pl.col("date") == d)).height == 0
    assert (df["known_at"] <= as_of).all()
    with pytest.raises(ValueError, match="timezone-aware"):
        store.load("v1", as_of=datetime(2019, 1, 1))


def test_validation_rejects_bad_data(small_panel: pl.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="missing columns"):
        validate_panel(small_panel.drop("known_at"))
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_panel(pl.concat([small_panel, small_panel.head(1)]))
    with pytest.raises(DataValidationError, match="non-positive"):
        validate_panel(small_panel.with_columns(pl.lit(-1.0).alias("close")))
    with pytest.raises(DataValidationError, match="known_at earlier"):
        validate_panel(small_panel.with_columns(pl.col("known_at") - timedelta(days=2)))
    sym = small_panel.filter(pl.col("is_delisted"))["symbol"][0]
    resurrected = small_panel.filter(pl.col("symbol") == sym).with_columns(
        pl.col("is_delisted").shift(-1, fill_value=False)
    )
    with pytest.raises(DataValidationError, match="after a symbol's delisting"):
        validate_panel(pl.concat([small_panel.filter(pl.col("symbol") != sym), resurrected]))


def test_vault_is_sealed(small_panel: pl.DataFrame, tmp_path: Path) -> None:
    cutoff = date(2019, 6, 28)
    research = seal_holdout(small_panel, cutoff, tmp_path / "vault")
    assert research["date"].max() <= cutoff
    with pytest.raises(FileExistsError):
        seal_holdout(small_panel, cutoff, tmp_path / "vault")
    with pytest.raises(VaultAccessError):
        load_vault(tmp_path / "vault")
    with pytest.raises(VaultAccessError):
        load_vault(tmp_path / "vault", confirm=True, reason=" ")
    assert vault_access_count(tmp_path / "vault") == 0
    held = load_vault(tmp_path / "vault", confirm=True, reason="final champion test")
    assert held["date"].min() > cutoff
    assert held.height + research.height == small_panel.height
    assert vault_access_count(tmp_path / "vault") == 1


def test_target_definition(small_panel: pl.DataFrame) -> None:
    h = 5
    lab = make_target(small_panel, TargetConfig(horizon_days=h))
    sym = lab.filter(~pl.col("is_delisted").any().over("symbol"))["symbol"][0]
    s = lab.filter(pl.col("symbol") == sym).sort("date")
    close = s["close"].to_numpy()
    np.testing.assert_allclose(s["fwd_ret"].to_numpy()[:-h], close[h:] / close[:-h] - 1)
    assert s["fwd_ret"].tail(h).is_null().all()
    # market neutral: excess returns average to zero each date
    means = lab.group_by("date").agg(pl.col("fwd_excess_ret").mean())["fwd_excess_ret"]
    assert means.drop_nulls().abs().max() < 1e-12  # type: ignore[operator]
    t = lab["target"].drop_nulls()
    assert t.min() > 0  # type: ignore[operator]
    assert t.max() <= 1.0  # type: ignore[operator]


def test_target_includes_delisting_loss(small_panel: pl.DataFrame) -> None:
    lab = make_target(small_panel)
    sym = lab.filter(pl.col("is_delisted"))["symbol"][0]
    s = lab.filter(pl.col("symbol") == sym).sort("date")
    last_close = s["close"][-1]
    row = s[-3]  # two rows before delisting: horizon runs past the end
    assert row["fwd_ret"][0] == pytest.approx(last_close / row["close"][0] - 1)
    assert s["fwd_ret"][-1] is None  # the delisting row itself has no future


def test_universe_mask_is_trailing(small_panel: pl.DataFrame) -> None:
    m = universe_mask(small_panel)
    first_rows = m.sort("symbol", "date").group_by("symbol").head(59)
    assert not first_rows["in_universe"].any()
    assert not m.filter(pl.col("is_delisted"))["in_universe"].any()
    # changing the future does not change past membership
    cut = small_panel["date"].unique().sort()[300]
    fut = small_panel.with_columns(
        pl.when(pl.col("date") > cut).then(pl.col("volume") * 0).otherwise(pl.col("volume"))
    )
    a = m.filter(pl.col("date") <= cut)["in_universe"]
    b = universe_mask(fut).filter(pl.col("date") <= cut)["in_universe"]
    assert a.equals(b)
