from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from quant_loop.core.backtest import (
    FoldPreprocessor,
    backtest,
    daily_rank_ic,
    evaluate_predictions,
    quantile_long_short_weights,
)
from quant_loop.core.schemas import PortfolioConfig


def _toy_panel(rets: dict[str, list[float]], delist: str | None = None) -> pl.DataFrame:
    rows = []
    start = date(2020, 1, 1)
    for sym, rs in rets.items():
        px = 100.0
        for i, r in enumerate(rs):
            px *= 1 + r
            rows.append(
                {
                    "symbol": sym,
                    "date": start + timedelta(days=i),
                    "close": px,
                    "is_delisted": sym == delist and i == len(rs) - 1,
                }
            )
    return pl.DataFrame(rows)


def test_preprocessor_fit_on_train_only() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, (500, 2))
    prep = FoldPreprocessor().fit(train)
    z = prep.transform(train)
    assert abs(z.mean()) < 0.05
    # test data with a huge shift is NOT re-centred: stats come from train only
    test = train + 100.0
    assert prep.transform(test).mean() > 1.0
    assert np.isfinite(prep.transform(np.full((3, 2), np.nan))).all()
    with pytest.raises(RuntimeError):
        FoldPreprocessor().transform(train)


def test_weights_dollar_neutral() -> None:
    preds = pl.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(10)],
            "date": [date(2020, 1, 1)] * 10,
            "prediction": np.arange(10, dtype=float),
        }
    )
    w = quantile_long_short_weights(preds, 0.2)
    assert w["weight"].sum() == pytest.approx(0.0)
    assert w["weight"].abs().sum() == pytest.approx(1.0)
    assert w.filter(pl.col("weight") > 0)["symbol"].to_list() == ["S8", "S9"]


def test_execution_lag_and_costs() -> None:
    n = 12
    # A rises 1%/day, B falls 1%/day: perfect prediction on day 0 only
    panel = _toy_panel({"A": [0.0] + [0.01] * (n - 1), "B": [0.0] + [-0.01] * (n - 1)})
    preds = panel.select(
        "symbol",
        "date",
        pl.when(pl.col("symbol") == "A").then(1.0).otherwise(-1.0).alias("prediction"),
    )
    cfg = PortfolioConfig(quantile=0.5, rebalance_every_days=100, execution_lag_days=1)
    free = backtest(preds, panel, cfg, cost_bps_per_side=0.0)
    # traded at close of day 1 (no PnL yet) => first PnL on day 2;
    # each later day earns 0.5*1% + 0.5*1%
    assert free.daily["date"][0] == date(2020, 1, 2)
    assert free.daily["gross"][0] == 0.0
    np.testing.assert_allclose(free.daily["gross"].to_numpy()[1:], 0.01)
    paid = backtest(preds, panel, cfg, cost_bps_per_side=10.0)
    assert paid.daily["net"].sum() < free.daily["net"].sum()
    # cost is charged once (entry, turnover 1.0) => 10 bps total
    assert paid.daily["cost"].sum() == pytest.approx(1.0 * 10 / 1e4)


def test_delisting_loss_is_realised() -> None:
    panel = _toy_panel(
        {"A": [0.0, 0.0, 0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, delist="A"
    )
    preds = panel.filter(pl.col("date") == date(2020, 1, 1)).select(
        "symbol",
        "date",
        pl.when(pl.col("symbol") == "A").then(1.0).otherwise(-1.0).alias("prediction"),
    )
    preds = pl.concat(
        [
            preds,
            panel.filter(pl.col("date") > date(2020, 1, 1)).select(
                "symbol", "date", pl.lit(0.0).alias("prediction")
            ),
        ]
    )
    cfg = PortfolioConfig(quantile=0.5, rebalance_every_days=100, execution_lag_days=1)
    res = backtest(preds, panel, cfg, cost_bps_per_side=0.0)
    # long A at +0.5 earns -50% on its delisting day
    assert res.daily["gross"].min() == pytest.approx(-0.25)
    assert res.max_drawdown >= 0.25 - 1e-9


def test_oracle_ic_and_sharpe(medium_labeled: pl.DataFrame) -> None:
    dates = medium_labeled["date"].unique().sort()[300:600].to_list()
    oracle = medium_labeled.filter(pl.col("date").is_in(dates)).select(
        "symbol", "date", pl.col("fwd_excess_ret").alias("prediction")
    )
    ic = daily_rank_ic(oracle, medium_labeled)
    assert ic["ic"].mean() == pytest.approx(1.0)
    m = evaluate_predictions("oracle", oracle, medium_labeled)
    assert m.net_sharpe > 5
    noise = oracle.with_columns(
        pl.Series("prediction", np.random.default_rng(0).normal(size=oracle.height))
    )
    mn = evaluate_predictions("noise", noise, medium_labeled)
    assert abs(mn.mean_oos_ic) < 0.03
    assert mn.net_sharpe < m.net_sharpe
