"""Walk-forward model evaluation and vectorized, cost-aware portfolio backtesting.

IMMUTABLE CORE.

Timing convention (no look-ahead):
    * features and predictions dated ``t`` use information up to the close of ``t``;
    * target weights formed from predictions on ``t`` are executed at the close of
      ``t + execution_lag_days`` (lag >= 1);
    * a position held from close ``d-1`` to close ``d`` earns ``ret_1d`` on ``d``.
    * Weights are held constant between rebalances (daily drift ignored), so
      turnover — and hence cost — is incurred on rebalance and delisting days.
    * A delisting row's (terminal) return is earned by the open position and
      the position is then liquidated, so delisting losses are never skipped.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from quant_loop.core.schemas import (
    KEY_COLUMNS,
    EvaluationConfig,
    FloatArray,
    PortfolioConfig,
    PreprocessingConfig,
    Regressor,
)
from quant_loop.core.splitter import Fold

# --------------------------------------------------------------------------- preprocessing


@dataclass
class FoldPreprocessor:
    """Winsorize + standardize, with all statistics fit on the training fold only."""

    winsorize_quantiles: tuple[float, float] = (0.01, 0.99)
    lower_: FloatArray | None = None
    upper_: FloatArray | None = None
    mean_: FloatArray | None = None
    std_: FloatArray | None = None

    def fit(self, X: FloatArray) -> FoldPreprocessor:
        q_lo, q_hi = self.winsorize_quantiles
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN feature columns
            self.lower_ = np.nanquantile(X, q_lo, axis=0)
            self.upper_ = np.nanquantile(X, q_hi, axis=0)
            clipped = np.clip(X, self.lower_, self.upper_)
            self.mean_ = np.nanmean(clipped, axis=0)
            std = np.nanstd(clipped, axis=0)
        self.mean_ = np.nan_to_num(self.mean_)
        self.std_ = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
        self.lower_ = np.nan_to_num(self.lower_, nan=-np.inf)
        self.upper_ = np.nan_to_num(self.upper_, nan=np.inf)
        return self

    def transform(self, X: FloatArray) -> FloatArray:
        if self.mean_ is None or self.std_ is None or self.lower_ is None or self.upper_ is None:
            raise RuntimeError("FoldPreprocessor must be fit before transform")
        Z = (np.clip(X, self.lower_, self.upper_) - self.mean_) / self.std_
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- walk-forward


def walk_forward_predict(
    data: pl.DataFrame,
    feature_cols: Sequence[str],
    model_factory: Callable[[], Regressor],
    folds: Sequence[Fold],
    preprocessing: PreprocessingConfig | None = None,
    target_col: str = "target",
) -> pl.DataFrame:
    """Fit a fresh model per fold on training dates only; predict the test block.

    ``data`` must contain ``symbol``, ``date``, the feature columns and the
    target. Training rows with a null target are dropped; test rows are kept
    regardless of label availability. Returns ``[symbol, date, fold_id, prediction]``.
    """
    preprocessing = preprocessing or PreprocessingConfig()
    cols = list(feature_cols)
    if not cols:
        raise ValueError("no feature columns")
    out: list[pl.DataFrame] = []
    for fold in folds:
        train = data.filter(
            pl.col("date").is_in(list(fold.train_dates)) & pl.col(target_col).is_not_null()
        )
        test = data.filter(pl.col("date").is_in(list(fold.test_dates)))
        if train.height == 0 or test.height == 0:
            continue
        X_train = train.select(cols).to_numpy().astype(np.float64)
        y_train = train[target_col].to_numpy().astype(np.float64)
        prep = FoldPreprocessor(preprocessing.winsorize_quantiles).fit(X_train)
        model = model_factory()
        set_dates = getattr(model, "set_fit_dates", None)
        if callable(set_dates):  # date-aware estimators (e.g. in-fold purged tuning)
            set_dates(train["date"].to_numpy())
        model.fit(prep.transform(X_train), y_train)
        X_test = test.select(cols).to_numpy().astype(np.float64)
        preds = np.asarray(model.predict(prep.transform(X_test)), dtype=np.float64)
        out.append(
            test.select(KEY_COLUMNS).with_columns(
                pl.lit(fold.fold_id).alias("fold_id"), pl.Series("prediction", preds)
            )
        )
    if not out:
        raise ValueError("walk-forward produced no predictions")
    return pl.concat(out).sort(KEY_COLUMNS)


# --------------------------------------------------------------------------- IC


def daily_rank_ic(
    predictions: pl.DataFrame, labels: pl.DataFrame, label_col: str = "fwd_excess_ret"
) -> pl.DataFrame:
    """Per-date Spearman rank correlation between ``prediction`` and the label."""
    joined = predictions.join(labels.select(*KEY_COLUMNS, label_col), on=KEY_COLUMNS).filter(
        pl.col("prediction").is_not_null() & pl.col(label_col).is_not_null()
    )
    return (
        joined.group_by("date")
        .agg(
            pl.corr("prediction", label_col, method="spearman").alias("ic"),
            pl.len().alias("n"),
        )
        .filter((pl.col("n") >= 5) & pl.col("ic").is_not_nan() & pl.col("ic").is_not_null())
        .sort("date")
    )


# --------------------------------------------------------------------------- portfolio


def quantile_long_short_weights(predictions: pl.DataFrame, quantile: float) -> pl.DataFrame:
    """Dollar-neutral weights: +0.5 gross spread over the top quantile, -0.5 over the bottom."""
    df = predictions.filter(pl.col("prediction").is_not_null() & pl.col("prediction").is_not_nan())
    pct = (pl.col("prediction").rank("average").over("date") - 0.5) / pl.len().over("date")
    df = df.with_columns(pct.alias("_pct"))
    long = pl.col("_pct") >= 1.0 - quantile
    short = pl.col("_pct") < quantile
    n_long = long.sum().over("date")
    n_short = short.sum().over("date")
    weight = pl.when(long).then(0.5 / n_long).when(short).then(-0.5 / n_short).otherwise(0.0)
    return df.with_columns(weight.alias("weight")).select(*KEY_COLUMNS, "weight")


@dataclass(frozen=True)
class BacktestResult:
    daily: pl.DataFrame  # date, gross, cost, net, turnover
    gross_sharpe: float
    net_sharpe: float
    max_drawdown: float
    daily_turnover: float
    n_days: int
    net_returns: FloatArray = field(repr=False)


def _sharpe(x: FloatArray, ann: int) -> float:
    if x.size < 2:
        return 0.0
    sd = float(np.std(x, ddof=1))
    return 0.0 if sd < 1e-12 else float(np.mean(x) / sd * math.sqrt(ann))


def _max_drawdown(x: FloatArray) -> float:
    if x.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    return float(np.max(1.0 - equity / peak))


def backtest(
    predictions: pl.DataFrame,
    panel: pl.DataFrame,
    portfolio: PortfolioConfig | None = None,
    cost_bps_per_side: float = 7.0,
    annualization_days: int = 252,
) -> BacktestResult:
    """Vectorized long/short backtest of ``[symbol, date, prediction]`` on ``panel``.

    ``panel`` needs ``symbol, date, close, is_delisted``. Returns are earned on
    the panel's trading dates from the first prediction date to the last.
    """
    portfolio = portfolio or PortfolioConfig()
    lag = portfolio.execution_lag_days
    px = panel.select(*KEY_COLUMNS, "close", "is_delisted").sort(KEY_COLUMNS)
    px = px.with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0).alias("ret_1d")
    )
    d0, d1 = predictions["date"].min(), predictions["date"].max()
    px = px.filter((pl.col("date") >= d0) & (pl.col("date") <= d1))
    dates = px["date"].unique().sort()
    symbols = px["symbol"].unique().sort()
    n_t, n_s = dates.len(), symbols.len()
    if n_t < lag + 2:
        raise ValueError("not enough dates to backtest")
    d_idx = {d: i for i, d in enumerate(dates.to_list())}
    s_idx = {s: i for i, s in enumerate(symbols.to_list())}

    def _grid(frame: pl.DataFrame, col: str, fill: float) -> FloatArray:
        g = np.full((n_t, n_s), fill)
        frame = frame.filter(
            pl.col("date").is_in(dates.to_list()) & pl.col("symbol").is_in(symbols.to_list())
        )
        ti = np.fromiter((d_idx[d] for d in frame["date"].to_list()), dtype=np.int64)
        si = np.fromiter((s_idx[s] for s in frame["symbol"].to_list()), dtype=np.int64)
        g[ti, si] = frame[col].cast(pl.Float64).fill_null(fill).to_numpy()
        return g

    rets = np.nan_to_num(_grid(px, "ret_1d", 0.0))
    present = _grid(px.with_columns(pl.lit(1.0).alias("_p")), "_p", 0.0) > 0
    delisting = _grid(px, "is_delisted", 0.0) > 0
    tradable = present & ~delisting

    # target weights at rebalance dates, held until the next rebalance
    pred_dates = predictions["date"].unique().sort().to_list()
    rebal = pred_dates[:: portfolio.rebalance_every_days]
    w = quantile_long_short_weights(
        predictions.filter(pl.col("date").is_in(rebal)), portfolio.quantile
    )
    target = np.full((n_t, n_s), np.nan)
    tw = _grid(w, "weight", 0.0)
    rebal_rows = np.array(sorted(d_idx[d] for d in rebal if d in d_idx), dtype=np.int64)
    target[rebal_rows] = tw[rebal_rows]
    # forward-fill held targets between rebalances
    filled = np.zeros((n_t, n_s))
    current = np.zeros(n_s)
    for t in range(n_t):
        if not np.isnan(target[t, 0]):
            current = target[t]
        filled[t] = current

    # execution lag, then liquidate untradable names (delisting day / absent)
    pos = np.zeros((n_t, n_s))
    pos[lag:] = filled[:-lag]
    pos = np.where(tradable, pos, 0.0)

    prev = np.vstack([np.zeros((1, n_s)), pos[:-1]])
    gross = np.sum(prev * rets, axis=1)
    turnover = np.sum(np.abs(pos - prev), axis=1)
    cost = turnover * cost_bps_per_side / 1e4
    net = gross - cost

    # drop warm-up rows before the first possible execution; keep the execution
    # day itself so the entry trade's cost is charged
    start = lag
    gross, cost, net, turnover = gross[start:], cost[start:], net[start:], turnover[start:]
    daily = pl.DataFrame(
        {
            "date": dates[start:],
            "gross": gross,
            "cost": cost,
            "net": net,
            "turnover": turnover,
        }
    )
    return BacktestResult(
        daily=daily,
        gross_sharpe=_sharpe(gross, annualization_days),
        net_sharpe=_sharpe(net, annualization_days),
        max_drawdown=_max_drawdown(net),
        daily_turnover=float(np.mean(turnover)) if turnover.size else 0.0,
        n_days=int(net.size),
        net_returns=net.astype(np.float64),
    )


# --------------------------------------------------------------------------- summary


@dataclass(frozen=True)
class StrategyMetrics:
    """OOS metrics for one candidate, consumed by the gatekeeper."""

    experiment_id: str
    mean_oos_ic: float
    ic_ir: float
    net_sharpe: float
    gross_sharpe: float
    max_drawdown: float
    daily_turnover: float
    n_days: int
    net_returns: FloatArray = field(repr=False)
    predictions: pl.DataFrame = field(repr=False)
    daily: pl.DataFrame | None = field(default=None, repr=False)  # date, gross, cost, net


def evaluate_predictions(
    experiment_id: str,
    predictions: pl.DataFrame,
    labeled_panel: pl.DataFrame,
    cfg: EvaluationConfig | None = None,
) -> StrategyMetrics:
    """Compute IC statistics and the cost-aware backtest for OOS predictions."""
    cfg = cfg or EvaluationConfig()
    ic = daily_rank_ic(predictions, labeled_panel)["ic"].to_numpy()
    mean_ic = float(np.mean(ic)) if ic.size else 0.0
    sd_ic = float(np.std(ic, ddof=1)) if ic.size > 1 else 0.0
    bt = backtest(
        predictions,
        labeled_panel,
        cfg.portfolio,
        cost_bps_per_side=cfg.costs.per_side_bps,
        annualization_days=cfg.annualization_days,
    )
    return StrategyMetrics(
        experiment_id=experiment_id,
        mean_oos_ic=mean_ic,
        ic_ir=mean_ic / sd_ic if sd_ic > 1e-12 else 0.0,
        net_sharpe=bt.net_sharpe,
        gross_sharpe=bt.gross_sharpe,
        max_drawdown=bt.max_drawdown,
        daily_turnover=bt.daily_turnover,
        n_days=bt.n_days,
        net_returns=bt.net_returns,
        predictions=predictions,
        daily=bt.daily,
    )
