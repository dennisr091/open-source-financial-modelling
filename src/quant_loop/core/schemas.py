"""Core contracts: data schema, plugin/model protocols, reports and typed configs.

IMMUTABLE CORE. Changes require a second maintainer approval (see CONTRIBUTING.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- data schema

#: Standard long-format panel schema (one row per symbol per trading date).
PANEL_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "date": pl.Date(),
    "known_at": pl.Datetime("us", "UTC"),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),
    "is_delisted": pl.Boolean(),
}
PANEL_COLUMNS: tuple[str, ...] = tuple(PANEL_SCHEMA)
KEY_COLUMNS: tuple[str, str] = ("symbol", "date")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

#: Columns produced by core.data_pit.make_target. Feature plugins never see these.
TARGET_COLUMNS: tuple[str, ...] = ("fwd_ret", "fwd_excess_ret", "target")

FloatArray = npt.NDArray[np.float64]


# --------------------------------------------------------------------------- protocols


@runtime_checkable
class FeaturePlugin(Protocol):
    """A point-in-time feature transformation.

    ``compute`` receives a long-format frame sorted by ``["symbol", "date"]``
    that contains only columns known on each row's date (never targets), and
    returns ``["symbol", "date", <new feature columns>]``. Every output value on
    date ``t`` must depend only on input rows with ``date <= t``; this is
    enforced by the future-perturbation canary.
    """

    @property
    def name(self) -> str: ...

    @property
    def required_columns(self) -> tuple[str, ...]: ...

    @property
    def max_lookback_days(self) -> int: ...

    def compute(self, df: pl.DataFrame) -> pl.DataFrame: ...


@runtime_checkable
class Regressor(Protocol):
    """Minimal estimator contract used by walk-forward evaluation."""

    def fit(self, X: FloatArray, y: FloatArray) -> Any: ...

    def predict(self, X: FloatArray) -> FloatArray: ...


# --------------------------------------------------------------------------- reports


@dataclass(frozen=True)
class EvaluationReport:
    """Outcome of evaluating one candidate against the promotion gates."""

    experiment_id: str
    mean_oos_ic: float
    ic_ir: float
    net_sharpe: float
    deflated_sharpe_pvalue: float
    max_drawdown: float
    daily_turnover: float
    max_corr_with_live: float
    passed_gate: bool
    rejection_reasons: list[str]


# --------------------------------------------------------------------------- configs


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        with Path(path).open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)


# ---- universe.yaml


class ScreenerConfig(_Frozen):
    kind: Literal["manual", "openbb_nasdaq"] = "openbb_nasdaq"
    exchange: Literal["all", "nasdaq", "nyse", "amex"] = "all"
    market_cap: Literal["all", "mega", "large", "mid", "small", "micro"] = "all"
    max_symbols: int = Field(default=25, ge=1, le=500)


class SourceConfig(_Frozen):
    kind: Literal["synthetic", "parquet", "yfinance", "tiingo"] = "synthetic"
    parquet_glob: str = "data/raw/*.parquet"
    screener: ScreenerConfig = ScreenerConfig()
    symbols: tuple[str, ...] = (
        "AAPL",
        "AMZN",
        "GOOGL",
        "JPM",
        "META",
        "MSFT",
        "NVDA",
        "WMT",
        "XOM",
    )
    start_date: str = "2015-01-02"
    end_date: str | None = None

    @model_validator(mode="after")
    def _check_yfinance(self) -> Self:
        if self.kind == "yfinance":
            if self.screener.kind == "manual" and not self.symbols:
                raise ValueError("yfinance source requires at least one symbol")
            if len(set(self.symbols)) != len(self.symbols):
                raise ValueError("yfinance source symbols must be unique")
            start = date.fromisoformat(self.start_date)
            if self.end_date is not None and start >= date.fromisoformat(self.end_date):
                raise ValueError("yfinance start_date must precede end_date")
        return self


class SyntheticConfig(_Frozen):
    seed: int = 20240101
    n_symbols: int = Field(default=200, ge=2)
    start_date: str = "2015-01-02"
    end_date: str = "2022-12-30"
    annual_delisting_rate: float = Field(default=0.04, ge=0.0, lt=1.0)
    delisting_return_range: tuple[float, float] = (-0.95, -0.30)
    late_listing_fraction: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        lo, hi = self.delisting_return_range
        if not -1.0 < lo <= hi:
            raise ValueError("delisting_return_range must satisfy -1 < lo <= hi")
        if self.start_date >= self.end_date:
            raise ValueError("start_date must precede end_date")
        return self


class FilterConfig(_Frozen):
    min_price: float = 2.0
    min_median_dollar_volume_20d: float = 1.0e6
    min_history_days: int = Field(default=60, ge=1)


class DelistedConfig(_Frozen):
    keep_in_history: bool = True
    liquidate_on_delisting: bool = True


class UniverseConfig(_Frozen):
    source: SourceConfig = SourceConfig()
    synthetic: SyntheticConfig = SyntheticConfig()
    filters: FilterConfig = FilterConfig()
    delisted: DelistedConfig = DelistedConfig()
    #: Settings for ``source.kind: tiingo``; validated by quant_loop.data.tiingo.TiingoConfig
    #: (outside the core) so adapter options can change without a core review.
    tiingo: dict[str, Any] = Field(default_factory=dict)


# ---- evaluation.yaml


class TargetConfig(_Frozen):
    horizon_days: int = Field(default=5, ge=1)
    market_neutral: bool = True
    cross_sectional_rank: bool = True


class WalkForwardConfig(_Frozen):
    scheme: Literal["expanding", "rolling"] = "expanding"
    min_train_days: int = Field(default=504, ge=1)
    rolling_train_days: int = Field(default=756, ge=1)
    test_days: int = Field(default=63, ge=1)
    step_days: int = Field(default=63, ge=1)
    purge_days: int = Field(default=5, ge=0)
    embargo_days: int = Field(default=5, ge=0)


class PreprocessingConfig(_Frozen):
    fit_scope: Literal["train_fold_only"] = "train_fold_only"
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99)


class PortfolioConfig(_Frozen):
    construction: Literal["long_short_quantile"] = "long_short_quantile"
    quantile: float = Field(default=0.2, gt=0.0, le=0.5)
    rebalance_every_days: int = Field(default=5, ge=1)
    execution_lag_days: int = Field(default=1, ge=1)


class CostConfig(_Frozen):
    commission_bps: float = Field(default=2.0, ge=0.0)
    slippage_bps: float = Field(default=5.0, ge=0.0)

    @property
    def per_side_bps(self) -> float:
        return self.commission_bps + self.slippage_bps


class EvaluationConfig(_Frozen):
    target: TargetConfig = TargetConfig()
    walk_forward: WalkForwardConfig = WalkForwardConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    portfolio: PortfolioConfig = PortfolioConfig()
    costs: CostConfig = CostConfig()
    annualization_days: int = 252

    @model_validator(mode="after")
    def _purge_covers_horizon(self) -> Self:
        h = self.target.horizon_days
        if self.walk_forward.purge_days < max(h, 5):
            raise ValueError(
                f"purge_days={self.walk_forward.purge_days} must be >= max(horizon_days={h}, 5)"
            )
        return self


# ---- promotion_gates.yaml


class BeatBaselineConfig(_Frozen):
    min_ic_improvement: float = Field(default=0.0, ge=0.0)
    min_net_sharpe_improvement: float = Field(default=0.0, ge=0.0)
    min_mean_oos_ic: float = 0.005
    min_net_sharpe: float = 0.0


class DeflatedSharpeConfig(_Frozen):
    max_pvalue: float = Field(default=0.05, gt=0.0, le=0.05)


class CorrelationConfig(_Frozen):
    max_prediction_corr_with_live: float = Field(default=0.70, gt=0.0, le=0.70)


class LeakageConfig(_Frozen):
    max_canary_failures: Literal[0] = 0
    n_random_cutoffs: int = Field(default=5, ge=1)


class RiskConfig(_Frozen):
    max_daily_turnover: float = Field(default=0.5, gt=0.0)
    max_drawdown: float = Field(default=0.35, gt=0.0, le=1.0)


class PromotionGatesConfig(_Frozen):
    beat_baseline: BeatBaselineConfig = BeatBaselineConfig()
    deflated_sharpe: DeflatedSharpeConfig = DeflatedSharpeConfig()
    correlation: CorrelationConfig = CorrelationConfig()
    leakage: LeakageConfig = LeakageConfig()
    risk: RiskConfig = RiskConfig()
    costs_bps_per_side_range: tuple[float, float] = (5.0, 10.0)
