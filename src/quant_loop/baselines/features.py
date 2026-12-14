"""Frozen, deterministic reference features (momentum, reversal, volatility, liquidity).

Every plugin here uses only trailing windows and positive shifts, and is run
through the future-perturbation canary in ``tests/test_leakage.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from quant_loop.core.gatekeeper import run_plugin
from quant_loop.core.schemas import KEY_COLUMNS, FeaturePlugin


def _ret1() -> pl.Expr:
    return pl.col("close") / pl.col("close").shift(1).over("symbol") - 1.0


@dataclass(frozen=True)
class Momentum:
    """Return from ``lookback`` to ``skip`` days ago (skips the short-term reversal window)."""

    lookback: int = 60
    skip: int = 5
    required_columns: tuple[str, ...] = ("close",)

    @property
    def name(self) -> str:
        return f"mom_{self.lookback}_{self.skip}"

    @property
    def max_lookback_days(self) -> int:
        return self.lookback

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        c = pl.col("close")
        expr = c.shift(self.skip).over("symbol") / c.shift(self.lookback).over("symbol") - 1.0
        return df.select(*KEY_COLUMNS, expr.alias(self.name))


@dataclass(frozen=True)
class ShortTermReversal:
    """Negative of the trailing ``window``-day return."""

    window: int = 5
    required_columns: tuple[str, ...] = ("close",)

    @property
    def name(self) -> str:
        return f"rev_{self.window}"

    @property
    def max_lookback_days(self) -> int:
        return self.window

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        c = pl.col("close")
        expr = -(c / c.shift(self.window).over("symbol") - 1.0)
        return df.select(*KEY_COLUMNS, expr.alias(self.name))


@dataclass(frozen=True)
class Volatility:
    """Trailing standard deviation of daily returns (low-volatility anomaly)."""

    window: int = 20
    required_columns: tuple[str, ...] = ("close",)

    @property
    def name(self) -> str:
        return f"vol_{self.window}"

    @property
    def max_lookback_days(self) -> int:
        return self.window + 1

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        expr = _ret1().rolling_std(self.window, min_samples=self.window).over("symbol")
        return df.select(*KEY_COLUMNS, expr.alias(self.name))


@dataclass(frozen=True)
class DollarVolume:
    """Log of trailing mean dollar volume (size / liquidity proxy)."""

    window: int = 20
    required_columns: tuple[str, ...] = ("close", "volume")

    @property
    def name(self) -> str:
        return f"log_dvol_{self.window}"

    @property
    def max_lookback_days(self) -> int:
        return self.window

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        dv = pl.col("close") * pl.col("volume")
        expr = (dv.rolling_mean(self.window, min_samples=self.window).over("symbol") + 1.0).log()
        return df.select(*KEY_COLUMNS, expr.alias(self.name))


@dataclass(frozen=True)
class Amihud:
    """Amihud illiquidity: trailing mean of |return| / dollar volume (scaled by 1e9)."""

    window: int = 20
    required_columns: tuple[str, ...] = ("close", "volume")

    @property
    def name(self) -> str:
        return f"amihud_{self.window}"

    @property
    def max_lookback_days(self) -> int:
        return self.window + 1

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        illiq = _ret1().abs() / (pl.col("close") * pl.col("volume") + 1.0) * 1e9
        expr = illiq.rolling_mean(self.window, min_samples=self.window).over("symbol")
        return df.select(*KEY_COLUMNS, expr.alias(self.name))


#: The frozen baseline feature set (auto-discovered by the leakage tests).
BASELINE_FEATURES: tuple[FeaturePlugin, ...] = (
    Momentum(60, 5),
    ShortTermReversal(5),
    Volatility(20),
    DollarVolume(20),
    Amihud(20),
)


def build_features(
    panel: pl.DataFrame, plugins: Sequence[FeaturePlugin]
) -> tuple[pl.DataFrame, list[str]]:
    """Run plugins on PIT columns and left-join their outputs onto ``panel``.

    Returns the joined frame and the list of new feature column names.
    """
    out = panel
    cols: list[str] = []
    for plugin in plugins:
        feats = run_plugin(plugin, panel)
        new = feats.columns[2:]
        clash = set(new) & set(out.columns)
        if clash:
            raise ValueError(f"feature name clash: {sorted(clash)}")
        out = out.join(feats, on=list(KEY_COLUMNS), how="left")
        cols.extend(new)
    return out, cols
