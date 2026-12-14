"""Typed configuration for fundamentals (``configs/fundamentals.yaml``).

Kept out of ``core/`` and ``universe.yaml`` on purpose: fundamentals are an optional data
layer, and the immutable core's config schema does not need to change to support them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field

#: Default location of the fundamentals config.
CONFIG_FILE = "fundamentals.yaml"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SecConfig(_Model):
    #: Local cache for company_tickers.json and companyfacts JSON (git-ignored).
    cache_dir: str = "data/raw/sec"
    #: SEC's fair-access limit is 10 requests per second; stay below it.
    max_requests_per_second: float = Field(default=8.0, gt=0.0, le=10.0)
    #: Re-download a company's facts when the cached copy is older than this.
    companyfacts_max_age_hours: float = Field(default=24.0, ge=0.0)
    tickers_max_age_hours: float = Field(default=168.0, ge=0.0)
    timeout_s: float = Field(default=30.0, gt=0.0)


class FundamentalsConfig(_Model):
    #: Add the fundamental features to `quant-loop baseline` (also: `--fundamentals`).
    enabled: bool = False
    sec: SecConfig = SecConfig()
    #: A ratio is dropped (null) when its newest fiscal period ended longer ago than this.
    max_staleness_days: int = Field(default=270, ge=30, le=730)
    #: Fetch split history from Yahoo Finance to put share counts on the same basis as
    #: Yahoo's split-adjusted prices (needed for market-cap based ratios).
    adjust_shares_for_splits: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        p = Path(path)
        if not p.exists():
            return cls()
        with p.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.model_validate(data)
