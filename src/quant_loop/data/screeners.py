"""Optional ticker-universe screeners."""

from __future__ import annotations

import polars as pl

from quant_loop.core.schemas import ScreenerConfig


def openbb_nasdaq_symbols(config: ScreenerConfig) -> list[str]:
    """Return the largest matching current listings from OpenBB's Nasdaq screener."""
    try:
        from openbb import obb
    except ImportError as exc:
        raise ImportError(
            "install the optional OpenBB screener extra: "
            "uv sync --extra openbb-screener"
        ) from exc

    namespace = "nasdaq"
    result = getattr(obb, namespace).equity.screener(
        exchange=config.exchange,
        mktcap=config.market_cap,
        provider="nasdaq",
    )
    raw = result.to_dataframe()
    frame = raw if isinstance(raw, pl.DataFrame) else pl.from_pandas(raw)
    required = {"symbol", "market_cap"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"OpenBB screener response is missing columns: {sorted(missing)}")

    symbols = (
        frame.select(
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("market_cap").cast(pl.Float64, strict=False),
        )
        .filter(pl.col("symbol").is_not_null() & (pl.col("symbol") != ""))
        .sort("market_cap", descending=True, nulls_last=True)
        .unique(subset="symbol", keep="first", maintain_order=True)
        .head(config.max_symbols)["symbol"]
        .to_list()
    )
    if not symbols:
        raise ValueError("OpenBB Nasdaq screener returned no usable symbols")
    return symbols
