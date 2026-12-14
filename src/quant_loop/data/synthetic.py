"""Deterministic synthetic equity panel generator.

Produces multi-year daily OHLCV data in the standard schema with:

* **regime shifts**: a 3-state Markov chain (calm / normal / crisis) driving the
  market factor's drift and volatility;
* **volatility clustering**: GARCH(1,1) idiosyncratic variance per symbol;
* **synthetic delistings**: a constant hazard with a terminal return on the
  final row (``is_delisted=True``), after which the symbol disappears;
* **staggered listings**: a fraction of symbols start trading later;
* **a weak planted signal**: a persistent latent AR(1) factor that shifts next-day
  expected returns and is only *partially* observable via abnormal volume, plus a
  mild short-term reversal. This gives baselines and candidates something
  realistic (low-IC) to find while keeping the data free of look-ahead.

Same config + same seed => bit-identical output, so CI is fully reproducible.
Results on synthetic data say nothing about real markets.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from quant_loop.core.schemas import PANEL_SCHEMA, SyntheticConfig

# (drift, vol) of the daily market factor per regime: calm, normal, crisis
_REGIME_DRIFT = np.array([0.0005, 0.0002, -0.0015])
_REGIME_VOL = np.array([0.006, 0.011, 0.028])
_REGIME_IDIO_MULT = np.array([0.9, 1.0, 1.6])
_REGIME_TRANSITIONS = np.array(
    [
        [0.985, 0.013, 0.002],
        [0.010, 0.982, 0.008],
        [0.010, 0.040, 0.950],
    ]
)

_SIGNAL_PHI = 0.98  # persistence of the latent alpha factor
_SIGNAL_KAPPA = 0.0006  # daily expected-return loading on the latent factor
_REVERSAL = -0.02  # loading on yesterday's idiosyncratic shock
_GARCH_A, _GARCH_B = 0.08, 0.90
_KNOWN_AT_HOURS_UTC = 21  # rows become observable at 21:00 UTC, after the US close
_MIN_LIFE_BEFORE_DELIST = 60


def business_days(start: date, end: date) -> list[date]:
    """Mon-Fri calendar between ``start`` and ``end`` inclusive (no holidays)."""
    days = np.arange(
        np.datetime64(start, "D"), np.datetime64(end + timedelta(days=1), "D"), dtype="M8[D]"
    )
    mask = np.is_busday(days)
    return [d.astype(object) for d in days[mask]]


def generate_panel(cfg: SyntheticConfig | None = None) -> pl.DataFrame:
    """Generate a synthetic panel in the standard schema, sorted by symbol, date."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(date.fromisoformat(cfg.start_date), date.fromisoformat(cfg.end_date))
    n_t, n_s = len(dates), cfg.n_symbols
    if n_t < 2 * _MIN_LIFE_BEFORE_DELIST:
        raise ValueError("date range too short for synthetic generation")

    # ---- regimes and market factor
    regimes = np.empty(n_t, dtype=np.int64)
    regimes[0] = 1
    u = rng.random(n_t)
    cum = np.cumsum(_REGIME_TRANSITIONS, axis=1)
    for t in range(1, n_t):
        regimes[t] = int(np.searchsorted(cum[regimes[t - 1]], u[t]))
    market = _REGIME_DRIFT[regimes] + _REGIME_VOL[regimes] * rng.standard_normal(n_t)

    # ---- static symbol characteristics
    beta = rng.uniform(0.6, 1.4, n_s)
    base_idio_var = rng.uniform(0.010, 0.030, n_s) ** 2
    price0 = np.exp(rng.normal(np.log(40.0), 0.8, n_s))
    dollar_vol0 = np.exp(rng.uniform(np.log(2e6), np.log(5e8), n_s))
    log_shares0 = np.log(dollar_vol0 / price0)

    listing_idx = np.zeros(n_s, dtype=np.int64)
    n_late = round(cfg.late_listing_fraction * n_s)
    late = rng.choice(n_s, size=n_late, replace=False)
    listing_idx[late] = rng.integers(1, int(0.6 * n_t), size=n_late)

    p_delist = 1.0 - (1.0 - cfg.annual_delisting_rate) ** (1.0 / 252.0)
    lo, hi = cfg.delisting_return_range

    # ---- state
    signal = rng.standard_normal(n_s)
    h = base_idio_var.copy()
    prev_eps = np.zeros(n_s)
    close_prev = price0.copy()
    alive = np.zeros(n_s, dtype=bool)
    dead = np.zeros(n_s, dtype=bool)
    age = np.zeros(n_s, dtype=np.int64)

    shape = (n_t, n_s)
    o_arr = np.full(shape, np.nan)
    h_arr = np.full(shape, np.nan)
    l_arr = np.full(shape, np.nan)
    c_arr = np.full(shape, np.nan)
    v_arr = np.full(shape, np.nan)
    delist_arr = np.zeros(shape, dtype=bool)

    innov_sd = np.sqrt(1.0 - _SIGNAL_PHI**2)
    for t in range(n_t):
        # Random draws happen for every symbol every day, so the stream is
        # independent of which symbols are alive (keeps output stable).
        z_sig, z_eps, z_gap, z_hi, z_lo, z_vol = rng.standard_normal((6, n_s))
        u_delist, u_term = rng.random((2, n_s))

        newly_listed = (listing_idx == t) & ~dead
        alive |= newly_listed
        mult = _REGIME_IDIO_MULT[regimes[t]]
        sigma = np.sqrt(h) * mult

        # expected return uses yesterday's latent state and shock (no look-ahead)
        mu = _SIGNAL_KAPPA * signal + _REVERSAL * prev_eps
        eps = sigma * z_eps
        ret = np.clip(beta * market[t] + mu + eps, -0.9, 3.0)

        delist_now = (
            alive & (age >= _MIN_LIFE_BEFORE_DELIST) & (u_delist < p_delist) & (t < n_t - 1)
        )
        ret = np.where(delist_now, lo + (hi - lo) * u_term, ret)

        close = np.where(newly_listed, close_prev, close_prev * (1.0 + ret))
        tot_sd = np.sqrt(beta**2 * _REGIME_VOL[regimes[t]] ** 2 + sigma**2)
        open_ = np.where(newly_listed, close, close_prev * np.exp(0.3 * tot_sd * z_gap))
        high = np.maximum(open_, close) * np.exp(0.5 * tot_sd * np.abs(z_hi))
        low = np.minimum(open_, close) * np.exp(-0.5 * tot_sd * np.abs(z_lo))
        # latent factor -> abnormal volume (partial observability); turbulence -> volume
        log_vol = (
            log_shares0
            + 0.35 * signal
            + 0.5 * np.log(h / base_idio_var)
            + 0.25 * z_vol
            + np.log(price0 / np.maximum(close, 1e-6)) * 0.5
        )

        a = alive
        o_arr[t, a], h_arr[t, a], l_arr[t, a], c_arr[t, a] = open_[a], high[a], low[a], close[a]
        v_arr[t, a] = np.exp(log_vol[a])
        delist_arr[t, a] = delist_now[a]

        # ---- state updates for t+1
        dead |= delist_now
        alive &= ~delist_now
        age += alive.astype(np.int64)
        close_prev = np.where(alive, close, close_prev)
        h = (1 - _GARCH_A - _GARCH_B) * base_idio_var + _GARCH_A * (eps / mult) ** 2 + _GARCH_B * h
        prev_eps = np.where(alive, eps, 0.0)
        signal = _SIGNAL_PHI * signal + innov_sd * z_sig

    return _to_long(dates, o_arr, h_arr, l_arr, c_arr, v_arr, delist_arr)


def _to_long(
    dates: list[date],
    o: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    delisted: np.ndarray,
) -> pl.DataFrame:
    _n_t, n_s = c.shape
    symbols = np.array([f"SYN{i:04d}" for i in range(n_s)])
    t_idx, s_idx = np.nonzero(~np.isnan(c))
    date_arr = np.array(dates, dtype="M8[D]")
    known_arr = date_arr.astype("M8[us]") + np.timedelta64(_KNOWN_AT_HOURS_UTC, "h")
    df = pl.DataFrame(
        {
            "symbol": symbols[s_idx],
            "date": date_arr[t_idx],
            "known_at": known_arr[t_idx],
            "open": o[t_idx, s_idx],
            "high": hi[t_idx, s_idx],
            "low": lo[t_idx, s_idx],
            "close": c[t_idx, s_idx],
            "volume": v[t_idx, s_idx],
            "is_delisted": delisted[t_idx, s_idx],
        }
    )
    df = df.with_columns(pl.col("known_at").dt.replace_time_zone("UTC"))
    return df.cast(PANEL_SCHEMA).sort("symbol", "date")  # type: ignore[arg-type]
