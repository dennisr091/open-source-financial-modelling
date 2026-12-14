"""quant-loop: open-source, leakage-guarded, self-improving return forecasting research.

RESEARCH ONLY. Nothing in this package is financial advice; see DISCLAIMER.md.
"""

from __future__ import annotations

__all__ = ["SurvivorshipBiasWarning", "__version__"]

__version__ = "0.1.0.dev0"


class SurvivorshipBiasWarning(UserWarning):
    """Emitted whenever price data that is not survivorship-bias-free is loaded.

    Public free sources (e.g. Yahoo Finance) typically omit delisted symbols,
    which inflates backtested returns. The test suite escalates this warning to
    an error so it can never be silenced accidentally in CI.
    """
