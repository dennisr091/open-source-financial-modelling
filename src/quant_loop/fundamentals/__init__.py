"""Point-in-time fundamentals from SEC EDGAR company facts.

Every value is dated by its filing (``known_at`` = end of the ``filed`` day, UTC), never by
the fiscal period it describes. See :mod:`quant_loop.fundamentals.pit`.
"""
