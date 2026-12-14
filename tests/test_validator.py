from __future__ import annotations

import pytest

from quant_loop.agent.proposer import _MOCK, PLUGIN_TEMPLATE
from quant_loop.agent.validator import validate_source

GOOD = PLUGIN_TEMPLATE


def _wrap(body: str, imports: str = "import polars as pl\n") -> str:
    return f"""{imports}

class P:
    name = "p_feature"
    required_columns = ("close",)
    max_lookback_days = 20

    def compute(self, df):
{body}
"""


def test_template_is_valid() -> None:
    res = validate_source(GOOD)
    assert res.ok, res.errors
    assert res.spec is not None
    assert res.spec.name == "my_feature"
    assert res.spec.max_lookback_days == 20
    assert res.spec.required_columns == ("close",)


@pytest.mark.parametrize(
    "module", ["os", "sys", "subprocess", "socket", "pathlib", "urllib", "httpx", "requests"]
)
def test_required_banned_imports(module: str) -> None:
    for imp in (f"import {module}\n", f"from {module} import x\n"):
        res = validate_source(_wrap("        return df", imports=imp + "import polars as pl\n"))
        assert not res.ok
        assert any("banned module" in e for e in res.errors), res.errors


def test_non_allowlisted_import() -> None:
    res = validate_source(_wrap("        return df", imports="import scipy\nimport polars as pl\n"))
    assert any("non-allowlisted" in e for e in res.errors)


@pytest.mark.parametrize(
    "call", ["open('x')", "exec('1')", "eval('1')", "__import__('os')", "getattr(df, 'x')",
             "compile('1', 'f', 'exec')", "globals()", "breakpoint()"],
)  # fmt: skip
def test_banned_calls(call: str) -> None:
    res = validate_source(_wrap(f"        {call}\n        return df"))
    assert not res.ok
    assert any("not allowed" in e for e in res.errors)


@pytest.mark.parametrize(
    "expr",
    [
        "pl.col('close').shift(-1)",
        "pl.col('close').shift(-5).over('symbol')",
        "pl.col('close').shift(n=-2)",
        "pl.col('close').shift(periods=-3)",
        "pl.col('close').shift_and_fill(-1, fill_value=0)",
    ],
)
def test_negative_shifts_rejected(expr: str) -> None:
    res = validate_source(_wrap(f"        x = {expr}\n        return df"))
    assert any("look-ahead shift" in e for e in res.errors), res.errors


@pytest.mark.parametrize(
    "expr", ["pl.col('close').shift(k)", "pl.col('close').shift(1 - 2)", "pl.col('c').shift(1.0)"]
)
def test_non_literal_shift_rejected(expr: str) -> None:
    res = validate_source(_wrap(f"        k = 1\n        x = {expr}\n        return df"))
    assert any("non-negative integer literal" in e for e in res.errors), res.errors


def test_positive_and_default_shift_ok() -> None:
    body = (
        "        a = pl.col('close').shift(5)\n"
        "        b = pl.col('close').shift()\n"
        "        return df"
    )
    assert validate_source(_wrap(body)).ok


def test_centered_window_rejected() -> None:
    res = validate_source(
        _wrap("        x = pl.col('close').rolling_mean(5, center=True)\n        return df")
    )
    assert any("center" in e for e in res.errors)


@pytest.mark.parametrize(
    "stmt",
    [
        "x = df.__class__.__subclasses__()",
        "x = pl.read_parquet('/data/vault_holdout/panel.parquet')",
        "df.write_csv('out.csv')",
        "x = pl.scan_csv('x')",
        "x = df.map_rows(lambda r: r)\n        y = pl.col('c').map_elements(abs)",
        "x = df._df",
        "import numpy as np\n        np.load('x')",
    ],
)
def test_escapes_and_io_rejected(stmt: str) -> None:
    res = validate_source(_wrap(f"        {stmt}\n        return df"))
    assert not res.ok, stmt


def test_structure_requirements() -> None:
    assert not validate_source("import polars as pl\n").ok
    two = GOOD + GOOD.replace("class MyFeature", "class Other").split("import polars as pl")[1]
    assert any("exactly one plugin" in e for e in validate_source(two).errors)
    bad_name = GOOD.replace('name = "my_feature"', 'name = "Bad Name!"')
    assert any("snake_case" in e for e in validate_source(bad_name).errors)
    dyn = GOOD.replace("max_lookback_days = 20", "max_lookback_days = int('20')")
    assert any("literal" in e for e in validate_source(dyn).errors)
    cols = GOOD.replace('("close",)', '("close", "target")')
    assert any("unknown columns" in e for e in validate_source(cols).errors)
    top = GOOD + "\nprint('side effect at import')\n"
    assert any("top-level statement" in e for e in validate_source(top).errors)
    inherit = GOOD.replace("class MyFeature:", "class MyFeature(dict):")
    assert any("base classes" in e for e in validate_source(inherit).errors)
    assert any("syntax error" in e for e in validate_source("def (:").errors)
    assert any("exceeds" in e for e in validate_source("#" * 30_000).errors)


def test_mock_proposals_classified() -> None:
    verdict = {p.name: validate_source(p.code).ok for p in _MOCK}
    assert verdict["abnormal_volume_20_60"]
    assert not verdict["lookahead_return"]
    assert not verdict["shell_escape"]
    # these pass static checks on purpose: the canary / sandbox must catch them
    assert verdict["distance_to_final_high"]
    assert verdict["crashes_at_runtime"]
