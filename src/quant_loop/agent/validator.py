"""AST static validator for LLM-generated FeaturePlugin modules.

The source is parsed, never imported or executed. It is rejected on any of:

* imports outside a small allowlist (``os``, ``sys``, ``subprocess``, ``socket``,
  ``pathlib``, ``urllib``, ``httpx``, ``requests``, ... are explicitly banned);
* file / code execution builtins (``open``, ``exec``, ``eval``, ``compile``,
  ``__import__``, ``getattr``/``setattr``, ``globals``, ``vars``, ...);
* any dunder attribute or name (introspection escapes such as ``__subclasses__``);
* look-ahead Polars shifts: ``.shift(n)`` where ``n`` is negative *or* not a
  non-negative integer literal; centred rolling windows (``center=True``);
* Polars / NumPy I/O (``read_*``, ``scan_*``, ``write_*``, ``sink_*``, ``np.load``...)
  and arbitrary Python callbacks (``map_elements``, ``map_batches``);
* a missing or malformed plugin class (literal ``name``, ``required_columns``,
  ``max_lookback_days`` and a ``compute(self, df)`` method are required).

Static analysis is only the first layer; the container sandbox and the
future-perturbation canary still apply to everything that passes.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from quant_loop.fundamentals.features import FUNDAMENTAL_FEATURE_NAMES

MAX_SOURCE_CHARS = 20_000

#: Columns a candidate may declare in ``required_columns``. The fundamental columns are only
#: supplied when fundamentals are enabled for the loop.
INPUT_COLUMNS = frozenset(
    {"open", "high", "low", "close", "volume", "is_delisted", *FUNDAMENTAL_FEATURE_NAMES}
)

ALLOWED_IMPORTS = frozenset(
    {"polars", "numpy", "math", "typing", "dataclasses", "__future__", "statistics"}
)
#: Explicitly banned modules (reported with a clearer message than "not allowlisted").
BANNED_IMPORTS = frozenset(
    {
        "os", "sys", "subprocess", "socket", "pathlib", "urllib", "httpx", "requests",
        "shutil", "importlib", "ctypes", "pickle", "marshal", "multiprocessing", "threading",
        "asyncio", "io", "builtins", "inspect", "gc", "signal", "resource", "tempfile",
        "glob", "http", "ftplib", "smtplib", "ssl", "select", "mmap", "code", "codeop",
        "runpy", "pty", "platform", "sqlite3", "duckdb", "pyarrow", "pandas", "quant_loop",
    }
)  # fmt: skip
BANNED_CALLS = frozenset(
    {
        "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
        "getattr", "setattr", "delattr", "breakpoint", "input", "help", "exit", "quit",
        "memoryview", "classmethod", "staticmethod", "super", "type", "object",
    }
)  # fmt: skip
BANNED_ATTRIBUTES = frozenset(
    {
        "map_elements", "map_batches", "map_groups", "apply",
        "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt",
        "fromfile", "tofile", "memmap", "genfromtxt", "ctypeslib", "lib", "frombuffer",
        "Config", "SQLContext", "sql", "register_plugin_function", "plugins",
    }
)  # fmt: skip
BANNED_ATTRIBUTE_PREFIXES = ("read_", "scan_", "write_", "sink_", "from_")
SHIFT_METHODS = frozenset({"shift", "shift_and_fill"})
_IDENT = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


@dataclass(frozen=True)
class PluginSpec:
    class_name: str
    name: str
    required_columns: tuple[str, ...]
    max_lookback_days: int


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    spec: PluginSpec | None = None

    @property
    def ok(self) -> bool:
        return not self.errors and self.spec is not None


def _literal_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) is int
    ):
        return -node.operand.value
    return None


class _Checker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.errors: list[str] = []

    def _err(self, node: ast.AST, msg: str) -> None:
        self.errors.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    # imports
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(node, alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._err(node, "relative imports are not allowed")
        self._check_module(node, node.module or "")
        self.generic_visit(node)

    def _check_module(self, node: ast.AST, module: str) -> None:
        root = module.split(".")[0]
        if root in BANNED_IMPORTS:
            self._err(node, f"import of banned module '{module}'")
        elif root not in ALLOWED_IMPORTS:
            self._err(node, f"import of non-allowlisted module '{module}'")
        elif module.startswith(("numpy.lib", "numpy.ctypeslib", "polars.io", "polars.plugins")):
            self._err(node, f"import of banned submodule '{module}'")

    # names and attributes
    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__") and node.id.endswith("__"):
            self._err(node, f"dunder name '{node.id}' is not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if attr.startswith("__") and attr.endswith("__"):
            self._err(node, f"dunder attribute '.{attr}' is not allowed")
        elif attr.startswith("_"):
            self._err(node, f"private attribute '.{attr}' is not allowed")
        elif attr in BANNED_ATTRIBUTES or attr.startswith(BANNED_ATTRIBUTE_PREFIXES):
            self._err(node, f"attribute '.{attr}' (I/O or arbitrary callback) is not allowed")
        self.generic_visit(node)

    # calls
    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in BANNED_CALLS:
            self._err(node, f"call to '{func.id}()' is not allowed")
        if isinstance(func, ast.Attribute) and func.attr in SHIFT_METHODS:
            self._check_shift(node)
        for kw in node.keywords:
            if kw.arg == "center" and not (
                isinstance(kw.value, ast.Constant) and kw.value.value is False
            ):
                self._err(node, "centred rolling windows (center=...) look into the future")
        self.generic_visit(node)

    def _check_shift(self, node: ast.Call) -> None:
        arg: ast.AST | None = node.args[0] if node.args else None
        for kw in node.keywords:
            if kw.arg in {"n", "periods"}:
                arg = kw.value
        if arg is None:  # default shift(1) is backward-looking
            return
        value = _literal_int(arg)
        if value is None:
            self._err(node, "shift() period must be a non-negative integer literal")
        elif value < 0:
            self._err(node, f"look-ahead shift({value}) is not allowed")

    # misc constructs
    def visit_Global(self, node: ast.Global) -> None:
        self._err(node, "global statements are not allowed")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._err(node, "nonlocal statements are not allowed")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._err(node, "async code is not allowed")


def _extract_spec(tree: ast.Module, errors: list[str]) -> PluginSpec | None:
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    plugins = [
        c
        for c in classes
        if any(isinstance(b, ast.FunctionDef) and b.name == "compute" for b in c.body)
    ]
    if len(plugins) != 1:
        errors.append(f"expected exactly one plugin class with compute(), found {len(plugins)}")
        return None
    cls = plugins[0]
    if cls.bases or cls.keywords or cls.decorator_list:
        errors.append("plugin class must not use base classes, metaclasses or decorators")
    attrs: dict[str, ast.AST] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                attrs[tgt.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
            attrs[stmt.target.id] = stmt.value
    try:
        name = ast.literal_eval(attrs["name"])
        required = ast.literal_eval(attrs["required_columns"])
        lookback = ast.literal_eval(attrs["max_lookback_days"])
    except (KeyError, ValueError, SyntaxError):
        errors.append(
            "plugin class needs literal 'name', 'required_columns' and 'max_lookback_days'"
        )
        return None
    if not isinstance(name, str) or not _IDENT.match(name):
        errors.append("'name' must be a snake_case identifier (2-49 chars)")
    if not isinstance(required, tuple) or not all(isinstance(c, str) for c in required):
        errors.append("'required_columns' must be a tuple of strings")
    elif not set(required) <= INPUT_COLUMNS:
        errors.append(f"'required_columns' references unknown columns: {required}")
    if type(lookback) is not int or not 1 <= lookback <= 504:
        errors.append("'max_lookback_days' must be an int in [1, 504]")
    compute = next(b for b in cls.body if isinstance(b, ast.FunctionDef) and b.name == "compute")
    if [a.arg for a in compute.args.args] != ["self", "df"]:
        errors.append("compute must have the signature compute(self, df)")
    if errors:
        return None
    return PluginSpec(cls.name, name, tuple(required), lookback)


def validate_source(source: str) -> ValidationResult:
    """Statically validate candidate plugin source code."""
    result = ValidationResult()
    if len(source) > MAX_SOURCE_CHARS:
        result.errors.append(f"source exceeds {MAX_SOURCE_CHARS} characters")
        return result
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        result.errors.append(f"syntax error: {exc.msg} (line {exc.lineno})")
        return result
    checker = _Checker()
    checker.visit(tree)
    result.errors.extend(checker.errors)
    for node in tree.body:
        allowed = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.Assign)
        is_docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not isinstance(node, allowed) and not is_docstring:
            result.errors.append(
                f"line {node.lineno}: top-level statement {type(node).__name__} not allowed"
            )
    spec_errors: list[str] = []
    result.spec = _extract_spec(tree, spec_errors)
    result.errors.extend(spec_errors)
    return result
