"""Entry point executed INSIDE the sandbox (container or unsafe local fallback).

Deliberately minimal: it imports only polars and the standard library, loads
the candidate module, runs ``compute`` on every input panel and writes one
output Parquet per input. It performs no evaluation: all checks (output
contract, canary comparison, backtest, gates) run on the trusted host.

Usage::

    python -I -m quant_loop.agent.sandbox_entry \\
        --candidate /sandbox/candidate.py --inputs /sandbox/inputs --out /sandbox/out
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path


def _load_plugin(path: Path) -> object:
    spec = importlib.util.spec_from_file_location("candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type) and obj.__module__ == "candidate" and hasattr(obj, "compute")
    ]
    if len(classes) != 1:
        raise TypeError(f"expected one plugin class, found {len(classes)}")
    return classes[0]()


def main(argv: list[str] | None = None) -> int:
    import polars as pl

    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    status: dict[str, object] = {"ok": True, "outputs": {}, "errors": {}}
    try:
        plugin = _load_plugin(args.candidate)
    except Exception:
        status = {"ok": False, "fatal": traceback.format_exc(limit=5)}
        (args.out / "status.json").write_text(json.dumps(status))
        return 2
    for inp in sorted(args.inputs.glob("*.parquet")):
        try:
            df = pl.read_parquet(inp).sort("symbol", "date")
            out = plugin.compute(df)  # type: ignore[attr-defined]
            if not isinstance(out, pl.DataFrame):
                raise TypeError("compute() did not return a polars DataFrame")
            out.write_parquet(args.out / inp.name)
            status["outputs"][inp.name] = out.height  # type: ignore[index]
        except Exception:
            status["errors"][inp.name] = traceback.format_exc(limit=5)  # type: ignore[index]
    (args.out / "status.json").write_text(json.dumps(status))
    return 0


if __name__ == "__main__":
    sys.exit(main())
