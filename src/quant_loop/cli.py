"""Command-line entry point.

v0.1 Phase 1 ships only ``--version`` and ``doctor``; pipeline sub-commands are
added as later phases land.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from quant_loop import __version__

CONFIG_FILES = ("universe.yaml", "evaluation.yaml", "promotion_gates.yaml", "agent.yaml")


def _doctor(config_dir: Path) -> int:
    """Check that configs parse and report which sandbox engines are installed."""
    ok = True
    for name in CONFIG_FILES:
        path = config_dir / name
        try:
            with path.open(encoding="utf-8") as fh:
                yaml.safe_load(fh)
        except (OSError, yaml.YAMLError) as exc:
            print(f"[FAIL] {path}: {exc}")
            ok = False
        else:
            print(f"[ OK ] {path}")
    for engine in ("podman", "docker"):
        found = shutil.which(engine)
        print(f"[{' OK ' if found else 'MISS'}] sandbox engine {engine}: {found or 'not found'}")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quant-loop",
        description="Leakage-guarded quant research loop (research only, not financial advice).",
    )
    parser.add_argument("--version", action="version", version=f"quant-loop {__version__}")
    sub = parser.add_subparsers(dest="command")
    doctor = sub.add_parser("doctor", help="validate configs and detect sandbox engines")
    doctor.add_argument("--config-dir", type=Path, default=Path("configs"))

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args.config_dir)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
