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


def _baseline(config_dir: Path, registry_dir: Path) -> int:
    from quant_loop.pipeline import Configs, run_baselines
    from quant_loop.registry.store import ModelRegistry

    cfg = Configs.load(config_dir)
    registry = ModelRegistry(registry_dir)
    results = run_baselines(cfg, registry)
    for name, res in results.items():
        m = res.metrics
        print(
            f"{name:20s} IC={m.mean_oos_ic:+.4f} ICIR={m.ic_ir:+.3f} "
            f"netSR={m.net_sharpe:+.3f} MDD={m.max_drawdown:.3f} TO={m.daily_turnover:.3f}"
        )
    champ = registry.champion()
    print(f"champion: {champ.name if champ else None}  (tracking: {registry.tracking_uri})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quant-loop",
        description="Leakage-guarded quant research loop (research only, not financial advice).",
    )
    parser.add_argument("--version", action="version", version=f"quant-loop {__version__}")
    sub = parser.add_subparsers(dest="command")
    doctor = sub.add_parser("doctor", help="validate configs and detect sandbox engines")
    doctor.add_argument("--config-dir", type=Path, default=Path("configs"))

    base = sub.add_parser("baseline", help="evaluate frozen baselines and log them to MLflow")
    base.add_argument("--config-dir", type=Path, default=Path("configs"))
    base.add_argument("--registry", type=Path, default=Path("artifacts/registry"))

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args.config_dir)
    if args.command == "baseline":
        return _baseline(args.config_dir, args.registry)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
