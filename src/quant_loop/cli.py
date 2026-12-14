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

import polars as pl
import yaml

from quant_loop import __version__

CONFIG_FILES = (
    "universe.yaml",
    "evaluation.yaml",
    "promotion_gates.yaml",
    "agent.yaml",
    "monitoring.yaml",
    "fundamentals.yaml",
)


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
    from quant_loop.baselines.models import LIGHTGBM_HINT, lightgbm_available

    lgbm = lightgbm_available()
    print(f"[{' OK ' if lgbm else 'MISS'}] lightgbm: {'loads' if lgbm else LIGHTGBM_HINT}")
    return 0 if ok else 1


def _baseline(config_dir: Path, registry_dir: Path, with_fundamentals: bool | None = None) -> int:
    from quant_loop.fundamentals.config import CONFIG_FILE, FundamentalsConfig
    from quant_loop.fundamentals.loader import fundamentals_for_symbols, fundamentals_symbols
    from quant_loop.fundamentals.pit import FundamentalsTable
    from quant_loop.fundamentals.sec import SecError
    from quant_loop.pipeline import Configs, load_panel, run_baselines
    from quant_loop.registry.store import ModelRegistry

    cfg = Configs.load(config_dir)
    registry = ModelRegistry(registry_dir)
    use_fund = (
        with_fundamentals
        if with_fundamentals is not None
        else FundamentalsConfig.from_yaml(config_dir / CONFIG_FILE).enabled
    )
    panel = load_panel(cfg.universe)
    table: FundamentalsTable | None = None
    if use_fund:
        symbols = fundamentals_symbols(panel)
        try:
            table = fundamentals_for_symbols(config_dir, symbols, cfg.universe.source.kind)
        except (SecError, ValueError) as exc:
            print(f"[baseline] fundamentals unavailable: {exc}")
            return 2
        print(f"[baseline] fundamentals: {len(table.symbols())}/{len(symbols)} symbols covered")
    results = run_baselines(cfg, registry, panel, fundamentals=table)
    for name, res in results.items():
        m = res.metrics
        print(
            f"{name:20s} IC={m.mean_oos_ic:+.4f} ICIR={m.ic_ir:+.3f} "
            f"netSR={m.net_sharpe:+.3f} MDD={m.max_drawdown:.3f} TO={m.daily_turnover:.3f}"
        )
    champ = registry.champion()
    print(f"champion: {champ.name if champ else None}  (tracking: {registry.tracking_uri})")
    return 0


def _loop(args: argparse.Namespace) -> int:
    from quant_loop.agent.config import AgentConfig
    from quant_loop.agent.loop import IterationOutcome, ResearchLoop
    from quant_loop.agent.memory import ExperimentMemory
    from quant_loop.agent.proposer import make_proposer
    from quant_loop.agent.runner import CandidateRunner, ContainerRunner, UnsafeLocalRunner
    from quant_loop.fundamentals.config import CONFIG_FILE, FundamentalsConfig
    from quant_loop.fundamentals.loader import fundamentals_for_symbols, fundamentals_symbols
    from quant_loop.fundamentals.sec import SecError
    from quant_loop.pipeline import Configs, load_panel
    from quant_loop.registry.store import ModelRegistry

    cfg = Configs.load(args.config_dir)
    agent_cfg = AgentConfig.from_yaml(args.config_dir / "agent.yaml")
    runner: CandidateRunner
    if args.unsafe_local_runner:
        print("WARNING: --unsafe-local-runner executes generated code WITHOUT isolation.")
        runner = UnsafeLocalRunner(
            timeout_s=agent_cfg.sandbox.timeout_s, i_understand_this_is_not_a_sandbox=True
        )
    else:
        container = ContainerRunner(agent_cfg.sandbox)
        if not container.available():
            print(
                f"sandbox image {agent_cfg.sandbox.image!r} not available for "
                f"{agent_cfg.sandbox.engine}. Build it with:\n  {agent_cfg.sandbox.engine} build "
                f"-f Containerfile.sandbox -t {agent_cfg.sandbox.image} ."
            )
            return 2
        runner = container

    def show(o: IterationOutcome) -> None:
        why = f" - {o.reasons[0][:120]}" if o.reasons else ""
        print(f"#{o.iteration:04d} {o.candidate:28s} {o.status:9s} [{o.stage}]{why}")

    panel = load_panel(cfg.universe)
    table = None
    if args.fundamentals or (
        args.fundamentals is None
        and FundamentalsConfig.from_yaml(args.config_dir / CONFIG_FILE).enabled
    ):
        symbols = fundamentals_symbols(panel)
        try:
            table = fundamentals_for_symbols(args.config_dir, symbols, cfg.universe.source.kind)
        except (SecError, ValueError) as exc:
            print(f"[loop] fundamentals unavailable: {exc}")
            return 2

    loop = ResearchLoop(
        cfg,
        agent_cfg,
        ModelRegistry(args.registry),
        ExperimentMemory(args.workspace / agent_cfg.paths.memory_db),
        runner,
        make_proposer(agent_cfg.proposer),
        panel,
        workspace_root=args.workspace,
        on_event=show,
        fundamentals=table,
    )
    loop.run(args.iterations)
    champ = loop.registry.champion()
    print(f"champion: {champ.name if champ else None}")
    return 0


def _shadow(args: argparse.Namespace) -> int:
    from datetime import UTC, datetime

    from quant_loop.agent.config import AgentConfig
    from quant_loop.agent.runner import ContainerRunner
    from quant_loop.core.data_pit import make_target
    from quant_loop.fundamentals.loader import FundamentalsProvider
    from quant_loop.pipeline import Configs, load_panel
    from quant_loop.production.inference import ShadowInference
    from quant_loop.production.monitor import MonitoringConfig, maybe_rollback, run_monitoring
    from quant_loop.registry.store import ModelRegistry

    cfg = Configs.load(args.config_dir)
    mon = MonitoringConfig.from_yaml(args.config_dir / "monitoring.yaml")
    agent_cfg = AgentConfig.from_yaml(args.config_dir / "agent.yaml")
    registry = ModelRegistry(args.registry)
    container = ContainerRunner(agent_cfg.sandbox)
    inference = ShadowInference(
        registry,
        mon.shadow.output_dir,
        runner=container if container.available() else None,
        filters=cfg.universe.filters,
        quantile=mon.shadow.quantile,
        fundamentals=FundamentalsProvider(args.config_dir, cfg.universe.source.kind),
    )
    panel = load_panel(cfg.universe)
    if args.as_of:
        cutoff = datetime.fromisoformat(args.as_of).replace(hour=23, tzinfo=UTC)
        panel = panel.filter(pl.col("known_at") <= cutoff)
    fc = inference.forecast(panel)
    day = str(fc["date"].max())
    print(f"[shadow] {fc.height} forecasts for {day} from {fc['model'][0]} (no orders placed)")
    top = fc.sort("prediction", descending=True).select("symbol", "prediction", "bucket")
    with pl.Config(tbl_rows=10):
        print(pl.concat([top.head(5), top.tail(5)]))
    if args.monitor_reference_end:
        ref_end = datetime.fromisoformat(args.monitor_reference_end).date()
        report = run_monitoring(
            registry, inference, panel, make_target(panel, cfg.evaluation.target), ref_end, mon,
            alerts_path=Path(mon.shadow.output_dir) / "alerts.jsonl",
        )  # fmt: skip
        print(f"[monitor] rolling IC={report.rolling_ic_last} alerts={len(report.alerts)}")
        for a in report.alerts:
            print(f"  {a.level.upper():8s} {a.message}")
        restored = maybe_rollback(report, registry, mon)
        if restored:
            print(f"[monitor] rolled back to {restored}")
    return 0


def _publish(args: argparse.Namespace) -> int:
    import json

    from quant_loop.pipeline import Configs
    from quant_loop.production.monitor import MonitoringConfig
    from quant_loop.production.publish import (
        PublishError,
        SurTarget,
        build_payload,
        latest_ranking,
        publish,
    )
    from quant_loop.registry.store import ModelRegistry

    cfg = Configs.load(args.config_dir)
    if cfg.universe.source.kind == "synthetic":
        print("[publish] refused: the data source is synthetic; its symbols are not real tickers")
        return 2
    mon = MonitoringConfig.from_yaml(args.config_dir / "monitoring.yaml")
    registry = ModelRegistry(args.registry)
    champ = registry.champion()
    if champ is None:
        print("[publish] no champion in the registry: run `quant-loop baseline` first")
        return 2
    files = sorted(Path(mon.shadow.output_dir).glob(f"forecast_*_{champ.name}.parquet"))
    try:
        if not files:
            raise PublishError("no shadow forecasts yet: run `quant-loop shadow` first")
        forecasts = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
        ranking = latest_ranking(forecasts, champ.name)
        metrics = registry.run(champ.run_id)["metrics"]
        payload = build_payload(ranking, champ.name, metrics, source=cfg.universe.source.kind)
        if args.dry_run:
            print(json.dumps(payload, indent=2))
            return 0
        answer = publish(payload, SurTarget.from_env())
    except PublishError as exc:
        print(f"[publish] {exc}")
        return 1
    print(f"[publish] sent {payload['universe']} symbols for {payload['asof']} to Sur: {answer}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from quant_loop.agent.config import AgentConfig
    from quant_loop.agent.runner import ContainerRunner
    from quant_loop.data.adapters import fetch_yfinance
    from quant_loop.fundamentals.loader import FundamentalsProvider
    from quant_loop.pipeline import Configs, load_panel
    from quant_loop.production.inference import ShadowInference
    from quant_loop.production.monitor import MonitoringConfig
    from quant_loop.production.publish import PublishError, SurTarget
    from quant_loop.production.serve import ModelRunner, ModelRunServer, SurClient
    from quant_loop.registry.store import ModelRegistry

    if args.interval < 5:
        print("[serve] --interval must be at least 5 seconds")
        return 2
    cfg = Configs.load(args.config_dir)
    if cfg.universe.source.kind == "synthetic":
        print("[serve] refused: the data source is synthetic; its symbols are not real tickers")
        return 2
    try:
        target = SurTarget.from_env()
    except PublishError as exc:
        print(f"[serve] {exc}")
        return 2
    mon = MonitoringConfig.from_yaml(args.config_dir / "monitoring.yaml")
    agent_cfg = AgentConfig.from_yaml(args.config_dir / "agent.yaml")
    registry = ModelRegistry(args.registry)
    container = ContainerRunner(agent_cfg.sandbox)
    inference = ShadowInference(
        registry,
        mon.shadow.output_dir,
        runner=container if container.available() else None,
        filters=cfg.universe.filters,
        quantile=mon.shadow.quantile,
        fundamentals=FundamentalsProvider(args.config_dir, cfg.universe.source.kind),
    )
    source = "yahoo" if cfg.universe.source.kind == "yfinance" else cfg.universe.source.kind
    runner = ModelRunner(registry, inference, lambda: load_panel(cfg.universe), fetch_yfinance,
                         source=source)  # fmt: skip
    server = ModelRunServer(SurClient(target), runner, interval=args.interval)
    print(
        f"[serve] polling {target.url} every {args.interval:g}s for model runs "
        "(research only, no orders; Ctrl-C stops)"
    )
    try:
        server.serve(once=args.once)
    except KeyboardInterrupt:
        print("[serve] stopped")
    return 0


def _ui(args: argparse.Namespace) -> int:
    import os
    import subprocess

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("the web interface needs the 'ui' extra: uv sync --extra ui")
        return 2
    app = Path(__file__).parent / "ui" / "app.py"
    env = {
        **os.environ,
        "QUANT_LOOP_CONFIG_DIR": str(args.config_dir),
        "QUANT_LOOP_REGISTRY": str(args.registry),
        "QUANT_LOOP_WORKSPACE": str(args.workspace),
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--browser.gatherUsageStats=false",
        f"--server.port={args.port}",
        "--server.address=127.0.0.1",
    ]  # fmt: skip
    return subprocess.call(cmd, env=env)  # noqa: S603 - fixed argv, no shell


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
    fund = base.add_mutually_exclusive_group()
    fund.add_argument(
        "--fundamentals",
        dest="fundamentals",
        action="store_true",
        default=None,
        help="add SEC point-in-time fundamental features (needs SEC_USER_AGENT)",
    )
    fund.add_argument(
        "--no-fundamentals",
        dest="fundamentals",
        action="store_false",
        help="price features only (overrides fundamentals.yaml)",
    )

    lp = sub.add_parser("loop", help="run the autonomous research loop")
    lp.add_argument("--config-dir", type=Path, default=Path("configs"))
    lp.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    lp.add_argument("--workspace", type=Path, default=Path("."))
    lp.add_argument("--iterations", type=int, default=None)
    lp.add_argument(
        "--fundamentals",
        dest="fundamentals",
        action="store_true",
        default=None,
        help="offer SEC point-in-time fundamental columns to candidates (needs SEC_USER_AGENT)",
    )
    lp.add_argument(
        "--unsafe-local-runner",
        action="store_true",
        help="run candidates in a local subprocess (NO isolation; trusted demos only)",
    )

    sh = sub.add_parser("shadow", help="generate shadow-mode forecasts (+ optional monitoring)")
    sh.add_argument("--config-dir", type=Path, default=Path("configs"))
    sh.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    sh.add_argument("--as-of", default=None, help="ISO date; only data known by then is used")
    sh.add_argument(
        "--monitor-reference-end", default=None, help="ISO date ending the PSI reference"
    )

    pub = sub.add_parser(
        "publish", help="send the latest shadow ranking to Sur (SUR_URL, SUR_SIGNALS_TOKEN)"
    )
    pub.add_argument("--config-dir", type=Path, default=Path("configs"))
    pub.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    pub.add_argument("--dry-run", action="store_true", help="print the payload, send nothing")

    srv = sub.add_parser(
        "serve", help="run models for tickers requested from Sur (SUR_URL, SUR_SIGNALS_TOKEN)"
    )
    srv.add_argument("--config-dir", type=Path, default=Path("configs"))
    srv.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    srv.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    srv.add_argument("--once", action="store_true", help="poll once, answer, and exit")

    ui = sub.add_parser("ui", help="open the local web interface (needs the 'ui' extra)")
    ui.add_argument("--config-dir", type=Path, default=Path("configs"))
    ui.add_argument("--registry", type=Path, default=Path("artifacts/registry"))
    ui.add_argument("--workspace", type=Path, default=Path("."))
    ui.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args.config_dir)
    if args.command == "baseline":
        return _baseline(args.config_dir, args.registry, args.fundamentals)
    if args.command == "loop":
        return _loop(args)
    if args.command == "shadow":
        return _shadow(args)
    if args.command == "publish":
        return _publish(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "ui":
        return _ui(args)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
