"""quant-loop web interface. Launch with ``quant-loop ui`` (needs the ``ui`` extra).

Tabs:
  * Overview: champion metrics, equity curve, rolling IC, plain-language explanation
  * Model lab: change features / model / costs, run purged walk-forward, see the
    real promotion-gate verdict and an explanation; log or promote (gate permitting)
  * Research loop: run the autonomous loop and browse its append-only memory
  * Shadow & monitoring: latest shadow forecasts, rolling IC and PSI drift alerts

Research only. Nothing here places orders or constitutes investment advice.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import altair as alt
import polars as pl
import streamlit as st

from quant_loop.explain.cards import card_from_registry
from quant_loop.explain.interpreter import ModelCard, explain
from quant_loop.ui.data import (
    SERIES_1,
    SERIES_2,
    AppContext,
    LabSpec,
    active_models_frame,
    champion_metrics,
    equity_frame,
    gross_vs_net,
    load_context,
    memory_frame,
    rolling_ic_frame,
    run_lab,
    save_lab,
    weights_frame,
)

CONFIG_DIR = os.environ.get("QUANT_LOOP_CONFIG_DIR", "configs")
REGISTRY_DIR = os.environ.get("QUANT_LOOP_REGISTRY", "artifacts/registry")
WORKSPACE = os.environ.get("QUANT_LOOP_WORKSPACE", ".")


# --------------------------------------------------------------------------- charts


def line_chart(
    df: pl.DataFrame,
    y: str,
    y_title: str,
    domain: list[str],
    zero_rule: bool = False,
    fmt: str = ".3f",
) -> alt.LayerChart:
    """1-2 series line chart: 2px lines, legend on top, nearest-date crosshair + tooltip."""
    colors = [SERIES_1, SERIES_2][: len(domain)]
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(df).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=domain, range=colors),
            legend=alt.Legend(orient="top", title=None),
        ),
    )
    lines = base.mark_line(strokeWidth=2)
    points = (
        base.mark_point(size=60, filled=True)
        .encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("date:T"),
                alt.Tooltip("series:N"),
                alt.Tooltip(f"{y}:Q", format=fmt),
            ],
        )
        .add_params(hover)
    )
    rule = (
        alt.Chart(df)
        .mark_rule(color="#999999", strokeWidth=1)
        .encode(x="date:T")
        .transform_filter(hover)
    )
    layers: list[Any] = [lines, points, rule]
    if zero_rule:
        layers.insert(
            0,
            alt.Chart(pl.DataFrame({"y": [0.0]}))
            .mark_rule(color="#bbbbbb", strokeDash=[4, 4])
            .encode(y="y:Q"),
        )
    chart: alt.LayerChart = alt.layer(*layers).properties(height=280)  # type: ignore[assignment]
    return chart


def weights_chart(card: ModelCard) -> Any:
    df = weights_frame(card)
    title = "importance" if card.model_kind == "lightgbm" else "coefficient (per 1 SD)"
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("weight:Q", title=title),
            y=alt.Y(
                "feature:N",
                sort=[f.name for f in card.features],
                title=None,
                scale=alt.Scale(paddingInner=0.3),
            ),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["positive", "negative"], range=[SERIES_1, SERIES_2]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["feature", alt.Tooltip("weight:Q", format=".4f"), "meaning"],
        )
        .properties(height=34 * df.height)
    )


# --------------------------------------------------------------------------- helpers


@st.cache_resource(show_spinner="Loading data and registry...")
def get_context(config_dir: str, registry_dir: str, workspace: str) -> AppContext:
    return load_context(config_dir, registry_dir, workspace)


def llm_complete(ctx: AppContext) -> Callable[[str, str], str] | None:
    if not st.session_state.get("use_llm"):
        return None
    from quant_loop.agent.proposer import OpenAICompatibleProposer

    cfg = ctx.agent_cfg.proposer.model_copy(update={"kind": "openai_compatible"})
    return OpenAICompatibleProposer(cfg).complete


def show_explanation(ctx: AppContext, card: ModelCard) -> None:
    exp = explain(card, llm_complete(ctx))
    st.markdown(exp.text)
    label = "local LLM" if exp.source == "llm" else "built-in template"
    st.caption(f"Explanation source: {label}")
    for w in exp.warnings:
        st.warning(w, icon="⚠️")


def metric_row(m: Any, ref: Any = None) -> None:
    c = st.columns(4)

    def delta(attr: str, pct: bool = False) -> str | None:
        if ref is None:
            return None
        diff = getattr(m, attr) - getattr(ref, attr)
        return f"{diff * 100:+.1f} pp vs champion" if pct else f"{diff:+.3f} vs champion"

    c[0].metric("OOS rank IC", f"{m.mean_oos_ic:.4f}", delta("mean_oos_ic"))
    c[1].metric("Net Sharpe", f"{m.net_sharpe:.2f}", delta("net_sharpe"))
    c[2].metric(
        "Max drawdown",
        f"{m.max_drawdown:.1%}",
        delta("max_drawdown", pct=True),
        delta_color="inverse",
    )
    c[3].metric(
        "Daily turnover",
        f"{m.daily_turnover:.1%}",
        delta("daily_turnover", pct=True),
        delta_color="inverse",
    )


# --------------------------------------------------------------------------- tabs


def tab_overview(ctx: AppContext) -> None:
    champ = ctx.registry.champion()
    if champ is None:
        st.info("No champion yet. Evaluate the frozen baselines to create one.")
        if st.button("Run baselines", type="primary"):
            from quant_loop.pipeline import run_baselines

            with st.spinner("Running purged walk-forward for Ridge and LightGBM..."):
                run_baselines(ctx.cfg, ctx.registry, panel=ctx.panel)
            st.rerun()
        return
    m = champion_metrics(ctx)
    assert m is not None
    st.subheader(f"Champion: {champ.name}")
    metric_row(m)
    left, right = st.columns(2)
    with left:
        st.markdown("**Growth of 1 (out-of-sample, paper portfolio)**")
        st.altair_chart(
            line_chart(
                gross_vs_net(m), "growth_of_1", "growth of 1", ["after costs", "before costs"]
            ),
            width="stretch",
        )
    with right:
        st.markdown("**Rolling 63-day rank IC**")
        ic = rolling_ic_frame(m, ctx.labeled).with_columns(pl.lit("rolling IC").alias("series"))
        st.altair_chart(
            line_chart(
                ic.drop_nulls("rolling_ic"), "rolling_ic", "rank IC", ["rolling IC"], zero_rule=True
            ),
            width="stretch",
        )
    st.markdown("**Active models** (every candidate must be < 0.70 correlated with all of them)")
    st.dataframe(active_models_frame(ctx.registry), hide_index=True, width="stretch")
    with st.expander("What does this model do? (plain language)", expanded=True):
        card = card_from_registry(ctx.registry, champ.name, ctx.cfg)
        st.altair_chart(weights_chart(card), width="stretch", height=110 + 34 * len(card.features))
        show_explanation(ctx, card)


def tab_lab(ctx: AppContext) -> None:
    st.markdown(
        "Change the recipe, run a purged walk-forward backtest, and see what the **real "
        "promotion gate** thinks. Every run here counts as a trial for the luck check."
    )
    with st.form("lab_form"):
        st.markdown("**Signals**")
        c = st.columns(5)
        mom_on = c[0].checkbox("Momentum", True)
        mom_lb = c[0].number_input("lookback", 20, 252, 60, key="mom_lb")
        mom_skip = c[0].number_input("skip", 0, 21, 5, key="mom_skip")
        rev_on = c[1].checkbox("Reversal", True)
        rev_w = c[1].number_input("window", 1, 21, 5, key="rev_w")
        vol_on = c[2].checkbox("Volatility", True)
        vol_w = c[2].number_input("window", 5, 126, 20, key="vol_w")
        dv_on = c[3].checkbox("Dollar volume", True)
        dv_w = c[3].number_input("window", 5, 126, 20, key="dv_w")
        am_on = c[4].checkbox("Illiquidity", True)
        am_w = c[4].number_input("window", 5, 126, 20, key="am_w")
        st.markdown("**Model and portfolio**")
        m1, m2, m3 = st.columns(3)
        kind = m1.radio("Model", ["ridge", "lightgbm"], horizontal=True)
        alpha = m1.select_slider("Ridge alpha", [0.1, 1.0, 10.0, 100.0, 1000.0], 10.0)
        n_est = m2.slider("LightGBM trees", 50, 500, 200, 50)
        leaves = m2.slider("LightGBM leaves", 4, 63, 15)
        lr = m2.select_slider("LightGBM learning rate", [0.01, 0.03, 0.05, 0.1], 0.03)
        cost = m3.slider("Cost (bps per side)", 0.0, 20.0, 7.0, 0.5)
        quant = m3.slider("Long/short bucket", 0.05, 0.5, 0.2, 0.05)
        rebal = m3.slider("Rebalance every N days", 1, 21, 5)
        submitted = st.form_submit_button("Run walk-forward", type="primary")
    if submitted:
        spec = LabSpec(
            momentum=(int(mom_lb), int(mom_skip)) if mom_on and mom_lb > mom_skip else None,
            reversal=int(rev_w) if rev_on else None,
            volatility=int(vol_w) if vol_on else None,
            dollar_volume=int(dv_w) if dv_on else None,
            amihud=int(am_w) if am_on else None,
            model_kind=kind,  # type: ignore[arg-type]
            alpha=float(alpha),
            n_estimators=int(n_est),
            num_leaves=int(leaves),
            learning_rate=float(lr),
            cost_bps_per_side=float(cost),
            quantile=float(quant),
            rebalance_every_days=int(rebal),
        )
        try:
            with st.spinner("Fitting one model per walk-forward fold..."):
                st.session_state["lab"] = run_lab(ctx, spec)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc), icon="🚫")
    lab = st.session_state.get("lab")
    if lab is None:
        return
    st.divider()
    st.subheader(lab.result.name)
    metric_row(lab.result.metrics, lab.champion)
    series = {"this model": lab.result.metrics}
    if lab.champion is not None:
        series["champion"] = lab.champion
    domain = list(series)
    st.markdown("**Growth of 1 after costs: this model vs champion (same cost assumptions)**")
    st.altair_chart(
        line_chart(equity_frame(series), "growth_of_1", "growth of 1", domain),
        width="stretch",
    )
    rep = lab.report
    if rep.passed_gate:
        st.success("Passed every promotion gate.", icon="✅")
    else:
        st.error(
            "Rejected by the promotion gate:\n\n- " + "\n- ".join(rep.rejection_reasons), icon="⛔"
        )
    st.caption(
        f"Deflated Sharpe p-value {rep.deflated_sharpe_pvalue:.3f} (needs < 0.05) · "
        f"max correlation with live models {rep.max_corr_with_live:.2f} (needs < 0.70)"
    )
    b1, b2 = st.columns(2)
    if b1.button("Log run to MLflow"):
        run_id = save_lab(ctx, lab, promote=False)
        st.toast(f"Logged run {run_id[:8]}")
    if b2.button("Promote to champion", disabled=not rep.passed_gate, type="primary"):
        save_lab(ctx, lab, promote=True)
        st.toast("Promoted")
    with st.expander("Plain-language explanation", expanded=True):
        st.altair_chart(
            weights_chart(lab.card), width="stretch", height=110 + 34 * len(lab.card.features)
        )
        show_explanation(ctx, lab.card)


def tab_loop(ctx: AppContext) -> None:
    from quant_loop.agent.runner import ContainerRunner

    container = ContainerRunner(ctx.agent_cfg.sandbox)
    available = container.available()
    p = ctx.agent_cfg.proposer
    st.markdown(
        f"Proposer: **{p.kind}**"
        + (f" ({p.model} at {p.base_url})" if p.kind != "mock" else " (deterministic demo)")
        + f" · Sandbox: **{ctx.agent_cfg.sandbox.engine}** "
        + ("(image ready)" if available else "(image not found)")
    )
    unsafe = False
    if not available:
        st.warning(
            f"Build the sandbox image first: `{ctx.agent_cfg.sandbox.engine} build -f "
            f"Containerfile.sandbox -t {ctx.agent_cfg.sandbox.image} .`",
            icon="⚠️",
        )
        unsafe = st.checkbox("Run WITHOUT isolation (unsafe local runner, trusted demo only)")
    n = st.number_input("Iterations", 1, 50, 3)
    if st.button("Run research loop", type="primary", disabled=not (available or unsafe)):
        from quant_loop.agent.loop import IterationOutcome, ResearchLoop
        from quant_loop.agent.proposer import make_proposer
        from quant_loop.agent.runner import CandidateRunner, UnsafeLocalRunner

        runner: CandidateRunner = (
            container
            if available
            else UnsafeLocalRunner(
                timeout_s=ctx.agent_cfg.sandbox.timeout_s, i_understand_this_is_not_a_sandbox=True
            )
        )
        log = st.empty()
        lines: list[str] = []

        def on_event(o: IterationOutcome) -> None:
            why = f": {o.reasons[0][:140]}" if o.reasons else ""
            lines.append(f"- `#{o.iteration}` **{o.candidate}**: {o.status} ({o.stage}){why}")
            log.markdown("\n".join(lines))

        with st.spinner("Running..."):
            ResearchLoop(
                ctx.cfg,
                ctx.agent_cfg,
                ctx.registry,
                ctx.memory,
                runner,
                make_proposer(p),
                ctx.panel,
                workspace_root=ctx.workspace,
                on_event=on_event,
            ).run(int(n))
    mem = memory_frame(ctx.memory)
    st.markdown(
        f"**Experiment memory** ({ctx.memory.count()} entries, "
        f"{ctx.memory.n_trials()} trials counted by the luck check)"
    )
    if mem.height:
        counts = mem.group_by("status").len().sort("len", descending=True)
        st.altair_chart(
            alt.Chart(counts)
            .mark_bar(cornerRadiusEnd=4, height=18, color=SERIES_1)
            .encode(
                x=alt.X("len:Q", title="experiments"),
                y=alt.Y("status:N", sort="-x", title=None),
                tooltip=["status", "len"],
            )
            .properties(height=34 * counts.height + 20),
            width="stretch",
        )
        st.dataframe(mem, hide_index=True, width="stretch")
        pick = st.selectbox(
            "Inspect an experiment", mem["id"].to_list(), format_func=lambda i: f"#{i}"
        )
        row = next(r for r in ctx.memory.rows() if r["id"] == pick)
        st.markdown(f"**{row['candidate']}**: {row['status']} at stage `{row['stage']}`")
        if row["hypothesis"]:
            st.markdown(f"_Hypothesis:_ {row['hypothesis']}")
        for r in row["reasons"]:
            st.markdown(f"- {r}")
        st.code(row["code"] or "(no code)", language="python")


def tab_shadow(ctx: AppContext) -> None:
    from quant_loop.agent.runner import ContainerRunner
    from quant_loop.core.data_pit import make_target
    from quant_loop.production.inference import ShadowInference, ShadowInferenceError
    from quant_loop.production.monitor import run_monitoring

    st.markdown("Shadow mode writes forecasts to local files only. **No orders are placed.**")
    container = ContainerRunner(ctx.agent_cfg.sandbox)
    inf = ShadowInference(
        ctx.registry,
        ctx.workspace / ctx.monitoring.shadow.output_dir,
        runner=container if container.available() else None,
        filters=ctx.cfg.universe.filters,
        quantile=ctx.monitoring.shadow.quantile,
    )
    if st.button("Generate latest shadow forecast", type="primary"):
        try:
            st.session_state["forecast"] = inf.forecast(ctx.panel)
        except ShadowInferenceError as exc:
            st.error(str(exc), icon="🚫")
    fc = st.session_state.get("forecast")
    if fc is not None:
        st.markdown(f"**{fc.height} forecasts for {fc['date'][0]}** from `{fc['model'][0]}`")
        c1, c2 = st.columns(2)
        cols = ["symbol", "prediction", "rank_pct"]
        c1.markdown("Long bucket")
        c1.dataframe(
            fc.filter(pl.col("bucket") == "long").sort("prediction", descending=True).select(cols),
            hide_index=True,
        )
        c2.markdown("Short bucket")
        c2.dataframe(
            fc.filter(pl.col("bucket") == "short").sort("prediction").select(cols), hide_index=True
        )
    st.divider()
    st.markdown("**Health check** (rolling rank IC of stored forecasts + PSI feature drift)")
    dates = ctx.panel["date"].unique().sort()
    default_ref = dates[max(0, len(dates) - 64)]
    ref_end = st.date_input(
        "Reference window ends on", default_ref, min_value=dates[0], max_value=dates[-1]
    )
    if st.button("Run health check"):
        try:
            report = run_monitoring(
                ctx.registry,
                inf,
                ctx.panel,
                make_target(ctx.panel, ctx.cfg.evaluation.target),
                ref_end if isinstance(ref_end, date) else default_ref,
                ctx.monitoring,
                ctx.workspace / ctx.monitoring.shadow.output_dir / "alerts.jsonl",
            )
        except (RuntimeError, ShadowInferenceError) as exc:
            st.error(str(exc), icon="🚫")
            return
        if not report.alerts:
            st.success("Healthy: no drift or performance alerts.", icon="✅")
        for a in report.alerts:
            (st.error if a.level == "critical" else st.warning)(
                f"{a.level.upper()}: {a.message}", icon="🚨" if a.level == "critical" else "⚠️"
            )
        st.dataframe(
            pl.DataFrame({"feature": list(report.psi), "psi": list(report.psi.values())}),
            hide_index=True,
        )
        st.caption("PSI < 0.10 stable · 0.10-0.25 moderate shift · > 0.25 major shift")


# --------------------------------------------------------------------------- main


def main() -> None:
    st.set_page_config(page_title="quant-loop", page_icon="📈", layout="wide")
    st.title("quant-loop")
    st.caption(
        "Research only. Not financial advice. Results on synthetic data say nothing "
        "about real markets."
    )
    with st.sidebar:
        st.header("Settings")
        config_dir = st.text_input("Config directory", CONFIG_DIR)
        registry_dir = st.text_input("Registry directory", REGISTRY_DIR)
        workspace = st.text_input("Workspace", WORKSPACE)
        st.toggle(
            "Explain with local LLM (Ollama/vLLM)",
            key="use_llm",
            help="Uses the proposer endpoint in agent.yaml; falls back to the built-in "
            "template if unreachable or if the reply invents numbers.",
        )
        if st.button("Reload data"):
            get_context.clear()
    if not Path(config_dir).is_dir():
        st.error(f"Config directory {config_dir!r} not found.", icon="🚫")
        return
    ctx = get_context(config_dir, registry_dir, workspace)
    t1, t2, t3, t4 = st.tabs(["Overview", "Model lab", "Research loop", "Shadow & monitoring"])
    with t1:
        tab_overview(ctx)
    with t2:
        tab_lab(ctx)
    with t3:
        tab_loop(ctx)
    with t4:
        tab_shadow(ctx)


main()
