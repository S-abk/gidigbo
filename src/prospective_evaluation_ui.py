"""Streamlit UI for the local-only Prospective Forecast Performance Dashboard (M5B.2).

Strictly read-only presentation layer over M5B.1's ``ProspectiveEvaluationReport``.
Never creates, initializes, migrates, repairs, or modifies SQLite databases; never
triggers ``Predictor`` inference, model loading, training, dataset rebuilding, or
remote network requests.
"""
from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd
import streamlit as st

from src.prospective_comparison_ui import clear_comparison_state, render_comparison

from src.prospective_uncertainty import evaluate_uncertainty
from src.prospective_uncertainty_view import build_uncertainty_view
from src.forecast_ledger import LedgerError, MatchupCohort
from src.local_ledger import LocalLedgerConfig, current_utc_clock
from src.prospective_evaluation import (
    CALIBRATION_GAP_CONVENTION,
    DEFAULT_PRIMARY_COHORT,
    EvaluationConfig,
    EvaluationError,
    ForecastSelectionPolicy,
    LOG_LOSS_CLIP_EPS,
    MULTICLASS_BRIER_CONVENTION,
    ProspectiveEvaluationReport,
    evaluate_prospective_ledger,
)
from src.prospective_evaluation_view import (
    ALL_OPTION,
    AUDIT_STATUS_LABELS,
    AUDIT_STATUS_OPTIONS,
    ActiveEvaluationSummary,
    COHORT_MODE_COMBINED,
    COHORT_MODE_LABELS,
    COHORT_MODE_OPTIONS,
    DashboardErrorView,
    DashboardFilterOptions,
    POLICY_DESCRIPTIONS,
    POLICY_LABELS,
    POLICY_OPTIONS,
    UNAVAILABLE_DISPLAY,
    build_calibration_figure,
    build_calibration_table_rows,
    build_calibration_warnings,
    build_cohort_comparison_rows,
    build_combined_cohort_row,
    build_coverage_overview,
    build_event_breakdown_rows,
    build_exclusion_summary_rows,
    build_matchup_detail_view,
    build_method_class_breakdown,
    build_method_confusion_rows,
    build_method_exclusion_rows,
    build_provenance_view,
    build_scope_overview,
    classify_empty_state,
    classify_evaluation_error,
    extract_filter_options,
    filter_audit_matchups,
    format_accuracy_with_denom,
    format_audit_table_row,
    format_metric_float,
    format_metric_pct,
    format_short_hash,
    paginate_sequence,
    resolve_active_summary,
    sanitize_filter_selections,
)

__all__ = [
    "FORECAST_PERF_SESSION_KEYS",
    "clear_forecast_performance_session_state",
    "render_forecast_performance_tab",
]

FORECAST_PERF_SESSION_KEYS: tuple[str, ...] = (
    "forecast_perf_state",
    "perf_policy",
    "perf_cohort",
    "perf_event",
    "perf_model_version",
    "perf_model_fp",
    "perf_scope_signature",
    "perf_event_page_size",
    "perf_event_page",
    "perf_audit_status",
    "perf_audit_search",
    "perf_audit_page_size",
    "perf_audit_page",
    "perf_audit_matchup",
    "perf_audit_filter_signature",
)


def clear_forecast_performance_session_state(state: Any) -> None:
    """Clear all Forecast Performance dashboard session-state keys safely."""
    clear_comparison_state(state)
    for key in FORECAST_PERF_SESSION_KEYS:
        state.pop(key, None)


def _reset_dashboard_filters() -> None:
    """Reset dashboard scope and audit filters back to their canonical defaults."""
    st.session_state["perf_policy"] = ForecastSelectionPolicy.FIRST_ELIGIBLE.value
    st.session_state["perf_cohort"] = DEFAULT_PRIMARY_COHORT.value
    st.session_state["perf_event"] = ALL_OPTION
    st.session_state["perf_model_version"] = ALL_OPTION
    st.session_state["perf_model_fp"] = ALL_OPTION
    st.session_state["perf_event_page"] = 1
    st.session_state["perf_audit_status"] = "active_scope"
    st.session_state["perf_audit_search"] = ""
    st.session_state["perf_audit_page"] = 1
    st.session_state.pop("perf_audit_matchup", None)
    st.session_state.pop("perf_scope_signature", None)
    st.session_state.pop("perf_audit_filter_signature", None)


def _build_evaluation_config(
    *,
    policy_val: str,
    cohort_mode: str,
    event_val: str,
    version_val: str,
    fp_val: str,
) -> EvaluationConfig:
    is_combined = cohort_mode == COHORT_MODE_COMBINED
    primary_cohort = DEFAULT_PRIMARY_COHORT if is_combined else MatchupCohort(cohort_mode)
    return EvaluationConfig(
        policy=ForecastSelectionPolicy(policy_val),
        primary_cohort=primary_cohort,
        include_combined_summary=is_combined,
        event_ids=None if event_val == ALL_OPTION else (event_val,),
        model_versions=None if version_val == ALL_OPTION else (version_val,),
        model_artifact_fingerprints=None if fp_val == ALL_OPTION else (fp_val,),
    )


def _ledger_source_caption(ledger_cfg: LocalLedgerConfig) -> str:
    if ledger_cfg.db_path is None:
        return "Ledger source: unconfigured"
    name = ledger_cfg.db_path.name or "forecasts.sqlite3"
    mode = "server-configured local path" if ledger_cfg.using_custom_path else "default local path"
    return f"Read-only local ledger: `{name}` ({mode})"


def _render_error_view(err: DashboardErrorView) -> None:
    body = f"**{err.title}**\n\n{err.message}\n\n{err.recovery_hint}"
    if err.level == "info":
        st.info(body)
    elif err.level == "warning":
        st.warning(body)
    else:
        st.error(body)


def _render_dashboard_header(ledger_cfg: LocalLedgerConfig) -> None:
    st.markdown("#### Forecast performance (prospective local evaluation)")
    st.caption(
        "Evaluates immutable pre-event forecasts recorded in your local SQLite ledger against "
        "settled real-world outcomes. This prospective benchmark is separate from the historical "
        "held-out backtest in **Model Performance** and never alters the database or invokes model inference."
    )
    st.caption(_ledger_source_caption(ledger_cfg))


def _evaluate_fresh_report(
    ledger_cfg: LocalLedgerConfig,
    cfg: EvaluationConfig,
) -> tuple[ProspectiveEvaluationReport | None, DashboardErrorView | None]:
    assert ledger_cfg.db_path is not None
    try:
        report = evaluate_prospective_ledger(
            ledger_cfg.db_path,
            cfg,
            clock=current_utc_clock,
        )
    except (LedgerError, EvaluationError, sqlite3.Error, OSError) as exc:
        return None, classify_evaluation_error(exc, db_path=ledger_cfg.db_path)
    except Exception as exc:  # pragma: no cover - defensive fail-closed guard
        return None, classify_evaluation_error(exc, db_path=ledger_cfg.db_path)
    return report, None


def _render_controls(
    *,
    filter_options: DashboardFilterOptions,
    policy_val: str,
    cohort_mode: str,
    event_val: str,
    version_val: str,
    fp_val: str,
    generated_at_utc: str,
    reset_notices: tuple[str, ...],
) -> None:
    event_choices = [ALL_OPTION, *filter_options.event_ids]
    event_label_map = {ALL_OPTION: "All recorded events", **{e.event_id: e.label for e in filter_options.events}}

    version_choices = [ALL_OPTION, *filter_options.model_versions]
    version_label_map = {ALL_OPTION: "All model versions", **{v: f"v{v}" for v in filter_options.model_versions}}

    fp_choices = [ALL_OPTION, *filter_options.model_fingerprints]
    fp_label_map = {
        ALL_OPTION: "All model fingerprints",
        **{opt.fingerprint: opt.label for opt in filter_options.fingerprint_options},
    }

    st.session_state["perf_policy"] = policy_val
    st.session_state["perf_cohort"] = cohort_mode
    st.session_state["perf_event"] = event_val
    st.session_state["perf_model_version"] = version_val
    st.session_state["perf_model_fp"] = fp_val

    has_non_default = any((
        policy_val != ForecastSelectionPolicy.FIRST_ELIGIBLE.value,
        cohort_mode != DEFAULT_PRIMARY_COHORT.value,
        event_val != ALL_OPTION,
        version_val != ALL_OPTION,
        fp_val != ALL_OPTION,
    ))

    with st.container(border=True):
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns([3, 4, 2, 2], vertical_alignment="bottom")
        with r1_c1:
            st.selectbox(
                "Forecast selection policy",
                list(POLICY_OPTIONS),
                key="perf_policy",
                format_func=POLICY_LABELS.get,
                help=(
                    "First eligible uses each matchup's earliest qualifying pre-cutoff forecast "
                    "(anti-cherry-picking default). Latest eligible uses the final qualifying "
                    "pre-cutoff forecast. Each matchup contributes at most one observation."
                ),
            )
        with r1_c2:
            st.selectbox(
                "Evaluation cohort",
                list(COHORT_MODE_OPTIONS),
                key="perf_cohort",
                format_func=COHORT_MODE_LABELS.get,
                help=(
                    "Known with history is the default primary benchmark. Non-primary cohorts are "
                    "kept segregated unless Combined all cohorts is explicitly selected."
                ),
            )
        with r1_c3:
            st.button(
                "Refresh evaluation",
                key="perf_refresh_btn",
                icon=":material/refresh:",
                width="stretch",
                help="Re-read a fresh read-only snapshot from the local SQLite ledger.",
            )
        with r1_c4:
            st.button(
                "Reset filters",
                key="perf_reset_filters_btn",
                width="stretch",
                disabled=not has_non_default,
                on_click=_reset_dashboard_filters,
            )

        st.caption(POLICY_DESCRIPTIONS.get(policy_val, ""))

        r2_c1, r2_c2, r2_c3 = st.columns([4, 2, 4])
        with r2_c1:
            st.selectbox(
                "Recorded event",
                event_choices,
                key="perf_event",
                format_func=lambda v: event_label_map.get(v, str(v)),
                help="Post-selection filter: never switches a matchup to another forecast revision.",
            )
        with r2_c2:
            st.selectbox(
                "Model version",
                version_choices,
                key="perf_model_version",
                format_func=lambda v: version_label_map.get(v, str(v)),
                help="Post-selection filter on the selected forecast's recorded model version.",
            )
        with r2_c3:
            st.selectbox(
                "Model fingerprint",
                fp_choices,
                key="perf_model_fp",
                format_func=lambda v: fp_label_map.get(v, str(v)),
                help="Post-selection filter on the selected forecast's exact SHA-256 artifact fingerprint.",
            )

        scope_parts = [
            f"Policy: **{POLICY_LABELS.get(policy_val, policy_val)}**",
            f"Cohort: **{COHORT_MODE_LABELS.get(cohort_mode, cohort_mode)}**",
            f"Event: **{event_label_map.get(event_val, event_val)}**",
        ]
        if version_val != ALL_OPTION:
            scope_parts.append(f"Model version: **v{version_val}**")
        if fp_val != ALL_OPTION:
            scope_parts.append(f"Fingerprint: **`{format_short_hash(fp_val, 12)}`**")
        scope_parts.append(f"Report generated (UTC): `{generated_at_utc}`")
        st.caption(" · ".join(scope_parts))

    for notice in reset_notices:
        st.info(notice)


def _render_overview_section(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> dict[str, Any]:
    cov = build_coverage_overview(report)
    scope = build_scope_overview(report, active_summary, cohort_mode)
    empty_banner = classify_empty_state(report, active_summary, cohort_mode)

    # Area A: Ledger-wide operational coverage
    st.markdown("##### Ledger-wide operational coverage")
    st.caption(
        "Unfiltered totals across the entire local SQLite ledger (independent of cohort, event, "
        "or model filters). One unique matchup contributes at most one observation per policy."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Unique matchups", cov["total_unique_matchups"])
    c2.metric("Forecast revisions", cov["total_forecast_revisions"])
    c3.metric("Pending outcomes", cov["all_pending_outcomes"])
    c4.metric(
        "Completed competitive",
        cov["all_completed_competitive_outcomes"],
        help=(
            f"Win: {cov['all_win_outcomes']} · Draw: {cov['all_draw_outcomes']} · "
            f"No contest: {cov['all_no_contest_outcomes']}"
        ),
    )
    c5.metric(
        "Cancelled / Replaced",
        cov["cancelled_and_replaced"],
        help=(
            f"Cancelled: {cov['all_cancelled_outcomes']} · "
            f"Opponent replaced: {cov['all_opponent_replaced_outcomes']}"
        ),
    )
    st.caption(
        f"Events recorded: **{cov['total_recorded_events']}** · "
        f"Outcome revisions: **{cov['total_outcome_revisions']}** "
        f"({cov['matchups_with_outcome_corrections']} matchup(s) with corrections) · "
        f"Matchups with qualifying forecast: **{cov['matchups_with_qualifying_forecast']}** · "
        f"Without qualifying forecast: **{cov['matchups_without_qualifying_forecast']}**"
    )

    # Area B: Active evaluation scope
    st.markdown("##### Active evaluation scope")
    st.caption(
        f"Scope: **{scope['cohort_label']}** · Policy: **{scope['policy_label']}** · "
        f"Qualifying in scope: **{scope['qualifying_in_scope']}** "
        f"(**{scope['evaluated_count']}** evaluated, **{scope['pending_in_scope']}** pending)"
    )

    if empty_banner is not None:
        if empty_banner.level == "warning":
            st.warning(f"**{empty_banner.title}.** {empty_banner.message}")
        else:
            st.info(f"**{empty_banner.title}.** {empty_banner.message}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Evaluated wins",
        f"{scope['evaluated_count']} / {scope['qualifying_in_scope']}",
        help="Competitive win observations scored out of total qualifying matchups in the active scope.",
    )
    m2.metric(
        "Directional accuracy",
        scope["directional_accuracy_display"],
        help=(
            f"Share of non-tie favorite picks that won (denominator excludes exact 50/50 ties). "
            f"Random expectation: {scope['neutral_directional_display']}."
        ),
    )
    m3.metric(
        "Brier score",
        scope["brier_score_display"],
        help=(
            f"Mean squared error of recorded winner probability. Lower is better. "
            f"Neutral 50/50 baseline: {scope['neutral_brier_display']}."
        ),
    )
    m4.metric(
        "Log loss",
        scope["log_loss_display"],
        help=(
            f"Mean natural negative log probability of the actual winner (clipped at {LOG_LOSS_CLIP_EPS:g}). "
            f"Lower is better. Neutral 50/50 baseline: {scope['neutral_log_loss_display']} (ln 2)."
        ),
    )
    m5.metric(
        "Brier skill score",
        scope["brier_skill_display"],
        help=(
            f"1 − (Brier / {scope['neutral_brier_display']}). Neutral baseline: {scope['neutral_bss_display']}. "
            "Positive improves on neutral 50/50 error; negative indicates worse probabilistic error."
        ),
    )

    tie_note = (
        f" · Exact 50/50 directional ties: **{scope['directional_tie_count']}** "
        "(excluded from directional accuracy and favorite confidence; retained in Brier and log loss)"
        if scope["directional_tie_count"] > 0
        else " · Exact 50/50 directional ties: **0**"
    )
    st.caption(
        f"Mean favorite confidence: **{scope['mean_favorite_confidence_display']}** "
        f"(n = {scope['accuracy_denominator']} directional){tie_note}"
    )
    st.caption(
        f"Neutral reference baselines — Random directional: **{scope['neutral_directional_display']}** · "
        f"Binary Brier: **{scope['neutral_brier_display']}** · "
        f"Binary log loss: **{scope['neutral_log_loss_display']}** (ln 2) · "
        f"Brier skill: **{scope['neutral_bss_display']}**. "
        "Lower Brier score and log loss are better. Prospective metrics summarize probabilistic error "
        "only and do not indicate betting profitability or statistically established superiority."
    )

    excl_rows = build_exclusion_summary_rows(report, active_summary, cohort_mode)
    counts = active_summary.counts
    non_win_in_scope = (
        counts.excluded_draw
        + counts.excluded_no_contest
        + counts.excluded_cancelled
        + counts.excluded_opponent_replaced
    )
    cls_counts = report.coverage.classification_counts
    st.caption(
        f"Exclusion overview — In scope: **{counts.pending_outcomes}** pending, "
        f"**{non_win_in_scope}** non-win/non-occurring · "
        f"Other exclusions: **{cls_counts.excluded_cohort if cohort_mode != COHORT_MODE_COMBINED else 0}** other cohort, "
        f"**{cls_counts.excluded_reporting_filter}** filtered out, "
        f"**{cls_counts.excluded_no_qualifying_forecast}** without qualifying forecast, "
        f"**{scope['invalid_count']}** invalid record(s)."
    )
    with st.expander("Detailed coverage & exclusion accounting", expanded=False):
        st.caption(
            "Pending outcomes, non-win results (draws, no contests, cancellations, replacements), "
            "and segregated cohorts are normal evaluation exclusions rather than ledger errors."
        )
        st.dataframe(pd.DataFrame(excl_rows), hide_index=True, width="stretch")

    return {
        "coverage": cov,
        "scope": scope,
        "empty_banner": empty_banner,
    }


def _render_uncertainty_section(report: ProspectiveEvaluationReport, cohort_mode: str) -> None:
    st.divider()
    st.markdown("##### Statistical uncertainty")
    combined = cohort_mode == COHORT_MODE_COMBINED
    try:
        result = evaluate_uncertainty(
            report, cohort=None if combined else MatchupCohort(cohort_mode), combined=combined,
        )
    except ValueError:
        st.warning("Uncertainty is unavailable for this snapshot. Refresh evaluation to retry.")
        return

    view = build_uncertainty_view(result)
    st.dataframe(pd.DataFrame(view.rows), hide_index=True, width="stretch")
    if view.notes:
        st.caption(" ".join(view.notes))
    st.caption(view.wilson)
    with st.expander("How to read these intervals", expanded=False):
        st.write(view.method)
        st.dataframe(pd.DataFrame(view.replicates), hide_index=True, width="stretch")
        st.write(
            "Higher accuracy means more correct picks. Exact 50/50 forecasts count only toward "
            "probability scores. Lower Brier and natural log loss are better. Higher Brier skill "
            "is better, with zero matching a constant 50/50 forecast. Wilson treats each "
            "directional pick independently and can be available even for one event. "
            "Missing intervals or no bootstrap spread do not establish poor performance or certainty."
        )


def _render_calibration_section(active_summary: ActiveEvaluationSummary) -> bool:
    st.divider()
    st.markdown("##### Calibration (favorite confidence)")
    cal = active_summary.calibration
    st.caption(
        "Evaluates predicted favorite confidence max(P(A), P(B)) against observed favorite win rate "
        "across fixed 5% bands (distinct from Fighter-A orientation calibration). "
        f"Gap convention: `{CALIBRATION_GAP_CONVENTION}` (positive = underconfident, negative = overconfident)."
    )

    ece_display = (
        f"{format_metric_float(cal.expected_calibration_error, 4)} "
        f"({cal.expected_calibration_error * 100.0:.1f} pp)"
        if cal.expected_calibration_error is not None
        else UNAVAILABLE_DISPLAY
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Directional observations", cal.evaluated_directional_count)
    k2.metric(
        "Excluded 50/50 ties",
        cal.excluded_directional_tie_count,
        help="Exact 50/50 predictions have no favorite and are excluded from calibration bands.",
    )
    k3.metric(
        "Expected calibration error (ECE)",
        ece_display,
        help="Sample-weighted mean absolute gap across populated favorite-confidence bands. Lower is better.",
    )

    for warning_msg in build_calibration_warnings(cal):
        st.warning(warning_msg)

    fig = build_calibration_figure(cal)
    if fig is None:
        if cal.excluded_directional_tie_count > 0:
            st.info(
                "No directional observations are available for the reliability diagram because all "
                f"{cal.excluded_directional_tie_count} evaluated win observation(s) are exact 50/50 ties."
            )
        else:
            st.info(
                "No directional evaluated observations exist in the active scope yet. "
                "The reliability diagram will appear once competitive win outcomes with a predicted favorite are settled."
            )
    else:
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Points are plotted at each populated band's actual mean predicted favorite probability "
            "(never bin midpoints). Empty bands are omitted from the plot and never bridged."
        )

    cal_rows = build_calibration_table_rows(cal)
    st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")
    return fig is not None


def _render_breakdowns_section(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> int:
    st.divider()
    st.markdown("##### Breakdowns")

    # A. Fighter-history cohorts
    st.markdown("**Fighter-history cohorts**")
    st.caption(
        "Segregated performance across the three fighter-history cohorts under the active policy, "
        "event, and model filters. Known with history is the default primary benchmark."
    )
    cohort_rows = build_cohort_comparison_rows(report)
    st.dataframe(pd.DataFrame(cohort_rows), hide_index=True, width="stretch")

    combined_row = build_combined_cohort_row(report)
    if combined_row is not None and cohort_mode == COHORT_MODE_COMBINED:
        st.caption(
            "Explicitly requested pooled total (kept separate from the segregated primary benchmark above):"
        )
        st.dataframe(pd.DataFrame([combined_row]), hide_index=True, width="stretch")

    # B. Event-level performance
    st.markdown("**Event-level performance (active scope)**")
    event_rows = build_event_breakdown_rows(report, active_summary)
    if not event_rows:
        st.info("No events contain qualifying matchups in the active evaluation scope.")
    else:
        ec1, ec2, _ = st.columns([2, 2, 6])
        with ec1:
            if st.session_state.get("perf_event_page_size") not in (10, 25, 50):
                st.session_state["perf_event_page_size"] = 10
            ev_page_size = st.selectbox("Events per page", [10, 25, 50], key="perf_event_page_size")

        req_ev_page = int(st.session_state.get("perf_event_page") or 1)
        ev_slice = paginate_sequence(event_rows, page=req_ev_page, page_size=int(ev_page_size))
        ev_page_choices = list(range(1, ev_slice.total_pages + 1))
        if st.session_state.get("perf_event_page") not in ev_page_choices:
            st.session_state["perf_event_page"] = ev_slice.page

        with ec2:
            cur_ev_page = st.selectbox(
                "Event page",
                ev_page_choices,
                key="perf_event_page",
                format_func=lambda p: f"Page {p} of {ev_slice.total_pages}",
            )
        if int(cur_ev_page) != ev_slice.page:
            ev_slice = paginate_sequence(event_rows, page=int(cur_ev_page), page_size=int(ev_page_size))

        st.caption(
            f"Showing events {ev_slice.start_index}–{ev_slice.end_index} of {ev_slice.total_items} "
            "in the active scope (computed from the same evaluation snapshot; pending events remain visible)."
        )
        ev_table = [
            {
                "Event": item.event_name,
                "Scheduled date": item.scheduled_date,
                "In scope": item.in_scope_matchups,
                "Evaluated": item.evaluated_count,
                "Pending": item.pending_count,
                "Other excl.": item.other_excluded_count,
                "Directional accuracy": format_accuracy_with_denom(
                    item.winner_metrics.directional_accuracy,
                    item.winner_metrics.correct_directional_count,
                    item.winner_metrics.accuracy_denominator,
                ),
                "Brier score": format_metric_float(item.winner_metrics.brier_score, 4),
                "Log loss": format_metric_float(item.winner_metrics.log_loss, 4),
            }
            for item in ev_slice.items
        ]
        st.dataframe(pd.DataFrame(ev_table), hide_index=True, width="stretch")

    # C. Method-of-victory performance
    st.markdown("**Method-of-victory performance (overall fight method)**")
    mm = active_summary.method_metrics
    wm = active_summary.winner_metrics
    m_nb = mm.neutral_baselines
    st.caption(
        "Scores fight-level overall method probabilities (`KO/TKO`, `SUB`, `DEC`) — distinct from "
        "fighter-specific conditional (`given_a_wins`/`given_b_wins`) or six-way joint probabilities. "
        "Method denominators can be smaller than winner denominators when a forecast omits method "
        "probabilities or an official win ends by DQ, OTHER, or an unrecorded method."
    )

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric(
        "Method-eligible",
        f"{mm.observation_count} / {wm.observation_count}",
        help="Evaluated competitive wins with both valid overall method probabilities and KO/TKO, SUB, or DEC outcome.",
    )
    mc2.metric(
        "Top-method accuracy",
        format_accuracy_with_denom(mm.top_method_accuracy, mm.correct_method_count, mm.accuracy_denominator),
        help=(
            f"Share of non-tie top-method predictions matching the actual method. "
            f"Uniform 3-class baseline: {format_metric_pct(m_nb.top_method_accuracy, 1)}."
        ),
    )
    mc3.metric(
        "Method ties",
        mm.method_tie_count,
        help="Method-eligible fights where 2+ methods tied for the highest predicted probability (excluded from top-method accuracy; retained in Brier and log loss).",
    )
    mc4.metric(
        "Multiclass Brier",
        format_metric_float(mm.multiclass_brier_score, 4),
        help=(
            f"Sum of squared errors over (KO/TKO, SUB, DEC), range [0, 2]; lower is better. "
            f"Uniform 3-class baseline: {format_metric_float(m_nb.multiclass_brier_score, 4)} (2/3). "
            "Do not compare directly to the binary 0.25 winner Brier baseline."
        ),
    )
    mc5.metric(
        "Multiclass log loss",
        format_metric_float(mm.multiclass_log_loss, 4),
        help=(
            f"Mean natural negative log probability assigned to the actual method. Lower is better. "
            f"Uniform 3-class baseline: {format_metric_float(m_nb.multiclass_log_loss, 4)} (ln 3)."
        ),
    )
    st.caption(
        f"Uniform 3-class baselines — Accuracy: **{format_metric_pct(m_nb.top_method_accuracy, 1)}** · "
        f"Multiclass Brier (`{MULTICLASS_BRIER_CONVENTION}`, range [0, 2]): "
        f"**{format_metric_float(m_nb.multiclass_brier_score, 4)}** (not comparable to binary winner Brier 0.25) · "
        f"Multiclass log loss: **{format_metric_float(m_nb.multiclass_log_loss, 4)}** (ln 3)."
    )

    if mm.observation_count == 0:
        if wm.observation_count == 0:
            st.info(
                "No method-of-victory observations are available yet because 0 competitive wins have been "
                "evaluated in the active scope."
            )
        else:
            st.info(
                f"0 of {wm.observation_count} evaluated winner observation(s) are method-eligible "
                f"({mm.excluded_from_winner_count} excluded from method scoring; winner metrics remain unaffected)."
            )
    else:
        class_rows = build_method_class_breakdown(report, active_summary)
        class_df = pd.DataFrame([
            {
                "Method category": r.method_label,
                "Avg predicted (overall)": format_metric_pct(r.mean_predicted_prob, 1),
                "Actual outcomes": r.actual_count,
                "Actual share": format_metric_pct(r.actual_share, 1),
                "Predicted top": r.predicted_top_count,
                "Hit rate when pred top": format_accuracy_with_denom(
                    r.precision_when_predicted_top,
                    r.correct_when_predicted_top,
                    r.predicted_top_count,
                ),
                "Actual share pred top": format_accuracy_with_denom(
                    r.recall_of_actual,
                    r.correct_when_predicted_top,
                    r.actual_count,
                ),
            }
            for r in class_rows
        ])
        st.dataframe(class_df, hide_index=True, width="stretch")

        conf_rows = build_method_confusion_rows(report, active_summary)
        if conf_rows:
            st.caption("Actual vs. predicted top overall method (rows = actual outcome, columns = predicted top method):")
            st.dataframe(pd.DataFrame(conf_rows), hide_index=True, width="stretch")

    excl_method_rows = build_method_exclusion_rows(mm)
    if excl_method_rows:
        st.caption(
            f"Method exclusions among evaluated winners: **{mm.excluded_from_winner_count}** "
            "(unavailable or unmodelled method data never excludes a valid winner observation)."
        )
        st.dataframe(pd.DataFrame(excl_method_rows), hide_index=True, width="stretch")
    else:
        st.caption(f"Method exclusions among evaluated winners: **{mm.excluded_from_winner_count}**.")

    return len(event_rows)


def _render_audit_detail_panel(
    matchup,
    *,
    policy: ForecastSelectionPolicy,
    active_cohort_mode: str,
) -> None:
    d = build_matchup_detail_view(matchup, policy=policy, active_cohort_mode=active_cohort_mode)
    with st.container(border=True):
        st.markdown(f"**{d.matchup_title}** · {d.event_name} (`{d.scheduled_date}`)")
        st.caption(f"Status: **{d.evaluation_status_label}** · Selection policy: **{d.policy_label}**")

        if d.is_reversed_orientation:
            st.info(
                "Reversed corner orientation recorded on the selected forecast: Fighter A and Fighter B "
                "appear in reverse order relative to canonical fighter IDs. Winner identity and probabilities "
                "are scored strictly by stable fighter ID."
            )

        left, right = st.columns(2)
        with left:
            st.markdown("**Recorded forecast & participants**")
            if d.has_selected_forecast:
                fa_line = f"{d.fighter_a_name} (`{d.fighter_a_id}`) — **{d.prob_a_display}**"
                fb_line = f"{d.fighter_b_name} (`{d.fighter_b_id}`) — **{d.prob_b_display}**"
            else:
                fa_line = f"Canonical fighter 1: `{d.canonical_fighter_1_id}` ({UNAVAILABLE_DISPLAY} no qualifying forecast)"
                fb_line = f"Canonical fighter 2: `{d.canonical_fighter_2_id}` ({UNAVAILABLE_DISPLAY} no qualifying forecast)"

            st.markdown(
                f"- **Fighter A (recorded):** {fa_line}\n"
                f"- **Fighter B (recorded):** {fb_line}\n"
                f"- **Orientation:** {d.orientation_label}\n"
                f"- **Selected forecast revision:** {d.selected_forecast_revision_display}\n"
                f"- **Bout context:** {d.bout_context_display}\n"
                f"- **Cohort:** {d.cohort_display}\n"
                f"- **Method probabilities (overall):** {d.method_probs_display}"
            )

        with right:
            st.markdown("**Outcome & metric contributions**")
            outcome_lines = [
                f"- **Outcome revision:** {d.outcome_revision_display}",
                f"- **Predicted winner:** {d.predicted_winner_display} ({d.confidence_display})",
                f"- **Actual outcome:** {d.actual_outcome_display}",
                f"- **Actual winner:** {d.actual_winner_display}",
                f"- **Winner directional result:** {d.winner_directional_display}",
                f"- **Winner Brier / Log loss:** `{d.winner_brier_display}` / `{d.winner_log_loss_display}`",
                f"- **Method status:** {d.method_status_display}",
                f"- **Predicted / Actual method:** {d.predicted_method_display} / {d.actual_method_display}",
                f"- **Method Brier / Log loss:** `{d.method_brier_display}` / `{d.method_log_loss_display}`",
            ]
            if d.is_outcome_corrected:
                outcome_lines.append(
                    f"- **Correction reason:** {d.outcome_correction_reason or UNAVAILABLE_DISPLAY}"
                )
            st.markdown("\n".join(outcome_lines))

        if d.exclusion_reasons_display:
            st.caption(
                "Eligibility / exclusion notes: " + " · ".join(d.exclusion_reasons_display)
            )

        with st.expander("Technical IDs, provenance & raw metadata", expanded=False):
            t1, t2 = st.columns(2)
            with t1:
                st.markdown(
                    f"- **Matchup ID:** `{d.matchup_id}`\n"
                    f"- **Event ID:** `{d.event_id}`\n"
                    f"- **Canonical fighter IDs:** `{d.canonical_fighter_1_id}` / `{d.canonical_fighter_2_id}`\n"
                    f"- **Selected forecast ID:** `{d.selected_forecast_id or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Forecast recorded (UTC):** `{d.selected_forecast_recorded_utc or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Eligibility cutoff (UTC):** `{d.selected_forecast_cutoff_utc or UNAVAILABLE_DISPLAY}` "
                    f"(`{d.selected_forecast_cutoff_source or UNAVAILABLE_DISPLAY}`)\n"
                    f"- **Exact stored P(A) / P(B):** `{d.prob_a_exact}` / `{d.prob_b_exact}`"
                )
            with t2:
                st.markdown(
                    f"- **Latest outcome ID:** `{d.outcome_id or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Outcome recorded (UTC):** `{d.outcome_recorded_utc or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Earliest outcome (UTC):** `{d.first_outcome_recorded_utc or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Outcome source ref:** `{d.outcome_source_ref or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Replacement matchup ID:** `{d.replacement_matchup_id or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Model:** `{d.model_type or UNAVAILABLE_DISPLAY}` v`{d.model_version or UNAVAILABLE_DISPLAY}` "
                    f"(`{d.model_fingerprint or UNAVAILABLE_DISPLAY}`)\n"
                    f"- **Dataset commit:** `{d.data_source_commit or UNAVAILABLE_DISPLAY}` "
                    f"(fights ≤ `{d.latest_historical_fight_date or UNAVAILABLE_DISPLAY}`, "
                    f"as-of `{d.predictor_as_of_date or UNAVAILABLE_DISPLAY}`)\n"
                    f"- **App revision:** `{d.app_git_revision or UNAVAILABLE_DISPLAY}`\n"
                    f"- **Raw exclusion codes:** `{', '.join(d.raw_exclusion_reasons) if d.raw_exclusion_reasons else 'none'}`"
                )


def _render_audit_section(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> dict[str, Any]:
    st.divider()
    st.markdown("##### Forecast audit")
    st.caption(
        "Inspect individual reviewed, pending, and excluded matchups strictly read-only. "
        "Search and status controls below affect **only this audit table** — they do not change "
        "the aggregate evaluation metrics above."
    )

    if st.session_state.get("perf_audit_status") not in AUDIT_STATUS_OPTIONS:
        st.session_state["perf_audit_status"] = "active_scope"
    if st.session_state.get("perf_audit_page_size") not in (10, 25, 50):
        st.session_state["perf_audit_page_size"] = 10

    a1, a2, a3, a4 = st.columns([3, 3, 2, 2])
    with a1:
        audit_status = st.selectbox(
            "Audit status filter (audit table only)",
            list(AUDIT_STATUS_OPTIONS),
            key="perf_audit_status",
            format_func=AUDIT_STATUS_LABELS.get,
        )
    with a2:
        audit_search = st.text_input(
            "Search audit table",
            key="perf_audit_search",
            placeholder="Fighter name/ID, event, or matchup ID",
        )
    with a3:
        audit_page_size = st.selectbox(
            "Audit rows per page",
            [10, 25, 50],
            key="perf_audit_page_size",
        )

    audit_filter_sig = (audit_status, audit_search.strip().lower())
    if st.session_state.get("perf_audit_filter_signature") != audit_filter_sig:
        st.session_state["perf_audit_filter_signature"] = audit_filter_sig
        st.session_state["perf_audit_page"] = 1
        st.session_state.pop("perf_audit_matchup", None)

    matching = filter_audit_matchups(
        report,
        active_summary,
        status_filter=audit_status,
        search_query=audit_search,
    )

    req_page = int(st.session_state.get("perf_audit_page") or 1)
    page_slice = paginate_sequence(matching, page=req_page, page_size=int(audit_page_size))
    page_choices = list(range(1, page_slice.total_pages + 1))
    if st.session_state.get("perf_audit_page") not in page_choices:
        st.session_state["perf_audit_page"] = page_slice.page

    with a4:
        cur_page = st.selectbox(
            "Audit page",
            page_choices,
            key="perf_audit_page",
            format_func=lambda p: f"Page {p} of {page_slice.total_pages}",
        )
    if int(cur_page) != page_slice.page:
        page_slice = paginate_sequence(matching, page=int(cur_page), page_size=int(audit_page_size))

    if not page_slice.items:
        st.session_state.pop("perf_audit_matchup", None)
        if report.coverage.diagnostic_counts.total_unique_matchups == 0:
            st.info("No matchups are recorded in this ledger yet.")
        elif audit_search.strip():
            st.info("No matchups match the current audit search and status filter.")
        elif audit_status == "active_scope" and report.coverage.diagnostic_counts.total_unique_matchups > 0:
            st.info(
                "No matchups appear in the active evaluation scope. Switch **Audit status filter** to "
                "**Excluded matchups** or **All ledger matchups** above to inspect excluded records."
            )
        else:
            st.info("No matchups match the selected audit status filter.")
        return {
            "audit_total_matching": 0,
            "audit_page": 1,
            "audit_total_pages": 1,
            "visible_audit_matchup_ids": [],
            "selected_audit_matchup_id": None,
        }

    st.caption(
        f"Showing matchups {page_slice.start_index}–{page_slice.end_index} of {page_slice.total_items} "
        f"matching audit filter ({len(report.matchups)} unique matchup(s) total in ledger)."
    )
    table_rows = [format_audit_table_row(m, active_cohort_mode=cohort_mode) for m in page_slice.items]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    visible_ids = [m.matchup_id for m in page_slice.items]
    visible_map = {m.matchup_id: m for m in page_slice.items}
    if st.session_state.get("perf_audit_matchup") not in visible_map:
        st.session_state["perf_audit_matchup"] = visible_ids[0]

    def _audit_option_label(mid: str) -> str:
        item = visible_map[mid]
        row_preview = format_audit_table_row(item, active_cohort_mode=cohort_mode)
        return (
            f"{row_preview['Matchup']} · {item.scheduled_date} · "
            f"{row_preview['Evaluation status']} · {format_short_hash(mid, 12)}"
        )

    selected_mid = st.selectbox(
        "Inspect individual matchup (selected by stable matchup ID)",
        visible_ids,
        key="perf_audit_matchup",
        format_func=_audit_option_label,
    )
    _render_audit_detail_panel(
        visible_map[selected_mid],
        policy=report.policy,
        active_cohort_mode=cohort_mode,
    )

    return {
        "audit_total_matching": page_slice.total_items,
        "audit_page": page_slice.page,
        "audit_total_pages": page_slice.total_pages,
        "visible_audit_matchup_ids": visible_ids,
        "selected_audit_matchup_id": selected_mid,
    }


def _render_provenance_section(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> None:
    st.divider()
    pv = build_provenance_view(report, active_summary, cohort_mode)

    with st.expander("Provenance & methodology", expanded=False):
        st.markdown(
            f"- **Evaluation generated (UTC):** `{pv.generated_at_utc}`\n"
            f"- **Ledger schema version:** `v{pv.schema_version}`\n"
            f"- **Selection policy:** {pv.policy_label}\n"
            f"- **Active cohort scope:** {pv.cohort_scope_label}\n"
            f"- **Selected qualifying matchups in scope:** {pv.selected_matchup_count}\n"
            f"- **Evaluated winner observations in scope:** {pv.evaluated_winner_count}\n"
            f"- **Method-eligible observations in scope:** {pv.method_eligible_count}"
        )

        if pv.evaluated_mixed_model_warning:
            st.warning(pv.evaluated_mixed_model_warning)
        elif pv.selected_mixed_model_note:
            st.info(pv.selected_mixed_model_note)

        st.markdown("**Selected vs. evaluated provenance summary**")
        sel_p = pv.selected_provenance
        eval_p = pv.evaluated_provenance
        st.caption(
            f"Selected forecasts in scope: **{len(sel_p.model_fingerprints)}** model fingerprint(s), "
            f"**{len(sel_p.model_versions)}** version(s), **{len(sel_p.data_source_commits)}** dataset commit(s) · "
            f"Evaluated winner observations in scope: **{len(eval_p.model_fingerprints)}** model fingerprint(s), "
            f"**{len(eval_p.model_versions)}** version(s), **{len(eval_p.data_source_commits)}** dataset commit(s)."
        )

        if pv.model_rows:
            st.markdown("**Model contributions (selected vs. evaluated)**")
            st.dataframe(pd.DataFrame(pv.model_rows), hide_index=True, width="stretch")
        else:
            st.caption("No qualifying selected forecasts in the active scope to attribute to models.")

        if pv.dataset_rows:
            st.markdown("**Dataset & as-of provenance**")
            st.dataframe(pd.DataFrame(pv.dataset_rows), hide_index=True, width="stretch")

        st.markdown("**Full provenance identifiers (on demand)**")
        id_lines = [
            f"Model fingerprints: {', '.join(pv.full_model_fingerprints) or UNAVAILABLE_DISPLAY}",
            f"Model versions: {', '.join(sel_p.model_versions) or UNAVAILABLE_DISPLAY}",
            f"Dataset source commits: {', '.join(pv.full_data_source_commits) or UNAVAILABLE_DISPLAY}",
            f"Historical fight data through: {', '.join(sel_p.latest_historical_fight_dates) or UNAVAILABLE_DISPLAY}",
            f"Predictor as-of dates: {', '.join(sel_p.predictor_as_of_dates) or UNAVAILABLE_DISPLAY}",
            f"Application git revisions: {', '.join(pv.full_app_git_revisions) or UNAVAILABLE_DISPLAY}",
        ]
        st.code("\n".join(id_lines), language="text")

        st.markdown("**Methodology notes**")
        st.caption(
            "1. Every metric uses immutable pre-event probabilities recorded before the eligibility cutoff "
            "and earliest recorded outcome—never recomputed with current models. "
            "2. Each unique matchup contributes at most one observation per selection policy; reporting filters "
            "apply strictly post-selection without switching revisions. "
            "3. Winner Brier and log loss evaluate the recorded probability assigned to the actual winner by "
            "stable fighter ID, guaranteeing fighter-reversal symmetry. "
            "4. Exact ties are excluded from directional/top-method accuracy and favorite calibration while "
            "retained in Brier score and log loss. "
            "5. All reads run inside one read-only SQLite snapshot transaction (`?mode=ro`, `PRAGMA query_only=ON`)."
        )


def render_forecast_performance_tab(ledger_cfg: LocalLedgerConfig) -> None:
    """Render the local-only, read-only Prospective Forecast Performance dashboard tab."""
    _render_dashboard_header(ledger_cfg)

    if not ledger_cfg.enabled:
        clear_forecast_performance_session_state(st.session_state)
        st.info("Local forecast ledger features are disabled.")
        return

    if ledger_cfg.config_error or ledger_cfg.db_path is None:
        clear_forecast_performance_session_state(st.session_state)
        st.session_state["forecast_perf_state"] = {
            "is_ready": False,
            "state": "config_error",
            "has_report": False,
            "generated_at_utc": None,
        }
        st.error(ledger_cfg.config_error or "Local forecast ledger path configuration is invalid.")
        return

    view = st.radio("Performance view", ("Performance overview", "Compare models"),
                    horizontal=True, key="paired_view", label_visibility="collapsed")
    if view == "Compare models":
        st.session_state.pop("forecast_perf_state", None)
        render_comparison(ledger_cfg.db_path)
        return

    # 1. Read active control state (sanitizing static enum values).
    policy_val = st.session_state.get("perf_policy")
    if policy_val not in POLICY_OPTIONS:
        policy_val = ForecastSelectionPolicy.FIRST_ELIGIBLE.value

    cohort_mode = st.session_state.get("perf_cohort")
    if cohort_mode not in COHORT_MODE_OPTIONS:
        cohort_mode = DEFAULT_PRIMARY_COHORT.value

    event_val = st.session_state.get("perf_event")
    if not isinstance(event_val, str) or not event_val.strip():
        event_val = ALL_OPTION

    version_val = st.session_state.get("perf_model_version")
    if not isinstance(version_val, str) or not version_val.strip():
        version_val = ALL_OPTION

    fp_val = st.session_state.get("perf_model_fp")
    if not isinstance(fp_val, str) or not fp_val.strip():
        fp_val = ALL_OPTION

    # 2. Evaluate a fresh consistent read-only snapshot (never cache stale reports).
    try:
        cfg = _build_evaluation_config(
            policy_val=policy_val,
            cohort_mode=cohort_mode,
            event_val=event_val,
            version_val=version_val,
            fp_val=fp_val,
        )
    except Exception as exc:
        err = classify_evaluation_error(exc, db_path=ledger_cfg.db_path)
        st.session_state["forecast_perf_state"] = {
            "is_ready": False,
            "state": err.state_code,
            "has_report": False,
            "generated_at_utc": None,
        }
        _render_error_view(err)
        st.button("Reset filters & retry", key="perf_error_reset_btn", on_click=_reset_dashboard_filters)
        return

    report, err = _evaluate_fresh_report(ledger_cfg, cfg)
    if err is not None or report is None:
        st.session_state["forecast_perf_state"] = {
            "is_ready": False,
            "state": "unexpected_error" if err is None else err.state_code,
            "has_report": False,
            "generated_at_utc": None,
        }
        if err is not None:
            _render_error_view(err)
        st.button("Refresh evaluation", key="perf_refresh_btn", icon=":material/refresh:")
        return

    # 3. Validate dynamic filter selections against the same snapshot; re-evaluate once if any became stale.
    filter_options = extract_filter_options(report)
    valid_event, valid_version, valid_fp, reset_notices = sanitize_filter_selections(
        event_id=event_val,
        model_version=version_val,
        model_fingerprint=fp_val,
        options=filter_options,
    )
    if reset_notices:
        event_val, version_val, fp_val = valid_event, valid_version, valid_fp
        cfg = _build_evaluation_config(
            policy_val=policy_val,
            cohort_mode=cohort_mode,
            event_val=event_val,
            version_val=version_val,
            fp_val=fp_val,
        )
        report, err = _evaluate_fresh_report(ledger_cfg, cfg)
        if err is not None or report is None:
            st.session_state["forecast_perf_state"] = {
                "is_ready": False,
                "state": "unexpected_error" if err is None else err.state_code,
                "has_report": False,
                "generated_at_utc": None,
            }
            if err is not None:
                _render_error_view(err)
            st.button("Refresh evaluation", key="perf_refresh_btn", icon=":material/refresh:")
            return
        filter_options = extract_filter_options(report)

    # 4. Reset pagination and selected audit matchup whenever the evaluation scope changes.
    scope_sig = (policy_val, cohort_mode, event_val, version_val, fp_val)
    if st.session_state.get("perf_scope_signature") != scope_sig:
        st.session_state["perf_scope_signature"] = scope_sig
        st.session_state["perf_event_page"] = 1
        st.session_state["perf_audit_page"] = 1
        st.session_state.pop("perf_audit_matchup", None)

    active_summary = resolve_active_summary(report, cohort_mode)

    # 5. Render controls and prominent scope/provenance warnings.
    _render_controls(
        filter_options=filter_options,
        policy_val=policy_val,
        cohort_mode=cohort_mode,
        event_val=event_val,
        version_val=version_val,
        fp_val=fp_val,
        generated_at_utc=report.generated_at_utc,
        reset_notices=reset_notices,
    )

    if cohort_mode == COHORT_MODE_COMBINED and report.combined_summary is not None:
        st.warning(f"**Combined cohorts active.** {report.combined_summary.warning}")

    if active_summary.evaluated_provenance.has_mixed_models:
        st.warning(
            f"**Mixed-model evaluation.** {active_summary.evaluated_provenance.mixed_model_warning} "
            "Use the Model version or Model fingerprint filter above to isolate a single model release."
        )

    # 6. Render dashboard sections strictly from the single consistent report snapshot.
    overview_ctx = _render_overview_section(report, active_summary, cohort_mode)
    _render_uncertainty_section(report, cohort_mode)
    has_cal_fig = _render_calibration_section(active_summary)
    event_breakdown_count = _render_breakdowns_section(report, active_summary, cohort_mode)
    audit_ctx = _render_audit_section(report, active_summary, cohort_mode)
    _render_provenance_section(report, active_summary, cohort_mode)

    wm = active_summary.winner_metrics
    mm = active_summary.method_metrics
    st.session_state["forecast_perf_state"] = {
        "is_ready": True,
        "state": "ready",
        "has_report": True,
        "generated_at_utc": report.generated_at_utc,
        "schema_version": report.schema_version,
        "policy": report.policy.value,
        "cohort_mode": cohort_mode,
        "event_filter": event_val,
        "model_version_filter": version_val,
        "model_fingerprint_filter": fp_val,
        "empty_state_kind": None if overview_ctx["empty_banner"] is None else overview_ctx["empty_banner"].kind,
        "coverage": overview_ctx["coverage"],
        "qualifying_in_scope": active_summary.counts.cohort_matchups,
        "evaluated_count": wm.observation_count,
        "accuracy_denominator": wm.accuracy_denominator,
        "directional_tie_count": wm.directional_tie_count,
        "directional_accuracy": wm.directional_accuracy,
        "brier_score": wm.brier_score,
        "log_loss": wm.log_loss,
        "brier_skill_score": wm.brier_skill_score,
        "mean_favorite_confidence": wm.mean_predicted_favorite_confidence,
        "method_evaluated_count": mm.observation_count,
        "method_accuracy_denominator": mm.accuracy_denominator,
        "method_tie_count": mm.method_tie_count,
        "has_calibration_figure": has_cal_fig,
        "evaluated_has_mixed_models": active_summary.evaluated_provenance.has_mixed_models,
        "selected_has_mixed_models": active_summary.selected_provenance.has_mixed_models,
        "event_breakdown_count": event_breakdown_count,
        "reset_notices": list(reset_notices),
        **audit_ctx,
    }
