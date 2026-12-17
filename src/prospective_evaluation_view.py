"""Pure presentation, view-model, and Plotly chart builders for Forecast Performance (M5B.2).

This module is strictly UI-framework-independent (no Streamlit dependency), read-only,
and free of SQL queries, ``Predictor`` inference, model loading, dataset loading, and
network access. Every metric, classification, calibration band, and provenance summary
is derived exclusively from an immutable M5B.1 ``ProspectiveEvaluationReport`` and its
approved public aggregation helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
from typing import Any, Generic, Mapping, Sequence, TypeVar

import plotly.graph_objects as go

from src.forecast_ledger import (
    FighterOrientation,
    LedgerError,
    LedgerNotInitializedError,
    MatchupCohort,
    OutcomeStatus,
    SCHEMA_VERSION,
    SchemaVersionError,
    UnsupportedSchemaVersionError,
    _is_busy_error,
)
from src.prospective_evaluation import (
    CALIBRATION_GAP_CONVENTION,
    COHORT_DISPLAY_ORDER,
    COHORT_LABELS,
    CohortEvaluationSummary,
    CombinedCohortSummary,
    CorruptLedgerError,
    DEFAULT_PRIMARY_COHORT,
    EvaluationClassification,
    EvaluationError,
    EvaluationValidationError,
    FavoriteCalibrationSummary,
    ForecastSelectionPolicy,
    MatchupEvaluation,
    MethodExclusionReason,
    MethodMetrics,
    MULTICLASS_BRIER_CONVENTION,
    ProspectiveEvaluationReport,
    ProvenanceAuditSummary,
    SUPPORTED_METHOD_CLASSES,
    WinnerMetrics,
    compute_winner_metrics,
)

__all__ = [
    "ALL_OPTION",
    "COHORT_MODE_COMBINED",
    "UNAVAILABLE_DISPLAY",
    "POLICY_OPTIONS",
    "POLICY_LABELS",
    "POLICY_DESCRIPTIONS",
    "COHORT_MODE_OPTIONS",
    "COHORT_MODE_LABELS",
    "COHORT_SHORT_LABELS",
    "AUDIT_STATUS_OPTIONS",
    "AUDIT_STATUS_LABELS",
    "METHOD_DISPLAY_LABELS",
    "SMALL_SAMPLE_DIRECTIONAL_THRESHOLD",
    "SPARSE_CALIBRATION_BIN_THRESHOLD",
    "ActiveEvaluationSummary",
    "EventFilterOption",
    "ModelFingerprintOption",
    "DashboardFilterOptions",
    "EmptyStateBanner",
    "EventBreakdownRow",
    "MethodClassBreakdownRow",
    "PageSlice",
    "MatchupDetailView",
    "ProvenanceView",
    "DashboardErrorView",
    "format_metric_float",
    "format_signed_float",
    "format_metric_pct",
    "format_signed_pp",
    "format_accuracy_with_denom",
    "format_short_hash",
    "format_classification_label",
    "format_exclusion_reason_label",
    "format_method_exclusion_label",
    "format_outcome_status_short",
    "sanitize_path_from_message",
    "resolve_active_summary",
    "extract_filter_options",
    "sanitize_filter_selections",
    "classify_empty_state",
    "build_coverage_overview",
    "build_scope_overview",
    "build_exclusion_summary_rows",
    "build_calibration_figure",
    "build_calibration_table_rows",
    "build_calibration_warnings",
    "build_cohort_comparison_rows",
    "build_event_breakdown_rows",
    "build_method_class_breakdown",
    "build_method_confusion_rows",
    "build_method_exclusion_rows",
    "filter_audit_matchups",
    "paginate_sequence",
    "format_audit_table_row",
    "build_matchup_detail_view",
    "build_provenance_view",
    "classify_evaluation_error",
]

# ------------------------------------------------------------------ constants
ALL_OPTION: str = "__all__"
COHORT_MODE_COMBINED: str = "combined_all_cohorts"
UNAVAILABLE_DISPLAY: str = "—"

SMALL_SAMPLE_DIRECTIONAL_THRESHOLD: int = 30
SPARSE_CALIBRATION_BIN_THRESHOLD: int = 5

# Accessible palette visible on both dark and light Streamlit themes.
COLOR_PRIMARY: str = "#d7263d"
COLOR_ACCENT: str = "#e09f1f"
COLOR_REFERENCE: str = "#7a828e"
COLOR_GRID: str = "rgba(128, 128, 128, 0.25)"

POLICY_OPTIONS: tuple[str, ...] = (
    ForecastSelectionPolicy.FIRST_ELIGIBLE.value,
    ForecastSelectionPolicy.LATEST_ELIGIBLE.value,
)
POLICY_LABELS: Mapping[str, str] = {
    ForecastSelectionPolicy.FIRST_ELIGIBLE.value: "First eligible (default)",
    ForecastSelectionPolicy.LATEST_ELIGIBLE.value: "Latest eligible",
}
POLICY_DESCRIPTIONS: Mapping[str, str] = {
    ForecastSelectionPolicy.FIRST_ELIGIBLE.value: (
        "Selects the earliest qualifying pre-cutoff, pre-outcome forecast revision per matchup "
        "(primary anti-cherry-picking benchmark)."
    ),
    ForecastSelectionPolicy.LATEST_ELIGIBLE.value: (
        "Selects the latest qualifying pre-cutoff, pre-outcome forecast revision per matchup "
        "(reflects final pre-event context or identity updates before cutoff)."
    ),
}

COHORT_SHORT_LABELS: Mapping[MatchupCohort, str] = {
    MatchupCohort.KNOWN_WITH_HISTORY: "Known with history",
    MatchupCohort.KNOWN_ZERO_HISTORY: "Known zero history",
    MatchupCohort.UNKNOWN_EXTERNAL: "Unknown external",
}
COHORT_MODE_OPTIONS: tuple[str, ...] = (
    MatchupCohort.KNOWN_WITH_HISTORY.value,
    MatchupCohort.KNOWN_ZERO_HISTORY.value,
    MatchupCohort.UNKNOWN_EXTERNAL.value,
    COHORT_MODE_COMBINED,
)
COHORT_MODE_LABELS: Mapping[str, str] = {
    MatchupCohort.KNOWN_WITH_HISTORY.value: "Known with history (default primary)",
    MatchupCohort.KNOWN_ZERO_HISTORY.value: "Known zero history (0 prior UFC fights)",
    MatchupCohort.UNKNOWN_EXTERNAL.value: "Unknown external (outside UFCStats)",
    COHORT_MODE_COMBINED: "Combined all cohorts (pooled — caution)",
}

AUDIT_STATUS_OPTIONS: tuple[str, ...] = (
    "active_scope",
    "evaluated",
    "pending",
    "excluded",
    "all_ledger",
)
AUDIT_STATUS_LABELS: Mapping[str, str] = {
    "active_scope": "Active scope (evaluated, pending & non-win)",
    "evaluated": "Evaluated only (scored wins)",
    "pending": "Pending outcomes only",
    "excluded": "Excluded matchups (non-win, cohort, filter & ineligible)",
    "all_ledger": "All ledger matchups (reviewed, pending & all exclusions)",
}

METHOD_DISPLAY_LABELS: Mapping[str, str] = {
    "KO/TKO": "KO/TKO",
    "SUB": "Submission (SUB)",
    "DEC": "Decision (DEC)",
}

_CLASSIFICATION_LABELS: Mapping[EvaluationClassification, str] = {
    EvaluationClassification.EVALUATED: "Evaluated",
    EvaluationClassification.PENDING_OUTCOME: "Pending outcome",
    EvaluationClassification.EXCLUDED_NO_QUALIFYING_FORECAST: "Excluded · No qualifying forecast",
    EvaluationClassification.EXCLUDED_COHORT: "Excluded · Outside selected cohort",
    EvaluationClassification.EXCLUDED_REPORTING_FILTER: "Excluded · Filtered out",
    EvaluationClassification.EXCLUDED_DRAW: "Excluded · Draw",
    EvaluationClassification.EXCLUDED_NO_CONTEST: "Excluded · No contest",
    EvaluationClassification.EXCLUDED_CANCELLED: "Excluded · Cancelled",
    EvaluationClassification.EXCLUDED_OPPONENT_REPLACED: "Excluded · Opponent replaced",
    EvaluationClassification.EXCLUDED_INVALID_RECORD: "Excluded · Invalid record",
}

_METHOD_EXCLUSION_LABELS: Mapping[MethodExclusionReason, str] = {
    MethodExclusionReason.NOT_WINNER_EVALUATED: "Matchup not winner-evaluated",
    MethodExclusionReason.MISSING_METHOD_FORECAST: "Selected forecast lacks method probabilities",
    MethodExclusionReason.INVALID_METHOD_PROBABILITIES: "Invalid stored method probabilities",
    MethodExclusionReason.MISSING_ACTUAL_METHOD: "Actual outcome method not recorded",
    MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_DQ: "Actual method is DQ (unmodelled)",
    MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_OTHER: "Actual method is OTHER (unmodelled)",
    MethodExclusionReason.INVALID_ACTUAL_METHOD: "Unrecognized actual outcome method",
}

_OUTCOME_STATUS_LABELS: Mapping[OutcomeStatus, str] = {
    OutcomeStatus.WIN: "Win",
    OutcomeStatus.DRAW: "Draw",
    OutcomeStatus.NO_CONTEST: "No contest",
    OutcomeStatus.CANCELLED: "Cancelled",
    OutcomeStatus.OPPONENT_REPLACED: "Opponent replaced",
}

ActiveEvaluationSummary = CohortEvaluationSummary | CombinedCohortSummary
T = TypeVar("T")


# ------------------------------------------------------------------ dataclasses
@dataclass(frozen=True)
class EventFilterOption:
    """One recorded event available in the active evaluation report snapshot."""

    event_id: str
    event_name: str
    scheduled_date: str
    total_matchups: int
    label: str


@dataclass(frozen=True)
class ModelFingerprintOption:
    """One distinct model artifact fingerprint from ledger-wide selected forecasts."""

    fingerprint: str
    model_versions: tuple[str, ...]
    model_types: tuple[str, ...]
    matchup_count: int
    label: str


@dataclass(frozen=True)
class DashboardFilterOptions:
    """Complete filter metadata derived from a single evaluation report snapshot."""

    events: tuple[EventFilterOption, ...]
    event_ids: tuple[str, ...]
    model_versions: tuple[str, ...]
    model_fingerprints: tuple[str, ...]
    fingerprint_options: tuple[ModelFingerprintOption, ...]


@dataclass(frozen=True)
class EmptyStateBanner:
    """Structured explanation for empty, pending-only, filtered-out, or all-tie states."""

    kind: str
    level: str
    title: str
    message: str


@dataclass(frozen=True)
class EventBreakdownRow:
    """Single-event aggregate metrics computed over the active report snapshot."""

    event_id: str
    event_name: str
    scheduled_date: str
    in_scope_matchups: int
    evaluated_count: int
    pending_count: int
    other_excluded_count: int
    winner_metrics: WinnerMetrics


@dataclass(frozen=True)
class MethodClassBreakdownRow:
    """Per-class summary for KO/TKO, SUB, or DEC over method-eligible observations."""

    method_code: str
    method_label: str
    mean_predicted_prob: float | None
    actual_count: int
    actual_share: float | None
    predicted_top_count: int
    correct_when_predicted_top: int
    precision_when_predicted_top: float | None
    recall_of_actual: float | None


@dataclass(frozen=True)
class PageSlice(Generic[T]):
    """Deterministic paginated slice of a sequence."""

    items: tuple[T, ...]
    page: int
    page_size: int
    total_items: int
    total_pages: int
    start_index: int
    end_index: int


@dataclass(frozen=True)
class MatchupDetailView:
    """Structured, strictly read-only audit detail for one recorded matchup."""

    matchup_id: str
    event_id: str
    event_name: str
    scheduled_date: str
    policy_label: str
    matchup_title: str
    evaluation_status_label: str
    effective_classification: EvaluationClassification
    primary_classification: EvaluationClassification
    cohort_classification: EvaluationClassification | None
    has_selected_forecast: bool
    has_outcome: bool
    forecast_revision_count: int
    qualifying_forecast_count: int

    canonical_fighter_1_id: str
    canonical_fighter_2_id: str
    fighter_a_id: str | None
    fighter_a_name: str | None
    fighter_b_id: str | None
    fighter_b_name: str | None
    orientation_label: str
    is_reversed_orientation: bool

    prob_a_display: str
    prob_b_display: str
    prob_a_exact: str
    prob_b_exact: str
    predicted_winner_display: str
    confidence_display: str
    actual_outcome_display: str
    actual_winner_display: str

    selected_forecast_revision_display: str
    selected_forecast_id: str | None
    selected_forecast_recorded_utc: str | None
    selected_forecast_cutoff_utc: str | None
    selected_forecast_cutoff_source: str | None
    bout_context_display: str
    cohort_display: str

    outcome_revision_display: str
    outcome_id: str | None
    outcome_recorded_utc: str | None
    first_outcome_recorded_utc: str | None
    outcome_source_ref: str | None
    outcome_correction_reason: str | None
    is_outcome_corrected: bool
    replacement_matchup_id: str | None

    method_probs_display: str
    predicted_method_display: str
    actual_method_display: str
    method_status_display: str

    winner_brier_display: str
    winner_log_loss_display: str
    winner_directional_display: str
    method_brier_display: str
    method_log_loss_display: str
    method_directional_display: str

    exclusion_reasons_display: tuple[str, ...]
    raw_exclusion_reasons: tuple[str, ...]

    model_type: str | None
    model_version: str | None
    model_fingerprint: str | None
    model_fingerprint_short: str
    model_trained_at_utc: str | None
    data_source_commit: str | None
    data_source_commit_short: str
    latest_historical_fight_date: str | None
    predictor_as_of_date: str | None
    app_git_revision: str | None
    app_git_revision_short: str


@dataclass(frozen=True)
class ProvenanceView:
    """Structured provenance & methodology audit summary separating selected vs evaluated scopes."""

    generated_at_utc: str
    schema_version: int
    policy_label: str
    cohort_scope_label: str
    selected_matchup_count: int
    evaluated_winner_count: int
    method_eligible_count: int
    evaluated_has_mixed_models: bool
    selected_has_mixed_models: bool
    evaluated_mixed_model_warning: str | None
    selected_mixed_model_note: str | None
    selected_provenance: ProvenanceAuditSummary
    evaluated_provenance: ProvenanceAuditSummary
    model_rows: tuple[dict[str, Any], ...]
    dataset_rows: tuple[dict[str, Any], ...]
    full_model_fingerprints: tuple[str, ...]
    full_data_source_commits: tuple[str, ...]
    full_app_git_revisions: tuple[str, ...]


@dataclass(frozen=True)
class DashboardErrorView:
    """Typed, sanitized operator error presentation without raw tracebacks."""

    state_code: str
    level: str
    title: str
    message: str
    recovery_hint: str


# ------------------------------------------------------------------ formatters
def _normalize_zero(value: float, digits: int) -> float:
    rounded = round(value, digits)
    return 0.0 if rounded == 0.0 else value


def format_metric_float(value: float | None, digits: int = 4) -> str:
    """Format a finite metric float; returns an em dash for ``None`` (never ``0.0``)."""
    if value is None or not math.isfinite(value):
        return UNAVAILABLE_DISPLAY
    val = _normalize_zero(float(value), digits)
    return f"{val:.{digits}f}"


def format_signed_float(value: float | None, digits: int = 3) -> str:
    """Format a signed finite metric float (e.g. Brier skill score), distinguishing ``0.0`` from ``None``."""
    if value is None or not math.isfinite(value):
        return UNAVAILABLE_DISPLAY
    val = float(value)
    if round(val, digits) == 0.0:
        return f"{0.0:.{digits}f}"
    return f"{val:+.{digits}f}"


def format_metric_pct(value: float | None, digits: int = 1) -> str:
    """Format a proportion in ``[0, 1]`` as a percentage; ``None`` renders as ``—``."""
    if value is None or not math.isfinite(value):
        return UNAVAILABLE_DISPLAY
    pct = _normalize_zero(float(value) * 100.0, digits)
    return f"{pct:.{digits}f}%"


def format_signed_pp(value: float | None, digits: int = 1) -> str:
    """Format a probability gap in percentage points (``observed - predicted``)."""
    if value is None or not math.isfinite(value):
        return UNAVAILABLE_DISPLAY
    pp = float(value) * 100.0
    if round(pp, digits) == 0.0:
        return f"{0.0:.{digits}f} pp"
    return f"{pp:+.{digits}f} pp"


def format_accuracy_with_denom(
    accuracy: float | None,
    correct: int,
    denominator: int,
    *,
    digits: int = 1,
) -> str:
    """Format directional or top-method accuracy alongside its explicit denominator."""
    if accuracy is None or denominator <= 0 or not math.isfinite(accuracy):
        return UNAVAILABLE_DISPLAY
    return f"{format_metric_pct(accuracy, digits=digits)} ({correct}/{denominator})"


def format_short_hash(value: str | None, length: int = 12) -> str:
    """Shorten a long SHA/commit identifier for primary display while keeping full IDs expandable."""
    if value is None:
        return UNAVAILABLE_DISPLAY
    cleaned = value.strip()
    if not cleaned:
        return UNAVAILABLE_DISPLAY
    if len(cleaned) <= length:
        return cleaned
    return f"{cleaned[:length]}…"


def format_classification_label(classification: EvaluationClassification) -> str:
    return _CLASSIFICATION_LABELS.get(classification, classification.value)


def format_method_exclusion_label(reason: MethodExclusionReason | None) -> str:
    if reason is None:
        return UNAVAILABLE_DISPLAY
    return _METHOD_EXCLUSION_LABELS.get(reason, reason.value)


def format_outcome_status_short(status: OutcomeStatus) -> str:
    return _OUTCOME_STATUS_LABELS.get(status, status.value)


def format_exclusion_reason_label(reason: str) -> str:
    """Convert canonical engine exclusion reason tokens into readable operator prose."""
    if reason == "pending_outcome":
        return "Pending outcome settlement"
    if reason == "no_forecast_revisions":
        return "No forecast revisions recorded"
    if reason == "historical_replay":
        return "Forecast is a historical replay (excluded from prospective evaluation)"
    if reason == "recorded_at_or_after_cutoff":
        return "Forecast recorded at or after the pre-event eligibility cutoff"
    if reason == "recorded_at_or_after_first_outcome":
        return "Forecast recorded at or after the earliest recorded outcome"
    if reason == "stored_excluded":
        return "Forecast stored with excluded eligibility status"
    if reason == "no_qualifying_forecast":
        return "No qualifying pre-event forecast revision"
    if reason == "orphaned_matchup_without_forecasts":
        return "Orphaned matchup without forecast revisions"
    if reason == "invalid_outcome_timestamp":
        return "Corrupted or timezone-naive outcome timestamp"
    if reason == "invalid_forecast_timestamp":
        return "Corrupted or timezone-naive forecast timestamp"
    if reason == "invalid_winner_probabilities":
        return "Invalid or non-complementary winner probabilities"
    if reason == "invalid_winner_fighter_id":
        return "Outcome winner fighter ID does not match matchup participants"
    if reason == "missing_winner_fighter_id":
        return "Win outcome missing winner fighter ID"
    if reason.startswith("reporting_filter_excluded:"):
        field = reason.split(":", 1)[1].replace("_", " ")
        return f"Excluded by active reporting filter ({field})"
    if reason.startswith("cohort_outside_primary_benchmark:"):
        raw_cohort = reason.split(":", 1)[1]
        try:
            cohort = MatchupCohort(raw_cohort)
            label = COHORT_SHORT_LABELS[cohort]
        except ValueError:
            label = raw_cohort
        return f"Outside selected cohort (belongs to {label})"
    if reason.startswith("outcome_status:"):
        raw_st = reason.split(":", 1)[1]
        try:
            st_lbl = format_outcome_status_short(OutcomeStatus(raw_st))
        except ValueError:
            st_lbl = raw_st
        return f"Non-win settled outcome ({st_lbl})"
    return reason.replace("_", " ")


def sanitize_path_from_message(message: str, db_path: Path | None) -> str:
    """Avoid unnecessarily exposing full host filesystem directory paths in UI error messages."""
    if not message or db_path is None:
        return message
    safe_name = db_path.name or "configured ledger file"
    out = message
    candidates: list[str] = [str(db_path)]
    try:
        resolved_str = str(db_path.resolve())
        if resolved_str not in candidates:
            candidates.append(resolved_str)
    except OSError:
        pass
    for raw in sorted(candidates, key=len, reverse=True):
        if raw and raw != safe_name:
            out = out.replace(raw, safe_name)
    return out


# ------------------------------------------------------------------ scope & filter discovery
def resolve_active_summary(
    report: ProspectiveEvaluationReport,
    cohort_mode: str,
) -> ActiveEvaluationSummary:
    """Return the active cohort or explicitly requested combined summary from ``report``."""
    if cohort_mode == COHORT_MODE_COMBINED:
        if report.combined_summary is None:
            raise EvaluationValidationError(
                "Combined cohort view requested, but report was generated without combined_summary."
            )
        return report.combined_summary
    try:
        cohort = MatchupCohort(cohort_mode)
    except ValueError as exc:
        raise EvaluationValidationError(f"Unsupported evaluation cohort selection: {cohort_mode!r}") from exc
    return report.cohort_summary(cohort)


def extract_filter_options(report: ProspectiveEvaluationReport) -> DashboardFilterOptions:
    """Derive available event and model filter options strictly from one report snapshot.

    Uses ``report.matchups`` for recorded events and ``report.ledger_selected_provenance``
    for model versions and fingerprints, ensuring every dropdown remains consistent with
    the single read-only SQLite snapshot even while post-selection reporting filters are active.
    """
    event_acc: dict[str, list[Any]] = {}
    for m in report.matchups:
        bucket = event_acc.get(m.event_id)
        if bucket is None:
            event_acc[m.event_id] = [m.event_name, m.scheduled_date, 1]
        else:
            bucket[2] += 1

    ordered_events = sorted(
        event_acc.items(),
        key=lambda kv: (kv[1][1], kv[0]),
        reverse=True,
    )
    event_options = tuple(
        EventFilterOption(
            event_id=eid,
            event_name=vals[0],
            scheduled_date=vals[1],
            total_matchups=vals[2],
            label=f"{vals[0]} · {vals[1]} ({vals[2]} matchup{'s' if vals[2] != 1 else ''})",
        )
        for eid, vals in ordered_events
    )

    prov = report.ledger_selected_provenance
    fp_acc: dict[str, tuple[set[str], set[str], int]] = {}
    for entry in prov.model_breakdown:
        cur = fp_acc.get(entry.model_artifact_fingerprint)
        if cur is None:
            fp_acc[entry.model_artifact_fingerprint] = (
                {entry.model_version},
                {entry.model_type},
                entry.matchup_count,
            )
        else:
            cur[0].add(entry.model_version)
            cur[1].add(entry.model_type)
            fp_acc[entry.model_artifact_fingerprint] = (
                cur[0],
                cur[1],
                cur[2] + entry.matchup_count,
            )

    fp_options: list[ModelFingerprintOption] = []
    for fp in prov.model_fingerprints:
        versions, types, count = fp_acc.get(fp, (set(), set(), 0))
        v_tup = tuple(sorted(versions))
        t_tup = tuple(sorted(types))
        ver_text = ", ".join(f"v{v}" for v in v_tup) if v_tup else "unknown version"
        type_text = ", ".join(t.replace("_", " ") for t in t_tup) if t_tup else "model"
        lbl = (
            f"{format_short_hash(fp, 12)} · {ver_text} ({type_text}, "
            f"{count} matchup{'s' if count != 1 else ''})"
        )
        fp_options.append(
            ModelFingerprintOption(
                fingerprint=fp,
                model_versions=v_tup,
                model_types=t_tup,
                matchup_count=count,
                label=lbl,
            )
        )

    return DashboardFilterOptions(
        events=event_options,
        event_ids=tuple(opt.event_id for opt in event_options),
        model_versions=prov.model_versions,
        model_fingerprints=prov.model_fingerprints,
        fingerprint_options=tuple(fp_options),
    )


def sanitize_filter_selections(
    *,
    event_id: str,
    model_version: str,
    model_fingerprint: str,
    options: DashboardFilterOptions,
) -> tuple[str, str, str, tuple[str, ...]]:
    """Reset any active filter selection that is no longer valid for the current snapshot."""
    resets: list[str] = []
    valid_event = event_id
    if event_id != ALL_OPTION and event_id not in options.event_ids:
        valid_event = ALL_OPTION
        resets.append("Recorded event filter was reset to All events because the prior selection is no longer present.")

    valid_version = model_version
    if model_version != ALL_OPTION and model_version not in options.model_versions:
        valid_version = ALL_OPTION
        resets.append("Model version filter was reset to All versions because the prior selection is no longer present.")

    valid_fp = model_fingerprint
    if model_fingerprint != ALL_OPTION and model_fingerprint not in options.model_fingerprints:
        valid_fp = ALL_OPTION
        resets.append(
            "Model fingerprint filter was reset to All fingerprints because the prior selection is no longer present."
        )

    return valid_event, valid_version, valid_fp, tuple(resets)


# ------------------------------------------------------------------ overview & empty states
def classify_empty_state(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> EmptyStateBanner | None:
    """Classify empty, pending-only, filtered-out, non-win-only, or all-tie evaluation states."""
    diag = report.coverage.diagnostic_counts
    cls_counts = report.coverage.classification_counts
    counts = active_summary.counts
    wm = active_summary.winner_metrics

    if diag.total_unique_matchups == 0:
        return EmptyStateBanner(
            kind="empty_ledger",
            level="info",
            title="No recorded forecasts yet",
            message=(
                "This local forecast ledger is initialized and contains 0 recorded matchups. "
                "Record pre-event forecasts on the **Upcoming Card** tab, then record official results "
                "on **Outcome Settlement** after events conclude to view prospective metrics."
            ),
        )

    if wm.observation_count > 0:
        if wm.accuracy_denominator == 0:
            return EmptyStateBanner(
                kind="all_ties",
                level="info",
                title="All evaluated observations are exact 50/50 ties",
                message=(
                    f"{wm.observation_count} competitive win observation(s) are scored for Brier score, "
                    "Brier skill score, and log loss, but all are exact 50/50 predictions with no favorite. "
                    "Directional accuracy, mean favorite confidence, and favorite calibration remain unavailable (—)."
                ),
            )
        return None

    # Zero evaluated winner observations in active scope; distinguish exact reason.
    if counts.pending_outcomes > 0:
        non_win_note = ""
        non_win_total = (
            counts.excluded_draw
            + counts.excluded_no_contest
            + counts.excluded_cancelled
            + counts.excluded_opponent_replaced
        )
        if non_win_total > 0:
            non_win_note = f" ({non_win_total} additional matchup(s) ended in draw, NC, cancellation, or replacement)"
        return EmptyStateBanner(
            kind="awaiting_outcomes",
            level="info",
            title="Awaiting settled competitive outcomes",
            message=(
                f"**{counts.pending_outcomes}** qualifying matchup(s) in the active scope are currently "
                f"pending outcome settlement and **0** have completed win outcomes yet{non_win_note}. "
                "Predictive metrics are unavailable (—) rather than zero until official results are recorded "
                "on the **Outcome Settlement** tab."
            ),
        )

    if counts.cohort_matchups == 0:
        if report.config.has_reporting_filters and cls_counts.excluded_reporting_filter > 0:
            return EmptyStateBanner(
                kind="filtered_empty",
                level="info",
                title="Active filters produced zero qualifying matchups",
                message=(
                    f"The active event or model filters excluded **{cls_counts.excluded_reporting_filter}** "
                    "qualifying matchup(s), leaving 0 matchups in this evaluation scope. "
                    "Broaden or reset the filters above to view prospective coverage and metrics."
                ),
            )

        if diag.matchups_with_qualifying_forecast == 0:
            return EmptyStateBanner(
                kind="no_qualifying",
                level="warning",
                title="No qualifying prospective forecasts available",
                message=(
                    f"The ledger contains **{diag.total_unique_matchups}** unique matchup(s), but 0 have a "
                    "qualifying pre-cutoff, pre-outcome prospective forecast revision (replays, late/post-cutoff "
                    "forecasts, post-outcome revisions, or invalid records are excluded from prospective scoring)."
                ),
            )

        if cohort_mode != COHORT_MODE_COMBINED:
            populated_others = [
                f"{COHORT_SHORT_LABELS[c]} ({s.counts.cohort_matchups})"
                for c, s in report.cohort_summaries
                if c.value != cohort_mode and s.counts.cohort_matchups > 0
            ]
            other_note = (
                f" Qualifying matchups exist in: {', '.join(populated_others)}."
                if populated_others
                else ""
            )
            return EmptyStateBanner(
                kind="cohort_empty",
                level="info",
                title="No qualifying matchups in the selected cohort",
                message=(
                    f"0 qualifying matchups match the active cohort (**{COHORT_MODE_LABELS.get(cohort_mode, cohort_mode)}**) "
                    f"and filters.{other_note}"
                ),
            )

    non_win_parts: list[str] = []
    if counts.excluded_draw:
        non_win_parts.append(f"{counts.excluded_draw} draw(s)")
    if counts.excluded_no_contest:
        non_win_parts.append(f"{counts.excluded_no_contest} no contest(s)")
    if counts.excluded_cancelled:
        non_win_parts.append(f"{counts.excluded_cancelled} cancelled")
    if counts.excluded_opponent_replaced:
        non_win_parts.append(f"{counts.excluded_opponent_replaced} opponent replaced")
    if counts.excluded_invalid_record:
        non_win_parts.append(f"{counts.excluded_invalid_record} invalid record(s)")
    detail = ", ".join(non_win_parts) if non_win_parts else "non-win outcomes"
    return EmptyStateBanner(
        kind="non_win_only",
        level="info",
        title="No evaluated competitive win observations in active scope",
        message=(
            f"All **{counts.cohort_matchups}** qualifying matchup(s) in the active scope are excluded from "
            f"binary winner scoring ({detail}). Predictive metrics remain unavailable (—)."
        ),
    )


def build_coverage_overview(report: ProspectiveEvaluationReport) -> dict[str, Any]:
    """Extract ledger-wide operational coverage counts from ``report.coverage.diagnostic_counts``."""
    d = report.coverage.diagnostic_counts
    return {
        "total_recorded_events": d.total_recorded_events,
        "total_unique_matchups": d.total_unique_matchups,
        "total_forecast_revisions": d.total_forecast_revisions,
        "total_outcome_revisions": d.total_outcome_revisions,
        "all_pending_outcomes": d.all_pending_outcomes,
        "all_completed_competitive_outcomes": d.all_completed_competitive_outcomes,
        "all_win_outcomes": d.all_win_outcomes,
        "all_draw_outcomes": d.all_draw_outcomes,
        "all_no_contest_outcomes": d.all_no_contest_outcomes,
        "cancelled_and_replaced": d.all_cancelled_outcomes + d.all_opponent_replaced_outcomes,
        "all_cancelled_outcomes": d.all_cancelled_outcomes,
        "all_opponent_replaced_outcomes": d.all_opponent_replaced_outcomes,
        "matchups_with_qualifying_forecast": d.matchups_with_qualifying_forecast,
        "matchups_without_qualifying_forecast": d.matchups_without_qualifying_forecast,
        "matchups_with_multiple_forecast_revisions": d.matchups_with_multiple_forecast_revisions,
        "matchups_with_outcome_corrections": d.matchups_with_outcome_corrections,
    }


def _invalid_exclusions(report, active_summary, cohort_mode) -> int:
    """Count invalid outcomes in the active cohorts plus invalid unselected forecasts."""
    counts = active_summary.counts
    cls = report.coverage.classification_counts
    if cohort_mode == COHORT_MODE_COMBINED:
        unselected_invalid = sum(
            1
            for m in report.matchups
            if m.selected_forecast is None
            and m.classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
        )
        invalid_count = counts.excluded_invalid_record + unselected_invalid
    else:
        invalid_count = cls.excluded_invalid_record

    return invalid_count


def build_scope_overview(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> dict[str, Any]:
    """Build formatted metrics and neutral engine baselines for the active evaluation scope."""
    wm = active_summary.winner_metrics
    nb = wm.neutral_baselines
    counts = active_summary.counts
    return {
        "policy_label": POLICY_LABELS.get(report.policy.value, report.policy.value),
        "cohort_label": COHORT_MODE_LABELS.get(cohort_mode, active_summary.label),
        "is_combined": cohort_mode == COHORT_MODE_COMBINED,
        "qualifying_in_scope": counts.cohort_matchups,
        "invalid_count": _invalid_exclusions(report, active_summary, cohort_mode),
        "evaluated_count": wm.observation_count,
        "pending_in_scope": counts.pending_outcomes,
        "accuracy_denominator": wm.accuracy_denominator,
        "correct_directional_count": wm.correct_directional_count,
        "incorrect_directional_count": wm.incorrect_directional_count,
        "directional_tie_count": wm.directional_tie_count,
        "directional_accuracy_display": format_accuracy_with_denom(
            wm.directional_accuracy,
            wm.correct_directional_count,
            wm.accuracy_denominator,
        ),
        "brier_score_display": format_metric_float(wm.brier_score, 4),
        "log_loss_display": format_metric_float(wm.log_loss, 4),
        "brier_skill_display": format_signed_float(wm.brier_skill_score, 3),
        "mean_favorite_confidence_display": format_metric_pct(wm.mean_predicted_favorite_confidence, 1),
        "neutral_directional_display": format_metric_pct(nb.directional_accuracy, 0),
        "neutral_brier_display": format_metric_float(nb.brier_score, 2),
        "neutral_log_loss_display": format_metric_float(nb.log_loss, 4),
        "neutral_bss_display": "0.000",
    }


def build_exclusion_summary_rows(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> list[dict[str, Any]]:
    """Produce a clear, non-alarmist breakdown separating pending, non-win, scope, and record exclusions."""
    counts = active_summary.counts
    cls = report.coverage.classification_counts

    rows: list[dict[str, Any]] = [
        {
            "Category": "Evaluated competitive wins (in scope)",
            "Count": counts.evaluated_winner_observations,
            "Type": "Evaluated",
            "Explanation": "Settled competitive win outcomes contributing to active winner metrics.",
        },
        {
            "Category": "Pending outcomes (in scope)",
            "Count": counts.pending_outcomes,
            "Type": "Awaiting settlement",
            "Explanation": "Qualifying pre-event forecasts whose event has not yet been settled (not an error).",
        },
        {
            "Category": "Draws (in scope)",
            "Count": counts.excluded_draw,
            "Type": "Non-win outcome",
            "Explanation": "Completed fights ending in a draw; excluded from binary win scoring.",
        },
        {
            "Category": "No contests (in scope)",
            "Count": counts.excluded_no_contest,
            "Type": "Non-win outcome",
            "Explanation": "Completed fights ruled no contest; excluded from binary win scoring.",
        },
        {
            "Category": "Cancelled bouts (in scope)",
            "Count": counts.excluded_cancelled,
            "Type": "Non-occurring bout",
            "Explanation": "Bouts called off before taking place; excluded from scoring.",
        },
        {
            "Category": "Opponent replaced (in scope)",
            "Count": counts.excluded_opponent_replaced,
            "Type": "Non-occurring bout",
            "Explanation": "Original matchup replaced by a different pairing; replacement is scored separately.",
        },
    ]

    if cohort_mode != COHORT_MODE_COMBINED:
        cohort_details = ", ".join(
            f"{COHORT_SHORT_LABELS[c]}: {cnt}"
            for c, cnt in report.coverage.cohort_exclusion_breakdown
            if cnt > 0
        )
        cohort_note = (
            f"Qualifying matchups segregated in other cohorts ({cohort_details})."
            if cohort_details
            else "Qualifying matchups belonging to other fighter-history cohorts."
        )
        rows.append({
            "Category": "Outside selected cohort (ledger-wide)",
            "Count": cls.excluded_cohort,
            "Type": "Cohort scope",
            "Explanation": cohort_note,
        })

    if report.config.has_reporting_filters or cls.excluded_reporting_filter > 0:
        rows.append({
            "Category": "Excluded by active event / model filters (ledger-wide)",
            "Count": cls.excluded_reporting_filter,
            "Type": "Reporting filter",
            "Explanation": "Qualifying matchups excluded post-selection by active dashboard filters.",
        })

    rows.append({
        "Category": "No qualifying prospective forecast (ledger-wide)",
        "Count": cls.excluded_no_qualifying_forecast,
        "Type": "Forecast eligibility",
        "Explanation": "Matchups with only late/post-cutoff, post-outcome, replay, or stored-excluded forecasts.",
    })

    invalid_count = _invalid_exclusions(report, active_summary, cohort_mode)
    if invalid_count > 0:
        rows.append({
            "Category": "Invalid or inconsistent records",
            "Count": invalid_count,
            "Type": "Record integrity",
            "Explanation": "Matchups excluded due to corrupted timestamps, probabilities, or invalid metadata.",
        })

    return rows


# ------------------------------------------------------------------ calibration
def build_calibration_figure(calibration: FavoriteCalibrationSummary) -> go.Figure | None:
    """Build a responsive Plotly reliability diagram from ``FavoriteCalibrationSummary``.

    - Returns ``None`` when there are zero directional observations so the UI renders an
      explicit empty state instead of a misleading chart.
    - Uses exact ``mean_favorite_probability`` for each populated bin (never bin midpoints).
    - Never fabricates points for empty bins and never draws connecting lines across empty
      confidence bands.
    """
    if calibration.evaluated_directional_count <= 0:
        return None

    populated = [b for b in calibration.bins if b.observation_count > 0]
    if not populated:
        return None

    fig = go.Figure()

    # 1. Dashed perfect-calibration reference line over [50%, 100%].
    fig.add_trace(
        go.Scatter(
            x=[0.50, 1.00],
            y=[0.50, 1.00],
            mode="lines",
            name="Perfect calibration",
            line=dict(color=COLOR_REFERENCE, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    # 2. Adjacent-populated-bin connector only (inserts None for empty bins + connectgaps=False
    # so empty confidence bands are never bridged visually).
    has_adjacent_pair = any(
        calibration.bins[i].observation_count > 0 and calibration.bins[i + 1].observation_count > 0
        for i in range(len(calibration.bins) - 1)
    )
    if has_adjacent_pair:
        line_x = [
            b.mean_favorite_probability if b.observation_count > 0 else None
            for b in calibration.bins
        ]
        line_y = [
            b.observed_favorite_win_rate if b.observation_count > 0 else None
            for b in calibration.bins
        ]
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                name="Adjacent bin link",
                connectgaps=False,
                showlegend=False,
                hoverinfo="skip",
                line=dict(color="rgba(215, 38, 61, 0.45)", width=2),
            )
        )

    # 3. Observed populated bins only — exact mean predicted probability vs observed win rate.
    xs = [float(b.mean_favorite_probability) for b in populated]
    ys = [float(b.observed_favorite_win_rate) for b in populated]
    texts = [f"n={b.observation_count}" for b in populated]
    text_positions = ["bottom center" if y >= 0.92 else "top center" for y in ys]
    marker_sizes = [
        min(20, max(10, int(round(8 + math.sqrt(b.observation_count) * 2.4))))
        for b in populated
    ]

    customdata: list[list[Any]] = []
    for b in populated:
        gap = b.calibration_gap
        if gap is None:
            gap_note = UNAVAILABLE_DISPLAY
        elif round(gap * 100.0, 1) > 0.0:
            gap_note = f"{format_signed_pp(gap)} (underconfident)"
        elif round(gap * 100.0, 1) < 0.0:
            gap_note = f"{format_signed_pp(gap)} (overconfident)"
        else:
            gap_note = "0.0 pp (aligned)"
        customdata.append([b.label, b.observation_count, b.correct_count, gap_note])

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            name="Observed favorite win rate",
            text=texts,
            textposition=text_positions,
            marker=dict(
                size=marker_sizes,
                color=COLOR_PRIMARY,
                line=dict(width=1.5, color=COLOR_ACCENT),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>Band %{customdata[0]}</b><br>"
                "Observations: %{customdata[1]} (%{customdata[2]}/%{customdata[1]} favorites won)<br>"
                "Mean predicted favorite: %{x:.1%}<br>"
                "Observed favorite win rate: %{y:.1%}<br>"
                "Calibration gap: %{customdata[3]}"
                "<extra></extra>"
            ),
        )
    )

    x_min = min(0.48, min(xs) - 0.02)
    x_max = max(1.02, max(xs) + 0.02)
    y_min = min(-0.05, min(ys) - 0.05)
    y_max = max(1.08, max(ys) + 0.08)

    fig.update_layout(
        title=dict(text="Favorite-confidence reliability diagram", font=dict(size=15)),
        height=370,
        margin=dict(l=16, r=16, t=54, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1.0, xanchor="right"),
        xaxis=dict(
            title="Mean predicted favorite probability",
            range=[x_min, x_max],
            tickformat=".0%",
            tick0=0.50,
            dtick=0.10,
            gridcolor=COLOR_GRID,
            zeroline=False,
        ),
        yaxis=dict(
            title="Observed favorite win rate",
            range=[y_min, y_max],
            tickformat=".0%",
            tick0=0.0,
            dtick=0.20,
            gridcolor=COLOR_GRID,
            zerolinecolor=COLOR_GRID,
        ),
    )
    return fig


def build_calibration_table_rows(calibration: FavoriteCalibrationSummary) -> list[dict[str, Any]]:
    """Build the compact confidence-band table preserving engine sign conventions and empty bands."""
    rows: list[dict[str, Any]] = []
    for b in calibration.bins:
        if b.observation_count == 0:
            rows.append({
                "Confidence range": b.label,
                "Observations": 0,
                "Avg predicted confidence": UNAVAILABLE_DISPLAY,
                "Actual favorite win rate": UNAVAILABLE_DISPLAY,
                "Calibration gap": UNAVAILABLE_DISPLAY,
            })
        else:
            rows.append({
                "Confidence range": b.label,
                "Observations": b.observation_count,
                "Avg predicted confidence": format_metric_pct(b.mean_favorite_probability, 1),
                "Actual favorite win rate": format_accuracy_with_denom(
                    b.observed_favorite_win_rate,
                    b.correct_count,
                    b.observation_count,
                ),
                "Calibration gap": format_signed_pp(b.calibration_gap, 1),
            })
    return rows


def build_calibration_warnings(calibration: FavoriteCalibrationSummary) -> list[str]:
    """Generate descriptive small-sample, sparse-bin, and tie-exclusion notices (no CIs/significance)."""
    notices: list[str] = []
    n_dir = calibration.evaluated_directional_count
    if n_dir == 0:
        if calibration.excluded_directional_tie_count > 0:
            notices.append(
                f"{calibration.excluded_directional_tie_count} exact 50/50 tie observation(s) are excluded "
                "from favorite calibration because neither fighter is predicted as a favorite."
            )
        return notices

    if n_dir < SMALL_SAMPLE_DIRECTIONAL_THRESHOLD:
        notices.append(
            f"Limited sample warning: calibration is based on {n_dir} directional observation(s). "
            "Small prospective samples carry wide sampling variance and should not be read as reliable "
            "evidence of calibration quality or drift."
        )

    populated = [b for b in calibration.bins if b.observation_count > 0]
    sparse = [b for b in populated if b.observation_count < SPARSE_CALIBRATION_BIN_THRESHOLD]
    if sparse:
        notices.append(
            f"Sparse confidence bands: {len(sparse)} of {len(populated)} populated band(s) have fewer "
            f"than {SPARSE_CALIBRATION_BIN_THRESHOLD} observations; individual bin win rates are noisy."
        )

    if calibration.excluded_directional_tie_count > 0:
        notices.append(
            f"{calibration.excluded_directional_tie_count} exact 50/50 tie observation(s) were excluded "
            "from favorite calibration bins (retained in Brier score and log loss)."
        )

    return notices


# ------------------------------------------------------------------ breakdowns
def _cohort_row_from_summary(
    label: str,
    summary: ActiveEvaluationSummary,
    *,
    role: str,
) -> dict[str, Any]:
    c = summary.counts
    wm = summary.winner_metrics
    mm = summary.method_metrics
    other_excl = (
        c.excluded_draw
        + c.excluded_no_contest
        + c.excluded_cancelled
        + c.excluded_opponent_replaced
        + c.excluded_invalid_record
    )
    return {
        "Cohort": label,
        "Role": role,
        "In scope": c.cohort_matchups,
        "Evaluated": wm.observation_count,
        "Pending": c.pending_outcomes,
        "Other excl.": other_excl,
        "Directional accuracy": format_accuracy_with_denom(
            wm.directional_accuracy,
            wm.correct_directional_count,
            wm.accuracy_denominator,
        ),
        "Brier score": format_metric_float(wm.brier_score, 4),
        "Log loss": format_metric_float(wm.log_loss, 4),
        "Brier skill": format_signed_float(wm.brier_skill_score, 3),
        "Method eligible": mm.observation_count,
    }


def build_cohort_comparison_rows(report: ProspectiveEvaluationReport) -> list[dict[str, Any]]:
    """Build segregated fighter-history cohort rows respecting active event/model filters."""
    rows: list[dict[str, Any]] = []
    for cohort in COHORT_DISPLAY_ORDER:
        summary = report.cohort_summary(cohort)
        role = "Primary benchmark" if cohort is DEFAULT_PRIMARY_COHORT else "Segregated cohort"
        rows.append(_cohort_row_from_summary(COHORT_SHORT_LABELS[cohort], summary, role=role))
    return rows


def build_combined_cohort_row(report: ProspectiveEvaluationReport) -> dict[str, Any] | None:
    """Build the explicitly requested pooled row separately from segregated cohort rows."""
    if report.combined_summary is None:
        return None
    return _cohort_row_from_summary(
        "Combined all cohorts",
        report.combined_summary,
        role="Explicitly pooled (warning)",
    )


def build_event_breakdown_rows(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
) -> list[EventBreakdownRow]:
    """Aggregate event-level performance over the active snapshot using ``compute_winner_metrics``.

    Never executes extra SQL queries or per-event ledger evaluations, and keeps pending
    events in the selected evaluation population visible.
    """
    included_set = set(active_summary.included_matchup_ids)
    grouped: dict[str, list[MatchupEvaluation]] = {}
    for m in report.matchups:
        if m.matchup_id not in included_set:
            continue
        grouped.setdefault(m.event_id, []).append(m)

    ordered_events = sorted(
        grouped.values(),
        key=lambda items: (items[0].scheduled_date, items[0].event_id),
        reverse=True,
    )

    out: list[EventBreakdownRow] = []
    for items in ordered_events:
        first = items[0]
        winner_obs: list[tuple[float, float, int]] = []
        pending_cnt = 0
        other_excl_cnt = 0
        for item in items:
            if item.cohort_classification is EvaluationClassification.EVALUATED:
                if item.selected_forecast is not None and item.winner_label_a is not None:
                    winner_obs.append(
                        (item.selected_forecast.prob_a, item.selected_forecast.prob_b, item.winner_label_a)
                    )
            elif item.cohort_classification is EvaluationClassification.PENDING_OUTCOME:
                pending_cnt += 1
            else:
                other_excl_cnt += 1

        wm = compute_winner_metrics(winner_obs)
        out.append(
            EventBreakdownRow(
                event_id=first.event_id,
                event_name=first.event_name,
                scheduled_date=first.scheduled_date,
                in_scope_matchups=len(items),
                evaluated_count=wm.observation_count,
                pending_count=pending_cnt,
                other_excluded_count=other_excl_cnt,
                winner_metrics=wm,
            )
        )
    return out


def build_method_class_breakdown(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
) -> list[MethodClassBreakdownRow]:
    """Summarize KO/TKO, SUB, and DEC overall-method predictions vs realized outcomes."""
    eval_set = set(active_summary.evaluated_matchup_ids)
    eligible_items = [
        m for m in report.matchups
        if m.matchup_id in eval_set and m.method_eligible and m.selected_forecast is not None
    ]
    total = len(eligible_items)
    rows: list[MethodClassBreakdownRow] = []
    for method_code in SUPPORTED_METHOD_CLASSES:
        label = METHOD_DISPLAY_LABELS.get(method_code, method_code)
        if total == 0:
            rows.append(
                MethodClassBreakdownRow(
                    method_code=method_code,
                    method_label=label,
                    mean_predicted_prob=None,
                    actual_count=0,
                    actual_share=None,
                    predicted_top_count=0,
                    correct_when_predicted_top=0,
                    precision_when_predicted_top=None,
                    recall_of_actual=None,
                )
            )
            continue

        probs: list[float] = []
        actual_cnt = 0
        pred_top_cnt = 0
        correct_top_cnt = 0
        for item in eligible_items:
            assert item.selected_forecast is not None
            mo = item.selected_forecast.method_overall_dict or {}
            probs.append(float(mo[method_code]))
            is_actual = item.actual_method == method_code
            is_pred = (not item.is_method_tie) and item.predicted_method == method_code
            if is_actual:
                actual_cnt += 1
            if is_pred:
                pred_top_cnt += 1
                if is_actual:
                    correct_top_cnt += 1

        rows.append(
            MethodClassBreakdownRow(
                method_code=method_code,
                method_label=label,
                mean_predicted_prob=math.fsum(probs) / total,
                actual_count=actual_cnt,
                actual_share=actual_cnt / total,
                predicted_top_count=pred_top_cnt,
                correct_when_predicted_top=correct_top_cnt,
                precision_when_predicted_top=(correct_top_cnt / pred_top_cnt) if pred_top_cnt > 0 else None,
                recall_of_actual=(correct_top_cnt / actual_cnt) if actual_cnt > 0 else None,
            )
        )
    return rows


def build_method_confusion_rows(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
) -> list[dict[str, Any]]:
    """Build a compact Actual-vs-Predicted top-method cross-tab over method-eligible fights."""
    eval_set = set(active_summary.evaluated_matchup_ids)
    eligible_items = [
        m for m in report.matchups
        if m.matchup_id in eval_set and m.method_eligible
    ]
    if not eligible_items:
        return []

    has_ties = any(bool(m.is_method_tie) for m in eligible_items)
    rows: list[dict[str, Any]] = []
    for actual_cls in SUPPORTED_METHOD_CLASSES:
        matching_actual = [m for m in eligible_items if m.actual_method == actual_cls]
        row: dict[str, Any] = {
            "Actual method": f"Actual: {actual_cls}",
        }
        for pred_cls in SUPPORTED_METHOD_CLASSES:
            row[f"Predicted: {pred_cls}"] = sum(
                1 for m in matching_actual if (not m.is_method_tie) and m.predicted_method == pred_cls
            )
        if has_ties:
            row["Predicted: Tie"] = sum(1 for m in matching_actual if m.is_method_tie)
        row["Actual total"] = len(matching_actual)
        rows.append(row)
    return rows


def build_method_exclusion_rows(method_metrics: MethodMetrics) -> list[dict[str, Any]]:
    """List explicit method-of-victory exclusions among evaluated winner observations."""
    entries = [
        ("Missing method forecast", method_metrics.excluded_missing_method_forecast),
        ("Invalid method probabilities", method_metrics.excluded_invalid_method_probabilities),
        ("Missing actual method", method_metrics.excluded_missing_actual_method),
        ("Actual method: DQ (unmodelled)", method_metrics.excluded_actual_method_dq),
        ("Actual method: OTHER (unmodelled)", method_metrics.excluded_actual_method_other),
        ("Invalid actual method", method_metrics.excluded_invalid_actual_method),
    ]
    return [
        {"Exclusion reason": label, "Excluded fights": count}
        for label, count in entries
        if count > 0
    ]


# ------------------------------------------------------------------ audit table & detail
def _effective_classification(
    matchup: MatchupEvaluation,
    *,
    active_cohort_mode: str,
) -> EvaluationClassification:
    """Resolve effective status for display (handling Combined cohort mode faithfully)."""
    if (
        active_cohort_mode == COHORT_MODE_COMBINED
        and matchup.selected_forecast is not None
        and matchup.cohort_classification is not None
    ):
        return matchup.cohort_classification
    return matchup.classification


def filter_audit_matchups(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    *,
    status_filter: str = "active_scope",
    search_query: str = "",
) -> list[MatchupEvaluation]:
    """Filter report matchup records for presentation in the Forecast Audit section."""
    included_set = set(active_summary.included_matchup_ids)
    evaluated_set = set(active_summary.evaluated_matchup_ids)
    q = search_query.strip().lower()

    ordered = sorted(
        report.matchups,
        key=lambda m: (m.scheduled_date, m.event_id, m.matchup_id),
        reverse=True,
    )

    filtered: list[MatchupEvaluation] = []
    for m in ordered:
        in_scope = m.matchup_id in included_set
        is_eval = m.matchup_id in evaluated_set
        is_pending_in_scope = in_scope and m.cohort_classification is EvaluationClassification.PENDING_OUTCOME

        if status_filter == "active_scope" and not in_scope:
            continue
        if status_filter == "evaluated" and not is_eval:
            continue
        if status_filter == "pending" and not is_pending_in_scope:
            continue
        if status_filter == "excluded" and (is_eval or is_pending_in_scope):
            continue

        if q:
            sf = m.selected_forecast
            haystack_parts = [
                m.event_name,
                m.event_id,
                m.scheduled_date,
                m.matchup_id,
                m.canonical_fighter_1_id,
                m.canonical_fighter_2_id,
                m.fighter_a_name or "",
                m.fighter_b_name or "",
            ]
            if sf is not None:
                haystack_parts.extend([sf.fighter_a_id, sf.fighter_b_id, sf.fighter_a_name, sf.fighter_b_name])
            haystack = " ".join(haystack_parts).lower()
            if q not in haystack:
                continue

        filtered.append(m)
    return filtered


def paginate_sequence(
    items: Sequence[T],
    *,
    page: int,
    page_size: int,
) -> PageSlice[T]:
    """Return a deterministic clamped page slice for tables."""
    size = max(1, int(page_size))
    total = len(items)
    total_pages = max(1, math.ceil(total / size)) if total else 1
    clamped = min(max(1, int(page)), total_pages)
    start = (clamped - 1) * size
    end = min(start + size, total)
    page_items = tuple(items[start:end])
    return PageSlice(
        items=page_items,
        page=clamped,
        page_size=size,
        total_items=total,
        total_pages=total_pages,
        start_index=(start + 1) if page_items else 0,
        end_index=end if page_items else 0,
    )


def _matchup_title(m: MatchupEvaluation) -> str:
    if m.selected_forecast is not None:
        return f"{m.selected_forecast.fighter_a_name} vs. {m.selected_forecast.fighter_b_name}"
    if m.fighter_a_name and m.fighter_b_name:
        return f"{m.fighter_a_name} vs. {m.fighter_b_name}"
    return f"{m.canonical_fighter_1_id} vs. {m.canonical_fighter_2_id}"


def _resolve_predicted_winner(m: MatchupEvaluation) -> tuple[str, str]:
    """Return ``(predicted_winner_display, confidence_display)`` strictly from stored probabilities."""
    sf = m.selected_forecast
    if sf is None:
        return UNAVAILABLE_DISPLAY, UNAVAILABLE_DISPLAY
    if sf.prob_a == sf.prob_b:
        return "Exact 50/50 tie", "50.0% (tie)"
    if sf.prob_a > sf.prob_b:
        return sf.fighter_a_name, format_metric_pct(sf.prob_a, 1)
    return sf.fighter_b_name, format_metric_pct(sf.prob_b, 1)


def _resolve_winner_name_for_outcome(m: MatchupEvaluation) -> str | None:
    """Resolve winner display strictly by stable fighter ID; never guess without a selected forecast."""
    oc = m.latest_outcome
    if oc is None or oc.winner_fighter_id is None:
        return None
    sf = m.selected_forecast
    if sf is not None:
        if oc.winner_fighter_id == sf.fighter_a_id:
            return sf.fighter_a_name
        if oc.winner_fighter_id == sf.fighter_b_id:
            return sf.fighter_b_name
    return f"ID {oc.winner_fighter_id}"


def _format_actual_outcome(m: MatchupEvaluation) -> str:
    oc = m.latest_outcome
    if oc is None:
        return "Pending"
    suffix_parts: list[str] = []
    if oc.outcome_method:
        suffix_parts.append(oc.outcome_method)
    if oc.end_round is not None:
        suffix_parts.append(f"R{oc.end_round}")
    detail = f" ({' '.join(suffix_parts)})" if suffix_parts else ""
    corr_note = f" [rev {oc.revision_number}]" if oc.outcome_revision_count > 1 else ""
    if oc.outcome_status is OutcomeStatus.WIN:
        winner_lbl = _resolve_winner_name_for_outcome(m) or "Winner missing"
        return f"Win: {winner_lbl}{detail}{corr_note}"
    return f"{format_outcome_status_short(oc.outcome_status)}{detail}{corr_note}"


def _format_eval_status_badge(
    m: MatchupEvaluation,
    *,
    active_cohort_mode: str,
) -> str:
    eff = _effective_classification(m, active_cohort_mode=active_cohort_mode)
    if eff is EvaluationClassification.EVALUATED:
        if m.is_directional_tie:
            return "Evaluated · 50/50 tie"
        if m.is_directional_correct is True:
            return "Evaluated · Correct"
        if m.is_directional_correct is False:
            return "Evaluated · Incorrect"
        return "Evaluated"
    return format_classification_label(eff)


def format_audit_table_row(
    m: MatchupEvaluation,
    *,
    active_cohort_mode: str,
) -> dict[str, str]:
    """Format one compact audit table row (avoiding excessive horizontal width)."""
    pred_winner, conf = _resolve_predicted_winner(m)
    return {
        "Event": f"{m.event_name} ({m.scheduled_date})",
        "Matchup": _matchup_title(m),
        "Predicted winner": pred_winner,
        "Confidence": conf,
        "Actual outcome": _format_actual_outcome(m),
        "Evaluation status": _format_eval_status_badge(m, active_cohort_mode=active_cohort_mode),
    }


def build_matchup_detail_view(
    m: MatchupEvaluation,
    *,
    policy: ForecastSelectionPolicy,
    active_cohort_mode: str,
) -> MatchupDetailView:
    """Construct an auditable detail view for one matchup using only available report fields."""
    sf = m.selected_forecast
    oc = m.latest_outcome
    eff_cls = _effective_classification(m, active_cohort_mode=active_cohort_mode)
    pred_winner, conf = _resolve_predicted_winner(m)

    if sf is not None:
        is_rev = sf.original_orientation is FighterOrientation.REVERSED
        orient_lbl = (
            "Reversed corner order (Fighter A is canonical fighter 2; scored identically by stable ID)"
            if is_rev
            else "Canonical corner order"
        )
        prob_a_disp = format_metric_pct(sf.prob_a, 1)
        prob_b_disp = format_metric_pct(sf.prob_b, 1)
        prob_a_exact = f"{sf.prob_a:.6f}"
        prob_b_exact = f"{sf.prob_b:.6f}"
        fc_rev_disp = (
            f"Rev {sf.revision_number} of {m.forecast_revision_count} recorded "
            f"({m.qualifying_forecast_count} qualifying)"
        )
        bout_ctx = (
            f"{sf.weight_class} · {sf.scheduled_rounds} rds"
            + (" · Title fight" if sf.is_title else "")
        )
        cohort_disp = COHORT_LABELS.get(sf.matchup_cohort, sf.matchup_cohort.value)
        if sf.method_overall is not None:
            mo = sf.method_overall_dict or {}
            method_probs_disp = " · ".join(
                f"{cls_name}: {format_metric_pct(mo.get(cls_name), 1)}"
                for cls_name in SUPPORTED_METHOD_CLASSES
            )
        else:
            method_probs_disp = f"{UNAVAILABLE_DISPLAY} (not recorded on selected forecast)"
    else:
        is_rev = False
        orient_lbl = f"{UNAVAILABLE_DISPLAY} (no qualifying forecast selected)"
        prob_a_disp = UNAVAILABLE_DISPLAY
        prob_b_disp = UNAVAILABLE_DISPLAY
        prob_a_exact = UNAVAILABLE_DISPLAY
        prob_b_exact = UNAVAILABLE_DISPLAY
        fc_rev_disp = (
            f"None (0 qualifying of {m.forecast_revision_count} recorded revision(s))"
        )
        bout_ctx = UNAVAILABLE_DISPLAY
        cohort_disp = UNAVAILABLE_DISPLAY
        method_probs_disp = UNAVAILABLE_DISPLAY

    if oc is not None:
        is_corr = oc.outcome_revision_count > 1
        oc_rev_disp = (
            f"Rev {oc.revision_number} of {oc.outcome_revision_count}"
            + (" (corrected)" if is_corr else " (initial)")
        )
        if oc.outcome_status is OutcomeStatus.WIN:
            winner_name = _resolve_winner_name_for_outcome(m)
            if oc.winner_fighter_id and sf is not None and m.winner_side in ("A", "B"):
                actual_winner_disp = f"{winner_name} (`{oc.winner_fighter_id}`, recorded side {m.winner_side})"
            elif oc.winner_fighter_id:
                actual_winner_disp = f"`{oc.winner_fighter_id}`"
            else:
                actual_winner_disp = f"{UNAVAILABLE_DISPLAY} (missing winner ID)"
        else:
            actual_winner_disp = f"{UNAVAILABLE_DISPLAY} ({format_outcome_status_short(oc.outcome_status)})"
    else:
        is_corr = False
        oc_rev_disp = "Pending (0 outcome revisions)"
        actual_winner_disp = "Pending"

    if m.is_directional_tie is True:
        winner_dir_disp = "Exact 50/50 tie (excluded from directional accuracy; retained in Brier/log loss)"
    elif m.is_directional_correct is True:
        winner_dir_disp = "Correct favorite prediction"
    elif m.is_directional_correct is False:
        winner_dir_disp = "Incorrect favorite prediction"
    else:
        winner_dir_disp = UNAVAILABLE_DISPLAY

    if m.method_eligible:
        if m.is_method_tie:
            pred_method_disp = f"Tie ({' / '.join(m.tied_top_methods)})"
            method_dir_disp = "Top-method tie (excluded from top-method accuracy; retained in Brier/log loss)"
        else:
            pred_method_disp = m.predicted_method or UNAVAILABLE_DISPLAY
            if m.is_method_correct is True:
                method_dir_disp = "Correct top method"
            elif m.is_method_correct is False:
                method_dir_disp = "Incorrect top method"
            else:
                method_dir_disp = UNAVAILABLE_DISPLAY
        method_status_disp = "Evaluated (overall fight method)"
    else:
        pred_method_disp = UNAVAILABLE_DISPLAY
        method_dir_disp = UNAVAILABLE_DISPLAY
        method_status_disp = f"Excluded · {format_method_exclusion_label(m.method_exclusion_reason)}"

    # When in Combined cohort mode, omit the primary-cohort-only exclusion reason if evaluated/pending in combined scope.
    raw_reasons = m.exclusion_reasons
    if active_cohort_mode == COHORT_MODE_COMBINED and eff_cls is not EvaluationClassification.EXCLUDED_COHORT:
        raw_reasons = tuple(r for r in raw_reasons if not r.startswith("cohort_outside_primary_benchmark:"))
    pretty_reasons = tuple(format_exclusion_reason_label(r) for r in raw_reasons)

    return MatchupDetailView(
        matchup_id=m.matchup_id,
        event_id=m.event_id,
        event_name=m.event_name,
        scheduled_date=m.scheduled_date,
        policy_label=POLICY_LABELS.get(policy.value, policy.value),
        matchup_title=_matchup_title(m),
        evaluation_status_label=_format_eval_status_badge(m, active_cohort_mode=active_cohort_mode),
        effective_classification=eff_cls,
        primary_classification=m.classification,
        cohort_classification=m.cohort_classification,
        has_selected_forecast=sf is not None,
        has_outcome=oc is not None,
        forecast_revision_count=m.forecast_revision_count,
        qualifying_forecast_count=m.qualifying_forecast_count,
        canonical_fighter_1_id=m.canonical_fighter_1_id,
        canonical_fighter_2_id=m.canonical_fighter_2_id,
        fighter_a_id=None if sf is None else sf.fighter_a_id,
        fighter_a_name=sf.fighter_a_name if sf is not None else m.fighter_a_name,
        fighter_b_id=None if sf is None else sf.fighter_b_id,
        fighter_b_name=sf.fighter_b_name if sf is not None else m.fighter_b_name,
        orientation_label=orient_lbl,
        is_reversed_orientation=is_rev,
        prob_a_display=prob_a_disp,
        prob_b_display=prob_b_disp,
        prob_a_exact=prob_a_exact,
        prob_b_exact=prob_b_exact,
        predicted_winner_display=pred_winner,
        confidence_display=conf,
        actual_outcome_display=_format_actual_outcome(m),
        actual_winner_display=actual_winner_disp,
        selected_forecast_revision_display=fc_rev_disp,
        selected_forecast_id=None if sf is None else sf.forecast_id,
        selected_forecast_recorded_utc=None if sf is None else sf.recorded_at_utc,
        selected_forecast_cutoff_utc=None if sf is None else sf.eligibility_cutoff_utc,
        selected_forecast_cutoff_source=None if sf is None else sf.eligibility_cutoff_source.value,
        bout_context_display=bout_ctx,
        cohort_display=cohort_disp,
        outcome_revision_display=oc_rev_disp,
        outcome_id=None if oc is None else oc.outcome_id,
        outcome_recorded_utc=None if oc is None else oc.recorded_at_utc,
        first_outcome_recorded_utc=None if oc is None else oc.first_outcome_recorded_at_utc,
        outcome_source_ref=None if oc is None else oc.source_ref,
        outcome_correction_reason=None if oc is None else oc.correction_reason,
        is_outcome_corrected=is_corr,
        replacement_matchup_id=None if oc is None else oc.replacement_matchup_id,
        method_probs_display=method_probs_disp,
        predicted_method_display=pred_method_disp,
        actual_method_display=m.actual_method or UNAVAILABLE_DISPLAY,
        method_status_display=method_status_disp,
        winner_brier_display=format_metric_float(m.brier_contribution, 4),
        winner_log_loss_display=format_metric_float(m.log_loss_contribution, 4),
        winner_directional_display=winner_dir_disp,
        method_brier_display=format_metric_float(m.method_brier_contribution, 4),
        method_log_loss_display=format_metric_float(m.method_log_loss_contribution, 4),
        method_directional_display=method_dir_disp,
        exclusion_reasons_display=pretty_reasons,
        raw_exclusion_reasons=raw_reasons,
        model_type=None if sf is None else sf.model_type,
        model_version=None if sf is None else sf.model_version,
        model_fingerprint=None if sf is None else sf.model_artifact_fingerprint,
        model_fingerprint_short=format_short_hash(None if sf is None else sf.model_artifact_fingerprint, 12),
        model_trained_at_utc=None if sf is None else sf.model_trained_at_utc,
        data_source_commit=None if sf is None else sf.data_source_commit,
        data_source_commit_short=format_short_hash(None if sf is None else sf.data_source_commit, 10),
        latest_historical_fight_date=None if sf is None else sf.latest_historical_fight_date,
        predictor_as_of_date=None if sf is None else sf.predictor_as_of_date,
        app_git_revision=None if sf is None else sf.app_git_revision,
        app_git_revision_short=format_short_hash(None if sf is None else sf.app_git_revision, 10),
    )


# ------------------------------------------------------------------ provenance
def build_provenance_view(
    report: ProspectiveEvaluationReport,
    active_summary: ActiveEvaluationSummary,
    cohort_mode: str,
) -> ProvenanceView:
    """Build provenance tables and mixed-model notices separating selected vs evaluated scopes."""
    sel_prov = active_summary.selected_provenance
    eval_prov = active_summary.evaluated_provenance

    eval_warning = eval_prov.mixed_model_warning if eval_prov.has_mixed_models else None
    sel_note: str | None = None
    if sel_prov.has_mixed_models and not eval_prov.has_mixed_models:
        sel_note = (
            f"Selected forecasts in this scope span {len(sel_prov.model_fingerprints)} model artifact "
            f"fingerprint(s) and {len(sel_prov.model_versions)} version(s) "
            f"(evaluated observations currently reflect {len(eval_prov.model_fingerprints)} fingerprint(s))."
        )

    model_rows = tuple(
        {
            "Model": entry.model_type.replace("_", " "),
            "Version": entry.model_version,
            "Artifact fingerprint": format_short_hash(entry.model_artifact_fingerprint, 12),
            "Selected matchups": entry.matchup_count,
            "Evaluated winners": entry.evaluated_winner_count,
            "Method eligible": entry.method_eligible_count,
        }
        for entry in sel_prov.model_breakdown
    )

    dataset_rows = tuple(
        {
            "Dataset commit": format_short_hash(entry.data_source_commit, 10),
            "Historical data through": entry.latest_historical_fight_date,
            "Predictor as-of date": entry.predictor_as_of_date,
            "Selected matchups": entry.matchup_count,
            "Evaluated winners": entry.evaluated_winner_count,
        }
        for entry in sel_prov.dataset_breakdown
    )

    return ProvenanceView(
        generated_at_utc=report.generated_at_utc,
        schema_version=report.schema_version,
        policy_label=POLICY_LABELS.get(report.policy.value, report.policy.value),
        cohort_scope_label=COHORT_MODE_LABELS.get(cohort_mode, active_summary.label),
        selected_matchup_count=active_summary.counts.cohort_matchups,
        evaluated_winner_count=active_summary.counts.evaluated_winner_observations,
        method_eligible_count=active_summary.method_metrics.observation_count,
        evaluated_has_mixed_models=eval_prov.has_mixed_models,
        selected_has_mixed_models=sel_prov.has_mixed_models,
        evaluated_mixed_model_warning=eval_warning,
        selected_mixed_model_note=sel_note,
        selected_provenance=sel_prov,
        evaluated_provenance=eval_prov,
        model_rows=model_rows,
        dataset_rows=dataset_rows,
        full_model_fingerprints=sel_prov.model_fingerprints,
        full_data_source_commits=sel_prov.data_source_commits,
        full_app_git_revisions=sel_prov.app_git_revisions,
    )


# ------------------------------------------------------------------ typed error mapping
def _is_lock_or_busy_exception(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, sqlite3.OperationalError) and _is_busy_error(cur):
            return True
        msg = str(cur).lower()
        if "database is locked" in msg or "database is busy" in msg or "table is locked" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def classify_evaluation_error(
    exc: BaseException,
    *,
    db_path: Path | None = None,
) -> DashboardErrorView:
    """Convert typed ledger/evaluation/SQLite exceptions into actionable, sanitized UI errors."""
    raw_msg = sanitize_path_from_message(str(exc), db_path)
    lower = raw_msg.lower()

    if _is_lock_or_busy_exception(exc):
        return DashboardErrorView(
            state_code="database_locked",
            level="warning",
            title="Local forecast ledger is temporarily locked",
            message=(
                "Another operation is currently writing to the local SQLite ledger, so a consistent "
                "read-only snapshot could not be acquired right now."
            ),
            recovery_hint="Wait a moment and click **Refresh evaluation** to retry.",
        )

    if isinstance(exc, LedgerNotInitializedError):
        is_empty_file = "empty" in lower
        return DashboardErrorView(
            state_code="uninitialized",
            level="info",
            title="Local forecast ledger is not initialized",
            message=(
                "The configured ledger file is empty and has not been initialized yet."
                if is_empty_file
                else "No local forecast ledger database exists at the configured location yet."
            ),
            recovery_hint=(
                "Forecast Performance is strictly read-only and never creates or initializes databases. "
                "Initialize the ledger explicitly on the **Upcoming Card** or **Forecast History** tab first."
            ),
        )

    if isinstance(exc, UnsupportedSchemaVersionError):
        return DashboardErrorView(
            state_code="unsupported_schema",
            level="error",
            title="Unsupported newer ledger schema version",
            message=(
                f"The local forecast ledger uses a newer schema version than this application supports "
                f"(supported: schema v{SCHEMA_VERSION}). Details: {raw_msg}"
            ),
            recovery_hint="Update Gidigbo before evaluating this ledger. No files were modified.",
        )

    if isinstance(exc, SchemaVersionError):
        if "schema version 1" in lower or "requires schema v" in lower:
            return DashboardErrorView(
                state_code="needs_migration",
                level="warning",
                title=f"Ledger schema migration required (v{SCHEMA_VERSION})",
                message=(
                    f"Prospective evaluation requires schema v{SCHEMA_VERSION}. "
                    f"Details: {raw_msg}"
                ),
                recovery_hint=(
                    "Forecast Performance is strictly read-only and will not migrate the database. "
                    "Run explicit migration on the **Upcoming Card** or **Forecast History** tab first."
                ),
            )
        return DashboardErrorView(
            state_code="schema_error",
            level="error",
            title="Incompatible or incomplete ledger schema",
            message=f"The configured SQLite database is not a valid schema v{SCHEMA_VERSION} forecast ledger: {raw_msg}",
            recovery_hint="Verify the configured ledger path and schema integrity. No files were modified.",
        )

    if isinstance(exc, CorruptLedgerError):
        if "foreign-key" in lower or "relational integrity" in lower:
            return DashboardErrorView(
                state_code="foreign_key_error",
                level="error",
                title="Ledger relational integrity check failed",
                message=f"Foreign-key integrity verification failed on the local forecast ledger: {raw_msg}",
                recovery_hint=(
                    "Evaluation failed closed rather than displaying unreliable metrics. "
                    "Restore a verified backup before continuing; no files were modified."
                ),
            )
        return DashboardErrorView(
            state_code="corrupt_ledger",
            level="error",
            title="Unreadable or corrupt forecast ledger",
            message=f"Could not read a valid prospective forecast ledger: {raw_msg}",
            recovery_hint=(
                "Forecast Performance never repairs, resets, or recreates databases. "
                "Check the database file or restore from an online SQLite backup."
            ),
        )

    if isinstance(exc, EvaluationValidationError):
        return DashboardErrorView(
            state_code="validation_error",
            level="error",
            title="Invalid evaluation filter or configuration",
            message=f"Evaluation settings were rejected: {raw_msg}",
            recovery_hint="Reset dashboard filters or verify the evaluation settings and retry.",
        )

    if isinstance(exc, (EvaluationError, LedgerError)):
        return DashboardErrorView(
            state_code="evaluation_error",
            level="error",
            title="Unable to evaluate local forecast ledger",
            message=raw_msg or "The local forecast ledger could not be opened for read-only evaluation.",
            recovery_hint="Verify storage permissions and ledger configuration, then click **Refresh evaluation**.",
        )

    if isinstance(exc, (sqlite3.Error, OSError)):
        return DashboardErrorView(
            state_code="storage_error",
            level="error",
            title="Local ledger storage unavailable",
            message=f"Could not access the local forecast ledger safely: {raw_msg}",
            recovery_hint="Verify that local disk storage is available and readable, then retry.",
        )

    return DashboardErrorView(
        state_code="unexpected_error",
        level="error",
        title="Prospective evaluation failed",
        message="An unexpected error prevented reading a fresh evaluation report.",
        recovery_hint="Retry with **Refresh evaluation** after checking the local ledger status.",
    )
