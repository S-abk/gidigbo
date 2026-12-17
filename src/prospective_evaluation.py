"""UI-independent, read-only prospective forecast evaluation engine (M5B.1).

Evaluates immutable pre-event forecasts recorded in Gidigbo's schema v2 SQLite
forecast ledger against authoritative settled outcomes without modifying,
initializing, or migrating any database files.

Design guarantees:
- Strictly independent of Streamlit, ``Predictor``, model artifacts, datasets,
  and network access.
- Read-only SQLite access (``?mode=ro`` + ``PRAGMA query_only = ON``) inside a
  single consistent read transaction snapshot per report.
- Deterministic forecast selection (``FIRST_ELIGIBLE`` default,
  ``LATEST_ELIGIBLE`` optional) using revision order, enforcing stored
  eligibility, non-replay status, pre-cutoff timing, and pre-first-outcome
  timing before any reporting filters are applied.
- Cohort segregation reusing ``MatchupCohort`` with ``known_with_history`` as
  the default primary benchmark; non-primary cohorts are never silently pooled
  into primary metrics.
- Full IEEE-754 double-precision calculations with explicit tie handling,
  documented log-loss clipping, explicit unavailability (``None``) for empty
  samples, and complete count reconciliation invariants.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from enum import Enum
import math
import numbers
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import urllib.parse

from src.forecast_ledger import (
    ALLOWED_OUTCOME_METHODS,
    ALLOWED_SCHEDULED_ROUNDS,
    CutoffSource,
    EligibilityStatus,
    FighterOrientation,
    ForecastLedger,
    LedgerError,
    LedgerNotInitializedError,
    MIN_MIGRATABLE_SCHEMA_VERSION,
    MatchupCohort,
    OutcomeRecord,
    OutcomeStatus,
    OutcomeValidationError,
    PROBABILITY_TOLERANCE,
    SCHEMA_VERSION,
    SchemaVersionError,
    UnsupportedSchemaVersionError,
    _BUSY_TIMEOUT_MS,
    _EXPECTED_TABLES,
    _EXPECTED_TRIGGERS,
    _MAX_LOCK_RETRIES,
    _V1_EXPECTED_TRIGGERS,
    _is_busy_error,
)
from src.method_model import METHODS

__all__ = [
    "LOG_LOSS_CLIP_EPS",
    "NEUTRAL_BRIER_BASELINE",
    "NEUTRAL_LOG_LOSS_BASELINE",
    "NEUTRAL_DIRECTIONAL_ACCURACY_BASELINE",
    "NEUTRAL_METHOD_BRIER_BASELINE",
    "NEUTRAL_METHOD_LOG_LOSS_BASELINE",
    "NEUTRAL_METHOD_ACCURACY_BASELINE",
    "SUPPORTED_METHOD_CLASSES",
    "FAVORITE_CALIBRATION_BIN_EDGES",
    "CALIBRATION_GAP_CONVENTION",
    "MULTICLASS_BRIER_CONVENTION",
    "DEFAULT_PRIMARY_COHORT",
    "COHORT_DISPLAY_ORDER",
    "COHORT_LABELS",
    "EvaluationError",
    "CorruptLedgerError",
    "EvaluationValidationError",
    "ForecastSelectionPolicy",
    "EvaluationClassification",
    "MethodExclusionReason",
    "EvaluationConfig",
    "SelectedForecastRef",
    "OutcomeRef",
    "MatchupEvaluation",
    "NeutralWinnerBaselines",
    "WinnerMetrics",
    "CalibrationBin",
    "FavoriteCalibrationSummary",
    "NeutralMethodBaselines",
    "MethodMetrics",
    "ModelProvenanceCount",
    "DatasetProvenanceCount",
    "ProvenanceAuditSummary",
    "PrimaryClassificationCounts",
    "LedgerDiagnosticCounts",
    "CoverageAndExclusionAccounting",
    "CohortClassificationCounts",
    "CohortEvaluationSummary",
    "CombinedCohortSummary",
    "ProspectiveEvaluationReport",
    "ProspectiveEvaluationEngine",
    "evaluate_prospective_ledger",
    "binary_brier_contribution",
    "binary_log_loss_contribution",
    "multiclass_brier_contribution",
    "multiclass_log_loss_contribution",
    "assign_favorite_calibration_bin",
    "compute_winner_metrics",
    "compute_favorite_calibration",
    "compute_method_metrics",
]

# ------------------------------------------------------------------ constants
LOG_LOSS_CLIP_EPS: float = 1e-15
NEUTRAL_BRIER_BASELINE: float = 0.25
NEUTRAL_LOG_LOSS_BASELINE: float = math.log(2.0)
NEUTRAL_DIRECTIONAL_ACCURACY_BASELINE: float = 0.5
NEUTRAL_METHOD_BRIER_BASELINE: float = 2.0 / 3.0
NEUTRAL_METHOD_LOG_LOSS_BASELINE: float = math.log(3.0)
NEUTRAL_METHOD_ACCURACY_BASELINE: float = 1.0 / 3.0

SUPPORTED_METHOD_CLASSES: tuple[str, ...] = tuple(METHODS)
_SUPPORTED_METHOD_SET: frozenset[str] = frozenset(SUPPORTED_METHOD_CLASSES)

FAVORITE_CALIBRATION_BIN_EDGES: tuple[tuple[float, float, bool], ...] = (
    (0.50, 0.55, False),
    (0.55, 0.60, False),
    (0.60, 0.65, False),
    (0.65, 0.70, False),
    (0.70, 0.75, False),
    (0.75, 0.80, False),
    (0.80, 0.85, False),
    (0.85, 0.90, False),
    (0.90, 0.95, False),
    (0.95, 1.00, True),
)
CALIBRATION_GAP_CONVENTION: str = "observed_favorite_win_rate - mean_favorite_probability"
MULTICLASS_BRIER_CONVENTION: str = "mean_sum_of_squared_class_errors"

DEFAULT_PRIMARY_COHORT: MatchupCohort = MatchupCohort.KNOWN_WITH_HISTORY
COHORT_DISPLAY_ORDER: tuple[MatchupCohort, ...] = (
    MatchupCohort.KNOWN_WITH_HISTORY,
    MatchupCohort.KNOWN_ZERO_HISTORY,
    MatchupCohort.UNKNOWN_EXTERNAL,
)
COHORT_LABELS: Mapping[MatchupCohort, str] = {
    MatchupCohort.KNOWN_WITH_HISTORY: "Primary benchmark (known fighters with UFC history)",
    MatchupCohort.KNOWN_ZERO_HISTORY: "Known UFCStats fighters (zero prior UFC fights)",
    MatchupCohort.UNKNOWN_EXTERNAL: "Unknown external fighters (debutants outside UFCStats)",
}

_EPOCH_UTC: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)
_FK_VIOLATION_SAMPLE_LIMIT: int = 5


# ------------------------------------------------------------------ exceptions
class EvaluationError(LedgerError):
    """Base error for prospective evaluation failures."""


class CorruptLedgerError(EvaluationError):
    """Raised when the ledger file is unreadable, structurally corrupt, violates relational integrity, or fails snapshot reconciliation."""


class EvaluationValidationError(EvaluationError):
    """Raised when evaluation configuration or direct metric inputs are invalid."""


# ------------------------------------------------------------------ enums
class ForecastSelectionPolicy(str, Enum):
    """Deterministic per-matchup forecast revision selection policy."""

    FIRST_ELIGIBLE = "first_eligible"
    LATEST_ELIGIBLE = "latest_eligible"


class EvaluationClassification(str, Enum):
    """Mutually exclusive final evaluation status for one unique matchup."""

    EVALUATED = "evaluated"
    PENDING_OUTCOME = "pending_outcome"
    EXCLUDED_NO_QUALIFYING_FORECAST = "excluded_no_qualifying_forecast"
    EXCLUDED_COHORT = "excluded_cohort"
    EXCLUDED_REPORTING_FILTER = "excluded_reporting_filter"
    EXCLUDED_DRAW = "excluded_draw"
    EXCLUDED_NO_CONTEST = "excluded_no_contest"
    EXCLUDED_CANCELLED = "excluded_cancelled"
    EXCLUDED_OPPONENT_REPLACED = "excluded_opponent_replaced"
    EXCLUDED_INVALID_RECORD = "excluded_invalid_record"


class MethodExclusionReason(str, Enum):
    """Explicit reason why a matchup does not contribute to method-of-victory metrics."""

    NOT_WINNER_EVALUATED = "not_winner_evaluated"
    MISSING_METHOD_FORECAST = "missing_method_forecast"
    INVALID_METHOD_PROBABILITIES = "invalid_method_probabilities"
    MISSING_ACTUAL_METHOD = "missing_actual_method"
    UNSUPPORTED_ACTUAL_METHOD_DQ = "unsupported_actual_method_dq"
    UNSUPPORTED_ACTUAL_METHOD_OTHER = "unsupported_actual_method_other"
    INVALID_ACTUAL_METHOD = "invalid_actual_method"


# ------------------------------------------------------------------ helper validators
def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_")


def _is_exact_int(value: Any) -> bool:
    """Return True only for exact integral scalars (never bool, float, str, bytes, or None)."""
    if _is_bool_like(value):
        return False
    return isinstance(value, numbers.Integral)


def _validate_log_loss_eps(eps: Any) -> float:
    if _is_bool_like(eps) or isinstance(eps, (str, bytes)) or eps is None:
        raise EvaluationValidationError(f"eps must be finite in (0, 0.5), got {eps!r}")
    try:
        eps_f = float(eps)
    except (TypeError, ValueError) as exc:
        raise EvaluationValidationError(f"eps must be finite in (0, 0.5), got {eps!r}") from exc
    if not math.isfinite(eps_f) or eps_f <= 0.0 or eps_f >= 0.5:
        raise EvaluationValidationError(f"eps must be finite in (0, 0.5), got {eps!r}")
    return eps_f


def _default_utc_clock() -> datetime:
    return datetime.now(timezone.utc)


def _validate_clock_utc(ts: Any) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise EvaluationValidationError(
            f"Evaluation clock must return a timezone-aware datetime, got {ts!r}"
        )
    return ts.astimezone(timezone.utc)


def _iso_to_utc_microseconds(raw: Any) -> int | None:
    """Parse an aware ISO-8601 timestamp into exact integer UTC microseconds since epoch."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    utc_dt = dt.astimezone(timezone.utc)
    delta = utc_dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _parse_iso_date_safe(raw: Any) -> date | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) != 10:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _coerce_finite_probability(value: Any, field_name: str) -> float:
    if _is_bool_like(value):
        raise EvaluationValidationError(f"{field_name} must be a finite float in [0, 1], not bool ({value!r})")
    if isinstance(value, (str, bytes)) or value is None:
        raise EvaluationValidationError(f"{field_name} must be a finite numeric probability, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationValidationError(f"{field_name} must be a finite numeric probability, got {value!r}") from exc
    if not math.isfinite(f):
        raise EvaluationValidationError(f"{field_name} must be finite (no NaN/Inf), got {value!r}")
    if f < 0.0 or f > 1.0:
        raise EvaluationValidationError(f"{field_name} must be in [0.0, 1.0], got {f!r}")
    return 0.0 if f == 0.0 else f


def _validate_binary_probabilities(prob_a: Any, prob_b: Any) -> tuple[float, float]:
    pa = _coerce_finite_probability(prob_a, "prob_a")
    pb = _coerce_finite_probability(prob_b, "prob_b")
    if abs((pa + pb) - 1.0) > PROBABILITY_TOLERANCE:
        raise EvaluationValidationError(
            f"Complementary probabilities prob_a + prob_b must equal 1.0 "
            f"(±{PROBABILITY_TOLERANCE:g}), got {pa + pb!r}"
        )
    return pa, pb


def _validate_method_probabilities(raw: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise EvaluationValidationError(
            f"method_overall must be a mapping with keys {SUPPORTED_METHOD_CLASSES}"
        )
    keys = set(raw.keys())
    if keys != _SUPPORTED_METHOD_SET:
        raise EvaluationValidationError(
            f"method_overall must have exact keys {sorted(_SUPPORTED_METHOD_SET)}, got {sorted(map(str, keys))}"
        )
    out = {m: _coerce_finite_probability(raw[m], f"method_overall[{m!r}]") for m in SUPPORTED_METHOD_CLASSES}
    total = math.fsum(out.values())
    if abs(total - 1.0) > PROBABILITY_TOLERANCE:
        raise EvaluationValidationError(
            f"method_overall probabilities must sum to 1.0 (±{PROBABILITY_TOLERANCE:g}), got {total!r}"
        )
    return out


def _validate_binary_label(y_a: Any) -> int:
    if _is_bool_like(y_a) or not isinstance(y_a, numbers.Integral) or int(y_a) not in (0, 1):
        raise EvaluationValidationError(f"Binary winner label y must be integer 0 or 1, got {y_a!r}")
    return int(y_a)


def _normalize_optional_filter(
    values: Sequence[str] | None,
    field_name: str,
) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise EvaluationValidationError(
            f"{field_name} must be a sequence of strings (e.g. tuple/list), not a single string"
        )
    cleaned: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise EvaluationValidationError(f"{field_name} entries must be non-empty strings, got {item!r}")
        cleaned.append(item.strip())
    return tuple(sorted(set(cleaned)))


# ------------------------------------------------------------------ immutable data structures
@dataclass(frozen=True)
class EvaluationConfig:
    """Immutable configuration controlling selection policy, cohort scope, and post-selection filters.

    Reporting filters (``event_ids``, ``model_artifact_fingerprints``, ``model_versions``,
    ``data_source_commits``) are always applied **after** per-matchup forecast selection and
    never switch a matchup to a different forecast revision to satisfy a filter.
    """

    policy: ForecastSelectionPolicy = ForecastSelectionPolicy.FIRST_ELIGIBLE
    primary_cohort: MatchupCohort = DEFAULT_PRIMARY_COHORT
    include_combined_summary: bool = False
    event_ids: tuple[str, ...] | None = None
    model_artifact_fingerprints: tuple[str, ...] | None = None
    model_versions: tuple[str, ...] | None = None
    data_source_commits: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.policy, ForecastSelectionPolicy):
            policy = self.policy
        elif isinstance(self.policy, str):
            try:
                policy = ForecastSelectionPolicy(self.policy.strip().lower())
            except ValueError as exc:
                raise EvaluationValidationError(f"Invalid ForecastSelectionPolicy: {self.policy!r}") from exc
        else:
            raise EvaluationValidationError(f"Invalid ForecastSelectionPolicy: {self.policy!r}")

        if isinstance(self.primary_cohort, MatchupCohort):
            cohort = self.primary_cohort
        elif isinstance(self.primary_cohort, str):
            try:
                cohort = MatchupCohort(self.primary_cohort.strip().lower())
            except ValueError as exc:
                raise EvaluationValidationError(f"Invalid primary_cohort: {self.primary_cohort!r}") from exc
        else:
            raise EvaluationValidationError(f"Invalid primary_cohort: {self.primary_cohort!r}")

        if not isinstance(self.include_combined_summary, bool):
            raise EvaluationValidationError(
                f"include_combined_summary must be a bool, got {self.include_combined_summary!r}"
            )

        object.__setattr__(self, "policy", policy)
        object.__setattr__(self, "primary_cohort", cohort)
        object.__setattr__(self, "event_ids", _normalize_optional_filter(self.event_ids, "event_ids"))
        object.__setattr__(
            self,
            "model_artifact_fingerprints",
            _normalize_optional_filter(self.model_artifact_fingerprints, "model_artifact_fingerprints"),
        )
        object.__setattr__(
            self,
            "model_versions",
            _normalize_optional_filter(self.model_versions, "model_versions"),
        )
        object.__setattr__(
            self,
            "data_source_commits",
            _normalize_optional_filter(self.data_source_commits, "data_source_commits"),
        )

    @property
    def has_reporting_filters(self) -> bool:
        return any(
            flt is not None
            for flt in (
                self.event_ids,
                self.model_artifact_fingerprints,
                self.model_versions,
                self.data_source_commits,
            )
        )


@dataclass(frozen=True)
class SelectedForecastRef:
    """Lightweight immutable snapshot of the single selected forecast revision for a matchup.

    Exposes ``matchup_id``, ``fighter_a_id``, and ``fighter_b_id`` so it satisfies
    ``OutcomeRecord.winner_side_for(forecast)`` without loading full artifact manifests
    or superseded revisions.
    """

    forecast_id: str
    matchup_id: str
    revision_number: int
    recorded_at_utc: str
    eligibility_cutoff_utc: str
    eligibility_cutoff_source: CutoffSource
    fighter_a_id: str
    fighter_b_id: str
    fighter_a_name: str
    fighter_b_name: str
    original_orientation: FighterOrientation
    matchup_cohort: MatchupCohort
    weight_class: str
    canonical_weight_class: str
    scheduled_rounds: int
    is_title: bool
    prob_a: float
    prob_b: float
    method_overall: tuple[tuple[str, float], ...] | None
    model_artifact_fingerprint: str
    model_type: str
    model_version: str
    model_trained_at_utc: str | None
    data_source_commit: str
    latest_historical_fight_date: str
    predictor_as_of_date: str
    app_git_revision: str | None

    @property
    def method_overall_dict(self) -> dict[str, float] | None:
        if self.method_overall is None:
            return None
        return dict(self.method_overall)

    def probability_for_side(self, side: str) -> float:
        """Return the recorded win probability for resolved side ``'A'`` or ``'B'``."""
        if side == "A":
            return self.prob_a
        if side == "B":
            return self.prob_b
        raise EvaluationValidationError(f"Winner side must be 'A' or 'B', got {side!r}")

    def probability_for(self, fighter_id: str) -> float:
        """Return the recorded win probability for ``fighter_id``, independent of A/B orientation."""
        if fighter_id == self.fighter_a_id:
            return self.prob_a
        if fighter_id == self.fighter_b_id:
            return self.prob_b
        raise KeyError(f"Fighter {fighter_id!r} is not in selected forecast {self.forecast_id!r}")


@dataclass(frozen=True)
class OutcomeRef:
    """Immutable audit summary of the latest authoritative outcome revision for a matchup."""

    outcome_id: str
    revision_number: int
    recorded_at_utc: str
    first_outcome_recorded_at_utc: str
    outcome_revision_count: int
    outcome_status: OutcomeStatus
    winner_fighter_id: str | None
    outcome_method: str | None
    end_round: int | None
    replacement_matchup_id: str | None
    source_ref: str
    correction_reason: str | None


@dataclass(frozen=True)
class MatchupEvaluation:
    """Complete auditable evaluation record for one unique matchup in the ledger."""

    event_id: str
    event_name: str
    scheduled_date: str
    matchup_id: str
    canonical_fighter_1_id: str
    canonical_fighter_2_id: str
    fighter_a_name: str | None
    fighter_b_name: str | None
    forecast_revision_count: int
    qualifying_forecast_count: int
    selected_forecast: SelectedForecastRef | None
    latest_outcome: OutcomeRef | None

    classification: EvaluationClassification
    cohort_classification: EvaluationClassification | None
    exclusion_reasons: tuple[str, ...]

    winner_side: str | None
    winner_label_a: int | None
    predicted_winner_side: str | None
    is_directional_tie: bool | None
    is_directional_correct: bool | None
    favorite_probability: float | None
    brier_contribution: float | None
    log_loss_contribution: float | None

    method_eligible: bool
    method_exclusion_reason: MethodExclusionReason | None
    actual_method: str | None
    predicted_method: str | None
    tied_top_methods: tuple[str, ...]
    is_method_tie: bool | None
    is_method_correct: bool | None
    method_log_loss_contribution: float | None
    method_brier_contribution: float | None


@dataclass(frozen=True)
class NeutralWinnerBaselines:
    """Neutral 50/50 reference baselines for binary winner evaluation."""

    brier_score: float = NEUTRAL_BRIER_BASELINE
    log_loss: float = NEUTRAL_LOG_LOSS_BASELINE
    directional_accuracy: float = NEUTRAL_DIRECTIONAL_ACCURACY_BASELINE


@dataclass(frozen=True)
class WinnerMetrics:
    """Aggregate binary winner probability metrics (unavailable fields are ``None``)."""

    observation_count: int
    accuracy_denominator: int
    correct_directional_count: int
    incorrect_directional_count: int
    directional_tie_count: int
    brier_score: float | None
    brier_skill_score: float | None
    log_loss: float | None
    directional_accuracy: float | None
    mean_predicted_favorite_confidence: float | None
    log_loss_clip_eps: float = LOG_LOSS_CLIP_EPS
    neutral_baselines: NeutralWinnerBaselines = NeutralWinnerBaselines()

    @property
    def metrics_available(self) -> bool:
        return self.observation_count > 0


@dataclass(frozen=True)
class CalibrationBin:
    """One deterministic favorite-confidence calibration band."""

    lower_bound: float
    upper_bound: float
    upper_inclusive: bool
    label: str
    observation_count: int
    correct_count: int
    mean_favorite_probability: float | None
    observed_favorite_win_rate: float | None
    calibration_gap: float | None


@dataclass(frozen=True)
class FavoriteCalibrationSummary:
    """Favorite-confidence calibration bands (distinct from Fighter-A calibration).

    Exact 50/50 directional ties are excluded from bins and reported in
    ``excluded_directional_tie_count``.
    """

    bins: tuple[CalibrationBin, ...]
    evaluated_directional_count: int
    excluded_directional_tie_count: int
    expected_calibration_error: float | None
    calibration_gap_convention: str = CALIBRATION_GAP_CONVENTION
    calibration_basis: str = "favorite_confidence"


@dataclass(frozen=True)
class NeutralMethodBaselines:
    """Uniform 3-class (KO/TKO, SUB, DEC) reference baselines."""

    multiclass_brier_score: float = NEUTRAL_METHOD_BRIER_BASELINE
    multiclass_log_loss: float = NEUTRAL_METHOD_LOG_LOSS_BASELINE
    top_method_accuracy: float = NEUTRAL_METHOD_ACCURACY_BASELINE


@dataclass(frozen=True)
class MethodMetrics:
    """Aggregate method-of-victory metrics computed strictly from ``method_overall``."""

    supported_classes: tuple[str, ...]
    observation_count: int
    accuracy_denominator: int
    correct_method_count: int
    incorrect_method_count: int
    method_tie_count: int
    top_method_accuracy: float | None
    multiclass_log_loss: float | None
    multiclass_brier_score: float | None
    brier_convention: str = MULTICLASS_BRIER_CONVENTION
    log_loss_clip_eps: float = LOG_LOSS_CLIP_EPS
    neutral_baselines: NeutralMethodBaselines = NeutralMethodBaselines()
    excluded_from_winner_count: int = 0
    excluded_missing_method_forecast: int = 0
    excluded_invalid_method_probabilities: int = 0
    excluded_missing_actual_method: int = 0
    excluded_actual_method_dq: int = 0
    excluded_actual_method_other: int = 0
    excluded_invalid_actual_method: int = 0

    @property
    def metrics_available(self) -> bool:
        return self.observation_count > 0


@dataclass(frozen=True)
class ModelProvenanceCount:
    """Contribution count for one distinct model artifact fingerprint and version."""

    model_artifact_fingerprint: str
    model_type: str
    model_version: str
    matchup_count: int
    evaluated_winner_count: int
    method_eligible_count: int


@dataclass(frozen=True)
class DatasetProvenanceCount:
    """Contribution count for one distinct dataset provenance tuple."""

    data_source_commit: str
    latest_historical_fight_date: str
    predictor_as_of_date: str
    matchup_count: int
    evaluated_winner_count: int


@dataclass(frozen=True)
class ProvenanceAuditSummary:
    """Model and dataset provenance attribution with explicit mixed-model signaling."""

    model_fingerprints: tuple[str, ...]
    model_versions: tuple[str, ...]
    model_types: tuple[str, ...]
    data_source_commits: tuple[str, ...]
    latest_historical_fight_dates: tuple[str, ...]
    predictor_as_of_dates: tuple[str, ...]
    app_git_revisions: tuple[str, ...]
    model_breakdown: tuple[ModelProvenanceCount, ...]
    dataset_breakdown: tuple[DatasetProvenanceCount, ...]
    has_mixed_model_fingerprints: bool
    has_mixed_model_versions: bool
    has_mixed_models: bool
    has_mixed_datasets: bool
    mixed_model_warning: str | None


@dataclass(frozen=True)
class PrimaryClassificationCounts:
    """Mutually exclusive final classification counts across all unique matchups.

    Reconciliation invariant::

        evaluated_winner_observations
        + pending_outcomes
        + excluded_no_qualifying_forecast
        + excluded_cohort
        + excluded_reporting_filter
        + excluded_draw
        + excluded_no_contest
        + excluded_cancelled
        + excluded_opponent_replaced
        + excluded_invalid_record
        == total_unique_matchups
    """

    total_unique_matchups: int
    evaluated_winner_observations: int
    pending_outcomes: int
    excluded_no_qualifying_forecast: int
    excluded_cohort: int
    excluded_reporting_filter: int
    excluded_draw: int
    excluded_no_contest: int
    excluded_cancelled: int
    excluded_opponent_replaced: int
    excluded_invalid_record: int

    def reconciled_total(self) -> int:
        return (
            self.evaluated_winner_observations
            + self.pending_outcomes
            + self.excluded_no_qualifying_forecast
            + self.excluded_cohort
            + self.excluded_reporting_filter
            + self.excluded_draw
            + self.excluded_no_contest
            + self.excluded_cancelled
            + self.excluded_opponent_replaced
            + self.excluded_invalid_record
        )

    @property
    def is_reconciled(self) -> bool:
        return self.reconciled_total() == self.total_unique_matchups


@dataclass(frozen=True)
class LedgerDiagnosticCounts:
    """Ledger-wide counts and overlapping diagnostic indicators across all recorded matchups.

    Reconciliation invariants:
    - ``matchups_with_qualifying_forecast + matchups_without_qualifying_forecast == total_unique_matchups``
    - ``all_completed_competitive_outcomes == all_win_outcomes + all_draw_outcomes + all_no_contest_outcomes``
    - ``all_pending_outcomes + all_completed_competitive_outcomes + all_cancelled_outcomes
         + all_opponent_replaced_outcomes + all_invalid_outcome_statuses == total_unique_matchups``
    - ``qualifying_known_with_history + qualifying_known_zero_history + qualifying_unknown_external
         + qualifying_invalid_cohort == matchups_with_qualifying_forecast``
    """

    total_recorded_events: int
    total_forecast_revisions: int
    total_outcome_revisions: int
    total_unique_matchups: int
    matchups_with_qualifying_forecast: int
    matchups_without_qualifying_forecast: int

    all_pending_outcomes: int
    all_completed_competitive_outcomes: int
    all_win_outcomes: int
    all_draw_outcomes: int
    all_no_contest_outcomes: int
    all_cancelled_outcomes: int
    all_opponent_replaced_outcomes: int
    all_invalid_outcome_statuses: int

    qualifying_known_with_history: int
    qualifying_known_zero_history: int
    qualifying_unknown_external: int
    qualifying_invalid_cohort: int

    matchups_with_historical_replay_forecasts: int
    matchups_with_stored_excluded_forecasts: int
    matchups_with_cutoff_excluded_forecasts: int
    matchups_with_post_outcome_forecasts: int
    matchups_with_multiple_forecast_revisions: int
    matchups_with_outcome_corrections: int
    matchups_with_reversed_selected_orientation: int
    invalid_or_inconsistent_records_total: int


@dataclass(frozen=True)
class CoverageAndExclusionAccounting:
    """Separated mutually exclusive primary counts and overlapping ledger diagnostics."""

    classification_counts: PrimaryClassificationCounts
    diagnostic_counts: LedgerDiagnosticCounts
    method_eligible_observations: int
    method_excluded_from_evaluated_winners: int
    cohort_exclusion_breakdown: tuple[tuple[MatchupCohort, int], ...]


@dataclass(frozen=True)
class CohortClassificationCounts:
    """Mutually exclusive counts for qualifying post-filter matchups within one cohort."""

    cohort_matchups: int
    evaluated_winner_observations: int
    pending_outcomes: int
    excluded_draw: int
    excluded_no_contest: int
    excluded_cancelled: int
    excluded_opponent_replaced: int
    excluded_invalid_record: int

    def reconciled_total(self) -> int:
        return (
            self.evaluated_winner_observations
            + self.pending_outcomes
            + self.excluded_draw
            + self.excluded_no_contest
            + self.excluded_cancelled
            + self.excluded_opponent_replaced
            + self.excluded_invalid_record
        )

    @property
    def is_reconciled(self) -> bool:
        return self.reconciled_total() == self.cohort_matchups


@dataclass(frozen=True)
class CohortEvaluationSummary:
    """Complete evaluation summary for a single ``MatchupCohort``."""

    cohort: MatchupCohort
    label: str
    counts: CohortClassificationCounts
    winner_metrics: WinnerMetrics
    calibration: FavoriteCalibrationSummary
    method_metrics: MethodMetrics
    included_event_ids: tuple[str, ...]
    included_matchup_ids: tuple[str, ...]
    evaluated_matchup_ids: tuple[str, ...]
    selected_forecast_refs: tuple[tuple[str, str, int], ...]
    latest_outcome_refs: tuple[tuple[str, str, int], ...]
    selected_provenance: ProvenanceAuditSummary
    evaluated_provenance: ProvenanceAuditSummary


@dataclass(frozen=True)
class CombinedCohortSummary:
    """Explicitly requested pooled summary across all cohorts.

    Never substitutes for the segregated primary benchmark.
    """

    label: str
    is_combined_all_cohorts: bool
    included_cohorts: tuple[MatchupCohort, ...]
    warning: str
    counts: CohortClassificationCounts
    winner_metrics: WinnerMetrics
    calibration: FavoriteCalibrationSummary
    method_metrics: MethodMetrics
    included_event_ids: tuple[str, ...]
    included_matchup_ids: tuple[str, ...]
    evaluated_matchup_ids: tuple[str, ...]
    selected_forecast_refs: tuple[tuple[str, str, int], ...]
    latest_outcome_refs: tuple[tuple[str, str, int], ...]
    selected_provenance: ProvenanceAuditSummary
    evaluated_provenance: ProvenanceAuditSummary


@dataclass(frozen=True)
class ProspectiveEvaluationReport:
    """Complete, immutable, auditable prospective evaluation report from one ledger snapshot."""

    schema_version: int
    config: EvaluationConfig
    policy: ForecastSelectionPolicy
    cohort_scope: str
    primary_cohort: MatchupCohort
    generated_at_utc: str

    coverage: CoverageAndExclusionAccounting
    primary_benchmark: CohortEvaluationSummary
    cohort_summaries: tuple[tuple[MatchupCohort, CohortEvaluationSummary], ...]
    combined_summary: CombinedCohortSummary | None

    included_event_ids: tuple[str, ...]
    included_matchup_ids: tuple[str, ...]
    evaluated_matchup_ids: tuple[str, ...]
    selected_forecast_refs: tuple[tuple[str, str, int], ...]
    latest_outcome_refs: tuple[tuple[str, str, int], ...]

    selected_provenance: ProvenanceAuditSummary
    evaluated_provenance: ProvenanceAuditSummary
    ledger_selected_provenance: ProvenanceAuditSummary
    matchups: tuple[MatchupEvaluation, ...]

    def cohort_summary(self, cohort: MatchupCohort) -> CohortEvaluationSummary:
        for key, summary in self.cohort_summaries:
            if key is cohort:
                return summary
        raise KeyError(f"Cohort {cohort!r} not present in evaluation report")

    def without_timestamp(self) -> ProspectiveEvaluationReport:
        """Return a copy with ``generated_at_utc=''`` for deterministic content comparison."""
        return replace(self, generated_at_utc="")

    def content_equals(self, other: ProspectiveEvaluationReport) -> bool:
        """Compare two reports deterministically, excluding ``generated_at_utc``."""
        if not isinstance(other, ProspectiveEvaluationReport):
            return False
        return self.without_timestamp() == other.without_timestamp()


# ------------------------------------------------------------------ pure math functions
def binary_brier_contribution(prob_a: float, y_a: int) -> float:
    """Single-matchup binary Brier contribution ``(p - y) ** 2`` (never clipped)."""
    p = _coerce_finite_probability(prob_a, "prob_a")
    y = _validate_binary_label(y_a)
    diff = p - float(y)
    return diff * diff


def binary_log_loss_contribution(
    prob_a: float,
    y_a: int,
    *,
    eps: float = LOG_LOSS_CLIP_EPS,
) -> float:
    """Single-matchup binary natural log loss with deterministic lower clipping on ``p_true``.

    Clipping policy:
    - Let ``p_true = prob_a`` if ``y == 1`` else ``1.0 - prob_a``.
    - Clamp ``p_eff = max(p_true, eps)`` (default ``eps = 1e-15``) only inside log loss.
    - Return ``-math.log(p_eff)``. When ``p_true == 1.0``, ``-math.log(1.0) == 0.0``
      exactly, preserving bit-for-bit fighter reversal symmetry at exact 0 and 1.
    """
    p = _coerce_finite_probability(prob_a, "prob_a")
    y = _validate_binary_label(y_a)
    eps_f = _validate_log_loss_eps(eps)
    p_true = p if y == 1 else (1.0 - p)
    p_eff = eps_f if p_true < eps_f else p_true
    loss = -math.log(p_eff)
    return 0.0 if loss == 0.0 else loss


def _paired_binary_brier_contribution(winner_prob: float) -> float:
    """Winner-oriented binary Brier contribution ``(1.0 - p_winner) ** 2`` (never clipped).

    Mathematically identical to ``(prob_a - y_a) ** 2`` whenever ``prob_a + prob_b = 1``,
    while remaining bit-for-bit invariant under fighter reversal even when stored
    probabilities include tolerated residuals (``<= PROBABILITY_TOLERANCE``) or lie near 0/1.
    """
    diff = 1.0 - winner_prob
    return diff * diff


def _paired_binary_log_loss_contribution(
    winner_prob: float,
    *,
    eps: float = LOG_LOSS_CLIP_EPS,
) -> float:
    """Winner-oriented binary natural log loss ``-ln(max(p_winner, eps))``.

    Evaluates directly on the recorded probability assigned to the actual winner rather
    than reconstructing ``1.0 - prob_a``, eliminating floating-point cancellation near 1.0
    and tolerated-residual asymmetry under fighter reversal.
    """
    eps_f = _validate_log_loss_eps(eps)
    p_eff = eps_f if winner_prob < eps_f else winner_prob
    loss = -math.log(p_eff)
    return 0.0 if loss == 0.0 else loss


def multiclass_brier_contribution(
    method_probs: Mapping[str, float],
    actual_method: str,
) -> float:
    """Multiclass Brier contribution: sum of squared class errors over ``(KO/TKO, SUB, DEC)``."""
    probs = _validate_method_probabilities(method_probs)
    if actual_method not in _SUPPORTED_METHOD_SET:
        raise EvaluationValidationError(
            f"actual_method must be one of {SUPPORTED_METHOD_CLASSES}, got {actual_method!r}"
        )
    return math.fsum(
        (probs[cls_name] - (1.0 if cls_name == actual_method else 0.0)) ** 2
        for cls_name in SUPPORTED_METHOD_CLASSES
    )


def multiclass_log_loss_contribution(
    method_probs: Mapping[str, float],
    actual_method: str,
    *,
    eps: float = LOG_LOSS_CLIP_EPS,
) -> float:
    """Multiclass natural log loss ``-ln(max(p_actual, eps))`` over ``(KO/TKO, SUB, DEC)``."""
    probs = _validate_method_probabilities(method_probs)
    if actual_method not in _SUPPORTED_METHOD_SET:
        raise EvaluationValidationError(
            f"actual_method must be one of {SUPPORTED_METHOD_CLASSES}, got {actual_method!r}"
        )
    eps_f = _validate_log_loss_eps(eps)
    p_true = probs[actual_method]
    p_eff = eps_f if p_true < eps_f else p_true
    loss = -math.log(p_eff)
    return 0.0 if loss == 0.0 else loss


def assign_favorite_calibration_bin(favorite_prob: float) -> int:
    """Assign a directional favorite probability in ``[0.50, 1.00]`` to its explicit bin index.

    Uses explicit boundary comparisons rather than floating-point division to eliminate
    bin-edge drift at values such as ``0.60`` or ``0.70``, and includes exact ``1.00``
    in the final bin ``[0.95, 1.00]``.
    """
    p = _coerce_finite_probability(favorite_prob, "favorite_prob")
    if p < 0.50:
        if 0.50 - p <= PROBABILITY_TOLERANCE:
            return 0
        raise EvaluationValidationError(
            f"favorite_prob must be >= 0.50 for favorite calibration bins, got {p!r}"
        )
    for idx, (low, high, upper_inclusive) in enumerate(FAVORITE_CALIBRATION_BIN_EDGES):
        if upper_inclusive:
            if low <= p <= high:
                return idx
        elif low <= p < high:
            return idx
    raise EvaluationValidationError(f"Could not assign favorite_prob {p!r} to a calibration bin")


def _bin_label(low: float, high: float, upper_inclusive: bool) -> str:
    closing = "]" if upper_inclusive else ")"
    return f"[{low:.2f}, {high:.2f}{closing}"


def _evaluate_winner_observation(
    prob_a: float,
    prob_b: float,
    y_a: int,
) -> tuple[str | None, bool, bool | None, float | None, float, float]:
    """Validate and compute per-observation winner evaluation quantities.

    Obtains the realized winner's probability directly from the recorded pair
    (``prob_a`` when ``y_a == 1``, ``prob_b`` when ``y_a == 0``) rather than
    reconstructing ``1.0 - prob_a``, guaranteeing exact numerical orientation
    invariance under fighter reversal without altering or renormalizing stored forecasts.

    Returns ``(predicted_side, is_tie, is_correct, favorite_prob, brier, log_loss)``.
    """
    pa, pb = _validate_binary_probabilities(prob_a, prob_b)
    y = _validate_binary_label(y_a)
    winner_prob = pa if y == 1 else pb
    brier = _paired_binary_brier_contribution(winner_prob)
    ll = _paired_binary_log_loss_contribution(winner_prob, eps=LOG_LOSS_CLIP_EPS)

    if pa == pb:
        return None, True, None, None, brier, ll
    if pa > pb:
        predicted_side = "A"
        fav_prob = pa
        is_correct = (y == 1)
    else:
        predicted_side = "B"
        fav_prob = pb
        is_correct = (y == 0)
    return predicted_side, False, is_correct, fav_prob, brier, ll


def _evaluate_method_observation(
    method_probs: Mapping[str, float],
    actual_method: str,
) -> tuple[str | None, tuple[str, ...], bool, bool | None, float, float]:
    """Validate and compute per-observation method evaluation quantities.

    Returns ``(predicted_method, tied_top_methods, is_tie, is_correct, log_loss, brier)``.
    """
    probs = _validate_method_probabilities(method_probs)
    if actual_method not in _SUPPORTED_METHOD_SET:
        raise EvaluationValidationError(
            f"actual_method must be one of {SUPPORTED_METHOD_CLASSES}, got {actual_method!r}"
        )
    max_p = max(probs[m] for m in SUPPORTED_METHOD_CLASSES)
    top_methods = tuple(m for m in SUPPORTED_METHOD_CLASSES if probs[m] == max_p)
    ll = multiclass_log_loss_contribution(probs, actual_method, eps=LOG_LOSS_CLIP_EPS)
    brier = multiclass_brier_contribution(probs, actual_method)
    if len(top_methods) > 1:
        return None, top_methods, True, None, ll, brier
    predicted = top_methods[0]
    return predicted, top_methods, False, (predicted == actual_method), ll, brier


def compute_winner_metrics(
    observations: Sequence[tuple[float, float, int]],
) -> WinnerMetrics:
    """Compute aggregate binary winner metrics from ``(prob_a, prob_b, y_a)`` tuples."""
    n = len(observations)
    if n == 0:
        return WinnerMetrics(
            observation_count=0,
            accuracy_denominator=0,
            correct_directional_count=0,
            incorrect_directional_count=0,
            directional_tie_count=0,
            brier_score=None,
            brier_skill_score=None,
            log_loss=None,
            directional_accuracy=None,
            mean_predicted_favorite_confidence=None,
        )

    briers: list[float] = []
    log_losses: list[float] = []
    fav_probs: list[float] = []
    correct_count = 0
    incorrect_count = 0
    tie_count = 0

    for prob_a, prob_b, y_a in observations:
        _, is_tie, is_correct, fav_prob, brier, ll = _evaluate_winner_observation(prob_a, prob_b, y_a)
        briers.append(brier)
        log_losses.append(ll)
        if is_tie:
            tie_count += 1
        else:
            if fav_prob is None or is_correct is None:
                raise EvaluationError("Non-tie winner observation missing favorite probability or correctness flag")
            fav_probs.append(fav_prob)
            if is_correct:
                correct_count += 1
            else:
                incorrect_count += 1

    brier_mean = math.fsum(briers) / n
    ll_mean = math.fsum(log_losses) / n
    brier_skill = 1.0 - (brier_mean / NEUTRAL_BRIER_BASELINE)

    acc_denom = correct_count + incorrect_count
    accuracy = (correct_count / acc_denom) if acc_denom > 0 else None
    mean_fav = (math.fsum(fav_probs) / acc_denom) if acc_denom > 0 else None

    return WinnerMetrics(
        observation_count=n,
        accuracy_denominator=acc_denom,
        correct_directional_count=correct_count,
        incorrect_directional_count=incorrect_count,
        directional_tie_count=tie_count,
        brier_score=brier_mean,
        brier_skill_score=brier_skill,
        log_loss=ll_mean,
        directional_accuracy=accuracy,
        mean_predicted_favorite_confidence=mean_fav,
    )


def compute_favorite_calibration(
    observations: Sequence[tuple[float, float, int]],
) -> FavoriteCalibrationSummary:
    """Compute favorite-confidence calibration bins from ``(prob_a, prob_b, y_a)`` tuples."""
    bin_probs: list[list[float]] = [[] for _ in FAVORITE_CALIBRATION_BIN_EDGES]
    bin_correct: list[int] = [0 for _ in FAVORITE_CALIBRATION_BIN_EDGES]
    tie_count = 0
    directional_count = 0

    for prob_a, prob_b, y_a in observations:
        _, is_tie, is_correct, fav_prob, _, _ = _evaluate_winner_observation(prob_a, prob_b, y_a)
        if is_tie:
            tie_count += 1
            continue
        if fav_prob is None or is_correct is None:
            raise EvaluationError("Non-tie calibration observation missing favorite probability or correctness flag")
        b_idx = assign_favorite_calibration_bin(fav_prob)
        bin_probs[b_idx].append(fav_prob)
        if is_correct:
            bin_correct[b_idx] += 1
        directional_count += 1

    bins: list[CalibrationBin] = []
    ece_terms: list[float] = []
    for idx, (low, high, upper_inclusive) in enumerate(FAVORITE_CALIBRATION_BIN_EDGES):
        count = len(bin_probs[idx])
        corr = bin_correct[idx]
        if count == 0:
            bins.append(
                CalibrationBin(
                    lower_bound=low,
                    upper_bound=high,
                    upper_inclusive=upper_inclusive,
                    label=_bin_label(low, high, upper_inclusive),
                    observation_count=0,
                    correct_count=0,
                    mean_favorite_probability=None,
                    observed_favorite_win_rate=None,
                    calibration_gap=None,
                )
            )
        else:
            mean_p = math.fsum(bin_probs[idx]) / count
            obs_rate = corr / count
            gap = obs_rate - mean_p
            ece_terms.append((count / directional_count) * abs(gap))
            bins.append(
                CalibrationBin(
                    lower_bound=low,
                    upper_bound=high,
                    upper_inclusive=upper_inclusive,
                    label=_bin_label(low, high, upper_inclusive),
                    observation_count=count,
                    correct_count=corr,
                    mean_favorite_probability=mean_p,
                    observed_favorite_win_rate=obs_rate,
                    calibration_gap=gap,
                )
            )

    ece = math.fsum(ece_terms) if directional_count > 0 else None
    return FavoriteCalibrationSummary(
        bins=tuple(bins),
        evaluated_directional_count=directional_count,
        excluded_directional_tie_count=tie_count,
        expected_calibration_error=ece,
    )


def compute_method_metrics(
    observations: Sequence[tuple[Mapping[str, float], str]],
    *,
    excluded_missing_method_forecast: int = 0,
    excluded_invalid_method_probabilities: int = 0,
    excluded_missing_actual_method: int = 0,
    excluded_actual_method_dq: int = 0,
    excluded_actual_method_other: int = 0,
    excluded_invalid_actual_method: int = 0,
) -> MethodMetrics:
    """Compute aggregate multiclass method-of-victory metrics over ``(KO/TKO, SUB, DEC)``."""
    excluded_total = (
        excluded_missing_method_forecast
        + excluded_invalid_method_probabilities
        + excluded_missing_actual_method
        + excluded_actual_method_dq
        + excluded_actual_method_other
        + excluded_invalid_actual_method
    )
    n = len(observations)
    if n == 0:
        return MethodMetrics(
            supported_classes=SUPPORTED_METHOD_CLASSES,
            observation_count=0,
            accuracy_denominator=0,
            correct_method_count=0,
            incorrect_method_count=0,
            method_tie_count=0,
            top_method_accuracy=None,
            multiclass_log_loss=None,
            multiclass_brier_score=None,
            excluded_from_winner_count=excluded_total,
            excluded_missing_method_forecast=excluded_missing_method_forecast,
            excluded_invalid_method_probabilities=excluded_invalid_method_probabilities,
            excluded_missing_actual_method=excluded_missing_actual_method,
            excluded_actual_method_dq=excluded_actual_method_dq,
            excluded_actual_method_other=excluded_actual_method_other,
            excluded_invalid_actual_method=excluded_invalid_actual_method,
        )

    log_losses: list[float] = []
    briers: list[float] = []
    correct_count = 0
    incorrect_count = 0
    tie_count = 0

    for method_probs, actual_method in observations:
        _, _, is_tie, is_correct, ll, brier = _evaluate_method_observation(method_probs, actual_method)
        log_losses.append(ll)
        briers.append(brier)
        if is_tie:
            tie_count += 1
        elif is_correct:
            correct_count += 1
        else:
            incorrect_count += 1

    acc_denom = correct_count + incorrect_count
    top_acc = (correct_count / acc_denom) if acc_denom > 0 else None

    return MethodMetrics(
        supported_classes=SUPPORTED_METHOD_CLASSES,
        observation_count=n,
        accuracy_denominator=acc_denom,
        correct_method_count=correct_count,
        incorrect_method_count=incorrect_count,
        method_tie_count=tie_count,
        top_method_accuracy=top_acc,
        multiclass_log_loss=math.fsum(log_losses) / n,
        multiclass_brier_score=math.fsum(briers) / n,
        excluded_from_winner_count=excluded_total,
        excluded_missing_method_forecast=excluded_missing_method_forecast,
        excluded_invalid_method_probabilities=excluded_invalid_method_probabilities,
        excluded_missing_actual_method=excluded_missing_actual_method,
        excluded_actual_method_dq=excluded_actual_method_dq,
        excluded_actual_method_other=excluded_actual_method_other,
        excluded_invalid_actual_method=excluded_invalid_actual_method,
    )


# ------------------------------------------------------------------ read-only SQLite access
def _resolve_db_path(ledger_or_path: ForecastLedger | Path | str) -> Path:
    if isinstance(ledger_or_path, ForecastLedger):
        return ledger_or_path.db_path
    if isinstance(ledger_or_path, str):
        if ledger_or_path.strip() == ":memory:":
            raise EvaluationError(
                "Prospective evaluation requires an existing filesystem SQLite ledger path, not ':memory:'"
            )
        if not ledger_or_path.strip():
            raise EvaluationError("Prospective evaluation requires a non-empty ledger path")
        return Path(ledger_or_path)
    if isinstance(ledger_or_path, Path):
        return ledger_or_path
    raise EvaluationValidationError(
        f"Expected ForecastLedger, Path, or str for ledger path, got {type(ledger_or_path).__name__}"
    )


def _sqlite_readonly_uri(path: Path) -> str:
    resolved = path.resolve()
    encoded = urllib.parse.quote(resolved.as_posix(), safe="/:")
    return f"file:{encoded}?mode=ro"


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database strictly read-only without creating files or directories."""
    if db_path.is_dir():
        raise EvaluationError(f"Forecast ledger path is a directory, not a SQLite file: {db_path}")
    if not db_path.exists():
        raise LedgerNotInitializedError(
            f"Forecast ledger database does not exist at {db_path}. "
            "Prospective evaluation is strictly read-only and will not create missing databases."
        )
    if not db_path.is_file():
        raise EvaluationError(f"Forecast ledger path is not a regular file: {db_path}")
    if not os.access(db_path, os.R_OK):
        raise EvaluationError(f"Forecast ledger database is not readable: {db_path}")

    try:
        conn = sqlite3.connect(
            _sqlite_readonly_uri(db_path),
            uri=True,
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
        )
    except sqlite3.DatabaseError as exc:
        raise CorruptLedgerError(f"Could not open forecast ledger at {db_path} read-only: {exc}") from exc
    except OSError as exc:
        raise EvaluationError(f"Could not open forecast ledger at {db_path}: {exc}") from exc

    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        conn.create_function("gidigbo_iso_utc_us", 1, _iso_to_utc_microseconds, deterministic=True)
    except sqlite3.DatabaseError as exc:
        conn.close()
        raise CorruptLedgerError(f"Forecast ledger at {db_path} is unreadable or corrupt: {exc}") from exc
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def _readonly_snapshot_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Acquire a single consistent read-only SQLite snapshot transaction."""
    for attempt in range(_MAX_LOCK_RETRIES):
        try:
            conn.execute("BEGIN")
            break
        except sqlite3.OperationalError as exc:
            if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                time.sleep(0.01 * (attempt + 1))
                continue
            raise
    try:
        yield conn
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")


def _parse_strict_schema_version(raw: Any, field_name: str, db_path: Path) -> int:
    """Validate an exact integer schema version without lossy coercion or truncation."""
    if not _is_exact_int(raw):
        raise SchemaVersionError(
            f"Ledger database at {db_path} has malformed {field_name}: "
            f"expected an integer schema version, got {type(raw).__name__} ({raw!r})"
        )
    return int(raw)


def _parse_strict_snapshot_int(
    raw: Any,
    field_name: str,
    db_path: Path,
    *,
    minimum: int = 0,
) -> int:
    """Validate an exact integer count produced by a snapshot query."""
    if not _is_exact_int(raw):
        raise CorruptLedgerError(
            f"Forecast ledger at {db_path} returned malformed integer count for {field_name}: "
            f"got {type(raw).__name__} ({raw!r})"
        )
    val = int(raw)
    if val < minimum:
        raise CorruptLedgerError(
            f"Forecast ledger at {db_path} returned out-of-range count for {field_name}: "
            f"{val} < {minimum}"
        )
    return val


def _validate_schema_v2_readonly(conn: sqlite3.Connection, db_path: Path) -> int:
    """Validate that the open read-only snapshot is a healthy schema v2 ledger.

    Executing ``PRAGMA user_version`` and reading ``sqlite_master`` / ``schema_meta``
    inside ``BEGIN`` also pins the WAL read snapshot before any data queries run.
    """
    try:
        user_version_row = conn.execute("PRAGMA user_version").fetchone()
        tables = {
            str(row["name"])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    except sqlite3.DatabaseError as exc:
        raise CorruptLedgerError(
            f"Forecast ledger at {db_path} is not a valid SQLite database or is corrupted: {exc}"
        ) from exc

    if user_version_row is None:
        raise CorruptLedgerError(
            f"Forecast ledger at {db_path} returned no result for PRAGMA user_version"
        )
    user_version = _parse_strict_schema_version(user_version_row[0], "PRAGMA user_version", db_path)

    if user_version > SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(
            f"Ledger database at {db_path} has unsupported newer schema version "
            f"(PRAGMA user_version={user_version} > supported {SCHEMA_VERSION})"
        )

    if not tables:
        if user_version != 0:
            raise SchemaVersionError(
                f"Database at {db_path} has user_version={user_version} but no ledger tables"
            )
        raise LedgerNotInitializedError(
            f"Database at {db_path} is empty and has not been initialized."
        )

    if "schema_meta" not in tables:
        raise SchemaVersionError(
            f"Database at {db_path} contains non-ledger tables without schema_meta"
        )

    try:
        meta_rows = conn.execute("SELECT schema_version FROM schema_meta").fetchall()
        triggers = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        }
    except sqlite3.OperationalError as exc:
        if "no such column" in str(exc).lower():
            raise SchemaVersionError(
                f"Ledger database at {db_path} has malformed schema_meta table "
                f"(missing required schema_version column): {exc}"
            ) from exc
        raise CorruptLedgerError(
            f"Forecast ledger metadata at {db_path} is corrupted or unreadable: {exc}"
        ) from exc
    except sqlite3.DatabaseError as exc:
        raise CorruptLedgerError(
            f"Forecast ledger metadata at {db_path} is corrupted or unreadable: {exc}"
        ) from exc

    if len(meta_rows) != 1:
        raise SchemaVersionError(
            f"Ledger database at {db_path} has invalid schema_meta row count ({len(meta_rows)})"
        )
    meta_version = _parse_strict_schema_version(
        meta_rows[0]["schema_version"],
        "schema_meta.schema_version",
        db_path,
    )
    if meta_version > SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(
            f"Ledger database at {db_path} has unsupported newer schema version "
            f"({meta_version} > supported {SCHEMA_VERSION})"
        )
    if user_version not in (0, meta_version):
        raise SchemaVersionError(
            f"Ledger database at {db_path} has mismatched PRAGMA user_version ({user_version}) "
            f"and schema_meta.schema_version ({meta_version})"
        )

    missing_tables = _EXPECTED_TABLES - tables
    if missing_tables:
        raise SchemaVersionError(
            f"Ledger database at {db_path} is missing required tables: {sorted(missing_tables)}"
        )

    if meta_version < SCHEMA_VERSION:
        if meta_version < MIN_MIGRATABLE_SCHEMA_VERSION:
            raise SchemaVersionError(
                f"Ledger database at {db_path} has unsupported older schema version ({meta_version})"
            )
        missing_v1 = _V1_EXPECTED_TRIGGERS - triggers
        if missing_v1:
            raise SchemaVersionError(
                f"Ledger v{meta_version} database at {db_path} is missing required triggers: {sorted(missing_v1)}"
            )
        raise SchemaVersionError(
            f"Ledger database at {db_path} is at schema version {meta_version} "
            f"(prospective evaluation requires schema v{SCHEMA_VERSION}; read-only evaluation will not migrate it)"
        )

    missing_triggers = _EXPECTED_TRIGGERS - triggers
    if missing_triggers:
        raise SchemaVersionError(
            f"Ledger database at {db_path} is missing required integrity/immutability triggers: "
            f"{sorted(missing_triggers)}"
        )
    return meta_version


def _validate_foreign_keys_readonly(conn: sqlite3.Connection, db_path: Path) -> None:
    """Validate relational integrity inside the active read-only snapshot using bounded sampling.

    Runs ``PRAGMA foreign_key_check`` and fetches at most ``_FK_VIOLATION_SAMPLE_LIMIT + 1``
    rows so memory usage remains O(1) regardless of how many violations exist. Fails closed
    with ``CorruptLedgerError`` if any foreign-key violation is detected.
    """
    cursor: sqlite3.Cursor | None = None
    try:
        cursor = conn.execute("PRAGMA foreign_key_check")
        sample_rows = cursor.fetchmany(_FK_VIOLATION_SAMPLE_LIMIT + 1)
    except sqlite3.DatabaseError as exc:
        raise CorruptLedgerError(
            f"Failed to verify foreign-key integrity for forecast ledger at {db_path}: {exc}"
        ) from exc
    finally:
        if cursor is not None:
            cursor.close()

    if not sample_rows:
        return

    has_more = len(sample_rows) > _FK_VIOLATION_SAMPLE_LIMIT
    shown = sample_rows[:_FK_VIOLATION_SAMPLE_LIMIT]
    details = "; ".join(
        f"table={row[0]!r} rowid={row[1]!r} parent={row[2]!r} fkid={row[3]!r}"
        for row in shown
    )
    if has_more:
        summary = (
            f"more than {_FK_VIOLATION_SAMPLE_LIMIT} foreign-key violations detected "
            f"(showing first {_FK_VIOLATION_SAMPLE_LIMIT}; additional violations truncated)"
        )
    else:
        summary = f"{len(shown)} foreign-key violation(s) detected"
    raise CorruptLedgerError(
        f"Forecast ledger at {db_path} failed relational integrity check ({summary}): {details}"
    )


def _build_snapshot_matchup_sql(
    policy: ForecastSelectionPolicy, *, restrict_fingerprint: bool = False,
) -> str:
    """Return the single-pass CTE SQL query selecting at most one qualifying forecast per matchup."""
    # Comparison binds one fingerprint before ranking. Benchmark filters stay post-selection.
    restriction = "WHERE f.model_artifact_fingerprint = ?" if restrict_fingerprint else ""
    if policy is ForecastSelectionPolicy.FIRST_ELIGIBLE:
        rev_dir = "ASC"
    elif policy is ForecastSelectionPolicy.LATEST_ELIGIBLE:
        rev_dir = "DESC"
    else:  # pragma: no cover - defensive guard
        raise EvaluationValidationError(f"Unsupported policy: {policy!r}")

    return f"""
    WITH
    outcome_parsed AS (
        SELECT
            o.outcome_id,
            o.matchup_id,
            o.recorded_at_utc,
            gidigbo_iso_utc_us(o.recorded_at_utc) AS recorded_us,
            o.outcome_status,
            o.winner_fighter_id,
            o.outcome_method,
            o.end_round,
            o.replacement_matchup_id,
            o.source_ref,
            o.correction_reason,
            o.notes,
            o.revision_number,
            o.supersedes_outcome_id,
            o.dedup_fingerprint
        FROM outcomes o
    ),
    outcome_agg AS (
        SELECT
            matchup_id,
            COUNT(*) AS outcome_revision_count,
            MAX(revision_number) AS max_outcome_rev,
            MIN(recorded_us) AS min_outcome_us,
            SUM(CASE WHEN recorded_us IS NULL THEN 1 ELSE 0 END) AS invalid_outcome_ts_count
        FROM outcome_parsed
        GROUP BY matchup_id
    ),
    first_outcome_ts AS (
        SELECT
            op.matchup_id,
            op.recorded_at_utc AS first_outcome_recorded_at_utc,
            ROW_NUMBER() OVER (
                PARTITION BY op.matchup_id
                ORDER BY
                    CASE WHEN op.recorded_us IS NULL THEN 1 ELSE 0 END ASC,
                    op.recorded_us ASC,
                    op.revision_number ASC,
                    op.outcome_id ASC
            ) AS rn
        FROM outcome_parsed op
    ),
    latest_outcome_ranked AS (
        SELECT
            op.*,
            ROW_NUMBER() OVER (
                PARTITION BY op.matchup_id
                ORDER BY op.revision_number DESC, op.outcome_id DESC
            ) AS rn
        FROM outcome_parsed op
    ),
    latest_outcomes AS (
        SELECT
            lor.outcome_id,
            oa.matchup_id,
            lor.recorded_at_utc,
            lor.outcome_status,
            lor.winner_fighter_id,
            lor.outcome_method,
            lor.end_round,
            lor.replacement_matchup_id,
            lor.source_ref,
            lor.correction_reason,
            lor.notes,
            lor.revision_number,
            lor.supersedes_outcome_id,
            lor.dedup_fingerprint,
            oa.outcome_revision_count,
            oa.min_outcome_us,
            oa.invalid_outcome_ts_count,
            fo.first_outcome_recorded_at_utc
        FROM outcome_agg oa
        LEFT JOIN latest_outcome_ranked lor
          ON lor.matchup_id = oa.matchup_id
         AND lor.rn = 1
        LEFT JOIN first_outcome_ts fo
          ON fo.matchup_id = oa.matchup_id
         AND fo.rn = 1
    ),
    forecast_eval AS (
        SELECT
            f.forecast_id,
            f.matchup_id,
            f.revision_number,
            f.eligibility_status,
            f.exclusion_reason,
            f.is_historical_replay,
            gidigbo_iso_utc_us(f.recorded_at_utc) AS recorded_us,
            gidigbo_iso_utc_us(f.eligibility_cutoff_utc) AS cutoff_us,
            oa.min_outcome_us,
            COALESCE(oa.invalid_outcome_ts_count, 0) AS invalid_outcome_ts_count
        FROM forecasts f
        LEFT JOIN outcome_agg oa ON oa.matchup_id = f.matchup_id
        {restriction}
    ),
    forecast_classified AS (
        SELECT
            fe.*,
            CASE
                WHEN fe.eligibility_status = 'prospective_eligible'
                 AND fe.is_historical_replay = 0
                 AND fe.recorded_us IS NOT NULL
                 AND fe.cutoff_us IS NOT NULL
                 AND fe.recorded_us < fe.cutoff_us
                 AND fe.invalid_outcome_ts_count = 0
                 AND (fe.min_outcome_us IS NULL OR fe.recorded_us < fe.min_outcome_us)
                THEN 1
                ELSE 0
            END AS is_qualifying
        FROM forecast_eval fe
    ),
    forecast_agg AS (
        SELECT
            matchup_id,
            COUNT(*) AS forecast_revision_count,
            MAX(revision_number) AS latest_forecast_rev,
            SUM(is_qualifying) AS qualifying_forecast_count,
            SUM(CASE WHEN is_historical_replay = 1 THEN 1 ELSE 0 END) AS historical_replay_count,
            SUM(CASE WHEN eligibility_status = 'excluded' THEN 1 ELSE 0 END) AS stored_excluded_count,
            SUM(
                CASE
                    WHEN (recorded_us IS NOT NULL AND cutoff_us IS NOT NULL AND recorded_us >= cutoff_us)
                      OR (exclusion_reason IS NOT NULL AND exclusion_reason LIKE '%recorded_at_or_after_cutoff%')
                    THEN 1 ELSE 0
                END
            ) AS cutoff_excluded_count,
            SUM(
                CASE
                    WHEN invalid_outcome_ts_count = 0
                     AND min_outcome_us IS NOT NULL
                     AND recorded_us IS NOT NULL
                     AND recorded_us >= min_outcome_us
                    THEN 1 ELSE 0
                END
            ) AS post_outcome_excluded_count,
            SUM(
                CASE
                    WHEN eligibility_status = 'prospective_eligible'
                     AND is_historical_replay = 0
                     AND (recorded_us IS NULL OR cutoff_us IS NULL)
                    THEN 1 ELSE 0
                END
            ) AS invalid_candidate_ts_count
        FROM forecast_classified
        GROUP BY matchup_id
    ),
    selected_forecast_key AS (
        SELECT
            matchup_id,
            forecast_id,
            ROW_NUMBER() OVER (
                PARTITION BY matchup_id
                ORDER BY revision_number {rev_dir}, forecast_id {rev_dir}
            ) AS rn
        FROM forecast_classified
        WHERE is_qualifying = 1
    ),
    latest_forecast_key AS (
        SELECT
            matchup_id,
            forecast_id,
            ROW_NUMBER() OVER (
                PARTITION BY matchup_id
                ORDER BY revision_number DESC, forecast_id DESC
            ) AS rn
        FROM forecast_classified
    )
    SELECT
        m.event_id AS matchup_event_id,
        e.event_id,
        e.event_name,
        e.scheduled_date,
        m.matchup_id,
        m.canonical_fighter_1_id,
        m.canonical_fighter_2_id,

        lf.fighter_a_name AS fallback_fighter_a_name,
        lf.fighter_b_name AS fallback_fighter_b_name,

        COALESCE(fa.forecast_revision_count, 0) AS forecast_revision_count,
        COALESCE(fa.qualifying_forecast_count, 0) AS qualifying_forecast_count,
        COALESCE(fa.historical_replay_count, 0) AS historical_replay_count,
        COALESCE(fa.stored_excluded_count, 0) AS stored_excluded_count,
        COALESCE(fa.cutoff_excluded_count, 0) AS cutoff_excluded_count,
        COALESCE(fa.post_outcome_excluded_count, 0) AS post_outcome_excluded_count,
        COALESCE(fa.invalid_candidate_ts_count, 0) AS invalid_candidate_ts_count,

        sf.forecast_id AS sf_forecast_id,
        sf.event_id AS sf_event_id,
        sf.revision_number AS sf_revision_number,
        sf.recorded_at_utc AS sf_recorded_at_utc,
        sf.eligibility_cutoff_utc AS sf_eligibility_cutoff_utc,
        sf.eligibility_cutoff_source AS sf_eligibility_cutoff_source,
        sf.fighter_a_id AS sf_fighter_a_id,
        sf.fighter_b_id AS sf_fighter_b_id,
        sf.fighter_a_name AS sf_fighter_a_name,
        sf.fighter_b_name AS sf_fighter_b_name,
        sf.original_orientation AS sf_original_orientation,
        sf.matchup_cohort AS sf_matchup_cohort,
        sf.weight_class AS sf_weight_class,
        sf.canonical_weight_class AS sf_canonical_weight_class,
        sf.scheduled_rounds AS sf_scheduled_rounds,
        sf.is_title AS sf_is_title,
        sf.prob_a AS sf_prob_a,
        sf.prob_b AS sf_prob_b,
        sf.method_overall_ko_tko AS sf_method_ko_tko,
        sf.method_overall_sub AS sf_method_sub,
        sf.method_overall_dec AS sf_method_dec,
        sf.model_artifact_fingerprint AS sf_model_artifact_fingerprint,
        sf.model_type AS sf_model_type,
        sf.model_version AS sf_model_version,
        sf.model_trained_at_utc AS sf_model_trained_at_utc,
        sf.data_source_commit AS sf_data_source_commit,
        sf.latest_historical_fight_date AS sf_latest_historical_fight_date,
        sf.predictor_as_of_date AS sf_predictor_as_of_date,
        sf.app_git_revision AS sf_app_git_revision,

        lo.outcome_id AS lo_outcome_id,
        lo.revision_number AS lo_revision_number,
        lo.recorded_at_utc AS lo_recorded_at_utc,
        lo.first_outcome_recorded_at_utc AS lo_first_outcome_recorded_at_utc,
        COALESCE(lo.outcome_revision_count, 0) AS lo_outcome_revision_count,
        COALESCE(lo.invalid_outcome_ts_count, 0) AS lo_invalid_outcome_ts_count,
        lo.outcome_status AS lo_outcome_status,
        lo.winner_fighter_id AS lo_winner_fighter_id,
        lo.outcome_method AS lo_outcome_method,
        lo.end_round AS lo_end_round,
        lo.replacement_matchup_id AS lo_replacement_matchup_id,
        lo.source_ref AS lo_source_ref,
        lo.correction_reason AS lo_correction_reason,
        lo.notes AS lo_notes,
        lo.supersedes_outcome_id AS lo_supersedes_outcome_id,
        lo.dedup_fingerprint AS lo_dedup_fingerprint
    FROM matchups m
    LEFT JOIN events e ON e.event_id = m.event_id
    LEFT JOIN forecast_agg fa ON fa.matchup_id = m.matchup_id
    LEFT JOIN selected_forecast_key sfk ON sfk.matchup_id = m.matchup_id AND sfk.rn = 1
    LEFT JOIN forecasts sf ON sf.forecast_id = sfk.forecast_id
    LEFT JOIN latest_forecast_key lfk
      ON sfk.forecast_id IS NULL
     AND lfk.matchup_id = m.matchup_id
     AND lfk.rn = 1
    LEFT JOIN forecasts lf ON lf.forecast_id = lfk.forecast_id
    LEFT JOIN latest_outcomes lo ON lo.matchup_id = m.matchup_id
    ORDER BY COALESCE(e.scheduled_date, '') ASC, COALESCE(e.event_id, m.event_id) ASC, m.matchup_id ASC
    """


def _validate_snapshot_population(
    totals: Mapping[str, int],
    rows: Sequence[sqlite3.Row],
    db_path: Path,
) -> None:
    """Enforce runtime snapshot population and relational completeness without relying on ``assert``."""
    total_events = _parse_strict_snapshot_int(totals.get("total_events"), "total_events", db_path)
    total_matchups = _parse_strict_snapshot_int(totals.get("total_matchups"), "total_matchups", db_path)
    total_forecasts = _parse_strict_snapshot_int(totals.get("total_forecasts"), "total_forecasts", db_path)
    total_outcomes = _parse_strict_snapshot_int(totals.get("total_outcomes"), "total_outcomes", db_path)

    if len(rows) != total_matchups:
        raise CorruptLedgerError(
            f"Snapshot population reconciliation failed for {db_path}: "
            f"database reports {total_matchups} matchup(s), but snapshot query returned {len(rows)} row(s)"
        )

    seen_matchups: set[str] = set()
    seen_events: set[str] = set()
    sum_forecast_revs = 0
    sum_outcome_revs = 0

    for idx, row in enumerate(rows):
        raw_mid = row["matchup_id"]
        if not isinstance(raw_mid, str) or not raw_mid.strip():
            raise CorruptLedgerError(
                f"Snapshot row {idx} in {db_path} has missing or non-string matchup_id ({raw_mid!r})"
            )
        if raw_mid in seen_matchups:
            raise CorruptLedgerError(
                f"Snapshot reconciliation failed for {db_path}: duplicate matchup_id {raw_mid!r} in snapshot rows"
            )
        seen_matchups.add(raw_mid)

        raw_ev_id = row["event_id"]
        raw_m_ev_id = row["matchup_event_id"]
        if (
            not isinstance(raw_ev_id, str)
            or not raw_ev_id.strip()
            or raw_ev_id != raw_m_ev_id
            or row["event_name"] is None
            or row["scheduled_date"] is None
        ):
            raise CorruptLedgerError(
                f"Snapshot relational integrity failed for {db_path}: matchup {raw_mid!r} references "
                f"missing or inconsistent parent event {raw_m_ev_id!r}"
            )
        seen_events.add(raw_ev_id)

        fc_cnt = _parse_strict_snapshot_int(row["forecast_revision_count"], "forecast_revision_count", db_path)
        qual_cnt = _parse_strict_snapshot_int(row["qualifying_forecast_count"], "qualifying_forecast_count", db_path)
        oc_cnt = _parse_strict_snapshot_int(row["lo_outcome_revision_count"], "lo_outcome_revision_count", db_path)
        if qual_cnt > fc_cnt:
            raise CorruptLedgerError(
                f"Snapshot reconciliation failed for {db_path}: matchup {raw_mid!r} has "
                f"qualifying_forecast_count ({qual_cnt}) > forecast_revision_count ({fc_cnt})"
            )
        if qual_cnt > 0 and row["sf_forecast_id"] is None:
            raise CorruptLedgerError(
                f"Snapshot reconciliation failed for {db_path}: matchup {raw_mid!r} has "
                f"{qual_cnt} qualifying forecast(s) but missing selected forecast row"
            )
        if oc_cnt > 0 and row["lo_outcome_id"] is None:
            raise CorruptLedgerError(
                f"Snapshot reconciliation failed for {db_path}: matchup {raw_mid!r} has "
                f"{oc_cnt} outcome revision(s) but missing latest outcome row"
            )
        sum_forecast_revs += fc_cnt
        sum_outcome_revs += oc_cnt

    if len(seen_events) > total_events:
        raise CorruptLedgerError(
            f"Snapshot population reconciliation failed for {db_path}: "
            f"snapshot references {len(seen_events)} distinct event(s) exceeding database event count ({total_events})"
        )
    if sum_forecast_revs != total_forecasts:
        raise CorruptLedgerError(
            f"Snapshot forecast reconciliation failed for {db_path}: "
            f"database contains {total_forecasts} forecast revision(s), but snapshot matchups account for "
            f"{sum_forecast_revs} (possible orphaned forecasts referencing missing matchups)"
        )
    if sum_outcome_revs != total_outcomes:
        raise CorruptLedgerError(
            f"Snapshot outcome reconciliation failed for {db_path}: "
            f"database contains {total_outcomes} outcome revision(s), but snapshot matchups account for "
            f"{sum_outcome_revs} (possible orphaned outcomes referencing missing matchups)"
        )


def _fetch_ledger_snapshot(
    conn: sqlite3.Connection,
    db_path: Path,
    policy: ForecastSelectionPolicy,
) -> tuple[int, dict[str, int], list[sqlite3.Row]]:
    """Read schema version, validate FK integrity, and fetch global counts & per-matchup snapshot atomically."""
    with _readonly_snapshot_transaction(conn):
        schema_version = _validate_schema_v2_readonly(conn, db_path)
        _validate_foreign_keys_readonly(conn, db_path)
        try:
            totals_row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM events) AS total_events,
                    (SELECT COUNT(*) FROM matchups) AS total_matchups,
                    (SELECT COUNT(*) FROM forecasts) AS total_forecasts,
                    (SELECT COUNT(*) FROM outcomes) AS total_outcomes
                """
            ).fetchone()
            if totals_row is None:
                raise CorruptLedgerError(
                    f"Forecast ledger at {db_path} returned no row for snapshot table count query"
                )
            totals = {
                "total_events": _parse_strict_snapshot_int(totals_row["total_events"], "total_events", db_path),
                "total_matchups": _parse_strict_snapshot_int(totals_row["total_matchups"], "total_matchups", db_path),
                "total_forecasts": _parse_strict_snapshot_int(totals_row["total_forecasts"], "total_forecasts", db_path),
                "total_outcomes": _parse_strict_snapshot_int(totals_row["total_outcomes"], "total_outcomes", db_path),
            }
            matchup_rows = conn.execute(_build_snapshot_matchup_sql(policy)).fetchall()
        except sqlite3.DatabaseError as exc:
            raise CorruptLedgerError(
                f"Failed to read consistent snapshot from forecast ledger at {db_path}: {exc}"
            ) from exc
        _validate_snapshot_population(totals, matchup_rows, db_path)
        return schema_version, totals, matchup_rows


# ------------------------------------------------------------------ row parsing & evaluation
def _parse_outcome_from_row(row: sqlite3.Row) -> tuple[OutcomeRecord | None, OutcomeRef | None, str | None]:
    """Parse latest outcome columns into ``(OutcomeRecord, OutcomeRef, invalid_reason)``."""
    if row["lo_outcome_id"] is None:
        return None, None, None
    raw_status = row["lo_outcome_status"]
    try:
        status = OutcomeStatus(str(raw_status))
    except ValueError:
        return None, None, f"invalid_outcome_status:{raw_status!r}"

    raw_rev = row["lo_revision_number"]
    if not _is_exact_int(raw_rev) or int(raw_rev) < 1:
        return None, None, f"invalid_outcome_revision_number:{raw_rev!r}"
    rev_num = int(raw_rev)

    raw_rev_count = row["lo_outcome_revision_count"]
    if not _is_exact_int(raw_rev_count) or int(raw_rev_count) < 1:
        return None, None, f"invalid_outcome_revision_count:{raw_rev_count!r}"
    rev_count = int(raw_rev_count)

    raw_end_round = row["lo_end_round"]
    if raw_end_round is None:
        end_round: int | None = None
    elif _is_exact_int(raw_end_round) and 1 <= int(raw_end_round) <= 5:
        end_round = int(raw_end_round)
    else:
        return None, None, f"invalid_outcome_end_round:{raw_end_round!r}"

    for col in (
        "lo_outcome_id",
        "lo_recorded_at_utc",
        "lo_first_outcome_recorded_at_utc",
        "lo_source_ref",
        "lo_dedup_fingerprint",
    ):
        val = row[col]
        if not isinstance(val, str) or not val.strip():
            return None, None, f"invalid_outcome_metadata:{col}"

    outcome_record = OutcomeRecord(
        outcome_id=str(row["lo_outcome_id"]),
        matchup_id=str(row["matchup_id"]),
        recorded_at_utc=str(row["lo_recorded_at_utc"]),
        outcome_status=status,
        winner_fighter_id=None if row["lo_winner_fighter_id"] is None else str(row["lo_winner_fighter_id"]),
        outcome_method=None if row["lo_outcome_method"] is None else str(row["lo_outcome_method"]),
        end_round=end_round,
        replacement_matchup_id=(
            None if row["lo_replacement_matchup_id"] is None else str(row["lo_replacement_matchup_id"])
        ),
        source_ref=str(row["lo_source_ref"]),
        correction_reason=None if row["lo_correction_reason"] is None else str(row["lo_correction_reason"]),
        notes=None if row["lo_notes"] is None else str(row["lo_notes"]),
        revision_number=rev_num,
        supersedes_outcome_id=(
            None if row["lo_supersedes_outcome_id"] is None else str(row["lo_supersedes_outcome_id"])
        ),
        dedup_fingerprint=str(row["lo_dedup_fingerprint"]),
    )
    outcome_ref = OutcomeRef(
        outcome_id=outcome_record.outcome_id,
        revision_number=outcome_record.revision_number,
        recorded_at_utc=outcome_record.recorded_at_utc,
        first_outcome_recorded_at_utc=str(row["lo_first_outcome_recorded_at_utc"]),
        outcome_revision_count=rev_count,
        outcome_status=status,
        winner_fighter_id=outcome_record.winner_fighter_id,
        outcome_method=outcome_record.outcome_method,
        end_round=outcome_record.end_round,
        replacement_matchup_id=outcome_record.replacement_matchup_id,
        source_ref=outcome_record.source_ref,
        correction_reason=outcome_record.correction_reason,
    )
    return outcome_record, outcome_ref, None


def _parse_selected_forecast_from_row(
    row: sqlite3.Row,
) -> tuple[SelectedForecastRef | None, list[str], bool]:
    """Validate and construct ``SelectedForecastRef`` from a snapshot row.

    Returns ``(selected_forecast, invalid_reasons, has_invalid_method_probs)``.
    Invalid winner probabilities or core structural inconsistencies populate
    ``invalid_reasons``; invalid optional ``method_overall`` probabilities are
    signalled separately via ``has_invalid_method_probs`` so valid winner
    observations are preserved while method evaluation rejects them explicitly.
    """
    if row["sf_forecast_id"] is None:
        return None, [], False

    invalid_reasons: list[str] = []
    matchup_id = str(row["matchup_id"])
    c1 = str(row["canonical_fighter_1_id"])
    c2 = str(row["canonical_fighter_2_id"])

    fa_id = str(row["sf_fighter_a_id"]) if row["sf_fighter_a_id"] is not None else ""
    fb_id = str(row["sf_fighter_b_id"]) if row["sf_fighter_b_id"] is not None else ""
    if not fa_id or not fb_id or fa_id == fb_id or {fa_id, fb_id} != {c1, c2}:
        invalid_reasons.append("invalid_forecast_participants")

    try:
        orientation = FighterOrientation(str(row["sf_original_orientation"]))
    except ValueError:
        invalid_reasons.append(f"invalid_original_orientation:{row['sf_original_orientation']!r}")
        orientation = FighterOrientation.CANONICAL

    try:
        cohort = MatchupCohort(str(row["sf_matchup_cohort"]))
    except ValueError:
        invalid_reasons.append(f"invalid_matchup_cohort:{row['sf_matchup_cohort']!r}")
        cohort = MatchupCohort.KNOWN_WITH_HISTORY

    try:
        cutoff_source = CutoffSource(str(row["sf_eligibility_cutoff_source"]))
    except ValueError:
        invalid_reasons.append(f"invalid_cutoff_source:{row['sf_eligibility_cutoff_source']!r}")
        cutoff_source = CutoffSource.SCHEDULED_DATE_PREV_DAY_00_UTC

    # Validate non-replay temporal dates against scheduled_date as defense in depth.
    sched_dt = _parse_iso_date_safe(row["scheduled_date"])
    hist_dt = _parse_iso_date_safe(row["sf_latest_historical_fight_date"])
    as_of_dt = _parse_iso_date_safe(row["sf_predictor_as_of_date"])
    rec_us = _iso_to_utc_microseconds(row["sf_recorded_at_utc"])
    cut_us = _iso_to_utc_microseconds(row["sf_eligibility_cutoff_utc"])
    if sched_dt is None or hist_dt is None or as_of_dt is None or rec_us is None or cut_us is None:
        invalid_reasons.append("invalid_forecast_provenance_dates")
    else:
        if hist_dt >= sched_dt:
            invalid_reasons.append("inconsistent_eligibility_historical_data_reaches_event_date")
        if as_of_dt > sched_dt:
            invalid_reasons.append("inconsistent_eligibility_predictor_as_of_after_event_date")
        if row["sf_model_trained_at_utc"] is not None:
            trained_us = _iso_to_utc_microseconds(row["sf_model_trained_at_utc"])
            if trained_us is None:
                invalid_reasons.append("invalid_model_trained_at_utc")
            elif trained_us > rec_us or trained_us >= cut_us:
                invalid_reasons.append("inconsistent_eligibility_model_trained_chronology")

    prob_a = 0.0
    prob_b = 0.0
    try:
        prob_a, prob_b = _validate_binary_probabilities(row["sf_prob_a"], row["sf_prob_b"])
    except EvaluationValidationError:
        invalid_reasons.append("invalid_winner_probabilities")

    # Optional method_overall probabilities.
    m_ko = row["sf_method_ko_tko"]
    m_sub = row["sf_method_sub"]
    m_dec = row["sf_method_dec"]
    method_overall: tuple[tuple[str, float], ...] | None = None
    has_invalid_method_probs = False
    if m_ko is None and m_sub is None and m_dec is None:
        method_overall = None
    elif m_ko is None or m_sub is None or m_dec is None:
        has_invalid_method_probs = True
    else:
        try:
            validated_m = _validate_method_probabilities(
                {"KO/TKO": m_ko, "SUB": m_sub, "DEC": m_dec}
            )
            method_overall = tuple((m, validated_m[m]) for m in SUPPORTED_METHOD_CLASSES)
        except EvaluationValidationError:
            has_invalid_method_probs = True

    raw_fc_rev = row["sf_revision_number"]
    if _is_exact_int(raw_fc_rev) and int(raw_fc_rev) >= 1:
        fc_rev_num = int(raw_fc_rev)
    else:
        invalid_reasons.append(f"invalid_forecast_revision_number:{raw_fc_rev!r}")
        fc_rev_num = 1

    raw_sched_rounds = row["sf_scheduled_rounds"]
    if _is_exact_int(raw_sched_rounds) and int(raw_sched_rounds) in ALLOWED_SCHEDULED_ROUNDS:
        sched_rounds = int(raw_sched_rounds)
    else:
        invalid_reasons.append(f"invalid_scheduled_rounds:{raw_sched_rounds!r}")
        sched_rounds = 3

    raw_is_title = row["sf_is_title"]
    if _is_exact_int(raw_is_title) and int(raw_is_title) in (0, 1):
        is_title_flag = bool(int(raw_is_title))
    else:
        invalid_reasons.append(f"invalid_is_title:{raw_is_title!r}")
        is_title_flag = False

    for col in (
        "sf_forecast_id",
        "sf_fighter_a_name",
        "sf_fighter_b_name",
        "sf_weight_class",
        "sf_canonical_weight_class",
        "sf_model_artifact_fingerprint",
        "sf_model_type",
        "sf_model_version",
        "sf_data_source_commit",
    ):
        val = row[col]
        if not isinstance(val, str) or not val.strip():
            invalid_reasons.append(f"invalid_forecast_metadata:{col}")

    if invalid_reasons:
        return None, invalid_reasons, has_invalid_method_probs

    ref = SelectedForecastRef(
        forecast_id=str(row["sf_forecast_id"]),
        matchup_id=matchup_id,
        revision_number=fc_rev_num,
        recorded_at_utc=str(row["sf_recorded_at_utc"]),
        eligibility_cutoff_utc=str(row["sf_eligibility_cutoff_utc"]),
        eligibility_cutoff_source=cutoff_source,
        fighter_a_id=fa_id,
        fighter_b_id=fb_id,
        fighter_a_name=str(row["sf_fighter_a_name"]),
        fighter_b_name=str(row["sf_fighter_b_name"]),
        original_orientation=orientation,
        matchup_cohort=cohort,
        weight_class=str(row["sf_weight_class"]),
        canonical_weight_class=str(row["sf_canonical_weight_class"]),
        scheduled_rounds=sched_rounds,
        is_title=is_title_flag,
        prob_a=prob_a,
        prob_b=prob_b,
        method_overall=method_overall,
        model_artifact_fingerprint=str(row["sf_model_artifact_fingerprint"]),
        model_type=str(row["sf_model_type"]),
        model_version=str(row["sf_model_version"]),
        model_trained_at_utc=(
            None if row["sf_model_trained_at_utc"] is None else str(row["sf_model_trained_at_utc"])
        ),
        data_source_commit=str(row["sf_data_source_commit"]),
        latest_historical_fight_date=str(row["sf_latest_historical_fight_date"]),
        predictor_as_of_date=str(row["sf_predictor_as_of_date"]),
        app_git_revision=None if row["sf_app_git_revision"] is None else str(row["sf_app_git_revision"]),
    )
    return ref, [], has_invalid_method_probs


def _reporting_filter_exclusions(
    event_id: str,
    selected: SelectedForecastRef,
    config: EvaluationConfig,
) -> list[str]:
    """Evaluate post-selection reporting filters without ever altering revision selection."""
    reasons: list[str] = []
    if config.event_ids is not None and event_id not in config.event_ids:
        reasons.append("reporting_filter_excluded:event_id")
    if (
        config.model_artifact_fingerprints is not None
        and selected.model_artifact_fingerprint not in config.model_artifact_fingerprints
    ):
        reasons.append("reporting_filter_excluded:model_artifact_fingerprint")
    if (
        config.model_versions is not None
        and selected.model_version not in config.model_versions
    ):
        reasons.append("reporting_filter_excluded:model_version")
    if (
        config.data_source_commits is not None
        and selected.data_source_commit not in config.data_source_commits
    ):
        reasons.append("reporting_filter_excluded:data_source_commit")
    return reasons


def _no_qualifying_forecast_reasons(row: sqlite3.Row) -> tuple[str, ...]:
    reasons: list[str] = []
    if int(row["forecast_revision_count"]) == 0:
        reasons.append("no_forecast_revisions")
        return tuple(reasons)
    if int(row["historical_replay_count"]) > 0:
        reasons.append("historical_replay")
    if int(row["cutoff_excluded_count"]) > 0:
        reasons.append("recorded_at_or_after_cutoff")
    if int(row["post_outcome_excluded_count"]) > 0:
        reasons.append("recorded_at_or_after_first_outcome")
    if int(row["stored_excluded_count"]) > 0 and not reasons:
        reasons.append("stored_excluded")
    if not reasons:
        reasons.append("no_qualifying_forecast")
    return tuple(reasons)


def _build_provenance_summary(
    matchups: Sequence[MatchupEvaluation],
    *,
    evaluated_only: bool,
) -> ProvenanceAuditSummary:
    """Summarize distinct model and dataset provenance values with mixed-model warnings."""
    model_counts: dict[tuple[str, str, str], list[int]] = {}
    dataset_counts: dict[tuple[str, str, str], list[int]] = {}
    app_revs: set[str] = set()

    for m in matchups:
        sf = m.selected_forecast
        if sf is None:
            continue
        is_eval = m.cohort_classification is EvaluationClassification.EVALUATED
        if evaluated_only and not is_eval:
            continue

        m_key = (sf.model_artifact_fingerprint, sf.model_type, sf.model_version)
        m_bucket = model_counts.setdefault(m_key, [0, 0, 0])
        m_bucket[0] += 1
        if is_eval:
            m_bucket[1] += 1
            if m.method_eligible:
                m_bucket[2] += 1

        d_key = (sf.data_source_commit, sf.latest_historical_fight_date, sf.predictor_as_of_date)
        d_bucket = dataset_counts.setdefault(d_key, [0, 0])
        d_bucket[0] += 1
        if is_eval:
            d_bucket[1] += 1

        if sf.app_git_revision is not None:
            app_revs.add(sf.app_git_revision)

    model_breakdown = tuple(
        ModelProvenanceCount(
            model_artifact_fingerprint=k[0],
            model_type=k[1],
            model_version=k[2],
            matchup_count=vals[0],
            evaluated_winner_count=vals[1],
            method_eligible_count=vals[2],
        )
        for k, vals in sorted(model_counts.items())
    )
    dataset_breakdown = tuple(
        DatasetProvenanceCount(
            data_source_commit=k[0],
            latest_historical_fight_date=k[1],
            predictor_as_of_date=k[2],
            matchup_count=vals[0],
            evaluated_winner_count=vals[1],
        )
        for k, vals in sorted(dataset_counts.items())
    )

    fingerprints = tuple(sorted({m.model_artifact_fingerprint for m in model_breakdown}))
    versions = tuple(sorted({m.model_version for m in model_breakdown}))
    model_types = tuple(sorted({m.model_type for m in model_breakdown}))
    commits = tuple(sorted({d.data_source_commit for d in dataset_breakdown}))
    hist_dates = tuple(sorted({d.latest_historical_fight_date for d in dataset_breakdown}))
    as_of_dates = tuple(sorted({d.predictor_as_of_date for d in dataset_breakdown}))

    mixed_fp = len(fingerprints) > 1
    mixed_ver = len(versions) > 1
    mixed_models = mixed_fp or mixed_ver
    mixed_datasets = len(commits) > 1 or len(hist_dates) > 1

    warning: str | None = None
    if mixed_models:
        warning = (
            f"Mixed-model sample: aggregates across {len(fingerprints)} distinct model artifact "
            f"fingerprint(s) and {len(versions)} model version(s); metrics do not represent a "
            "single model release."
        )

    return ProvenanceAuditSummary(
        model_fingerprints=fingerprints,
        model_versions=versions,
        model_types=model_types,
        data_source_commits=commits,
        latest_historical_fight_dates=hist_dates,
        predictor_as_of_dates=as_of_dates,
        app_git_revisions=tuple(sorted(app_revs)),
        model_breakdown=model_breakdown,
        dataset_breakdown=dataset_breakdown,
        has_mixed_model_fingerprints=mixed_fp,
        has_mixed_model_versions=mixed_ver,
        has_mixed_models=mixed_models,
        has_mixed_datasets=mixed_datasets,
        mixed_model_warning=warning,
    )


def _summarize_matchup_group(
    group: Sequence[MatchupEvaluation],
) -> tuple[
    CohortClassificationCounts,
    WinnerMetrics,
    FavoriteCalibrationSummary,
    MethodMetrics,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[str, str, int], ...],
    tuple[tuple[str, str, int], ...],
    ProvenanceAuditSummary,
    ProvenanceAuditSummary,
]:
    """Compute segregated counts, winner/calibration/method metrics, IDs, and provenance for a group."""
    evaluated_cnt = 0
    pending_cnt = 0
    draw_cnt = 0
    nc_cnt = 0
    cancelled_cnt = 0
    replaced_cnt = 0
    invalid_cnt = 0

    winner_obs: list[tuple[float, float, int]] = []
    method_obs: list[tuple[Mapping[str, float], str]] = []
    m_missing_fc = 0
    m_invalid_probs = 0
    m_missing_actual = 0
    m_dq = 0
    m_other = 0
    m_invalid_actual = 0

    event_ids_ordered: list[str] = []
    seen_events: set[str] = set()
    included_matchup_ids: list[str] = []
    evaluated_matchup_ids: list[str] = []
    selected_fc_refs: list[tuple[str, str, int]] = []
    latest_oc_refs: list[tuple[str, str, int]] = []

    for item in group:
        if item.event_id not in seen_events:
            seen_events.add(item.event_id)
            event_ids_ordered.append(item.event_id)
        included_matchup_ids.append(item.matchup_id)
        if item.selected_forecast is not None:
            selected_fc_refs.append(
                (item.matchup_id, item.selected_forecast.forecast_id, item.selected_forecast.revision_number)
            )
        if item.latest_outcome is not None:
            latest_oc_refs.append(
                (item.matchup_id, item.latest_outcome.outcome_id, item.latest_outcome.revision_number)
            )

        cls = item.cohort_classification
        if cls is EvaluationClassification.EVALUATED:
            evaluated_cnt += 1
            evaluated_matchup_ids.append(item.matchup_id)
            if item.selected_forecast is None or item.winner_label_a is None:
                raise CorruptLedgerError(
                    f"Evaluated matchup {item.matchup_id!r} missing selected_forecast or winner_label_a"
                )
            winner_obs.append(
                (item.selected_forecast.prob_a, item.selected_forecast.prob_b, item.winner_label_a)
            )
            if item.method_eligible:
                if item.selected_forecast.method_overall is None or item.actual_method is None:
                    raise CorruptLedgerError(
                        f"Method-eligible matchup {item.matchup_id!r} missing method_overall or actual_method"
                    )
                method_obs.append((dict(item.selected_forecast.method_overall), item.actual_method))
            else:
                reason = item.method_exclusion_reason
                if reason is MethodExclusionReason.MISSING_METHOD_FORECAST:
                    m_missing_fc += 1
                elif reason is MethodExclusionReason.INVALID_METHOD_PROBABILITIES:
                    m_invalid_probs += 1
                elif reason is MethodExclusionReason.MISSING_ACTUAL_METHOD:
                    m_missing_actual += 1
                elif reason is MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_DQ:
                    m_dq += 1
                elif reason is MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_OTHER:
                    m_other += 1
                elif reason is MethodExclusionReason.INVALID_ACTUAL_METHOD:
                    m_invalid_actual += 1
        elif cls is EvaluationClassification.PENDING_OUTCOME:
            pending_cnt += 1
        elif cls is EvaluationClassification.EXCLUDED_DRAW:
            draw_cnt += 1
        elif cls is EvaluationClassification.EXCLUDED_NO_CONTEST:
            nc_cnt += 1
        elif cls is EvaluationClassification.EXCLUDED_CANCELLED:
            cancelled_cnt += 1
        elif cls is EvaluationClassification.EXCLUDED_OPPONENT_REPLACED:
            replaced_cnt += 1
        else:
            invalid_cnt += 1

    counts = CohortClassificationCounts(
        cohort_matchups=len(group),
        evaluated_winner_observations=evaluated_cnt,
        pending_outcomes=pending_cnt,
        excluded_draw=draw_cnt,
        excluded_no_contest=nc_cnt,
        excluded_cancelled=cancelled_cnt,
        excluded_opponent_replaced=replaced_cnt,
        excluded_invalid_record=invalid_cnt,
    )
    winner_metrics = compute_winner_metrics(winner_obs)
    calibration = compute_favorite_calibration(winner_obs)
    method_metrics = compute_method_metrics(
        method_obs,
        excluded_missing_method_forecast=m_missing_fc,
        excluded_invalid_method_probabilities=m_invalid_probs,
        excluded_missing_actual_method=m_missing_actual,
        excluded_actual_method_dq=m_dq,
        excluded_actual_method_other=m_other,
        excluded_invalid_actual_method=m_invalid_actual,
    )
    selected_prov = _build_provenance_summary(group, evaluated_only=False)
    evaluated_prov = _build_provenance_summary(group, evaluated_only=True)

    return (
        counts,
        winner_metrics,
        calibration,
        method_metrics,
        tuple(event_ids_ordered),
        tuple(included_matchup_ids),
        tuple(evaluated_matchup_ids),
        tuple(selected_fc_refs),
        tuple(latest_oc_refs),
        selected_prov,
        evaluated_prov,
    )


def _evaluate_matchup_row(
    row: sqlite3.Row,
    config: EvaluationConfig,
) -> tuple[MatchupEvaluation, bool]:
    """Evaluate one matchup row from the consistent ledger snapshot.

    Returns ``(MatchupEvaluation, has_any_invalid_record_signal)``.
    """
    event_id = str(row["event_id"])
    event_name = str(row["event_name"])
    scheduled_date = str(row["scheduled_date"])
    matchup_id = str(row["matchup_id"])
    c1 = str(row["canonical_fighter_1_id"])
    c2 = str(row["canonical_fighter_2_id"])

    fc_rev_count = int(row["forecast_revision_count"])
    qual_fc_count = int(row["qualifying_forecast_count"])
    invalid_candidate_ts_count = int(row["invalid_candidate_ts_count"])
    invalid_outcome_ts_count = int(row["lo_invalid_outcome_ts_count"])

    outcome_record, outcome_ref, invalid_outcome_reason = _parse_outcome_from_row(row)
    selected_forecast, invalid_forecast_reasons, has_invalid_method_probs = _parse_selected_forecast_from_row(row)

    fighter_a_name = (
        selected_forecast.fighter_a_name
        if selected_forecast is not None
        else (None if row["fallback_fighter_a_name"] is None else str(row["fallback_fighter_a_name"]))
    )
    fighter_b_name = (
        selected_forecast.fighter_b_name
        if selected_forecast is not None
        else (None if row["fallback_fighter_b_name"] is None else str(row["fallback_fighter_b_name"]))
    )

    def _make_non_evaluated(
        classification: EvaluationClassification,
        cohort_classification: EvaluationClassification | None,
        reasons: Sequence[str],
        *,
        invalid_signal: bool = False,
        clear_selected_forecast: bool = False,
    ) -> tuple[MatchupEvaluation, bool]:
        effective_sf = None if clear_selected_forecast else selected_forecast
        return (
            MatchupEvaluation(
                event_id=event_id,
                event_name=event_name,
                scheduled_date=scheduled_date,
                matchup_id=matchup_id,
                canonical_fighter_1_id=c1,
                canonical_fighter_2_id=c2,
                fighter_a_name=fighter_a_name,
                fighter_b_name=fighter_b_name,
                forecast_revision_count=fc_rev_count,
                qualifying_forecast_count=qual_fc_count,
                selected_forecast=effective_sf,
                latest_outcome=outcome_ref,
                classification=classification,
                cohort_classification=cohort_classification,
                exclusion_reasons=tuple(reasons),
                winner_side=None,
                winner_label_a=None,
                predicted_winner_side=None,
                is_directional_tie=None,
                is_directional_correct=None,
                favorite_probability=None,
                brier_contribution=None,
                log_loss_contribution=None,
                method_eligible=False,
                method_exclusion_reason=MethodExclusionReason.NOT_WINNER_EVALUATED,
                actual_method=None if outcome_ref is None else outcome_ref.outcome_method,
                predicted_method=None,
                tied_top_methods=(),
                is_method_tie=None,
                is_method_correct=None,
                method_log_loss_contribution=None,
                method_brier_contribution=None,
            ),
            invalid_signal,
        )

    # Step 1: Record-level structural/temporal corruption preventing safe selection.
    if fc_rev_count == 0:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            None,
            ("orphaned_matchup_without_forecasts",),
            invalid_signal=True,
            clear_selected_forecast=True,
        )
    if invalid_outcome_ts_count > 0:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            None,
            ("invalid_outcome_timestamp",),
            invalid_signal=True,
            clear_selected_forecast=True,
        )
    if invalid_candidate_ts_count > 0:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            None,
            ("invalid_forecast_timestamp",),
            invalid_signal=True,
            clear_selected_forecast=True,
        )
    if selected_forecast is None and invalid_forecast_reasons:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            None,
            invalid_forecast_reasons,
            invalid_signal=True,
            clear_selected_forecast=True,
        )

    # Step 2: No qualifying pre-event, pre-outcome forecast revision.
    if selected_forecast is None:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_NO_QUALIFYING_FORECAST,
            None,
            _no_qualifying_forecast_reasons(row),
            invalid_signal=(invalid_outcome_reason is not None),
        )

    # Step 3: Post-selection reporting filters (never switch revisions to satisfy a filter).
    filter_reasons = _reporting_filter_exclusions(event_id, selected_forecast, config)
    if filter_reasons:
        return _make_non_evaluated(
            EvaluationClassification.EXCLUDED_REPORTING_FILTER,
            None,
            filter_reasons,
            invalid_signal=(invalid_outcome_reason is not None or has_invalid_method_probs),
        )

    # Step 4: Evaluate outcome status within the selected forecast's own cohort.
    is_primary_cohort = selected_forecast.matchup_cohort is config.primary_cohort
    cohort_excl_reason = (
        None if is_primary_cohort else f"cohort_outside_primary_benchmark:{selected_forecast.matchup_cohort.value}"
    )

    if invalid_outcome_reason is not None:
        primary_cls = (
            EvaluationClassification.EXCLUDED_INVALID_RECORD
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            (invalid_outcome_reason,)
            if is_primary_cohort
            else (cohort_excl_reason, invalid_outcome_reason)
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            reasons,
            invalid_signal=True,
        )

    if outcome_record is None or outcome_ref is None:
        primary_cls = (
            EvaluationClassification.PENDING_OUTCOME
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = ("pending_outcome",) if is_primary_cohort else (cohort_excl_reason, "pending_outcome")
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.PENDING_OUTCOME,
            reasons,
            invalid_signal=has_invalid_method_probs,
        )

    status = outcome_record.outcome_status
    if status is OutcomeStatus.DRAW:
        primary_cls = (
            EvaluationClassification.EXCLUDED_DRAW
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = ("outcome_status:draw",) if is_primary_cohort else (cohort_excl_reason, "outcome_status:draw")
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_DRAW,
            reasons,
            invalid_signal=has_invalid_method_probs,
        )
    if status is OutcomeStatus.NO_CONTEST:
        primary_cls = (
            EvaluationClassification.EXCLUDED_NO_CONTEST
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            ("outcome_status:no_contest",)
            if is_primary_cohort
            else (cohort_excl_reason, "outcome_status:no_contest")
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_NO_CONTEST,
            reasons,
            invalid_signal=has_invalid_method_probs,
        )
    if status is OutcomeStatus.CANCELLED:
        primary_cls = (
            EvaluationClassification.EXCLUDED_CANCELLED
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            ("outcome_status:cancelled",)
            if is_primary_cohort
            else (cohort_excl_reason, "outcome_status:cancelled")
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_CANCELLED,
            reasons,
            invalid_signal=has_invalid_method_probs,
        )
    if status is OutcomeStatus.OPPONENT_REPLACED:
        primary_cls = (
            EvaluationClassification.EXCLUDED_OPPONENT_REPLACED
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            ("outcome_status:opponent_replaced",)
            if is_primary_cohort
            else (cohort_excl_reason, "outcome_status:opponent_replaced")
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_OPPONENT_REPLACED,
            reasons,
            invalid_signal=has_invalid_method_probs,
        )

    # Competitive WIN: resolve stable fighter identity via OutcomeRecord.winner_side_for().
    try:
        winner_side = outcome_record.winner_side_for(selected_forecast)  # type: ignore[arg-type]
    except OutcomeValidationError:
        primary_cls = (
            EvaluationClassification.EXCLUDED_INVALID_RECORD
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            ("invalid_winner_fighter_id",)
            if is_primary_cohort
            else (cohort_excl_reason, "invalid_winner_fighter_id")
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            reasons,
            invalid_signal=True,
        )

    if winner_side not in ("A", "B"):
        primary_cls = (
            EvaluationClassification.EXCLUDED_INVALID_RECORD
            if is_primary_cohort
            else EvaluationClassification.EXCLUDED_COHORT
        )
        reasons = (
            ("missing_winner_fighter_id",)
            if is_primary_cohort
            else (cohort_excl_reason, "missing_winner_fighter_id")
        )
        return _make_non_evaluated(
            primary_cls,
            EvaluationClassification.EXCLUDED_INVALID_RECORD,
            reasons,
            invalid_signal=True,
        )

    y_a = 1 if winner_side == "A" else 0
    predicted_side, is_tie, is_correct, fav_prob, brier, log_loss = _evaluate_winner_observation(
        selected_forecast.prob_a,
        selected_forecast.prob_b,
        y_a,
    )

    # Method-of-victory evaluation (independent of winner inclusion).
    actual_method = outcome_record.outcome_method
    method_eligible = False
    method_excl_reason: MethodExclusionReason | None = None
    predicted_method: str | None = None
    tied_top_methods: tuple[str, ...] = ()
    is_method_tie: bool | None = None
    is_method_correct: bool | None = None
    method_ll: float | None = None
    method_brier: float | None = None
    invalid_signal = has_invalid_method_probs

    if has_invalid_method_probs:
        method_excl_reason = MethodExclusionReason.INVALID_METHOD_PROBABILITIES
    elif selected_forecast.method_overall is None:
        method_excl_reason = MethodExclusionReason.MISSING_METHOD_FORECAST
    elif actual_method is None:
        method_excl_reason = MethodExclusionReason.MISSING_ACTUAL_METHOD
    elif actual_method == "DQ":
        method_excl_reason = MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_DQ
    elif actual_method == "OTHER":
        method_excl_reason = MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_OTHER
    elif actual_method not in _SUPPORTED_METHOD_SET:
        method_excl_reason = MethodExclusionReason.INVALID_ACTUAL_METHOD
        if actual_method not in ALLOWED_OUTCOME_METHODS:
            invalid_signal = True
    else:
        method_eligible = True
        (
            predicted_method,
            tied_top_methods,
            is_method_tie,
            is_method_correct,
            method_ll,
            method_brier,
        ) = _evaluate_method_observation(dict(selected_forecast.method_overall), actual_method)

    primary_cls = (
        EvaluationClassification.EVALUATED
        if is_primary_cohort
        else EvaluationClassification.EXCLUDED_COHORT
    )
    reasons = () if is_primary_cohort else (cohort_excl_reason,)

    return (
        MatchupEvaluation(
            event_id=event_id,
            event_name=event_name,
            scheduled_date=scheduled_date,
            matchup_id=matchup_id,
            canonical_fighter_1_id=c1,
            canonical_fighter_2_id=c2,
            fighter_a_name=fighter_a_name,
            fighter_b_name=fighter_b_name,
            forecast_revision_count=fc_rev_count,
            qualifying_forecast_count=qual_fc_count,
            selected_forecast=selected_forecast,
            latest_outcome=outcome_ref,
            classification=primary_cls,
            cohort_classification=EvaluationClassification.EVALUATED,
            exclusion_reasons=reasons,
            winner_side=winner_side,
            winner_label_a=y_a,
            predicted_winner_side=predicted_side,
            is_directional_tie=is_tie,
            is_directional_correct=is_correct,
            favorite_probability=fav_prob,
            brier_contribution=brier,
            log_loss_contribution=log_loss,
            method_eligible=method_eligible,
            method_exclusion_reason=method_excl_reason,
            actual_method=actual_method,
            predicted_method=predicted_method,
            tied_top_methods=tied_top_methods,
            is_method_tie=is_method_tie,
            is_method_correct=is_method_correct,
            method_log_loss_contribution=method_ll,
            method_brier_contribution=method_brier,
        ),
        invalid_signal,
    )


def _validate_report_reconciliation(
    *,
    totals: Mapping[str, int],
    rows: Sequence[sqlite3.Row],
    evaluations: Sequence[MatchupEvaluation],
    classification_counts: PrimaryClassificationCounts,
    diagnostic_counts: LedgerDiagnosticCounts,
    coverage: CoverageAndExclusionAccounting,
    primary_summary: CohortEvaluationSummary,
    cohort_summary_pairs: Sequence[tuple[MatchupCohort, CohortEvaluationSummary]],
    combined_summary: CombinedCohortSummary | None,
    db_path: Path,
) -> None:
    """Independently verify all report population and accounting invariants at runtime."""
    db_matchups = totals["total_matchups"]
    snap_matchups = len(rows)
    eval_matchups = len(evaluations)

    if not (
        db_matchups
        == snap_matchups
        == eval_matchups
        == classification_counts.total_unique_matchups
        == diagnostic_counts.total_unique_matchups
    ):
        raise CorruptLedgerError(
            f"Report matchup reconciliation failed for {db_path}: "
            f"db_matchups={db_matchups}, snapshot_rows={snap_matchups}, "
            f"evaluations={eval_matchups}, classification_total={classification_counts.total_unique_matchups}, "
            f"diagnostic_total={diagnostic_counts.total_unique_matchups}"
        )

    if not classification_counts.is_reconciled:
        raise CorruptLedgerError(
            f"Primary classification reconciliation failed for {db_path}: "
            f"sum={classification_counts.reconciled_total()} != total_unique_matchups="
            f"{classification_counts.total_unique_matchups}"
        )

    qual_pop_sum = (
        diagnostic_counts.matchups_with_qualifying_forecast
        + diagnostic_counts.matchups_without_qualifying_forecast
    )
    if qual_pop_sum != db_matchups:
        raise CorruptLedgerError(
            f"Qualifying population reconciliation failed for {db_path}: "
            f"with_qualifying ({diagnostic_counts.matchups_with_qualifying_forecast}) + "
            f"without_qualifying ({diagnostic_counts.matchups_without_qualifying_forecast}) "
            f"!= total_unique_matchups ({db_matchups})"
        )

    qual_cohort_sum = (
        diagnostic_counts.qualifying_known_with_history
        + diagnostic_counts.qualifying_known_zero_history
        + diagnostic_counts.qualifying_unknown_external
        + diagnostic_counts.qualifying_invalid_cohort
    )
    if qual_cohort_sum != diagnostic_counts.matchups_with_qualifying_forecast:
        raise CorruptLedgerError(
            f"Qualifying cohort population reconciliation failed for {db_path}: "
            f"sum={qual_cohort_sum} != matchups_with_qualifying_forecast="
            f"{diagnostic_counts.matchups_with_qualifying_forecast}"
        )

    comp_sum = (
        diagnostic_counts.all_win_outcomes
        + diagnostic_counts.all_draw_outcomes
        + diagnostic_counts.all_no_contest_outcomes
    )
    if comp_sum != diagnostic_counts.all_completed_competitive_outcomes:
        raise CorruptLedgerError(
            f"Competitive outcome reconciliation failed for {db_path}: "
            f"win+draw+no_contest ({comp_sum}) != all_completed_competitive_outcomes "
            f"({diagnostic_counts.all_completed_competitive_outcomes})"
        )

    outcome_dist_sum = (
        diagnostic_counts.all_pending_outcomes
        + diagnostic_counts.all_completed_competitive_outcomes
        + diagnostic_counts.all_cancelled_outcomes
        + diagnostic_counts.all_opponent_replaced_outcomes
        + diagnostic_counts.all_invalid_outcome_statuses
    )
    if outcome_dist_sum != db_matchups:
        raise CorruptLedgerError(
            f"Outcome distribution reconciliation failed for {db_path}: "
            f"sum={outcome_dist_sum} != total_unique_matchups={db_matchups}"
        )

    eval_fc_total = sum(item.forecast_revision_count for item in evaluations)
    if eval_fc_total != diagnostic_counts.total_forecast_revisions or eval_fc_total != totals["total_forecasts"]:
        raise CorruptLedgerError(
            f"Forecast revision reconciliation failed for {db_path}: "
            f"evaluated_sum={eval_fc_total}, diagnostic={diagnostic_counts.total_forecast_revisions}, "
            f"db_total={totals['total_forecasts']}"
        )

    row_oc_total = sum(int(row["lo_outcome_revision_count"]) for row in rows)
    if row_oc_total != diagnostic_counts.total_outcome_revisions or row_oc_total != totals["total_outcomes"]:
        raise CorruptLedgerError(
            f"Outcome revision reconciliation failed for {db_path}: "
            f"snapshot_sum={row_oc_total}, diagnostic={diagnostic_counts.total_outcome_revisions}, "
            f"db_total={totals['total_outcomes']}"
        )

    if (
        coverage.method_eligible_observations + coverage.method_excluded_from_evaluated_winners
        != classification_counts.evaluated_winner_observations
    ):
        raise CorruptLedgerError(
            f"Method observation reconciliation failed for {db_path}: "
            f"{coverage.method_eligible_observations} + {coverage.method_excluded_from_evaluated_winners} "
            f"!= {classification_counts.evaluated_winner_observations}"
        )

    cohort_excl_sum = sum(cnt for _, cnt in coverage.cohort_exclusion_breakdown)
    if cohort_excl_sum != classification_counts.excluded_cohort:
        raise CorruptLedgerError(
            f"Cohort exclusion breakdown reconciliation failed for {db_path}: "
            f"sum={cohort_excl_sum} != excluded_cohort={classification_counts.excluded_cohort}"
        )

    total_cohort_matchups = 0
    for cohort, summary in cohort_summary_pairs:
        total_cohort_matchups += summary.counts.cohort_matchups
        if not summary.counts.is_reconciled:
            raise CorruptLedgerError(
                f"Cohort {cohort.value!r} count reconciliation failed for {db_path}: "
                f"sum={summary.counts.reconciled_total()} != cohort_matchups={summary.counts.cohort_matchups}"
            )
        if summary.winner_metrics.observation_count != summary.counts.evaluated_winner_observations:
            raise CorruptLedgerError(
                f"Cohort {cohort.value!r} winner metric count mismatch for {db_path}"
            )
        if (
            summary.method_metrics.observation_count + summary.method_metrics.excluded_from_winner_count
            != summary.counts.evaluated_winner_observations
        ):
            raise CorruptLedgerError(
                f"Cohort {cohort.value!r} method metric count mismatch for {db_path}"
            )

    if combined_summary is not None:
        if not combined_summary.counts.is_reconciled:
            raise CorruptLedgerError(
                f"Combined cohort summary count reconciliation failed for {db_path}"
            )
        if combined_summary.counts.cohort_matchups != total_cohort_matchups:
            raise CorruptLedgerError(
                f"Combined cohort summary matchup count ({combined_summary.counts.cohort_matchups}) "
                f"!= sum of segregated cohort matchups ({total_cohort_matchups}) for {db_path}"
            )

    pc = primary_summary.counts
    if (
        pc.evaluated_winner_observations != classification_counts.evaluated_winner_observations
        or pc.pending_outcomes != classification_counts.pending_outcomes
        or pc.excluded_draw != classification_counts.excluded_draw
        or pc.excluded_no_contest != classification_counts.excluded_no_contest
        or pc.excluded_cancelled != classification_counts.excluded_cancelled
        or pc.excluded_opponent_replaced != classification_counts.excluded_opponent_replaced
        or pc.excluded_invalid_record > classification_counts.excluded_invalid_record
    ):
        raise CorruptLedgerError(
            f"Primary benchmark counts disagree with primary classification counts for {db_path}"
        )


# ------------------------------------------------------------------ main entry point
def evaluate_prospective_ledger(
    ledger_or_path: ForecastLedger | Path | str,
    config: EvaluationConfig | None = None,
    *,
    clock: Callable[[], datetime] | None = None,
) -> ProspectiveEvaluationReport:
    """Evaluate a schema v2 prospective forecast ledger strictly read-only in one snapshot.

    Never creates, initializes, migrates, or writes to the SQLite database.
    """
    cfg = config if config is not None else EvaluationConfig()
    if not isinstance(cfg, EvaluationConfig):
        raise EvaluationValidationError(
            f"config must be an EvaluationConfig instance or None, got {type(config).__name__}"
        )

    now_utc = _validate_clock_utc((clock or _default_utc_clock)())
    db_path = _resolve_db_path(ledger_or_path)

    conn = _open_readonly_connection(db_path)
    try:
        schema_version, totals, rows = _fetch_ledger_snapshot(conn, db_path, cfg.policy)
    finally:
        conn.close()

    _validate_snapshot_population(totals, rows, db_path)

    evaluations: list[MatchupEvaluation] = []

    # Mutually exclusive primary classification counters.
    p_eval = 0
    p_pending = 0
    p_no_qual = 0
    p_cohort = 0
    p_filter = 0
    p_draw = 0
    p_nc = 0
    p_cancelled = 0
    p_replaced = 0
    p_invalid = 0

    cohort_excl_counts: dict[MatchupCohort, int] = {
        c: 0 for c in COHORT_DISPLAY_ORDER if c is not cfg.primary_cohort
    }

    # Ledger-wide diagnostic counters.
    diag_with_qual = 0
    diag_without_qual = 0
    diag_pending = 0
    diag_win = 0
    diag_draw = 0
    diag_nc = 0
    diag_cancelled = 0
    diag_replaced = 0
    diag_invalid_outcome_status = 0

    diag_qual_kwh = 0
    diag_qual_kzh = 0
    diag_qual_unk = 0
    diag_qual_invalid_cohort = 0

    diag_has_replay = 0
    diag_has_stored_excl = 0
    diag_has_cutoff_excl = 0
    diag_has_post_outcome = 0
    diag_multi_fc = 0
    diag_outcome_corr = 0
    diag_reversed_orient = 0
    diag_invalid_total = 0

    # Per-cohort post-filter buckets.
    cohort_buckets: dict[MatchupCohort, list[MatchupEvaluation]] = {c: [] for c in COHORT_DISPLAY_ORDER}
    all_post_filter_qualifying: list[MatchupEvaluation] = []
    all_selected_matchups: list[MatchupEvaluation] = []

    for row in rows:
        item, invalid_signal = _evaluate_matchup_row(row, cfg)
        evaluations.append(item)

        if invalid_signal:
            diag_invalid_total += 1

        # Qualifying vs non-qualifying ledger-wide diagnostics.
        if int(row["qualifying_forecast_count"]) > 0:
            diag_with_qual += 1
            raw_cohort = row["sf_matchup_cohort"]
            if raw_cohort == MatchupCohort.KNOWN_WITH_HISTORY.value:
                diag_qual_kwh += 1
            elif raw_cohort == MatchupCohort.KNOWN_ZERO_HISTORY.value:
                diag_qual_kzh += 1
            elif raw_cohort == MatchupCohort.UNKNOWN_EXTERNAL.value:
                diag_qual_unk += 1
            else:
                diag_qual_invalid_cohort += 1
        else:
            diag_without_qual += 1

        # Ledger-wide latest outcome distribution across all unique matchups.
        if row["lo_outcome_id"] is None:
            diag_pending += 1
        else:
            raw_st = str(row["lo_outcome_status"])
            if raw_st == OutcomeStatus.WIN.value:
                diag_win += 1
            elif raw_st == OutcomeStatus.DRAW.value:
                diag_draw += 1
            elif raw_st == OutcomeStatus.NO_CONTEST.value:
                diag_nc += 1
            elif raw_st == OutcomeStatus.CANCELLED.value:
                diag_cancelled += 1
            elif raw_st == OutcomeStatus.OPPONENT_REPLACED.value:
                diag_replaced += 1
            else:
                diag_invalid_outcome_status += 1

        if int(row["historical_replay_count"]) > 0:
            diag_has_replay += 1
        if int(row["stored_excluded_count"]) > 0:
            diag_has_stored_excl += 1
        if int(row["cutoff_excluded_count"]) > 0:
            diag_has_cutoff_excl += 1
        if int(row["post_outcome_excluded_count"]) > 0:
            diag_has_post_outcome += 1
        if int(row["forecast_revision_count"]) > 1:
            diag_multi_fc += 1
        if int(row["lo_outcome_revision_count"]) > 1:
            diag_outcome_corr += 1
        if item.selected_forecast is not None:
            all_selected_matchups.append(item)
            if item.selected_forecast.original_orientation is FighterOrientation.REVERSED:
                diag_reversed_orient += 1

        # Mutually exclusive primary classification accounting.
        cls = item.classification
        if cls is EvaluationClassification.EVALUATED:
            p_eval += 1
        elif cls is EvaluationClassification.PENDING_OUTCOME:
            p_pending += 1
        elif cls is EvaluationClassification.EXCLUDED_NO_QUALIFYING_FORECAST:
            p_no_qual += 1
        elif cls is EvaluationClassification.EXCLUDED_COHORT:
            p_cohort += 1
            if item.selected_forecast is None:
                raise CorruptLedgerError(
                    f"Cohort-excluded matchup {item.matchup_id!r} missing selected_forecast"
                )
            cohort_excl_counts[item.selected_forecast.matchup_cohort] += 1
        elif cls is EvaluationClassification.EXCLUDED_REPORTING_FILTER:
            p_filter += 1
        elif cls is EvaluationClassification.EXCLUDED_DRAW:
            p_draw += 1
        elif cls is EvaluationClassification.EXCLUDED_NO_CONTEST:
            p_nc += 1
        elif cls is EvaluationClassification.EXCLUDED_CANCELLED:
            p_cancelled += 1
        elif cls is EvaluationClassification.EXCLUDED_OPPONENT_REPLACED:
            p_replaced += 1
        else:
            p_invalid += 1

        # Group valid, post-filter matchups into their immutable selected forecast cohort.
        if item.selected_forecast is not None and item.cohort_classification is not None:
            cohort_buckets[item.selected_forecast.matchup_cohort].append(item)
            all_post_filter_qualifying.append(item)

    # Build segregated cohort summaries.
    cohort_summary_pairs: list[tuple[MatchupCohort, CohortEvaluationSummary]] = []
    primary_summary: CohortEvaluationSummary | None = None
    for cohort in COHORT_DISPLAY_ORDER:
        (
            c_counts,
            c_winner,
            c_cal,
            c_method,
            c_events,
            c_matchups,
            c_eval_matchups,
            c_fc_refs,
            c_oc_refs,
            c_sel_prov,
            c_eval_prov,
        ) = _summarize_matchup_group(cohort_buckets[cohort])
        summary = CohortEvaluationSummary(
            cohort=cohort,
            label=COHORT_LABELS[cohort],
            counts=c_counts,
            winner_metrics=c_winner,
            calibration=c_cal,
            method_metrics=c_method,
            included_event_ids=c_events,
            included_matchup_ids=c_matchups,
            evaluated_matchup_ids=c_eval_matchups,
            selected_forecast_refs=c_fc_refs,
            latest_outcome_refs=c_oc_refs,
            selected_provenance=c_sel_prov,
            evaluated_provenance=c_eval_prov,
        )
        cohort_summary_pairs.append((cohort, summary))
        if cohort is cfg.primary_cohort:
            primary_summary = summary
    if primary_summary is None:
        raise CorruptLedgerError(
            f"Primary cohort {cfg.primary_cohort!r} missing from cohort summaries for {db_path}"
        )

    combined_summary: CombinedCohortSummary | None = None
    if cfg.include_combined_summary:
        (
            all_counts,
            all_winner,
            all_cal,
            all_method,
            all_events,
            all_matchups,
            all_eval_matchups,
            all_fc_refs,
            all_oc_refs,
            all_sel_prov,
            all_eval_prov,
        ) = _summarize_matchup_group(all_post_filter_qualifying)
        combined_summary = CombinedCohortSummary(
            label="Combined all cohorts (explicitly requested; pools known_with_history, known_zero_history, and unknown_external)",
            is_combined_all_cohorts=True,
            included_cohorts=COHORT_DISPLAY_ORDER,
            warning=(
                "Combined summary pools distinct fighter-history cohorts "
                "(known_with_history, known_zero_history, unknown_external). "
                "Use the segregated primary_benchmark (known_with_history) for primary evaluation."
            ),
            counts=all_counts,
            winner_metrics=all_winner,
            calibration=all_cal,
            method_metrics=all_method,
            included_event_ids=all_events,
            included_matchup_ids=all_matchups,
            evaluated_matchup_ids=all_eval_matchups,
            selected_forecast_refs=all_fc_refs,
            latest_outcome_refs=all_oc_refs,
            selected_provenance=all_sel_prov,
            evaluated_provenance=all_eval_prov,
        )

    classification_counts = PrimaryClassificationCounts(
        total_unique_matchups=len(evaluations),
        evaluated_winner_observations=p_eval,
        pending_outcomes=p_pending,
        excluded_no_qualifying_forecast=p_no_qual,
        excluded_cohort=p_cohort,
        excluded_reporting_filter=p_filter,
        excluded_draw=p_draw,
        excluded_no_contest=p_nc,
        excluded_cancelled=p_cancelled,
        excluded_opponent_replaced=p_replaced,
        excluded_invalid_record=p_invalid,
    )

    diagnostic_counts = LedgerDiagnosticCounts(
        total_recorded_events=totals["total_events"],
        total_forecast_revisions=totals["total_forecasts"],
        total_outcome_revisions=totals["total_outcomes"],
        total_unique_matchups=totals["total_matchups"],
        matchups_with_qualifying_forecast=diag_with_qual,
        matchups_without_qualifying_forecast=diag_without_qual,
        all_pending_outcomes=diag_pending,
        all_completed_competitive_outcomes=diag_win + diag_draw + diag_nc,
        all_win_outcomes=diag_win,
        all_draw_outcomes=diag_draw,
        all_no_contest_outcomes=diag_nc,
        all_cancelled_outcomes=diag_cancelled,
        all_opponent_replaced_outcomes=diag_replaced,
        all_invalid_outcome_statuses=diag_invalid_outcome_status,
        qualifying_known_with_history=diag_qual_kwh,
        qualifying_known_zero_history=diag_qual_kzh,
        qualifying_unknown_external=diag_qual_unk,
        qualifying_invalid_cohort=diag_qual_invalid_cohort,
        matchups_with_historical_replay_forecasts=diag_has_replay,
        matchups_with_stored_excluded_forecasts=diag_has_stored_excl,
        matchups_with_cutoff_excluded_forecasts=diag_has_cutoff_excl,
        matchups_with_post_outcome_forecasts=diag_has_post_outcome,
        matchups_with_multiple_forecast_revisions=diag_multi_fc,
        matchups_with_outcome_corrections=diag_outcome_corr,
        matchups_with_reversed_selected_orientation=diag_reversed_orient,
        invalid_or_inconsistent_records_total=diag_invalid_total,
    )

    coverage = CoverageAndExclusionAccounting(
        classification_counts=classification_counts,
        diagnostic_counts=diagnostic_counts,
        method_eligible_observations=primary_summary.method_metrics.observation_count,
        method_excluded_from_evaluated_winners=primary_summary.method_metrics.excluded_from_winner_count,
        cohort_exclusion_breakdown=tuple(
            (c, cohort_excl_counts[c]) for c in COHORT_DISPLAY_ORDER if c is not cfg.primary_cohort
        ),
    )

    _validate_report_reconciliation(
        totals=totals,
        rows=rows,
        evaluations=evaluations,
        classification_counts=classification_counts,
        diagnostic_counts=diagnostic_counts,
        coverage=coverage,
        primary_summary=primary_summary,
        cohort_summary_pairs=cohort_summary_pairs,
        combined_summary=combined_summary,
        db_path=db_path,
    )

    ledger_selected_prov = _build_provenance_summary(all_selected_matchups, evaluated_only=False)

    return ProspectiveEvaluationReport(
        schema_version=schema_version,
        config=cfg,
        policy=cfg.policy,
        cohort_scope=cfg.primary_cohort.value,
        primary_cohort=cfg.primary_cohort,
        generated_at_utc=now_utc.isoformat(),
        coverage=coverage,
        primary_benchmark=primary_summary,
        cohort_summaries=tuple(cohort_summary_pairs),
        combined_summary=combined_summary,
        included_event_ids=primary_summary.included_event_ids,
        included_matchup_ids=primary_summary.included_matchup_ids,
        evaluated_matchup_ids=primary_summary.evaluated_matchup_ids,
        selected_forecast_refs=primary_summary.selected_forecast_refs,
        latest_outcome_refs=primary_summary.latest_outcome_refs,
        selected_provenance=primary_summary.selected_provenance,
        evaluated_provenance=primary_summary.evaluated_provenance,
        ledger_selected_provenance=ledger_selected_prov,
        matchups=tuple(evaluations),
    )


class ProspectiveEvaluationEngine:
    """Read-only service facade for evaluating a configured prospective forecast ledger."""

    def __init__(
        self,
        ledger_or_path: ForecastLedger | Path | str,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._db_path = _resolve_db_path(ledger_or_path)
        self._clock = clock

    @property
    def db_path(self) -> Path:
        return self._db_path

    def evaluate(
        self,
        config: EvaluationConfig | None = None,
        *,
        policy: ForecastSelectionPolicy | None = None,
        primary_cohort: MatchupCohort | None = None,
        include_combined_summary: bool | None = None,
    ) -> ProspectiveEvaluationReport:
        """Generate an immutable read-only evaluation report from one consistent snapshot."""
        if config is not None:
            if any(x is not None for x in (policy, primary_cohort, include_combined_summary)):
                raise EvaluationValidationError(
                    "Pass either an EvaluationConfig or individual keyword overrides, not both"
                )
            cfg = config
        else:
            cfg = EvaluationConfig(
                policy=ForecastSelectionPolicy.FIRST_ELIGIBLE if policy is None else policy,
                primary_cohort=DEFAULT_PRIMARY_COHORT if primary_cohort is None else primary_cohort,
                include_combined_summary=(
                    False if include_combined_summary is None else include_combined_summary
                ),
            )
        return evaluate_prospective_ledger(self._db_path, cfg, clock=self._clock)
