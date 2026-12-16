"""Application-independent, append-only SQLite prospective forecast ledger.

Storage is strictly opt-in and explicitly initialized via ``ForecastLedger.initialize()``:
importing this module or instantiating ``ForecastLedger`` never creates directories or
database files on disk.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import Enum
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import urllib.parse
import uuid

from src.build_dataset import canonical_weight_class
from src.config import ROOT
from src.data_loader import normalize_name
from src.identity import IdentityResolution, ResolutionStatus, UNANNOUNCED_PLACEHOLDERS
from src.method_model import METHODS
from src.model_provenance import (
    ArtifactDigest,
    ModelProvenance,
    ModelProvenanceError,
    ModelProvenanceMismatchError,
    PREDICTION_ARTIFACTS,
    collect_model_provenance,
    compute_artifact_fingerprint,
    detect_app_git_revision,
    get_predictor_provenance,
    validate_artifact_manifest,
    validate_sha256_hex,
    verify_model_provenance,
)

__all__ = [
    "SCHEMA_VERSION",
    "MIN_MIGRATABLE_SCHEMA_VERSION",
    "FORECAST_FORMAT_VERSION",
    "DEFAULT_LEDGER_PATH",
    "PROBABILITY_TOLERANCE",
    "ALLOWED_SCHEDULED_ROUNDS",
    "ALLOWED_RESOLUTION_STATUSES",
    "ALLOWED_OUTCOME_METHODS",
    "COMPETITIVE_OUTCOME_STATUSES",
    "NON_COMPETITIVE_OUTCOME_STATUSES",
    "ALLOWED_METHODS_BY_OUTCOME_STATUS",
    "PREDICTION_ARTIFACTS",
    "EXCLUSION_REASON_LABELS",
    "LedgerError",
    "LedgerNotInitializedError",
    "SchemaVersionError",
    "UnsupportedSchemaVersionError",
    "ForecastValidationError",
    "OutcomeValidationError",
    "MatchupNotFoundError",
    "StaleRevisionConflictError",
    "StaleOutcomeConflictError",
    "ModelProvenanceError",
    "ModelProvenanceMismatchError",
    "LedgerState",
    "FighterCohort",
    "MatchupCohort",
    "EligibilityStatus",
    "CutoffSource",
    "FighterOrientation",
    "OutcomeStatus",
    "SettlementTemporalPolicy",
    "TemporalGuardResult",
    "ArtifactDigest",
    "ModelProvenance",
    "EventRef",
    "FighterEntry",
    "BoutContext",
    "ForecastSubmission",
    "ForecastSubmissionPreview",
    "OutcomeSubmission",
    "EventRecord",
    "MatchupRecord",
    "ForecastRecord",
    "ForecastWriteResult",
    "ForecastBatchWriteResult",
    "ForecastHistoryEntry",
    "ForecastHistoryPage",
    "EventSettlementSummary",
    "SettlementMatchupSummary",
    "SettlementMatchupPage",
    "ReplacementMatchupCandidate",
    "MatchupSettlementDetail",
    "OutcomeHistoryEntry",
    "OutcomeHistoryPage",
    "LedgerStatus",
    "OutcomeRecord",
    "OutcomeWriteResult",
    "ForecastLedger",
    "derive_event_id",
    "derive_matchup_id",
    "compute_eligibility_cutoff",
    "inspect_forecast_submission",
    "evaluate_outcome_temporal_guard",
    "format_exclusion_reasons",
    "compute_artifact_fingerprint",
    "collect_model_provenance",
    "get_predictor_provenance",
    "validate_artifact_manifest",
    "verify_model_provenance",
    "detect_app_git_revision",
]

SCHEMA_VERSION: int = 2
MIN_MIGRATABLE_SCHEMA_VERSION: int = 1
FORECAST_FORMAT_VERSION: str = "1.0"
DEFAULT_LEDGER_PATH: Path = ROOT / "data" / "local" / "forecasts.sqlite3"
PROBABILITY_TOLERANCE: float = 1e-9
ALLOWED_SCHEDULED_ROUNDS: frozenset[int] = frozenset({3, 5})
ALLOWED_RESOLUTION_STATUSES: frozenset[ResolutionStatus] = frozenset({
    ResolutionStatus.EXACT,
    ResolutionStatus.ALIAS,
    ResolutionStatus.INFERRED,
    ResolutionStatus.MANUAL,
    ResolutionStatus.UNKNOWN,
})
ALLOWED_OUTCOME_METHODS: frozenset[str] = frozenset({"KO/TKO", "SUB", "DEC", "DQ", "OTHER"})
_METHOD_KEYS: tuple[str, ...] = tuple(METHODS)
_METHOD_KEY_SET: frozenset[str] = frozenset(_METHOD_KEYS)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BUSY_TIMEOUT_MS = 30000
_MAX_LOCK_RETRIES = 12
_UNSET: Any = object()

EXCLUSION_REASON_LABELS: Mapping[str, str] = {
    "historical_replay": "Explicitly marked as a historical replay",
    "historical_data_reaches_or_exceeds_event_date": (
        "Historical fight dataset already reaches or exceeds the scheduled event date"
    ),
    "predictor_as_of_after_event_date": "Predictor as-of date is after the scheduled event date",
    "historical_data_after_recording_date": "Historical fight dataset date is after the recording date",
    "model_trained_before_historical_data_cutoff": (
        "Model training timestamp precedes the historical data cutoff date"
    ),
    "model_trained_after_recording": "Model training timestamp is after the recording timestamp",
    "model_trained_at_or_after_cutoff": "Model training timestamp is at or after the eligibility cutoff",
    "recorded_at_or_after_cutoff": "Recorded at or after the pre-event eligibility cutoff",
}


def format_exclusion_reasons(reasons: Sequence[str] | str | None) -> str:
    """Format canonical exclusion reason codes into human-readable explanations."""
    if not reasons:
        return ""
    if isinstance(reasons, str):
        tokens = [part.strip() for part in reasons.split(";") if part.strip()]
    else:
        tokens = [str(part).strip() for part in reasons if str(part).strip()]
    if not tokens:
        return ""
    return "; ".join(EXCLUSION_REASON_LABELS.get(tok, tok) for tok in tokens)


# ------------------------------------------------------------------ exceptions
class LedgerError(Exception):
    """Base error for forecast ledger operations."""


class LedgerNotInitializedError(LedgerError):
    """Raised when attempting to access a ledger database that has not been initialized."""


class SchemaVersionError(LedgerError):
    """Raised when database schema metadata is missing, inconsistent, or requires migration."""


class UnsupportedSchemaVersionError(SchemaVersionError):
    """Raised when an existing ledger database has a newer schema version than supported."""


class ForecastValidationError(LedgerError):
    """Raised when a forecast submission fails validation rules."""


class OutcomeValidationError(LedgerError):
    """Raised when an outcome submission fails validation rules."""


class MatchupNotFoundError(LedgerError):
    """Raised when an operation references a matchup_id that does not exist in the ledger."""


class StaleRevisionConflictError(LedgerError):
    """Raised when a matchup's head revision changed materially between preview and commit."""

    def __init__(
        self,
        message: str,
        *,
        matchup_id: str,
        expected_head_forecast_id: str | None,
        actual_head_forecast_id: str | None,
        actual_revision_number: int | None = None,
    ) -> None:
        super().__init__(message)
        self.matchup_id = matchup_id
        self.expected_head_forecast_id = expected_head_forecast_id
        self.actual_head_forecast_id = actual_head_forecast_id
        self.actual_revision_number = actual_revision_number


class StaleOutcomeConflictError(LedgerError):
    """Raised when a matchup's or linked replacement matchup's outcome/forecast head changed between preview and commit."""

    def __init__(
        self,
        message: str,
        *,
        matchup_id: str,
        conflict_kind: str,
        expected_head_outcome_id: str | None = None,
        actual_head_outcome_id: str | None = None,
        actual_outcome_revision: int | None = None,
        expected_head_forecast_id: str | None = None,
        actual_head_forecast_id: str | None = None,
        actual_forecast_revision: int | None = None,
        replacement_matchup_id: str | None = None,
        expected_replacement_head_outcome_id: str | None = None,
        actual_replacement_head_outcome_id: str | None = None,
        actual_replacement_outcome_revision: int | None = None,
        expected_replacement_head_forecast_id: str | None = None,
        actual_replacement_head_forecast_id: str | None = None,
        actual_replacement_forecast_revision: int | None = None,
    ) -> None:
        super().__init__(message)
        self.matchup_id = matchup_id
        self.conflict_kind = conflict_kind
        self.expected_head_outcome_id = expected_head_outcome_id
        self.actual_head_outcome_id = actual_head_outcome_id
        self.actual_outcome_revision = actual_outcome_revision
        self.expected_head_forecast_id = expected_head_forecast_id
        self.actual_head_forecast_id = actual_head_forecast_id
        self.actual_forecast_revision = actual_forecast_revision
        self.replacement_matchup_id = replacement_matchup_id
        self.expected_replacement_head_outcome_id = expected_replacement_head_outcome_id
        self.actual_replacement_head_outcome_id = actual_replacement_head_outcome_id
        self.actual_replacement_outcome_revision = actual_replacement_outcome_revision
        self.expected_replacement_head_forecast_id = expected_replacement_head_forecast_id
        self.actual_replacement_head_forecast_id = actual_replacement_head_forecast_id
        self.actual_replacement_forecast_revision = actual_replacement_forecast_revision


# ------------------------------------------------------------------ enums
class LedgerState(str, Enum):
    UNINITIALIZED = "uninitialized"
    NEEDS_MIGRATION = "needs_migration"
    READY = "ready"
    UNSUPPORTED_VERSION = "unsupported_version"
    INVALID_SCHEMA = "invalid_schema"
    INACCESSIBLE = "inaccessible"


class FighterCohort(str, Enum):
    KNOWN_WITH_HISTORY = "known_with_history"
    KNOWN_ZERO_HISTORY = "known_zero_history"
    UNKNOWN_EXTERNAL = "unknown_external"


class MatchupCohort(str, Enum):
    KNOWN_WITH_HISTORY = "known_with_history"
    KNOWN_ZERO_HISTORY = "known_zero_history"
    UNKNOWN_EXTERNAL = "unknown_external"


class EligibilityStatus(str, Enum):
    PROSPECTIVE_ELIGIBLE = "prospective_eligible"
    EXCLUDED = "excluded"


class CutoffSource(str, Enum):
    EVENT_START_UTC = "event_start_utc"
    SCHEDULED_DATE_PREV_DAY_00_UTC = "scheduled_date_prev_day_00_utc"


class FighterOrientation(str, Enum):
    CANONICAL = "canonical"
    REVERSED = "reversed"


class OutcomeStatus(str, Enum):
    WIN = "win"
    DRAW = "draw"
    NO_CONTEST = "no_contest"
    CANCELLED = "cancelled"
    OPPONENT_REPLACED = "opponent_replaced"


class SettlementTemporalPolicy(str, Enum):
    EXPLICIT_EVENT_START_UTC = "explicit_event_start_utc"
    DATE_ONLY_UTC_ELAPSED = "date_only_utc_elapsed"
    CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME = "conservative_fallback_ambiguous_time"
    PRE_EVENT_NON_COMPETITIVE = "pre_event_non_competitive"


COMPETITIVE_OUTCOME_STATUSES: frozenset[OutcomeStatus] = frozenset({
    OutcomeStatus.WIN,
    OutcomeStatus.DRAW,
    OutcomeStatus.NO_CONTEST,
})
NON_COMPETITIVE_OUTCOME_STATUSES: frozenset[OutcomeStatus] = frozenset({
    OutcomeStatus.CANCELLED,
    OutcomeStatus.OPPONENT_REPLACED,
})
ALLOWED_METHODS_BY_OUTCOME_STATUS: Mapping[OutcomeStatus, frozenset[str]] = {
    OutcomeStatus.WIN: ALLOWED_OUTCOME_METHODS,
    OutcomeStatus.DRAW: frozenset({"DEC", "OTHER"}),
    OutcomeStatus.NO_CONTEST: frozenset({"OTHER"}),
    OutcomeStatus.CANCELLED: frozenset(),
    OutcomeStatus.OPPONENT_REPLACED: frozenset(),
}


# ------------------------------------------------------------------ input & output records
@dataclass(frozen=True)
class EventRef:
    """Event metadata describing the scheduled event for a forecast."""

    event_name: str
    scheduled_date: date | str
    event_start_utc: datetime | str | None = None
    event_source_ref: str | None = None
    event_id: str | None = None


@dataclass(frozen=True)
class FighterEntry:
    """Resolved fighter identity and prior-history summary for one corner of a bout."""

    fighter_id: str
    display_name: str
    resolution_status: ResolutionStatus | str
    prior_fights: int
    resolution_reason: str | None = None

    @classmethod
    def from_identity_resolution(
        cls,
        resolution: IdentityResolution,
        *,
        prior_fights: int | None = None,
        display_name: str | None = None,
    ) -> FighterEntry:
        """Build a validated ``FighterEntry`` from ``src.identity.IdentityResolution``."""
        if not isinstance(resolution, IdentityResolution):
            raise ForecastValidationError("Expected an IdentityResolution instance")
        if resolution.is_unannounced_placeholder:
            raise ForecastValidationError(
                f"Cannot record forecast for unannounced opponent placeholder: {resolution.input_name!r}"
            )
        if resolution.status is ResolutionStatus.AMBIGUOUS:
            raise ForecastValidationError(
                f"Cannot record forecast for ambiguous fighter identity: {resolution.input_name!r} "
                f"({resolution.reason})"
            )
        if resolution.status is ResolutionStatus.INVALID:
            raise ForecastValidationError(
                f"Cannot record forecast for invalid fighter identity: {resolution.input_name!r} "
                f"({resolution.reason})"
            )
        if resolution.status not in ALLOWED_RESOLUTION_STATUSES:
            raise ForecastValidationError(f"Unsupported resolution status: {resolution.status!r}")

        fid = resolution.prediction_fighter_id
        if not fid:
            raise ForecastValidationError(
                f"Resolution for {resolution.input_name!r} did not yield a fighter_id"
            )

        cand = resolution.resolved_candidate
        if resolution.status is ResolutionStatus.UNKNOWN:
            resolved_prior = 0 if prior_fights is None else prior_fights
            resolved_display = display_name or _collapse_spaces(resolution.input_name)
        else:
            if cand is not None:
                if prior_fights is not None and _validate_non_negative_int(prior_fights, "prior_fights") != cand.n_fights:
                    raise ForecastValidationError(
                        f"prior_fights ({prior_fights}) disagrees with resolved candidate history "
                        f"({cand.n_fights}) for {fid!r}"
                    )
                resolved_prior = cand.n_fights
                resolved_display = display_name or cand.display_name or cand.name or _collapse_spaces(resolution.input_name)
            else:
                if prior_fights is None:
                    raise ForecastValidationError(
                        f"prior_fights is required when resolved candidate metadata is absent for {fid!r}"
                    )
                resolved_prior = prior_fights
                resolved_display = display_name or _collapse_spaces(resolution.input_name)

        return cls(
            fighter_id=fid,
            display_name=resolved_display,
            resolution_status=resolution.status,
            prior_fights=resolved_prior,
            resolution_reason=resolution.reason or None,
        )


@dataclass(frozen=True)
class BoutContext:
    """Scheduled bout context."""

    weight_class: str
    scheduled_rounds: int
    is_title: bool


@dataclass(frozen=True)
class ForecastSubmission:
    """Validated input contract for recording one forecast revision."""

    event: EventRef
    fighter_a: FighterEntry
    fighter_b: FighterEntry
    context: BoutContext
    prob_a: float
    prob_b: float
    provenance: ModelProvenance
    method_overall: Mapping[str, float] | None = None
    joint_a: Mapping[str, float] | None = None
    joint_b: Mapping[str, float] | None = None
    given_a_wins: Mapping[str, float] | None = None
    given_b_wins: Mapping[str, float] | None = None
    round_distance_prob: float | None = None
    round_probs: Sequence[float] | None = None
    is_historical_replay: bool = False

    @classmethod
    def from_prediction(
        cls,
        *,
        event: EventRef,
        fighter_a: FighterEntry | IdentityResolution,
        fighter_b: FighterEntry | IdentityResolution,
        context: BoutContext,
        prediction: Mapping[str, Any],
        provenance: ModelProvenance,
        is_historical_replay: bool = False,
    ) -> ForecastSubmission:
        """Build a ``ForecastSubmission`` directly from ``Predictor.predict_ids`` or ``predict_fight`` output.

        Optional method and round distributions are preserved faithfully when present
        and kept as ``None`` when absent—unavailable outputs are never fabricated.
        """
        if not isinstance(prediction, Mapping):
            raise ForecastValidationError("prediction must be a mapping")
        if not isinstance(context, BoutContext):
            raise ForecastValidationError("context must be a BoutContext instance")
        if not isinstance(provenance, ModelProvenance):
            raise ForecastValidationError("provenance must be a ModelProvenance instance")
        if "prob_a" not in prediction or "prob_b" not in prediction:
            raise ForecastValidationError("prediction must contain 'prob_a' and 'prob_b'")

        pred_as_of = prediction.get("as_of")
        if pred_as_of is not None and str(pred_as_of) != provenance.predictor_as_of_date:
            raise ForecastValidationError(
                f"prediction as_of ({pred_as_of!r}) disagrees with provenance predictor_as_of_date "
                f"({provenance.predictor_as_of_date!r})"
            )
        pred_model_type = prediction.get("model_type")
        if pred_model_type is not None and str(pred_model_type) != provenance.model_type:
            raise ForecastValidationError(
                f"prediction model_type ({pred_model_type!r}) disagrees with provenance model_type "
                f"({provenance.model_type!r})"
            )

        pred_a_prior = prediction.get("a_prior_fights")
        pred_b_prior = prediction.get("b_prior_fights")
        if pred_a_prior is None and isinstance(prediction.get("fighter_a"), Mapping):
            pred_a_prior = prediction["fighter_a"].get("n_fights")
        if pred_b_prior is None and isinstance(prediction.get("fighter_b"), Mapping):
            pred_b_prior = prediction["fighter_b"].get("n_fights")

        entry_a = (
            FighterEntry.from_identity_resolution(fighter_a, prior_fights=pred_a_prior)
            if isinstance(fighter_a, IdentityResolution)
            else fighter_a
        )
        entry_b = (
            FighterEntry.from_identity_resolution(fighter_b, prior_fights=pred_b_prior)
            if isinstance(fighter_b, IdentityResolution)
            else fighter_b
        )

        if not isinstance(entry_a, FighterEntry) or not isinstance(entry_b, FighterEntry):
            raise ForecastValidationError("fighter_a and fighter_b must be FighterEntry or IdentityResolution")

        if pred_a_prior is not None and _validate_non_negative_int(pred_a_prior, "a_prior_fights") != entry_a.prior_fights:
            raise ForecastValidationError(
                f"prediction a_prior_fights ({pred_a_prior}) disagrees with fighter_a.prior_fights ({entry_a.prior_fights})"
            )
        if pred_b_prior is not None and _validate_non_negative_int(pred_b_prior, "b_prior_fights") != entry_b.prior_fights:
            raise ForecastValidationError(
                f"prediction b_prior_fights ({pred_b_prior}) disagrees with fighter_b.prior_fights ({entry_b.prior_fights})"
            )

        if isinstance(prediction.get("fighter_a"), Mapping) and prediction["fighter_a"].get("fighter_id") is not None:
            if str(prediction["fighter_a"]["fighter_id"]) != entry_a.fighter_id:
                raise ForecastValidationError(
                    "prediction fighter_a.fighter_id disagrees with fighter_a.fighter_id"
                )
        if isinstance(prediction.get("fighter_b"), Mapping) and prediction["fighter_b"].get("fighter_id") is not None:
            if str(prediction["fighter_b"]["fighter_id"]) != entry_b.fighter_id:
                raise ForecastValidationError(
                    "prediction fighter_b.fighter_id disagrees with fighter_b.fighter_id"
                )

        method_overall: Mapping[str, float] | None = None
        joint_a: Mapping[str, float] | None = None
        joint_b: Mapping[str, float] | None = None
        given_a: Mapping[str, float] | None = None
        given_b: Mapping[str, float] | None = None
        round_distance: float | None = None
        round_probs: Sequence[float] | None = None

        method_block = prediction.get("method")
        if method_block is not None:
            if not isinstance(method_block, Mapping):
                raise ForecastValidationError("prediction['method'] must be a mapping or None")
            m_ctx = method_block.get("context")
            if m_ctx is not None:
                if not isinstance(m_ctx, Mapping):
                    raise ForecastValidationError("prediction['method']['context'] must be a mapping")
                if "scheduled_rounds" in m_ctx:
                    mr = m_ctx["scheduled_rounds"]
                    if _is_bool_like(mr) or not isinstance(mr, numbers.Integral) or int(mr) != context.scheduled_rounds:
                        raise ForecastValidationError(
                            f"method context scheduled_rounds ({mr!r}) disagrees with "
                            f"bout context ({context.scheduled_rounds!r})"
                        )
                if "is_title" in m_ctx:
                    mt = m_ctx["is_title"]
                    if not isinstance(mt, bool) or mt != context.is_title:
                        raise ForecastValidationError(
                            f"method context is_title ({mt!r}) disagrees with "
                            f"bout context ({context.is_title!r})"
                        )
                if "weight_class" in m_ctx:
                    m_wc = _collapse_spaces(str(m_ctx["weight_class"]))
                    c_wc = _collapse_spaces(str(context.weight_class))
                    if m_wc and c_wc and m_wc.casefold() != c_wc.casefold():
                        raise ForecastValidationError(
                            f"method context weight_class ({m_wc!r}) disagrees with bout context ({c_wc!r})"
                        )

            method_overall = method_block.get("overall")
            joint_a = method_block.get("A")
            joint_b = method_block.get("B")
            given_a = method_block.get("given_A_wins")
            given_b = method_block.get("given_B_wins")

            rounds_block = method_block.get("rounds")
            if rounds_block is not None:
                if not isinstance(rounds_block, Mapping):
                    raise ForecastValidationError("prediction['method']['rounds'] must be a mapping or None")
                if "distance" not in rounds_block or "by_round" not in rounds_block:
                    raise ForecastValidationError("rounds mapping must contain 'distance' and 'by_round'")
                round_distance = rounds_block["distance"]
                round_probs = rounds_block["by_round"]

        return cls(
            event=event,
            fighter_a=entry_a,
            fighter_b=entry_b,
            context=context,
            prob_a=prediction["prob_a"],
            prob_b=prediction["prob_b"],
            provenance=provenance,
            method_overall=method_overall,
            joint_a=joint_a,
            joint_b=joint_b,
            given_a_wins=given_a,
            given_b_wins=given_b,
            round_distance_prob=round_distance,
            round_probs=round_probs,
            is_historical_replay=is_historical_replay,
        )


@dataclass(frozen=True)
class OutcomeSubmission:
    """Validated input contract for appending an outcome (or outcome correction) for a matchup."""

    matchup_id: str
    outcome_status: OutcomeStatus | str
    source_ref: str
    winner_fighter_id: str | None = None
    outcome_method: str | None = None
    end_round: int | None = None
    replacement_matchup_id: str | None = None
    correction_reason: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class EventRecord:
    event_id: str
    event_name: str
    scheduled_date: str
    event_start_utc: str | None
    event_source_ref: str | None
    created_at_utc: str


@dataclass(frozen=True)
class MatchupRecord:
    matchup_id: str
    event_id: str
    canonical_fighter_1_id: str
    canonical_fighter_2_id: str
    created_at_utc: str


@dataclass(frozen=True)
class ForecastRecord:
    forecast_id: str
    forecast_format_version: str
    recorded_at_utc: str

    event_id: str
    event_name: str
    scheduled_date: str
    event_start_utc: str | None
    event_source_ref: str | None

    matchup_id: str
    fighter_a_id: str
    fighter_b_id: str
    fighter_a_name: str
    fighter_b_name: str
    original_orientation: FighterOrientation

    fighter_a_resolution_status: ResolutionStatus
    fighter_b_resolution_status: ResolutionStatus
    fighter_a_resolution_reason: str | None
    fighter_b_resolution_reason: str | None
    fighter_a_prior_fights: int
    fighter_b_prior_fights: int
    fighter_a_history_cohort: FighterCohort
    fighter_b_history_cohort: FighterCohort
    matchup_cohort: MatchupCohort

    weight_class: str
    canonical_weight_class: str
    scheduled_rounds: int
    is_title: bool

    prob_a: float
    prob_b: float

    method_overall: dict[str, float] | None
    joint_a: dict[str, float] | None
    joint_b: dict[str, float] | None
    given_a_wins: dict[str, float] | None
    given_b_wins: dict[str, float] | None
    round_distance_prob: float | None
    round_probs: tuple[float, ...] | None

    data_source_commit: str
    latest_historical_fight_date: str
    predictor_as_of_date: str
    model_trained_at_utc: str | None
    model_artifact_fingerprint: str
    model_artifact_manifest: tuple[ArtifactDigest, ...]
    model_type: str
    model_version: str
    app_git_revision: str | None

    eligibility_status: EligibilityStatus
    exclusion_reason: str | None
    eligibility_cutoff_utc: str
    eligibility_cutoff_source: CutoffSource
    is_historical_replay: bool

    revision_number: int
    supersedes_forecast_id: str | None
    dedup_fingerprint: str

    @property
    def canonical_pair(self) -> tuple[str, str]:
        return (self.fighter_a_id, self.fighter_b_id) if self.fighter_a_id < self.fighter_b_id else (self.fighter_b_id, self.fighter_a_id)

    @property
    def is_prospective_eligible(self) -> bool:
        return self.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    @property
    def exclusion_reasons(self) -> tuple[str, ...]:
        if not self.exclusion_reason:
            return ()
        return tuple(part for part in self.exclusion_reason.split(";") if part)

    def probability_for(self, fighter_id: str) -> float:
        """Return win probability for ``fighter_id``, independent of A/B display orientation."""
        if fighter_id == self.fighter_a_id:
            return self.prob_a
        if fighter_id == self.fighter_b_id:
            return self.prob_b
        raise KeyError(f"Fighter {fighter_id!r} is not in forecast {self.forecast_id!r}")


@dataclass(frozen=True)
class ForecastWriteResult:
    record: ForecastRecord
    created: bool
    deduplicated: bool


@dataclass(frozen=True)
class ForecastBatchWriteResult:
    """Structured per-forecast result returned by ``ForecastLedger.record_forecasts_batch``."""

    results: tuple[ForecastWriteResult, ...]
    recorded_at_utc: str | None

    @property
    def total_count(self) -> int:
        return len(self.results)

    @property
    def created_count(self) -> int:
        return sum(1 for item in self.results if item.created)

    @property
    def new_forecast_count(self) -> int:
        return sum(1 for item in self.results if item.created and item.record.revision_number == 1)

    @property
    def revision_count(self) -> int:
        return sum(1 for item in self.results if item.created and item.record.revision_number > 1)

    @property
    def deduplicated_count(self) -> int:
        return sum(1 for item in self.results if item.deduplicated)

    @property
    def prospective_eligible_count(self) -> int:
        return sum(
            1 for item in self.results
            if item.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
        )

    @property
    def excluded_count(self) -> int:
        return sum(
            1 for item in self.results
            if item.record.eligibility_status is EligibilityStatus.EXCLUDED
        )

    @property
    def unknown_external_count(self) -> int:
        return sum(
            1 for item in self.results
            if item.record.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL
        )


@dataclass(frozen=True)
class ForecastSubmissionPreview:
    """Non-authoritative preview evaluation of a validated ``ForecastSubmission``."""

    event_id: str
    event_name: str
    scheduled_date: str
    event_start_utc: str | None
    event_source_ref: str | None
    matchup_id: str
    fighter_a_id: str
    fighter_b_id: str
    fighter_a_name: str
    fighter_b_name: str
    original_orientation: FighterOrientation
    fighter_a_resolution_status: ResolutionStatus
    fighter_b_resolution_status: ResolutionStatus
    fighter_a_prior_fights: int
    fighter_b_prior_fights: int
    fighter_a_history_cohort: FighterCohort
    fighter_b_history_cohort: FighterCohort
    matchup_cohort: MatchupCohort
    weight_class: str
    canonical_weight_class: str
    scheduled_rounds: int
    is_title: bool
    prob_a: float
    prob_b: float
    method_overall: dict[str, float] | None
    round_distance_prob: float | None
    round_probs: tuple[float, ...] | None
    model_artifact_fingerprint: str
    model_type: str
    model_version: str
    data_source_commit: str
    latest_historical_fight_date: str
    predictor_as_of_date: str
    eligibility_cutoff_utc: str
    eligibility_cutoff_source: CutoffSource
    expected_eligibility_status: EligibilityStatus
    expected_exclusion_reasons: tuple[str, ...]
    expected_is_historical_replay: bool
    preview_evaluated_at_utc: str
    dedup_fingerprint: str


@dataclass(frozen=True)
class ForecastHistoryEntry:
    """One historical forecast revision annotated with its current-head status."""

    record: ForecastRecord
    is_current_revision: bool
    latest_revision_number: int


@dataclass(frozen=True)
class ForecastHistoryPage:
    """Bounded, deterministically ordered page of forecast history entries."""

    entries: tuple[ForecastHistoryEntry, ...]
    total_count: int
    total_ledger_forecasts: int
    limit: int
    offset: int


@dataclass(frozen=True)
class LedgerStatus:
    """Read-only health and schema status for a local ledger path."""

    state: LedgerState
    db_path: Path
    schema_version: int | None
    target_schema_version: int
    message: str
    writable: bool = True

    @property
    def is_ready(self) -> bool:
        return self.state is LedgerState.READY and self.writable

    @property
    def can_initialize(self) -> bool:
        return self.state is LedgerState.UNINITIALIZED

    @property
    def can_migrate(self) -> bool:
        return self.state is LedgerState.NEEDS_MIGRATION


@dataclass(frozen=True)
class OutcomeRecord:
    outcome_id: str
    matchup_id: str
    recorded_at_utc: str
    outcome_status: OutcomeStatus
    winner_fighter_id: str | None
    outcome_method: str | None
    end_round: int | None
    replacement_matchup_id: str | None
    source_ref: str
    correction_reason: str | None
    notes: str | None
    revision_number: int
    supersedes_outcome_id: str | None
    dedup_fingerprint: str

    def winner_side_for(self, forecast: ForecastRecord) -> str | None:
        """Map ``winner_fighter_id`` to ``'A'`` or ``'B'`` for a forecast's orientation."""
        if forecast.matchup_id != self.matchup_id:
            raise OutcomeValidationError(
                f"Outcome matchup_id ({self.matchup_id!r}) does not match forecast matchup_id ({forecast.matchup_id!r})"
            )
        if self.outcome_status is not OutcomeStatus.WIN or self.winner_fighter_id is None:
            return None
        if self.winner_fighter_id == forecast.fighter_a_id:
            return "A"
        if self.winner_fighter_id == forecast.fighter_b_id:
            return "B"
        raise OutcomeValidationError(
            f"Winner {self.winner_fighter_id!r} does not belong to forecast fighters "
            f"({forecast.fighter_a_id!r}, {forecast.fighter_b_id!r})"
        )


@dataclass(frozen=True)
class OutcomeWriteResult:
    record: OutcomeRecord
    created: bool
    deduplicated: bool


@dataclass(frozen=True)
class TemporalGuardResult:
    """Result of evaluating whether an outcome status may be settled at a given UTC timestamp."""

    allowed: bool
    policy: SettlementTemporalPolicy
    evaluated_at_utc: str
    earliest_allowed_utc: str | None
    reason: str


@dataclass(frozen=True)
class EventSettlementSummary:
    """Recorded event annotated with matchup settlement counts."""

    event: EventRecord
    total_matchups: int
    pending_count: int
    settled_count: int
    completed_count: int
    cancelled_count: int
    replaced_count: int


@dataclass(frozen=True)
class SettlementMatchupSummary:
    """One recorded matchup with its latest forecast, revision counts, and latest outcome."""

    event: EventRecord
    matchup: MatchupRecord
    latest_forecast: ForecastRecord
    forecast_revision_count: int
    has_mixed_orientation: bool
    latest_outcome: OutcomeRecord | None
    outcome_revision_count: int


@dataclass(frozen=True)
class SettlementMatchupPage:
    """Bounded, deterministically ordered page of matchups for an event."""

    entries: tuple[SettlementMatchupSummary, ...]
    total_count: int
    total_event_matchups: int
    pending_count: int
    settled_count: int
    completed_count: int
    cancelled_count: int
    replaced_count: int
    limit: int
    offset: int


@dataclass(frozen=True)
class ReplacementMatchupCandidate:
    """Valid same-event replacement matchup sharing exactly one canonical fighter."""

    matchup: MatchupRecord
    fighter_a_id: str
    fighter_a_name: str
    fighter_b_id: str
    fighter_b_name: str
    shared_fighter_id: str
    shared_fighter_name: str
    new_opponent_id: str
    new_opponent_name: str
    latest_outcome_status: OutcomeStatus | None
    latest_forecast_id: str | None = None
    latest_forecast_revision: int | None = None
    latest_outcome_id: str | None = None
    latest_outcome_revision: int | None = None


@dataclass(frozen=True)
class MatchupSettlementDetail:
    """Consistent read snapshot of one matchup for outcome settlement and audit inspection."""

    event: EventRecord
    matchup: MatchupRecord
    latest_forecast: ForecastRecord
    forecast_revision_count: int
    has_mixed_orientation: bool
    has_context_changes: bool
    forecast_event_starts: tuple[str | None, ...]
    latest_outcome: OutcomeRecord | None
    outcome_revision_count: int
    replacement_candidates: tuple[ReplacementMatchupCandidate, ...]
    current_replacement_summary: str | None


@dataclass(frozen=True)
class OutcomeHistoryEntry:
    """One outcome revision annotated with its current-head status and replacement summary."""

    record: OutcomeRecord
    is_current_revision: bool
    latest_revision_number: int
    replacement_summary: str | None = None


@dataclass(frozen=True)
class OutcomeHistoryPage:
    """Bounded, deterministically ordered (newest-revision-first) page of outcome revisions."""

    entries: tuple[OutcomeHistoryEntry, ...]
    total_count: int
    limit: int
    offset: int


# ------------------------------------------------------------------ helpers & validation
def _collapse_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_canonical(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _float_exact_token(value: float) -> str:
    """Lossless IEEE-754 binary64 token (normalizing -0.0 to 0.0, never rounded)."""
    val = 0.0 if value == 0.0 else float(value)
    return val.hex()


def _require_clean_str(value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError) -> str:
    if not isinstance(value, str):
        raise exc_cls(f"{field_name} must be a non-empty string, got {type(value).__name__}")
    cleaned = _collapse_spaces(value)
    if not cleaned:
        raise exc_cls(f"{field_name} must be a non-empty string")
    return cleaned


def _optional_clean_str(
    value: Any,
    field_name: str,
    *,
    exc_cls: type[LedgerError] = ForecastValidationError,
    reject_empty_str: bool = False,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise exc_cls(f"{field_name} must be a string or None, got {type(value).__name__}")
    cleaned = _collapse_spaces(value)
    if not cleaned:
        if reject_empty_str:
            raise exc_cls(f"{field_name} cannot be empty or whitespace; pass None if unavailable")
        return None
    return cleaned


def _validate_fighter_id(value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError) -> str:
    if not isinstance(value, str):
        raise exc_cls(f"{field_name} must be a non-empty string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped or stripped != value or any(ch.isspace() for ch in stripped):
        raise exc_cls(f"{field_name} must be a clean non-empty identifier without whitespace: {value!r}")
    return stripped


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_")


def _validate_non_negative_int(
    value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError
) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise exc_cls(f"{field_name} must be an integer (not bool), got {value!r}")
    iv = int(value)
    if iv < 0:
        raise exc_cls(f"{field_name} must be >= 0, got {iv}")
    return iv


def _validate_bool(value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError) -> bool:
    if not isinstance(value, bool):
        raise exc_cls(f"{field_name} must be a bool, got {value!r}")
    return value


def _validate_iso_date(
    value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError
) -> date:
    if isinstance(value, datetime):
        raise exc_cls(f"{field_name} must be a calendar date (YYYY-MM-DD), not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not _DATE_RE.match(value.strip()):
        raise exc_cls(f"{field_name} must be a valid YYYY-MM-DD date, got {value!r}")
    text = value.strip()
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise exc_cls(f"Invalid calendar date for {field_name}: {value!r}") from exc


def _validate_aware_utc_datetime(
    value: Any, field_name: str, *, exc_cls: type[LedgerError] = ForecastValidationError
) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise exc_cls(f"{field_name} must be a valid timezone-aware ISO-8601 timestamp")
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise exc_cls(f"Invalid ISO-8601 timestamp for {field_name}: {value!r}") from exc
    else:
        raise exc_cls(f"{field_name} must be a timezone-aware datetime or ISO-8601 string, got {type(value).__name__}")

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise exc_cls(f"{field_name} must be timezone-aware (naive timestamps are rejected): {value!r}")
    return dt.astimezone(timezone.utc)


def _validate_probability(value: Any, field_name: str) -> float:
    if _is_bool_like(value):
        raise ForecastValidationError(f"{field_name} must be a finite float in [0, 1], not bool ({value!r})")
    if isinstance(value, (str, bytes)) or value is None:
        raise ForecastValidationError(f"{field_name} must be a finite numeric probability, got {value!r}")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ForecastValidationError(f"{field_name} must be a finite numeric probability, got {value!r}") from exc
    if not math.isfinite(f):
        raise ForecastValidationError(f"{field_name} must be finite (no NaN/Inf), got {value!r}")
    if f < 0.0 or f > 1.0:
        raise ForecastValidationError(f"{field_name} must be in [0.0, 1.0], got {f}")
    return 0.0 if f == 0.0 else f


def _validate_method_distribution(
    raw: Mapping[str, Any],
    field_name: str,
    *,
    expected_sum: float | None = 1.0,
) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ForecastValidationError(f"{field_name} must be a mapping with keys {_METHOD_KEYS}")
    keys = set(raw.keys())
    if keys != _METHOD_KEY_SET:
        raise ForecastValidationError(
            f"{field_name} must have exact method keys {sorted(_METHOD_KEY_SET)}, got {sorted(map(str, keys))}"
        )
    out = {m: _validate_probability(raw[m], f"{field_name}[{m!r}]") for m in _METHOD_KEYS}
    if expected_sum is not None:
        total = sum(out.values())
        if abs(total - expected_sum) > PROBABILITY_TOLERANCE:
            raise ForecastValidationError(
                f"{field_name} must sum to {expected_sum} (±{PROBABILITY_TOLERANCE:g}), got {total!r}"
            )
    return out


# ------------------------------------------------------------------ identity & eligibility functions
def derive_event_id(
    scheduled_date: date | str,
    event_name: str,
    event_source_ref: str | None = None,
) -> str:
    """Derive a stable canonical event identity from event source/name and scheduled date."""
    sched_iso = _validate_iso_date(scheduled_date, "scheduled_date").isoformat()
    clean_name = _require_clean_str(event_name, "event_name")
    clean_ref = _optional_clean_str(event_source_ref, "event_source_ref", reject_empty_str=True)
    if clean_ref is not None:
        norm_ref = clean_ref.rstrip("/").casefold()
        digest = _sha256_canonical(["event:v1", sched_iso, "source", norm_ref])
    else:
        digest = _sha256_canonical(["event:v1", sched_iso, "name", clean_name.casefold()])
    return f"ev_{digest[:32]}"


def derive_matchup_id(event_id: str, fighter_a_id: str, fighter_b_id: str) -> str:
    """Derive an orientation-independent, card-order-independent matchup identity."""
    ev_id = _validate_fighter_id(event_id, "event_id")
    fid_a = _validate_fighter_id(fighter_a_id, "fighter_a_id")
    fid_b = _validate_fighter_id(fighter_b_id, "fighter_b_id")
    if fid_a == fid_b:
        raise ForecastValidationError(f"Duplicate fighter identity in matchup: {fid_a!r}")
    c1, c2 = (fid_a, fid_b) if fid_a < fid_b else (fid_b, fid_a)
    digest = _sha256_canonical(["matchup:v1", ev_id, c1, c2])
    return f"mu_{digest[:32]}"


def compute_eligibility_cutoff(
    scheduled_date: date,
    event_start_utc: datetime | None,
) -> tuple[datetime, CutoffSource]:
    """Compute the strict UTC deadline before which a forecast qualifies as prospective."""
    if event_start_utc is not None:
        return event_start_utc.astimezone(timezone.utc), CutoffSource.EVENT_START_UTC
    prev_day = scheduled_date - timedelta(days=1)
    cutoff = datetime(prev_day.year, prev_day.month, prev_day.day, 0, 0, 0, tzinfo=timezone.utc)
    return cutoff, CutoffSource.SCHEDULED_DATE_PREV_DAY_00_UTC


def _coerce_resolution_status(value: ResolutionStatus | str, field_name: str) -> ResolutionStatus:
    if isinstance(value, ResolutionStatus):
        status = value
    elif isinstance(value, str):
        try:
            status = ResolutionStatus(value.strip().lower())
        except ValueError as exc:
            raise ForecastValidationError(f"Invalid {field_name}: {value!r}") from exc
    else:
        raise ForecastValidationError(f"Invalid {field_name}: {value!r}")

    if status is ResolutionStatus.AMBIGUOUS:
        raise ForecastValidationError(f"{field_name} cannot be 'ambiguous'; resolve fighter identity before recording")
    if status is ResolutionStatus.INVALID:
        raise ForecastValidationError(f"{field_name} cannot be 'invalid'")
    if status not in ALLOWED_RESOLUTION_STATUSES:
        raise ForecastValidationError(f"Unsupported {field_name}: {status!r}")
    return status


def _validate_fighter_entry(entry: FighterEntry, side: str) -> tuple[str, str, ResolutionStatus, str | None, int, FighterCohort]:
    if not isinstance(entry, FighterEntry):
        raise ForecastValidationError(f"fighter_{side} must be a FighterEntry")
    status = _coerce_resolution_status(entry.resolution_status, f"fighter_{side}.resolution_status")
    fid = _validate_fighter_id(entry.fighter_id, f"fighter_{side}.fighter_id")
    display_name = _require_clean_str(entry.display_name, f"fighter_{side}.display_name")
    reason = _optional_clean_str(entry.resolution_reason, f"fighter_{side}.resolution_reason")
    prior_fights = _validate_non_negative_int(entry.prior_fights, f"fighter_{side}.prior_fights")

    norm_name = normalize_name(display_name)
    if not norm_name or norm_name in UNANNOUNCED_PLACEHOLDERS:
        raise ForecastValidationError(
            f"fighter_{side}.display_name represents an unannounced placeholder or unusable name: {display_name!r}"
        )

    if fid.startswith("amb_"):
        raise ForecastValidationError(
            f"fighter_{side}.fighter_id ({fid!r}) is an unresolved historical ambiguity ID"
        )

    if status is ResolutionStatus.UNKNOWN:
        if not fid.startswith("new_") or len(fid) <= 4:
            raise ForecastValidationError(
                f"Unknown external fighter_{side}.fighter_id must use 'new_<normalized_name>', got {fid!r}"
            )
        suffix_norm = normalize_name(fid[4:])
        if not suffix_norm or suffix_norm in UNANNOUNCED_PLACEHOLDERS:
            raise ForecastValidationError(
                f"Unknown external fighter_{side}.fighter_id refers to an invalid/placeholder name: {fid!r}"
            )
        if prior_fights != 0:
            raise ForecastValidationError(
                f"Unknown external fighter_{side} cannot have prior_fights > 0 (got {prior_fights})"
            )
        cohort = FighterCohort.UNKNOWN_EXTERNAL
    else:
        if fid.startswith("new_"):
            raise ForecastValidationError(
                f"Known fighter_{side} (status={status.value!r}) cannot use unknown-external ID {fid!r}"
            )
        cohort = FighterCohort.KNOWN_ZERO_HISTORY if prior_fights == 0 else FighterCohort.KNOWN_WITH_HISTORY

    return fid, display_name, status, reason, prior_fights, cohort


def _derive_matchup_cohort(cohort_a: FighterCohort, cohort_b: FighterCohort) -> MatchupCohort:
    if cohort_a is FighterCohort.UNKNOWN_EXTERNAL or cohort_b is FighterCohort.UNKNOWN_EXTERNAL:
        return MatchupCohort.UNKNOWN_EXTERNAL
    if cohort_a is FighterCohort.KNOWN_ZERO_HISTORY or cohort_b is FighterCohort.KNOWN_ZERO_HISTORY:
        return MatchupCohort.KNOWN_ZERO_HISTORY
    return MatchupCohort.KNOWN_WITH_HISTORY


@dataclass(frozen=True)
class _ValidatedForecastPayload:
    """Non-temporal validated forecast payload computed outside the SQLite write lock."""

    forecast_format_version: str
    event_id: str
    event_name: str
    scheduled_date: date
    event_start_utc: datetime | None
    event_source_ref: str | None
    matchup_id: str
    canonical_fighter_1_id: str
    canonical_fighter_2_id: str
    fighter_a_id: str
    fighter_b_id: str
    fighter_a_name: str
    fighter_b_name: str
    original_orientation: FighterOrientation
    fighter_a_resolution_status: ResolutionStatus
    fighter_b_resolution_status: ResolutionStatus
    fighter_a_resolution_reason: str | None
    fighter_b_resolution_reason: str | None
    fighter_a_prior_fights: int
    fighter_b_prior_fights: int
    fighter_a_history_cohort: FighterCohort
    fighter_b_history_cohort: FighterCohort
    matchup_cohort: MatchupCohort
    weight_class: str
    canonical_weight_class: str
    scheduled_rounds: int
    is_title: bool
    prob_a: float
    prob_b: float
    method_overall: dict[str, float] | None
    joint_a: dict[str, float] | None
    joint_b: dict[str, float] | None
    given_a_wins: dict[str, float] | None
    given_b_wins: dict[str, float] | None
    round_distance_prob: float | None
    round_probs: tuple[float, ...] | None
    data_source_commit: str
    latest_historical_fight_date: date
    predictor_as_of_date: date
    model_trained_at_utc: datetime | None
    model_artifact_fingerprint: str
    model_artifact_manifest_json: str
    model_type: str
    model_version: str
    app_git_revision: str | None
    eligibility_cutoff_utc: datetime
    eligibility_cutoff_source: CutoffSource
    explicit_historical_replay: bool
    is_historical_replay: bool
    dedup_fingerprint: str


def _validate_provenance_for_forecast(
    prov: ModelProvenance,
) -> tuple[str, date, date, datetime | None, str, tuple[ArtifactDigest, ...], str, str, str, str | None]:
    if not isinstance(prov, ModelProvenance):
        raise ForecastValidationError("provenance must be a ModelProvenance instance")
    try:
        fp = validate_sha256_hex(prov.model_artifact_fingerprint, "model_artifact_fingerprint")
        validated_manifest = validate_artifact_manifest(prov.artifacts)
    except ModelProvenanceError as exc:
        raise ForecastValidationError(str(exc)) from exc

    commit = _require_clean_str(prov.data_source_commit, "provenance.data_source_commit")
    latest_date = _validate_iso_date(prov.latest_historical_fight_date, "provenance.latest_historical_fight_date")
    as_of_date = _validate_iso_date(prov.predictor_as_of_date, "provenance.predictor_as_of_date")
    if as_of_date < latest_date:
        raise ForecastValidationError(
            f"Inconsistent temporal provenance: predictor_as_of_date ({as_of_date.isoformat()}) "
            f"precedes latest_historical_fight_date ({latest_date.isoformat()})"
        )
    trained_dt = (
        _validate_aware_utc_datetime(prov.model_trained_at_utc, "provenance.model_trained_at_utc")
        if prov.model_trained_at_utc is not None
        else None
    )
    model_type = _require_clean_str(prov.model_type, "provenance.model_type")
    model_version = _require_clean_str(prov.model_version, "provenance.model_version")
    app_git = _optional_clean_str(prov.app_git_revision, "provenance.app_git_revision", reject_empty_str=True)
    manifest_json = json.dumps(
        [a.to_dict() for a in validated_manifest],
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        commit,
        latest_date,
        as_of_date,
        trained_dt,
        fp,
        validated_manifest,
        manifest_json,
        model_type,
        model_version,
        app_git,
    )


def _validate_forecast_payload(submission: ForecastSubmission) -> _ValidatedForecastPayload:
    """Validate all non-temporal forecast inputs and compute deterministic dedup_fingerprint."""
    if not isinstance(submission, ForecastSubmission):
        raise ForecastValidationError("submission must be a ForecastSubmission instance")
    if not isinstance(submission.event, EventRef):
        raise ForecastValidationError("submission.event must be an EventRef instance")
    if not isinstance(submission.context, BoutContext):
        raise ForecastValidationError("submission.context must be a BoutContext instance")

    # 1. Event validation
    ev = submission.event
    event_name = _require_clean_str(ev.event_name, "event.event_name")
    scheduled_date = _validate_iso_date(ev.scheduled_date, "event.scheduled_date")
    event_source_ref = _optional_clean_str(ev.event_source_ref, "event.event_source_ref", reject_empty_str=True)
    event_start_utc = (
        _validate_aware_utc_datetime(ev.event_start_utc, "event.event_start_utc")
        if ev.event_start_utc is not None
        else None
    )
    if event_start_utc is not None:
        day_diff = abs((event_start_utc.date() - scheduled_date).days)
        if day_diff > 1:
            raise ForecastValidationError(
                f"event.event_start_utc ({event_start_utc.isoformat()}) is {day_diff} days from "
                f"event.scheduled_date ({scheduled_date.isoformat()}); expected at most 1 calendar day timezone offset"
            )
    if ev.event_id is not None:
        event_id = _validate_fighter_id(ev.event_id, "event.event_id")
    else:
        event_id = derive_event_id(scheduled_date, event_name, event_source_ref)

    # 2. Fighter validation & matchup identity
    fa_id, fa_name, fa_status, fa_reason, fa_prior, fa_cohort = _validate_fighter_entry(submission.fighter_a, "a")
    fb_id, fb_name, fb_status, fb_reason, fb_prior, fb_cohort = _validate_fighter_entry(submission.fighter_b, "b")
    if fa_id == fb_id:
        raise ForecastValidationError(f"Fighter A and Fighter B resolved to the same fighter_id: {fa_id!r}")

    if fa_id < fb_id:
        c1, c2 = fa_id, fb_id
        orientation = FighterOrientation.CANONICAL
    else:
        c1, c2 = fb_id, fa_id
        orientation = FighterOrientation.REVERSED
    matchup_id = derive_matchup_id(event_id, fa_id, fb_id)
    matchup_cohort = _derive_matchup_cohort(fa_cohort, fb_cohort)

    # 3. Context validation
    ctx = submission.context
    weight_class = _require_clean_str(ctx.weight_class, "context.weight_class")
    canon_wc = canonical_weight_class(weight_class)[0]
    if _is_bool_like(ctx.scheduled_rounds) or not isinstance(ctx.scheduled_rounds, numbers.Integral):
        raise ForecastValidationError(
            f"context.scheduled_rounds must be an integer in {sorted(ALLOWED_SCHEDULED_ROUNDS)}, "
            f"got {ctx.scheduled_rounds!r}"
        )
    scheduled_rounds = int(ctx.scheduled_rounds)
    if scheduled_rounds not in ALLOWED_SCHEDULED_ROUNDS:
        raise ForecastValidationError(
            f"context.scheduled_rounds must be one of {sorted(ALLOWED_SCHEDULED_ROUNDS)}, "
            f"got {scheduled_rounds}"
        )
    is_title = _validate_bool(ctx.is_title, "context.is_title")

    # 4. Probability validation (win + optional method/joint/conditional/round distributions)
    prob_a = _validate_probability(submission.prob_a, "prob_a")
    prob_b = _validate_probability(submission.prob_b, "prob_b")
    if abs((prob_a + prob_b) - 1.0) > PROBABILITY_TOLERANCE:
        raise ForecastValidationError(
            f"prob_a + prob_b must equal 1.0 (±{PROBABILITY_TOLERANCE:g}), got {prob_a + prob_b!r}"
        )

    method_overall = (
        _validate_method_distribution(submission.method_overall, "method_overall", expected_sum=1.0)
        if submission.method_overall is not None
        else None
    )

    if (submission.joint_a is None) != (submission.joint_b is None):
        raise ForecastValidationError("joint_a and joint_b must both be provided or both be None")
    joint_a: dict[str, float] | None = None
    joint_b: dict[str, float] | None = None
    if submission.joint_a is not None and submission.joint_b is not None:
        joint_a = _validate_method_distribution(submission.joint_a, "joint_a", expected_sum=None)
        joint_b = _validate_method_distribution(submission.joint_b, "joint_b", expected_sum=None)
        sum_a = sum(joint_a.values())
        sum_b = sum(joint_b.values())
        if abs(sum_a - prob_a) > PROBABILITY_TOLERANCE:
            raise ForecastValidationError(
                f"joint_a marginal sum ({sum_a!r}) disagrees with prob_a ({prob_a!r})"
            )
        if abs(sum_b - prob_b) > PROBABILITY_TOLERANCE:
            raise ForecastValidationError(
                f"joint_b marginal sum ({sum_b!r}) disagrees with prob_b ({prob_b!r})"
            )
        if abs((sum_a + sum_b) - 1.0) > PROBABILITY_TOLERANCE:
            raise ForecastValidationError(
                f"joint_a + joint_b total ({sum_a + sum_b!r}) must equal 1.0 (±{PROBABILITY_TOLERANCE:g})"
            )
        if method_overall is not None:
            for m in _METHOD_KEYS:
                if abs((joint_a[m] + joint_b[m]) - method_overall[m]) > PROBABILITY_TOLERANCE:
                    raise ForecastValidationError(
                        f"Joint probabilities for {m!r} ({joint_a[m] + joint_b[m]!r}) disagree with "
                        f"method_overall[{m!r}] ({method_overall[m]!r})"
                    )

    if (submission.given_a_wins is None) != (submission.given_b_wins is None):
        raise ForecastValidationError("given_a_wins and given_b_wins must both be provided or both be None")
    given_a: dict[str, float] | None = None
    given_b: dict[str, float] | None = None
    if submission.given_a_wins is not None and submission.given_b_wins is not None:
        given_a = _validate_method_distribution(submission.given_a_wins, "given_a_wins", expected_sum=1.0)
        given_b = _validate_method_distribution(submission.given_b_wins, "given_b_wins", expected_sum=1.0)
        if joint_a is not None and joint_b is not None:
            for m in _METHOD_KEYS:
                if abs(prob_a * given_a[m] - joint_a[m]) > PROBABILITY_TOLERANCE:
                    raise ForecastValidationError(
                        f"prob_a * given_a_wins[{m!r}] ({prob_a * given_a[m]!r}) disagrees with joint_a[{m!r}] ({joint_a[m]!r})"
                    )
                if abs(prob_b * given_b[m] - joint_b[m]) > PROBABILITY_TOLERANCE:
                    raise ForecastValidationError(
                        f"prob_b * given_b_wins[{m!r}] ({prob_b * given_b[m]!r}) disagrees with joint_b[{m!r}] ({joint_b[m]!r})"
                    )
        # Law of total probability: enforce even when joint_a and joint_b are omitted.
        if method_overall is not None:
            for m in _METHOD_KEYS:
                implied = prob_a * given_a[m] + prob_b * given_b[m]
                if abs(implied - method_overall[m]) > PROBABILITY_TOLERANCE:
                    raise ForecastValidationError(
                        f"prob_a * given_a_wins[{m!r}] + prob_b * given_b_wins[{m!r}] ({implied!r}) "
                        f"disagrees with method_overall[{m!r}] ({method_overall[m]!r})"
                    )

    if (submission.round_distance_prob is None) != (submission.round_probs is None):
        raise ForecastValidationError("round_distance_prob and round_probs must both be provided or both be None")
    round_distance: float | None = None
    round_probs: tuple[float, ...] | None = None
    if submission.round_distance_prob is not None and submission.round_probs is not None:
        round_distance = _validate_probability(submission.round_distance_prob, "round_distance_prob")
        if isinstance(submission.round_probs, (str, bytes)) or not isinstance(submission.round_probs, Sequence):
            raise ForecastValidationError("round_probs must be a sequence of per-round finish probabilities")
        if len(submission.round_probs) != scheduled_rounds:
            raise ForecastValidationError(
                f"round_probs length ({len(submission.round_probs)}) must match scheduled_rounds ({scheduled_rounds})"
            )
        round_probs = tuple(
            _validate_probability(v, f"round_probs[{i}]") for i, v in enumerate(submission.round_probs)
        )
        round_total = sum(round_probs) + round_distance
        if abs(round_total - 1.0) > PROBABILITY_TOLERANCE:
            raise ForecastValidationError(
                f"sum(round_probs) + round_distance_prob must equal 1.0 (±{PROBABILITY_TOLERANCE:g}), got {round_total!r}"
            )
        if method_overall is not None:
            if abs(round_distance - method_overall["DEC"]) > PROBABILITY_TOLERANCE:
                raise ForecastValidationError(
                    f"round_distance_prob ({round_distance!r}) disagrees with method_overall['DEC'] ({method_overall['DEC']!r})"
                )
        if joint_a is not None and joint_b is not None:
            dec_prob = joint_a["DEC"] + joint_b["DEC"]
            if abs(round_distance - dec_prob) > PROBABILITY_TOLERANCE:
                raise ForecastValidationError(
                    f"round_distance_prob ({round_distance!r}) disagrees with joint DEC sum ({dec_prob!r})"
                )
        if given_a is not None and given_b is not None:
            implied_dec = prob_a * given_a["DEC"] + prob_b * given_b["DEC"]
            if abs(round_distance - implied_dec) > PROBABILITY_TOLERANCE:
                raise ForecastValidationError(
                    f"round_distance_prob ({round_distance!r}) disagrees with conditional implied DEC ({implied_dec!r})"
                )

    # 5. Model & dataset provenance validation (including manifest completeness & consistency)
    (
        data_source_commit,
        latest_hist_date,
        as_of_date,
        model_trained_dt,
        artifact_fp,
        validated_manifest,
        manifest_json,
        model_type,
        model_version,
        app_git_revision,
    ) = _validate_provenance_for_forecast(submission.provenance)

    manifest_by_name = {a.name: a for a in validated_manifest}
    has_any_method_output = any(
        x is not None for x in (method_overall, joint_a, joint_b, given_a, given_b)
    )
    if has_any_method_output and not manifest_by_name["method_model.joblib"].present:
        raise ForecastValidationError(
            "Contradictory provenance manifest: method probabilities were supplied while "
            "method_model.joblib is marked absent"
        )
    if round_probs is not None and not manifest_by_name["round_split.json"].present:
        raise ForecastValidationError(
            "Contradictory provenance manifest: round probabilities were supplied while "
            "round_split.json is marked absent"
        )

    explicit_replay = _validate_bool(submission.is_historical_replay, "is_historical_replay")
    is_replay = explicit_replay or (latest_hist_date >= scheduled_date)
    cutoff_utc, cutoff_source = compute_eligibility_cutoff(scheduled_date, event_start_utc)

    # 6. Deterministic full-precision deduplication fingerprint (never includes forecast_id or recorded_at_utc)
    dedup_payload = {
        "v": FORECAST_FORMAT_VERSION,
        "event_id": event_id,
        "event_name": event_name,
        "scheduled_date": scheduled_date.isoformat(),
        "event_start_utc": event_start_utc.isoformat() if event_start_utc is not None else None,
        "event_source_ref": event_source_ref,
        "matchup_id": matchup_id,
        "fighter_a_id": fa_id,
        "fighter_b_id": fb_id,
        "fighter_a_name": fa_name,
        "fighter_b_name": fb_name,
        "original_orientation": orientation.value,
        "fighter_a_resolution_status": fa_status.value,
        "fighter_b_resolution_status": fb_status.value,
        "fighter_a_resolution_reason": fa_reason,
        "fighter_b_resolution_reason": fb_reason,
        "fighter_a_prior_fights": fa_prior,
        "fighter_b_prior_fights": fb_prior,
        "fighter_a_history_cohort": fa_cohort.value,
        "fighter_b_history_cohort": fb_cohort.value,
        "matchup_cohort": matchup_cohort.value,
        "weight_class": weight_class,
        "canonical_weight_class": canon_wc,
        "scheduled_rounds": scheduled_rounds,
        "is_title": is_title,
        "prob_a": _float_exact_token(prob_a),
        "prob_b": _float_exact_token(prob_b),
        "method_overall": (
            {m: _float_exact_token(method_overall[m]) for m in _METHOD_KEYS}
            if method_overall is not None
            else None
        ),
        "joint_a": (
            {m: _float_exact_token(joint_a[m]) for m in _METHOD_KEYS}
            if joint_a is not None
            else None
        ),
        "joint_b": (
            {m: _float_exact_token(joint_b[m]) for m in _METHOD_KEYS}
            if joint_b is not None
            else None
        ),
        "given_a_wins": (
            {m: _float_exact_token(given_a[m]) for m in _METHOD_KEYS}
            if given_a is not None
            else None
        ),
        "given_b_wins": (
            {m: _float_exact_token(given_b[m]) for m in _METHOD_KEYS}
            if given_b is not None
            else None
        ),
        "round_distance_prob": _float_exact_token(round_distance) if round_distance is not None else None,
        "round_probs": [_float_exact_token(v) for v in round_probs] if round_probs is not None else None,
        "data_source_commit": data_source_commit,
        "latest_historical_fight_date": latest_hist_date.isoformat(),
        "predictor_as_of_date": as_of_date.isoformat(),
        "model_trained_at_utc": model_trained_dt.isoformat() if model_trained_dt is not None else None,
        "model_artifact_fingerprint": artifact_fp,
        "model_type": model_type,
        "model_version": model_version,
        "app_git_revision": app_git_revision,
        "is_historical_replay": is_replay,
    }
    dedup_fp = _sha256_canonical(dedup_payload)

    return _ValidatedForecastPayload(
        forecast_format_version=FORECAST_FORMAT_VERSION,
        event_id=event_id,
        event_name=event_name,
        scheduled_date=scheduled_date,
        event_start_utc=event_start_utc,
        event_source_ref=event_source_ref,
        matchup_id=matchup_id,
        canonical_fighter_1_id=c1,
        canonical_fighter_2_id=c2,
        fighter_a_id=fa_id,
        fighter_b_id=fb_id,
        fighter_a_name=fa_name,
        fighter_b_name=fb_name,
        original_orientation=orientation,
        fighter_a_resolution_status=fa_status,
        fighter_b_resolution_status=fb_status,
        fighter_a_resolution_reason=fa_reason,
        fighter_b_resolution_reason=fb_reason,
        fighter_a_prior_fights=fa_prior,
        fighter_b_prior_fights=fb_prior,
        fighter_a_history_cohort=fa_cohort,
        fighter_b_history_cohort=fb_cohort,
        matchup_cohort=matchup_cohort,
        weight_class=weight_class,
        canonical_weight_class=canon_wc,
        scheduled_rounds=scheduled_rounds,
        is_title=is_title,
        prob_a=prob_a,
        prob_b=prob_b,
        method_overall=method_overall,
        joint_a=joint_a,
        joint_b=joint_b,
        given_a_wins=given_a,
        given_b_wins=given_b,
        round_distance_prob=round_distance,
        round_probs=round_probs,
        data_source_commit=data_source_commit,
        latest_historical_fight_date=latest_hist_date,
        predictor_as_of_date=as_of_date,
        model_trained_at_utc=model_trained_dt,
        model_artifact_fingerprint=artifact_fp,
        model_artifact_manifest_json=manifest_json,
        model_type=model_type,
        model_version=model_version,
        app_git_revision=app_git_revision,
        eligibility_cutoff_utc=cutoff_utc,
        eligibility_cutoff_source=cutoff_source,
        explicit_historical_replay=explicit_replay,
        is_historical_replay=is_replay,
        dedup_fingerprint=dedup_fp,
    )


def _evaluate_forecast_eligibility(
    payload: _ValidatedForecastPayload,
    recorded_at_utc: datetime,
) -> tuple[EligibilityStatus, str | None, bool]:
    """Compute prospective eligibility from the authoritative in-transaction ``recorded_at_utc``."""
    exclusion_reasons: list[str] = []
    is_replay = payload.explicit_historical_replay

    if payload.explicit_historical_replay:
        exclusion_reasons.append("historical_replay")

    if payload.latest_historical_fight_date >= payload.scheduled_date:
        is_replay = True
        exclusion_reasons.append("historical_data_reaches_or_exceeds_event_date")

    if payload.predictor_as_of_date > payload.scheduled_date:
        exclusion_reasons.append("predictor_as_of_after_event_date")

    if payload.latest_historical_fight_date > recorded_at_utc.date():
        exclusion_reasons.append("historical_data_after_recording_date")

    if payload.model_trained_at_utc is not None:
        if payload.model_trained_at_utc.date() < payload.latest_historical_fight_date:
            exclusion_reasons.append("model_trained_before_historical_data_cutoff")
        if payload.model_trained_at_utc > recorded_at_utc:
            exclusion_reasons.append("model_trained_after_recording")
        if payload.model_trained_at_utc >= payload.eligibility_cutoff_utc:
            exclusion_reasons.append("model_trained_at_or_after_cutoff")

    if recorded_at_utc >= payload.eligibility_cutoff_utc:
        exclusion_reasons.append("recorded_at_or_after_cutoff")

    if exclusion_reasons:
        return EligibilityStatus.EXCLUDED, ";".join(exclusion_reasons), is_replay
    return EligibilityStatus.PROSPECTIVE_ELIGIBLE, None, False


def inspect_forecast_submission(
    submission: ForecastSubmission,
    *,
    as_of_utc: datetime | None = None,
) -> ForecastSubmissionPreview:
    """Validate a submission and compute its non-authoritative preview metadata.

    Reuses the exact payload validator, deduplication fingerprint, and eligibility
    rules enforced during persistence without opening or modifying any database.
    Final eligibility is always determined inside the ledger's write transaction.
    """
    payload = _validate_forecast_payload(submission)
    eval_dt = _default_utc_clock() if as_of_utc is None else _validate_aware_utc_datetime(as_of_utc, "as_of_utc")
    exp_status, exp_reason_str, exp_replay = _evaluate_forecast_eligibility(payload, eval_dt)
    exp_reasons = tuple(part for part in (exp_reason_str or "").split(";") if part)
    return ForecastSubmissionPreview(
        event_id=payload.event_id,
        event_name=payload.event_name,
        scheduled_date=payload.scheduled_date.isoformat(),
        event_start_utc=payload.event_start_utc.isoformat() if payload.event_start_utc is not None else None,
        event_source_ref=payload.event_source_ref,
        matchup_id=payload.matchup_id,
        fighter_a_id=payload.fighter_a_id,
        fighter_b_id=payload.fighter_b_id,
        fighter_a_name=payload.fighter_a_name,
        fighter_b_name=payload.fighter_b_name,
        original_orientation=payload.original_orientation,
        fighter_a_resolution_status=payload.fighter_a_resolution_status,
        fighter_b_resolution_status=payload.fighter_b_resolution_status,
        fighter_a_prior_fights=payload.fighter_a_prior_fights,
        fighter_b_prior_fights=payload.fighter_b_prior_fights,
        fighter_a_history_cohort=payload.fighter_a_history_cohort,
        fighter_b_history_cohort=payload.fighter_b_history_cohort,
        matchup_cohort=payload.matchup_cohort,
        weight_class=payload.weight_class,
        canonical_weight_class=payload.canonical_weight_class,
        scheduled_rounds=payload.scheduled_rounds,
        is_title=payload.is_title,
        prob_a=payload.prob_a,
        prob_b=payload.prob_b,
        method_overall=dict(payload.method_overall) if payload.method_overall is not None else None,
        round_distance_prob=payload.round_distance_prob,
        round_probs=payload.round_probs,
        model_artifact_fingerprint=payload.model_artifact_fingerprint,
        model_type=payload.model_type,
        model_version=payload.model_version,
        data_source_commit=payload.data_source_commit,
        latest_historical_fight_date=payload.latest_historical_fight_date.isoformat(),
        predictor_as_of_date=payload.predictor_as_of_date.isoformat(),
        eligibility_cutoff_utc=payload.eligibility_cutoff_utc.isoformat(),
        eligibility_cutoff_source=payload.eligibility_cutoff_source,
        expected_eligibility_status=exp_status,
        expected_exclusion_reasons=exp_reasons,
        expected_is_historical_replay=exp_replay,
        preview_evaluated_at_utc=eval_dt.isoformat(),
        dedup_fingerprint=payload.dedup_fingerprint,
    )


@dataclass(frozen=True)
class _ValidatedOutcomePayload:
    """Non-temporal validated outcome payload computed outside the SQLite write lock."""

    matchup_id: str
    outcome_status: OutcomeStatus
    winner_fighter_id: str | None
    outcome_method: str | None
    end_round: int | None
    replacement_matchup_id: str | None
    source_ref: str
    correction_reason: str | None
    notes: str | None
    dedup_fingerprint: str


def _validate_outcome_payload(submission: OutcomeSubmission) -> _ValidatedOutcomePayload:
    if not isinstance(submission, OutcomeSubmission):
        raise OutcomeValidationError("submission must be an OutcomeSubmission instance")

    matchup_id = _validate_fighter_id(submission.matchup_id, "matchup_id", exc_cls=OutcomeValidationError)

    if isinstance(submission.outcome_status, OutcomeStatus):
        status = submission.outcome_status
    elif isinstance(submission.outcome_status, str):
        try:
            status = OutcomeStatus(submission.outcome_status.strip().lower())
        except ValueError as exc:
            raise OutcomeValidationError(f"Invalid outcome_status: {submission.outcome_status!r}") from exc
    else:
        raise OutcomeValidationError(f"Invalid outcome_status: {submission.outcome_status!r}")

    source_ref = _require_clean_str(submission.source_ref, "source_ref", exc_cls=OutcomeValidationError)
    correction_reason = _optional_clean_str(
        submission.correction_reason, "correction_reason", exc_cls=OutcomeValidationError, reject_empty_str=True
    )
    notes = _optional_clean_str(submission.notes, "notes", exc_cls=OutcomeValidationError, reject_empty_str=True)

    winner_id: str | None = None
    if status is OutcomeStatus.WIN:
        if submission.winner_fighter_id is None:
            raise OutcomeValidationError("winner_fighter_id is required when outcome_status is 'win'")
        winner_id = _validate_fighter_id(
            submission.winner_fighter_id, "winner_fighter_id", exc_cls=OutcomeValidationError
        )
    elif submission.winner_fighter_id is not None:
        raise OutcomeValidationError(
            f"winner_fighter_id must be None when outcome_status is {status.value!r}"
        )

    outcome_method: str | None = None
    if submission.outcome_method is not None:
        if status in (OutcomeStatus.CANCELLED, OutcomeStatus.OPPONENT_REPLACED):
            raise OutcomeValidationError(
                f"outcome_method must be None when outcome_status is {status.value!r}"
            )
        if not isinstance(submission.outcome_method, str) or submission.outcome_method.strip() not in ALLOWED_OUTCOME_METHODS:
            raise OutcomeValidationError(
                f"outcome_method must be one of {sorted(ALLOWED_OUTCOME_METHODS)}, got {submission.outcome_method!r}"
            )
        outcome_method = submission.outcome_method.strip()

    end_round: int | None = None
    if submission.end_round is not None:
        if status in (OutcomeStatus.CANCELLED, OutcomeStatus.OPPONENT_REPLACED):
            raise OutcomeValidationError(
                f"end_round must be None when outcome_status is {status.value!r}"
            )
        if _is_bool_like(submission.end_round) or not isinstance(submission.end_round, numbers.Integral):
            raise OutcomeValidationError(f"end_round must be an integer in 1..5, got {submission.end_round!r}")
        er = int(submission.end_round)
        if not (1 <= er <= 5):
            raise OutcomeValidationError(f"end_round must be between 1 and 5, got {er}")
        end_round = er

    replacement_matchup_id: str | None = None
    if submission.replacement_matchup_id is not None:
        if status is not OutcomeStatus.OPPONENT_REPLACED:
            raise OutcomeValidationError(
                f"replacement_matchup_id is only permitted when outcome_status is 'opponent_replaced', not {status.value!r}"
            )
        replacement_matchup_id = _validate_fighter_id(
            submission.replacement_matchup_id, "replacement_matchup_id", exc_cls=OutcomeValidationError
        )
        if replacement_matchup_id == matchup_id:
            raise OutcomeValidationError("replacement_matchup_id cannot equal matchup_id")

    dedup_payload = {
        "v": "outcome:1.0",
        "matchup_id": matchup_id,
        "outcome_status": status.value,
        "winner_fighter_id": winner_id,
        "outcome_method": outcome_method,
        "end_round": end_round,
        "replacement_matchup_id": replacement_matchup_id,
        "source_ref": source_ref,
        "correction_reason": correction_reason,
        "notes": notes,
    }
    dedup_fp = _sha256_canonical(dedup_payload)

    return _ValidatedOutcomePayload(
        matchup_id=matchup_id,
        outcome_status=status,
        winner_fighter_id=winner_id,
        outcome_method=outcome_method,
        end_round=end_round,
        replacement_matchup_id=replacement_matchup_id,
        source_ref=source_ref,
        correction_reason=correction_reason,
        notes=notes,
        dedup_fingerprint=dedup_fp,
    )


def _is_meaningful_text(text: str, *, min_alnum: int = 1, min_len: int = 1) -> bool:
    return len(text) >= min_len and sum(1 for ch in text if ch.isalnum()) >= min_alnum


def _outcome_substantive_tuple(
    *,
    outcome_status: OutcomeStatus,
    winner_fighter_id: str | None,
    outcome_method: str | None,
    end_round: int | None,
    replacement_matchup_id: str | None,
    source_ref: str,
    notes: str | None,
) -> tuple[Any, ...]:
    """Canonical substantive outcome fields excluding ``correction_reason``."""
    return (
        outcome_status.value,
        winner_fighter_id,
        outcome_method,
        end_round,
        replacement_matchup_id,
        source_ref,
        notes,
    )


def _validate_outcome_settlement_rules(
    payload: _ValidatedOutcomePayload,
    *,
    scheduled_rounds: int | None,
    existing_outcome: OutcomeRecord | None,
    enforce_scheduled_rounds: bool = True,
    enforce_correction_policy: bool = True,
    reject_identical_existing: bool = False,
) -> None:
    """Enforce domain settlement rules for source, method/round limits, and corrections."""
    if enforce_scheduled_rounds or enforce_correction_policy:
        if not _is_meaningful_text(payload.source_ref, min_alnum=1, min_len=2):
            raise OutcomeValidationError(
                "source_ref must be a meaningful nonblank reference (at least 2 characters with alphanumeric content)"
            )

    if enforce_scheduled_rounds:
        allowed_methods = ALLOWED_METHODS_BY_OUTCOME_STATUS[payload.outcome_status]
        if payload.outcome_method is not None and payload.outcome_method not in allowed_methods:
            allowed_desc = ", ".join(sorted(allowed_methods)) if allowed_methods else "none"
            raise OutcomeValidationError(
                f"outcome_method {payload.outcome_method!r} is not valid for outcome_status "
                f"{payload.outcome_status.value!r} (allowed: {allowed_desc})"
            )

        if payload.end_round is not None:
            max_round = scheduled_rounds if scheduled_rounds in ALLOWED_SCHEDULED_ROUNDS else 5
            if payload.end_round > max_round:
                raise OutcomeValidationError(
                    f"end_round ({payload.end_round}) exceeds scheduled_rounds ({max_round}) for this matchup"
                )
            if payload.outcome_status in (OutcomeStatus.WIN, OutcomeStatus.DRAW) and payload.outcome_method is None:
                raise OutcomeValidationError(
                    f"outcome_method is required when end_round is specified for outcome_status "
                    f"{payload.outcome_status.value!r}"
                )
            if payload.outcome_method == "DEC":
                min_dec_round = (max_round // 2) + 1
                if payload.end_round < min_dec_round:
                    raise OutcomeValidationError(
                        f"end_round ({payload.end_round}) is incompatible with outcome_method 'DEC' "
                        f"for a {max_round}-round bout (expected at least round {min_dec_round} for a "
                        f"technical decision or round {max_round} for full distance)"
                    )

    if enforce_correction_policy:
        if existing_outcome is None:
            if payload.correction_reason is not None:
                raise OutcomeValidationError(
                    "correction_reason must not be set when recording an initial outcome (revision 1)"
                )
        else:
            proposed_tuple = _outcome_substantive_tuple(
                outcome_status=payload.outcome_status,
                winner_fighter_id=payload.winner_fighter_id,
                outcome_method=payload.outcome_method,
                end_round=payload.end_round,
                replacement_matchup_id=payload.replacement_matchup_id,
                source_ref=payload.source_ref,
                notes=payload.notes,
            )
            existing_tuple = _outcome_substantive_tuple(
                outcome_status=existing_outcome.outcome_status,
                winner_fighter_id=existing_outcome.winner_fighter_id,
                outcome_method=existing_outcome.outcome_method,
                end_round=existing_outcome.end_round,
                replacement_matchup_id=existing_outcome.replacement_matchup_id,
                source_ref=existing_outcome.source_ref,
                notes=existing_outcome.notes,
            )
            if proposed_tuple == existing_tuple:
                if reject_identical_existing or payload.dedup_fingerprint != existing_outcome.dedup_fingerprint:
                    raise OutcomeValidationError(
                        "Correction does not change any substantive outcome field (status, winner, method, "
                        "end round, replacement matchup, source, or notes); varying only correction_reason "
                        "cannot create a no-op correction revision"
                    )
            if payload.correction_reason is None or not _is_meaningful_text(
                payload.correction_reason, min_alnum=2, min_len=3
            ):
                raise OutcomeValidationError(
                    "A meaningful nonblank correction_reason (at least 3 characters with alphanumeric content) "
                    "is required when superseding an existing outcome"
                )


def _parse_trustworthy_event_start(raw: Any, scheduled_date: date) -> tuple[datetime | None, bool]:
    """Return ``(utc_datetime, True)`` if ``raw`` is a valid aware timestamp within ±1 day of ``scheduled_date``."""
    try:
        dt = _validate_aware_utc_datetime(raw, "event_start_utc", exc_cls=OutcomeValidationError)
    except OutcomeValidationError:
        return None, False
    if abs((dt.date() - scheduled_date).days) > 1:
        return None, False
    return dt, True


def evaluate_outcome_temporal_guard(
    *,
    outcome_status: OutcomeStatus | str,
    scheduled_date_raw: date | str | None,
    event_start_utc_raw: datetime | str | None,
    forecast_event_starts_raw: Sequence[datetime | str | None] = (),
    now_utc: datetime,
) -> TemporalGuardResult:
    """Evaluate temporal safeguards for settling an outcome at authoritative UTC time ``now_utc``.

    Policy:
    - Sourced ``cancelled`` and ``opponent_replaced`` outcomes are allowed prior to or after the event.
    - Competitive outcomes (``win``, ``draw``, ``no_contest``) require:
      1. When an unambiguous, trustworthy timezone-aware ``event_start_utc`` (consistent within ±1 day
         of ``scheduled_date``) exists and is not contradicted by forecast revisions, reject competitive
         settlement strictly before ``event_start_utc`` (``now_utc < event_start_utc``).
      2. For date-only events (no explicit start timestamp), apply the conservative UTC policy blocking
         competitive settlement until ``scheduled_date`` has completely elapsed in UTC, i.e.,
         ``(scheduled_date + 1 day) 00:00:00+00:00`` (``now_utc < next_day_00_utc``).
      3. When temporal metadata is missing, malformed, timezone-naive, out-of-range, or contradictory
         across event/forecast rows, apply the strictest conservative fallback: reject if
         ``scheduled_date`` cannot be verified, otherwise require ``now_utc`` to reach the latest of
         the conservative date-elapsed boundary and any valid explicit start timestamps.
    - Forecast eligibility cutoffs (``scheduled_date - 1 day 00:00:00 UTC``) are never treated as
      event completion timestamps.
    """
    status = (
        outcome_status
        if isinstance(outcome_status, OutcomeStatus)
        else OutcomeStatus(str(outcome_status).strip().lower())
    )
    eval_dt = _validate_aware_utc_datetime(now_utc, "now_utc", exc_cls=OutcomeValidationError)
    eval_iso = eval_dt.isoformat()

    try:
        sched_date = _validate_iso_date(scheduled_date_raw, "scheduled_date", exc_cls=OutcomeValidationError)
    except OutcomeValidationError:
        if status in NON_COMPETITIVE_OUTCOME_STATUSES:
            return TemporalGuardResult(
                allowed=True,
                policy=SettlementTemporalPolicy.PRE_EVENT_NON_COMPETITIVE,
                evaluated_at_utc=eval_iso,
                earliest_allowed_utc=None,
                reason=(
                    f"Sourced {status.value!r} outcomes are allowed without requiring event completion "
                    "(event scheduled_date metadata is missing or invalid)."
                ),
            )
        return TemporalGuardResult(
            allowed=False,
            policy=SettlementTemporalPolicy.CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME,
            evaluated_at_utc=eval_iso,
            earliest_allowed_utc=None,
            reason=(
                "Event scheduled_date is missing or invalid; competitive outcomes cannot be settled "
                "without verifiable event timing."
            ),
        )

    if status in NON_COMPETITIVE_OUTCOME_STATUSES:
        return TemporalGuardResult(
            allowed=True,
            policy=SettlementTemporalPolicy.PRE_EVENT_NON_COMPETITIVE,
            evaluated_at_utc=eval_iso,
            earliest_allowed_utc=None,
            reason=(
                f"Sourced {status.value!r} outcomes are permitted before or after the scheduled event "
                f"({sched_date.isoformat()})."
            ),
        )

    next_day = sched_date + timedelta(days=1)
    date_elapsed_utc = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=timezone.utc)

    raw_fc_starts = tuple(forecast_event_starts_raw)
    non_null_fc_starts = [item for item in raw_fc_starts if item is not None]
    has_null_fc_start = any(item is None for item in raw_fc_starts)

    # Case 1: Clean date-only event (no explicit start on event or any forecast).
    if event_start_utc_raw is None and not non_null_fc_starts:
        earliest_iso = date_elapsed_utc.isoformat()
        if eval_dt < date_elapsed_utc:
            return TemporalGuardResult(
                allowed=False,
                policy=SettlementTemporalPolicy.DATE_ONLY_UTC_ELAPSED,
                evaluated_at_utc=eval_iso,
                earliest_allowed_utc=earliest_iso,
                reason=(
                    f"Competitive result ({status.value}) cannot be settled before {earliest_iso}: "
                    f"for date-only event {sched_date.isoformat()}, settlement is blocked until the "
                    f"scheduled date has elapsed in UTC (current UTC: {eval_iso})."
                ),
            )
        return TemporalGuardResult(
            allowed=True,
            policy=SettlementTemporalPolicy.DATE_ONLY_UTC_ELAPSED,
            evaluated_at_utc=eval_iso,
            earliest_allowed_utc=earliest_iso,
            reason=(
                f"Date-only event {sched_date.isoformat()} has elapsed in UTC "
                f"(earliest competitive settlement: {earliest_iso})."
            ),
        )

    # Parse event and forecast start timestamps to detect untrustworthy or ambiguous timing.
    ev_dt: datetime | None = None
    ev_ok = False
    if event_start_utc_raw is not None:
        ev_dt, ev_ok = _parse_trustworthy_event_start(event_start_utc_raw, sched_date)

    valid_fc_dts: list[datetime] = []
    any_invalid_fc = False
    for raw_fc in non_null_fc_starts:
        fc_dt, fc_ok = _parse_trustworthy_event_start(raw_fc, sched_date)
        if fc_ok and fc_dt is not None:
            valid_fc_dts.append(fc_dt)
        else:
            any_invalid_fc = True

    # Case 2: Unambiguous, trustworthy explicit event_start_utc (not contradicted by forecasts).
    if (
        event_start_utc_raw is not None
        and ev_ok
        and ev_dt is not None
        and not any_invalid_fc
        and not has_null_fc_start
        and all(fc_dt == ev_dt for fc_dt in valid_fc_dts)
    ):
        earliest_iso = ev_dt.isoformat()
        if eval_dt < ev_dt:
            return TemporalGuardResult(
                allowed=False,
                policy=SettlementTemporalPolicy.EXPLICIT_EVENT_START_UTC,
                evaluated_at_utc=eval_iso,
                earliest_allowed_utc=earliest_iso,
                reason=(
                    f"Competitive result ({status.value}) cannot be settled before the explicit event "
                    f"start time {earliest_iso} (current UTC: {eval_iso})."
                ),
            )
        return TemporalGuardResult(
            allowed=True,
            policy=SettlementTemporalPolicy.EXPLICIT_EVENT_START_UTC,
            evaluated_at_utc=eval_iso,
            earliest_allowed_utc=earliest_iso,
            reason=(
                f"Current UTC ({eval_iso}) is at or after the explicit event start time ({earliest_iso})."
            ),
        )

    # Case 3: Ambiguous, conflicting, or untrustworthy start timestamp -> strictest conservative fallback.
    candidates: list[datetime] = [date_elapsed_utc]
    if ev_ok and ev_dt is not None:
        candidates.append(ev_dt)
    candidates.extend(valid_fc_dts)
    conservative_earliest = max(candidates)
    earliest_iso = conservative_earliest.isoformat()
    if eval_dt < conservative_earliest:
        return TemporalGuardResult(
            allowed=False,
            policy=SettlementTemporalPolicy.CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME,
            evaluated_at_utc=eval_iso,
            earliest_allowed_utc=earliest_iso,
            reason=(
                f"Event start timestamp metadata is ambiguous or untrustworthy for {sched_date.isoformat()}; "
                f"conservative fallback blocks competitive settlement ({status.value}) until {earliest_iso} "
                f"(current UTC: {eval_iso})."
            ),
        )
    return TemporalGuardResult(
        allowed=True,
        policy=SettlementTemporalPolicy.CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME,
        evaluated_at_utc=eval_iso,
        earliest_allowed_utc=earliest_iso,
        reason=(
            f"Conservative fallback for ambiguous event start timing satisfied "
            f"(earliest competitive settlement: {earliest_iso})."
        ),
    )


# ------------------------------------------------------------------ SQL schema DDL (v2)
_TABLE_AND_INDEX_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY NOT NULL CHECK (length(trim(event_id)) > 0),
        event_name TEXT NOT NULL CHECK (length(trim(event_name)) > 0),
        scheduled_date TEXT NOT NULL CHECK (length(scheduled_date) = 10),
        event_start_utc TEXT,
        event_source_ref TEXT,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS matchups (
        matchup_id TEXT PRIMARY KEY NOT NULL CHECK (length(trim(matchup_id)) > 0),
        event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        canonical_fighter_1_id TEXT NOT NULL CHECK (length(trim(canonical_fighter_1_id)) > 0),
        canonical_fighter_2_id TEXT NOT NULL CHECK (length(trim(canonical_fighter_2_id)) > 0),
        created_at_utc TEXT NOT NULL,
        CHECK (canonical_fighter_1_id < canonical_fighter_2_id),
        UNIQUE (event_id, canonical_fighter_1_id, canonical_fighter_2_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_matchups_event_id ON matchups(event_id)",
    """
    CREATE TABLE IF NOT EXISTS forecasts (
        forecast_id TEXT PRIMARY KEY NOT NULL CHECK (length(trim(forecast_id)) > 0),
        forecast_format_version TEXT NOT NULL CHECK (length(trim(forecast_format_version)) > 0),
        recorded_at_utc TEXT NOT NULL,

        event_id TEXT NOT NULL REFERENCES events(event_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        event_name TEXT NOT NULL CHECK (length(trim(event_name)) > 0),
        scheduled_date TEXT NOT NULL CHECK (length(scheduled_date) = 10),
        event_start_utc TEXT,
        event_source_ref TEXT,

        matchup_id TEXT NOT NULL REFERENCES matchups(matchup_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        fighter_a_id TEXT NOT NULL CHECK (length(trim(fighter_a_id)) > 0),
        fighter_b_id TEXT NOT NULL CHECK (length(trim(fighter_b_id)) > 0),
        fighter_a_name TEXT NOT NULL CHECK (length(trim(fighter_a_name)) > 0),
        fighter_b_name TEXT NOT NULL CHECK (length(trim(fighter_b_name)) > 0),
        original_orientation TEXT NOT NULL CHECK (original_orientation IN ('canonical', 'reversed')),

        fighter_a_resolution_status TEXT NOT NULL CHECK (
            fighter_a_resolution_status IN ('exact', 'alias', 'inferred', 'manual', 'unknown')
        ),
        fighter_b_resolution_status TEXT NOT NULL CHECK (
            fighter_b_resolution_status IN ('exact', 'alias', 'inferred', 'manual', 'unknown')
        ),
        fighter_a_resolution_reason TEXT,
        fighter_b_resolution_reason TEXT,
        fighter_a_prior_fights INTEGER NOT NULL CHECK (fighter_a_prior_fights >= 0),
        fighter_b_prior_fights INTEGER NOT NULL CHECK (fighter_b_prior_fights >= 0),
        fighter_a_history_cohort TEXT NOT NULL CHECK (
            fighter_a_history_cohort IN ('known_with_history', 'known_zero_history', 'unknown_external')
        ),
        fighter_b_history_cohort TEXT NOT NULL CHECK (
            fighter_b_history_cohort IN ('known_with_history', 'known_zero_history', 'unknown_external')
        ),
        matchup_cohort TEXT NOT NULL CHECK (
            matchup_cohort IN ('known_with_history', 'known_zero_history', 'unknown_external')
        ),

        weight_class TEXT NOT NULL CHECK (length(trim(weight_class)) > 0),
        canonical_weight_class TEXT NOT NULL CHECK (length(trim(canonical_weight_class)) > 0),
        scheduled_rounds INTEGER NOT NULL CHECK (scheduled_rounds IN (3, 5)),
        is_title INTEGER NOT NULL CHECK (is_title IN (0, 1)),

        prob_a REAL NOT NULL CHECK (prob_a >= 0.0 AND prob_a <= 1.0),
        prob_b REAL NOT NULL CHECK (prob_b >= 0.0 AND prob_b <= 1.0),

        method_overall_ko_tko REAL CHECK (
            method_overall_ko_tko IS NULL OR (method_overall_ko_tko >= 0.0 AND method_overall_ko_tko <= 1.0)
        ),
        method_overall_sub REAL CHECK (
            method_overall_sub IS NULL OR (method_overall_sub >= 0.0 AND method_overall_sub <= 1.0)
        ),
        method_overall_dec REAL CHECK (
            method_overall_dec IS NULL OR (method_overall_dec >= 0.0 AND method_overall_dec <= 1.0)
        ),

        joint_a_ko_tko REAL CHECK (
            joint_a_ko_tko IS NULL OR (joint_a_ko_tko >= 0.0 AND joint_a_ko_tko <= 1.0)
        ),
        joint_a_sub REAL CHECK (
            joint_a_sub IS NULL OR (joint_a_sub >= 0.0 AND joint_a_sub <= 1.0)
        ),
        joint_a_dec REAL CHECK (
            joint_a_dec IS NULL OR (joint_a_dec >= 0.0 AND joint_a_dec <= 1.0)
        ),
        joint_b_ko_tko REAL CHECK (
            joint_b_ko_tko IS NULL OR (joint_b_ko_tko >= 0.0 AND joint_b_ko_tko <= 1.0)
        ),
        joint_b_sub REAL CHECK (
            joint_b_sub IS NULL OR (joint_b_sub >= 0.0 AND joint_b_sub <= 1.0)
        ),
        joint_b_dec REAL CHECK (
            joint_b_dec IS NULL OR (joint_b_dec >= 0.0 AND joint_b_dec <= 1.0)
        ),

        given_a_ko_tko REAL CHECK (
            given_a_ko_tko IS NULL OR (given_a_ko_tko >= 0.0 AND given_a_ko_tko <= 1.0)
        ),
        given_a_sub REAL CHECK (
            given_a_sub IS NULL OR (given_a_sub >= 0.0 AND given_a_sub <= 1.0)
        ),
        given_a_dec REAL CHECK (
            given_a_dec IS NULL OR (given_a_dec >= 0.0 AND given_a_dec <= 1.0)
        ),
        given_b_ko_tko REAL CHECK (
            given_b_ko_tko IS NULL OR (given_b_ko_tko >= 0.0 AND given_b_ko_tko <= 1.0)
        ),
        given_b_sub REAL CHECK (
            given_b_sub IS NULL OR (given_b_sub >= 0.0 AND given_b_sub <= 1.0)
        ),
        given_b_dec REAL CHECK (
            given_b_dec IS NULL OR (given_b_dec >= 0.0 AND given_b_dec <= 1.0)
        ),

        round_distance_prob REAL CHECK (
            round_distance_prob IS NULL OR (round_distance_prob >= 0.0 AND round_distance_prob <= 1.0)
        ),
        round_probs_json TEXT,

        data_source_commit TEXT NOT NULL CHECK (length(trim(data_source_commit)) > 0),
        latest_historical_fight_date TEXT NOT NULL CHECK (length(latest_historical_fight_date) = 10),
        predictor_as_of_date TEXT NOT NULL CHECK (length(predictor_as_of_date) = 10),
        model_trained_at_utc TEXT,
        model_artifact_fingerprint TEXT NOT NULL CHECK (length(model_artifact_fingerprint) = 64),
        model_artifact_manifest_json TEXT NOT NULL,
        model_type TEXT NOT NULL CHECK (length(trim(model_type)) > 0),
        model_version TEXT NOT NULL CHECK (length(trim(model_version)) > 0),
        app_git_revision TEXT,

        eligibility_status TEXT NOT NULL CHECK (eligibility_status IN ('prospective_eligible', 'excluded')),
        exclusion_reason TEXT,
        eligibility_cutoff_utc TEXT NOT NULL,
        eligibility_cutoff_source TEXT NOT NULL CHECK (
            eligibility_cutoff_source IN ('event_start_utc', 'scheduled_date_prev_day_00_utc')
        ),
        is_historical_replay INTEGER NOT NULL DEFAULT 0 CHECK (is_historical_replay IN (0, 1)),

        revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
        supersedes_forecast_id TEXT UNIQUE REFERENCES forecasts(forecast_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        dedup_fingerprint TEXT NOT NULL CHECK (length(dedup_fingerprint) = 64),

        CHECK (fighter_a_id <> fighter_b_id),
        CHECK (
            (method_overall_ko_tko IS NULL AND method_overall_sub IS NULL AND method_overall_dec IS NULL)
            OR
            (method_overall_ko_tko IS NOT NULL AND method_overall_sub IS NOT NULL AND method_overall_dec IS NOT NULL)
        ),
        CHECK (
            (joint_a_ko_tko IS NULL AND joint_a_sub IS NULL AND joint_a_dec IS NULL
             AND joint_b_ko_tko IS NULL AND joint_b_sub IS NULL AND joint_b_dec IS NULL)
            OR
            (joint_a_ko_tko IS NOT NULL AND joint_a_sub IS NOT NULL AND joint_a_dec IS NOT NULL
             AND joint_b_ko_tko IS NOT NULL AND joint_b_sub IS NOT NULL AND joint_b_dec IS NOT NULL)
        ),
        CHECK (
            (given_a_ko_tko IS NULL AND given_a_sub IS NULL AND given_a_dec IS NULL
             AND given_b_ko_tko IS NULL AND given_b_sub IS NULL AND given_b_dec IS NULL)
            OR
            (given_a_ko_tko IS NOT NULL AND given_a_sub IS NOT NULL AND given_a_dec IS NOT NULL
             AND given_b_ko_tko IS NOT NULL AND given_b_sub IS NOT NULL AND given_b_dec IS NOT NULL)
        ),
        CHECK ((round_distance_prob IS NULL) = (round_probs_json IS NULL)),
        CHECK (
            (eligibility_status = 'prospective_eligible' AND exclusion_reason IS NULL AND is_historical_replay = 0)
            OR
            (eligibility_status = 'excluded' AND exclusion_reason IS NOT NULL AND length(trim(exclusion_reason)) > 0)
        ),
        UNIQUE (matchup_id, revision_number)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_forecasts_single_root
    ON forecasts(matchup_id) WHERE supersedes_forecast_id IS NULL
    """,
    "CREATE INDEX IF NOT EXISTS idx_forecasts_event_id ON forecasts(event_id)",
    "CREATE INDEX IF NOT EXISTS idx_forecasts_matchup_rev ON forecasts(matchup_id, revision_number)",
    "CREATE INDEX IF NOT EXISTS idx_forecasts_eligibility ON forecasts(eligibility_status, matchup_cohort)",
    """
    CREATE TABLE IF NOT EXISTS outcomes (
        outcome_id TEXT PRIMARY KEY NOT NULL CHECK (length(trim(outcome_id)) > 0),
        matchup_id TEXT NOT NULL REFERENCES matchups(matchup_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        recorded_at_utc TEXT NOT NULL,
        outcome_status TEXT NOT NULL CHECK (
            outcome_status IN ('win', 'draw', 'no_contest', 'cancelled', 'opponent_replaced')
        ),
        winner_fighter_id TEXT,
        outcome_method TEXT CHECK (
            outcome_method IS NULL OR outcome_method IN ('KO/TKO', 'SUB', 'DEC', 'DQ', 'OTHER')
        ),
        end_round INTEGER CHECK (end_round IS NULL OR (end_round >= 1 AND end_round <= 5)),
        replacement_matchup_id TEXT REFERENCES matchups(matchup_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        source_ref TEXT NOT NULL CHECK (length(trim(source_ref)) > 0),
        correction_reason TEXT,
        notes TEXT,

        revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
        supersedes_outcome_id TEXT UNIQUE REFERENCES outcomes(outcome_id) ON DELETE RESTRICT ON UPDATE RESTRICT,
        dedup_fingerprint TEXT NOT NULL CHECK (length(dedup_fingerprint) = 64),

        CHECK (
            (outcome_status = 'win' AND winner_fighter_id IS NOT NULL AND length(trim(winner_fighter_id)) > 0)
            OR
            (outcome_status <> 'win' AND winner_fighter_id IS NULL)
        ),
        CHECK (
            outcome_status = 'opponent_replaced' OR replacement_matchup_id IS NULL
        ),
        CHECK (
            outcome_status NOT IN ('cancelled', 'opponent_replaced')
            OR (outcome_method IS NULL AND end_round IS NULL)
        ),
        CHECK (
            replacement_matchup_id IS NULL OR replacement_matchup_id <> matchup_id
        ),
        UNIQUE (matchup_id, revision_number)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_outcomes_single_root
    ON outcomes(matchup_id) WHERE supersedes_outcome_id IS NULL
    """,
    "CREATE INDEX IF NOT EXISTS idx_outcomes_matchup_rev ON outcomes(matchup_id, revision_number)",
)

_TRIGGER_STATEMENTS: tuple[str, ...] = (
    # ---------------- Append-only UPDATE / DELETE triggers
    """
    CREATE TRIGGER IF NOT EXISTS trg_events_no_update
    BEFORE UPDATE ON events
    BEGIN
        SELECT RAISE(ABORT, 'events table is append-only; UPDATE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_events_no_delete
    BEFORE DELETE ON events
    BEGIN
        SELECT RAISE(ABORT, 'events table is append-only; DELETE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_matchups_no_update
    BEFORE UPDATE ON matchups
    BEGIN
        SELECT RAISE(ABORT, 'matchups table is append-only; UPDATE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_matchups_no_delete
    BEFORE DELETE ON matchups
    BEGIN
        SELECT RAISE(ABORT, 'matchups table is append-only; DELETE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_forecasts_no_update
    BEFORE UPDATE ON forecasts
    BEGIN
        SELECT RAISE(ABORT, 'forecasts table is append-only; UPDATE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_forecasts_no_delete
    BEFORE DELETE ON forecasts
    BEGIN
        SELECT RAISE(ABORT, 'forecasts table is append-only; DELETE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_outcomes_no_update
    BEFORE UPDATE ON outcomes
    BEGIN
        SELECT RAISE(ABORT, 'outcomes table is append-only; UPDATE is prohibited');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_outcomes_no_delete
    BEFORE DELETE ON outcomes
    BEGIN
        SELECT RAISE(ABORT, 'outcomes table is append-only; DELETE is prohibited');
    END
    """,
    # ---------------- Anti-replace BEFORE INSERT triggers (fire even when recursive_triggers = OFF)
    """
    CREATE TRIGGER IF NOT EXISTS trg_events_validate_insert
    BEFORE INSERT ON events
    BEGIN
        SELECT CASE
            WHEN NEW.rowid IS NOT NULL AND EXISTS (SELECT 1 FROM events WHERE rowid = NEW.rowid)
            THEN RAISE(ABORT, 'events table is append-only; replacing existing rowid is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (SELECT 1 FROM events WHERE event_id = NEW.event_id)
            THEN RAISE(ABORT, 'events table is append-only; replacing existing event_id is prohibited')
        END;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_matchups_validate_insert
    BEFORE INSERT ON matchups
    BEGIN
        SELECT CASE
            WHEN NEW.rowid IS NOT NULL AND EXISTS (SELECT 1 FROM matchups WHERE rowid = NEW.rowid)
            THEN RAISE(ABORT, 'matchups table is append-only; replacing existing rowid is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (SELECT 1 FROM matchups WHERE matchup_id = NEW.matchup_id)
            THEN RAISE(ABORT, 'matchups table is append-only; replacing existing matchup_id is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (
                SELECT 1 FROM matchups
                WHERE event_id = NEW.event_id
                  AND canonical_fighter_1_id = NEW.canonical_fighter_1_id
                  AND canonical_fighter_2_id = NEW.canonical_fighter_2_id
            )
            THEN RAISE(ABORT, 'matchups table is append-only; replacing existing matchup pair is prohibited')
        END;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_forecasts_validate_insert
    BEFORE INSERT ON forecasts
    BEGIN
        SELECT CASE
            WHEN NEW.rowid IS NOT NULL AND EXISTS (SELECT 1 FROM forecasts WHERE rowid = NEW.rowid)
            THEN RAISE(ABORT, 'forecasts table is append-only; replacing existing rowid is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (SELECT 1 FROM forecasts WHERE forecast_id = NEW.forecast_id)
            THEN RAISE(ABORT, 'forecasts table is append-only; replacing existing forecast_id is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (
                SELECT 1 FROM forecasts
                WHERE matchup_id = NEW.matchup_id AND revision_number = NEW.revision_number
            )
            THEN RAISE(ABORT, 'forecasts table is append-only; replacing existing matchup revision is prohibited')
        END;
        SELECT CASE
            WHEN NEW.supersedes_forecast_id IS NULL AND EXISTS (
                SELECT 1 FROM forecasts
                WHERE matchup_id = NEW.matchup_id AND supersedes_forecast_id IS NULL
            )
            THEN RAISE(ABORT, 'forecasts table is append-only; replacing root forecast revision is prohibited')
        END;
        SELECT CASE
            WHEN NEW.supersedes_forecast_id IS NOT NULL AND EXISTS (
                SELECT 1 FROM forecasts WHERE supersedes_forecast_id = NEW.supersedes_forecast_id
            )
            THEN RAISE(ABORT, 'forecasts table is append-only; replacing superseding forecast link is prohibited')
        END;
        SELECT CASE
            WHEN NOT EXISTS (
                SELECT 1 FROM matchups m
                WHERE m.matchup_id = NEW.matchup_id
                  AND m.event_id = NEW.event_id
                  AND (
                      (NEW.original_orientation = 'canonical'
                       AND m.canonical_fighter_1_id = NEW.fighter_a_id
                       AND m.canonical_fighter_2_id = NEW.fighter_b_id)
                      OR
                      (NEW.original_orientation = 'reversed'
                       AND m.canonical_fighter_1_id = NEW.fighter_b_id
                       AND m.canonical_fighter_2_id = NEW.fighter_a_id)
                  )
            )
            THEN RAISE(ABORT, 'forecast fighters/event/orientation do not match referenced matchup')
        END;
        SELECT CASE
            WHEN NEW.supersedes_forecast_id IS NULL AND NEW.revision_number <> 1
            THEN RAISE(ABORT, 'root forecast revision must have revision_number = 1')
        END;
        SELECT CASE
            WHEN NEW.supersedes_forecast_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM forecasts p
                WHERE p.forecast_id = NEW.supersedes_forecast_id
                  AND p.matchup_id = NEW.matchup_id
                  AND NEW.revision_number = p.revision_number + 1
                  AND NEW.dedup_fingerprint <> p.dedup_fingerprint
            )
            THEN RAISE(ABORT, 'superseding forecast must advance matchup head revision with a distinct fingerprint')
        END;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_outcomes_validate_insert
    BEFORE INSERT ON outcomes
    BEGIN
        SELECT CASE
            WHEN NEW.rowid IS NOT NULL AND EXISTS (SELECT 1 FROM outcomes WHERE rowid = NEW.rowid)
            THEN RAISE(ABORT, 'outcomes table is append-only; replacing existing rowid is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (SELECT 1 FROM outcomes WHERE outcome_id = NEW.outcome_id)
            THEN RAISE(ABORT, 'outcomes table is append-only; replacing existing outcome_id is prohibited')
        END;
        SELECT CASE
            WHEN EXISTS (
                SELECT 1 FROM outcomes
                WHERE matchup_id = NEW.matchup_id AND revision_number = NEW.revision_number
            )
            THEN RAISE(ABORT, 'outcomes table is append-only; replacing existing outcome revision is prohibited')
        END;
        SELECT CASE
            WHEN NEW.supersedes_outcome_id IS NULL AND EXISTS (
                SELECT 1 FROM outcomes
                WHERE matchup_id = NEW.matchup_id AND supersedes_outcome_id IS NULL
            )
            THEN RAISE(ABORT, 'outcomes table is append-only; replacing root outcome revision is prohibited')
        END;
        SELECT CASE
            WHEN NEW.supersedes_outcome_id IS NOT NULL AND EXISTS (
                SELECT 1 FROM outcomes WHERE supersedes_outcome_id = NEW.supersedes_outcome_id
            )
            THEN RAISE(ABORT, 'outcomes table is append-only; replacing superseding outcome link is prohibited')
        END;
        SELECT CASE
            WHEN NEW.outcome_status = 'win' AND NOT EXISTS (
                SELECT 1 FROM matchups m
                WHERE m.matchup_id = NEW.matchup_id
                  AND (NEW.winner_fighter_id = m.canonical_fighter_1_id
                       OR NEW.winner_fighter_id = m.canonical_fighter_2_id)
            )
            THEN RAISE(ABORT, 'winner_fighter_id is not a participant in referenced matchup')
        END;
        SELECT CASE
            WHEN NEW.replacement_matchup_id IS NOT NULL AND NOT EXISTS (
                SELECT 1
                FROM matchups orig
                JOIN matchups repl ON repl.matchup_id = NEW.replacement_matchup_id
                WHERE orig.matchup_id = NEW.matchup_id
                  AND repl.matchup_id <> orig.matchup_id
                  AND repl.event_id = orig.event_id
                  AND (
                      (orig.canonical_fighter_1_id IN (repl.canonical_fighter_1_id, repl.canonical_fighter_2_id))
                      +
                      (orig.canonical_fighter_2_id IN (repl.canonical_fighter_1_id, repl.canonical_fighter_2_id))
                  ) = 1
            )
            THEN RAISE(ABORT, 'replacement_matchup_id must be a distinct matchup on the same event sharing exactly one fighter')
        END;
        SELECT CASE
            WHEN NEW.supersedes_outcome_id IS NULL AND NEW.revision_number <> 1
            THEN RAISE(ABORT, 'root outcome revision must have revision_number = 1')
        END;
        SELECT CASE
            WHEN NEW.supersedes_outcome_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM outcomes p
                WHERE p.outcome_id = NEW.supersedes_outcome_id
                  AND p.matchup_id = NEW.matchup_id
                  AND NEW.revision_number = p.revision_number + 1
                  AND NEW.dedup_fingerprint <> p.dedup_fingerprint
            )
            THEN RAISE(ABORT, 'superseding outcome must advance matchup head revision with a distinct fingerprint')
        END;
    END
    """,
)

_SCHEMA_STATEMENTS: tuple[str, ...] = _TABLE_AND_INDEX_STATEMENTS + _TRIGGER_STATEMENTS

_EXPECTED_TABLES: frozenset[str] = frozenset({"schema_meta", "events", "matchups", "forecasts", "outcomes"})
_V1_EXPECTED_TRIGGERS: frozenset[str] = frozenset({
    "trg_events_no_update",
    "trg_events_no_delete",
    "trg_matchups_no_update",
    "trg_matchups_no_delete",
    "trg_forecasts_no_update",
    "trg_forecasts_no_delete",
    "trg_outcomes_no_update",
    "trg_outcomes_no_delete",
    "trg_forecasts_validate_insert",
    "trg_outcomes_validate_insert",
})
_EXPECTED_TRIGGERS: frozenset[str] = _V1_EXPECTED_TRIGGERS | frozenset({
    "trg_events_validate_insert",
    "trg_matchups_validate_insert",
})
_V2_UPGRADED_TRIGGERS: tuple[str, ...] = (
    "trg_events_validate_insert",
    "trg_matchups_validate_insert",
    "trg_forecasts_validate_insert",
    "trg_outcomes_validate_insert",
)


# ------------------------------------------------------------------ ledger implementation
def _default_utc_clock() -> datetime:
    return datetime.now(timezone.utc)


def _sqlite_uri(path: Path, mode: str) -> str:
    resolved = path.resolve()
    encoded = urllib.parse.quote(resolved.as_posix(), safe="/:")
    return f"file:{encoded}?mode={mode}"


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class ForecastLedger:
    """Opt-in local SQLite ledger for append-only prospective forecasts and outcomes.

    Constructing ``ForecastLedger(db_path)`` performs no filesystem I/O. Call
    ``initialize()`` explicitly before first use on a new database path or to
    safely migrate an older v1 ledger database to the current schema version.
    """

    def __init__(
        self,
        db_path: Path | str = DEFAULT_LEDGER_PATH,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(db_path, str) and db_path.strip() == ":memory:":
            raise LedgerError("ForecastLedger requires a filesystem path (use a temporary file path in tests)")
        self._db_path = Path(db_path)
        self._clock: Callable[[], datetime] = clock if clock is not None else _default_utc_clock

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _now_utc(self) -> datetime:
        ts = self._clock()
        if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
            raise ForecastValidationError(
                f"Ledger clock must return a timezone-aware datetime, got {ts!r}"
            )
        return ts.astimezone(timezone.utc)

    def _configure_connection(self, conn: sqlite3.Connection) -> None:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA recursive_triggers = ON")
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")

    def _connect_existing(self) -> sqlite3.Connection:
        if not self._db_path.is_file():
            raise LedgerNotInitializedError(
                f"Forecast ledger database does not exist at {self._db_path}. Call initialize() explicitly first."
            )
        conn = sqlite3.connect(
            _sqlite_uri(self._db_path, "rw"),
            uri=True,
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
        )
        self._configure_connection(conn)
        return conn

    def _connect_for_init(self) -> sqlite3.Connection:
        if self._db_path.is_dir():
            raise LedgerError(f"Forecast ledger path is a directory, not a file: {self._db_path}")
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            _sqlite_uri(self._db_path, "rwc"),
            uri=True,
            timeout=_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
        )
        self._configure_connection(conn)
        return conn

    @contextmanager
    def _transaction(self, conn: sqlite3.Connection, *, immediate: bool) -> Iterator[sqlite3.Connection]:
        stmt = "BEGIN IMMEDIATE" if immediate else "BEGIN"
        for attempt in range(_MAX_LOCK_RETRIES):
            try:
                conn.execute(stmt)
                break
            except sqlite3.OperationalError as exc:
                if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                    time.sleep(0.01 * (attempt + 1))
                    continue
                raise
        try:
            yield conn
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        else:
            if conn.in_transaction:
                conn.execute("COMMIT")

    def _inspect_schema_version(
        self,
        conn: sqlite3.Connection,
        *,
        allow_empty: bool,
        allow_migratable: bool = False,
    ) -> int | None:
        user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if user_version > SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"Ledger database at {self._db_path} has unsupported newer schema version "
                f"(PRAGMA user_version={user_version} > supported {SCHEMA_VERSION})"
            )

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }

        if not tables:
            if user_version != 0:
                raise SchemaVersionError(
                    f"Database at {self._db_path} has user_version={user_version} but no ledger tables"
                )
            if allow_empty:
                return None
            raise LedgerNotInitializedError(
                f"Database at {self._db_path} is empty and has not been initialized. Call initialize() first."
            )

        if "schema_meta" not in tables:
            raise SchemaVersionError(
                f"Database at {self._db_path} contains non-ledger tables without schema_meta"
            )

        rows = conn.execute("SELECT schema_version FROM schema_meta").fetchall()
        if len(rows) != 1:
            raise SchemaVersionError(
                f"Ledger database at {self._db_path} has invalid schema_meta row count ({len(rows)})"
            )
        meta_version = int(rows[0]["schema_version"])
        if meta_version > SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"Ledger database at {self._db_path} has unsupported newer schema version "
                f"({meta_version} > supported {SCHEMA_VERSION})"
            )
        if user_version not in (0, meta_version):
            raise SchemaVersionError(
                f"Ledger database at {self._db_path} has mismatched PRAGMA user_version ({user_version}) "
                f"and schema_meta.schema_version ({meta_version})"
            )

        missing_tables = _EXPECTED_TABLES - tables
        if missing_tables:
            raise SchemaVersionError(
                f"Ledger database at {self._db_path} is missing required tables: {sorted(missing_tables)}"
            )

        triggers = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        }

        if meta_version < SCHEMA_VERSION:
            if meta_version < MIN_MIGRATABLE_SCHEMA_VERSION:
                raise SchemaVersionError(
                    f"Ledger database at {self._db_path} has unsupported older schema version ({meta_version})"
                )
            missing_v1_triggers = _V1_EXPECTED_TRIGGERS - triggers
            if missing_v1_triggers:
                raise SchemaVersionError(
                    f"Ledger v{meta_version} database at {self._db_path} is missing required triggers "
                    f"and cannot be migrated safely: {sorted(missing_v1_triggers)}"
                )
            if allow_migratable:
                return meta_version
            raise SchemaVersionError(
                f"Ledger database at {self._db_path} is at schema version {meta_version} "
                f"(current version is {SCHEMA_VERSION}); call initialize() to safely migrate"
            )

        missing_triggers = _EXPECTED_TRIGGERS - triggers
        if missing_triggers:
            raise SchemaVersionError(
                f"Ledger database at {self._db_path} is missing required integrity/immutability triggers: "
                f"{sorted(missing_triggers)}"
            )
        return meta_version

    def _validate_existing_forecasts_for_v2_migration(self, conn: sqlite3.Connection) -> None:
        """Validate existing v1 forecasts against v2 integrity and eligibility rules before upgrading.

        Reuses ``_validate_forecast_payload`` and ``_evaluate_forecast_eligibility`` so no
        invalid legacy forecast can silently retain prospective eligibility after migration.
        Historical rows are never rewritten or deleted; any violation aborts the migration
        transaction with actionable diagnostics naming all affected forecast IDs and reasons.
        """
        rows = conn.execute(
            "SELECT * FROM forecasts ORDER BY recorded_at_utc ASC, forecast_id ASC"
        ).fetchall()
        violations: list[str] = []

        for row in rows:
            fid = str(row["forecast_id"])
            stored_elig = str(row["eligibility_status"])
            try:
                raw_manifest = json.loads(row["model_artifact_manifest_json"])
                if not isinstance(raw_manifest, list):
                    raise ForecastValidationError("model_artifact_manifest_json must decode to a JSON array")
                manifest_entries: list[ArtifactDigest] = []
                for item in raw_manifest:
                    if not isinstance(item, Mapping):
                        raise ForecastValidationError("Artifact manifest entry must be a JSON object")
                    manifest_entries.append(
                        ArtifactDigest(
                            name=item.get("name"),  # type: ignore[arg-type]
                            present=item.get("present"),  # type: ignore[arg-type]
                            size_bytes=item.get("size_bytes"),  # type: ignore[arg-type]
                            sha256=item.get("sha256"),  # type: ignore[arg-type]
                        )
                    )
                validated_manifest = validate_artifact_manifest(tuple(manifest_entries))

                rec = self._row_to_forecast(row)
                sub = ForecastSubmission(
                    event=EventRef(
                        event_name=rec.event_name,
                        scheduled_date=rec.scheduled_date,
                        event_start_utc=rec.event_start_utc,
                        event_source_ref=rec.event_source_ref,
                        event_id=rec.event_id,
                    ),
                    fighter_a=FighterEntry(
                        fighter_id=rec.fighter_a_id,
                        display_name=rec.fighter_a_name,
                        resolution_status=rec.fighter_a_resolution_status,
                        prior_fights=rec.fighter_a_prior_fights,
                        resolution_reason=rec.fighter_a_resolution_reason,
                    ),
                    fighter_b=FighterEntry(
                        fighter_id=rec.fighter_b_id,
                        display_name=rec.fighter_b_name,
                        resolution_status=rec.fighter_b_resolution_status,
                        prior_fights=rec.fighter_b_prior_fights,
                        resolution_reason=rec.fighter_b_resolution_reason,
                    ),
                    context=BoutContext(
                        weight_class=rec.weight_class,
                        scheduled_rounds=rec.scheduled_rounds,
                        is_title=rec.is_title,
                    ),
                    prob_a=rec.prob_a,
                    prob_b=rec.prob_b,
                    provenance=ModelProvenance(
                        model_artifact_fingerprint=rec.model_artifact_fingerprint,
                        artifacts=validated_manifest,
                        model_type=rec.model_type,
                        model_version=rec.model_version,
                        data_source_commit=rec.data_source_commit,
                        latest_historical_fight_date=rec.latest_historical_fight_date,
                        predictor_as_of_date=rec.predictor_as_of_date,
                        model_trained_at_utc=rec.model_trained_at_utc,
                        app_git_revision=rec.app_git_revision,
                    ),
                    method_overall=rec.method_overall,
                    joint_a=rec.joint_a,
                    joint_b=rec.joint_b,
                    given_a_wins=rec.given_a_wins,
                    given_b_wins=rec.given_b_wins,
                    round_distance_prob=rec.round_distance_prob,
                    round_probs=rec.round_probs,
                    is_historical_replay=rec.is_historical_replay,
                )

                payload = _validate_forecast_payload(sub)
                recorded_dt = _validate_aware_utc_datetime(rec.recorded_at_utc, "recorded_at_utc")
                expected_status, expected_reason, _ = _evaluate_forecast_eligibility(payload, recorded_dt)
                if (
                    rec.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
                    and expected_status is not EligibilityStatus.PROSPECTIVE_ELIGIBLE
                ):
                    violations.append(
                        f"{fid}: stored as 'prospective_eligible' but excluded under v2 rules ({expected_reason})"
                    )
            except (
                ForecastValidationError,
                ModelProvenanceError,
                KeyError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                kind = "prospective" if stored_elig == EligibilityStatus.PROSPECTIVE_ELIGIBLE.value else "historical"
                violations.append(f"{fid}: invalid {kind} forecast ({exc})")

        if violations:
            detail = "; ".join(violations)
            raise SchemaVersionError(
                f"Cannot migrate v1 database at {self._db_path} to v2: "
                f"{len(violations)} forecast record(s) fail v2 integrity/eligibility validation "
                f"(historical records are immutable and were not modified): {detail}"
            )

    def _migrate_v1_to_v2(self, conn: sqlite3.Connection, now_iso: str) -> None:
        """Atomically upgrade a validated v1 ledger database to v2 without mutating historical records."""
        # 1. Verify existing historical forecasts satisfy v2 integrity and prospective eligibility rules.
        self._validate_existing_forecasts_for_v2_migration(conn)

        # 2. Verify any existing opponent_replaced outcomes with replacement_matchup_id satisfy v2 invariants.
        invalid_repl = conn.execute(
            """
            SELECT o.outcome_id
            FROM outcomes o
            JOIN matchups orig ON orig.matchup_id = o.matchup_id
            LEFT JOIN matchups repl ON repl.matchup_id = o.replacement_matchup_id
            WHERE o.replacement_matchup_id IS NOT NULL
              AND (
                  repl.matchup_id IS NULL
                  OR repl.matchup_id = orig.matchup_id
                  OR repl.event_id <> orig.event_id
                  OR (
                      (orig.canonical_fighter_1_id IN (repl.canonical_fighter_1_id, repl.canonical_fighter_2_id))
                      +
                      (orig.canonical_fighter_2_id IN (repl.canonical_fighter_1_id, repl.canonical_fighter_2_id))
                  ) <> 1
              )
            """
        ).fetchall()
        if invalid_repl:
            bad_ids = [r["outcome_id"] for r in invalid_repl]
            raise SchemaVersionError(
                f"Cannot migrate v1 database to v2: existing outcomes contain invalid replacement_matchup_id "
                f"links ({bad_ids})"
            )

        for trig in _V2_UPGRADED_TRIGGERS:
            conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
        for stmt in _TRIGGER_STATEMENTS:
            conn.execute(stmt)
        conn.execute(
            "UPDATE schema_meta SET schema_version = ?, updated_at_utc = ? WHERE id = 1",
            (SCHEMA_VERSION, now_iso),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def initialize(self) -> int:
        """Explicitly create, verify, or safely migrate the ledger database to the current schema.

        Safe and idempotent on an already-initialized database of the current version.
        Safely migrates v1 databases to v2 in an explicit transaction while preserving all
        existing records. Rejects unsupported newer schema versions without modifying them.
        """
        # Validate clock before creating directories or files on disk.
        self._now_utc()
        conn = self._connect_for_init()
        try:
            # Verify before switching journal mode so unsupported newer DBs are never mutated.
            existing = self._inspect_schema_version(conn, allow_empty=True, allow_migratable=True)
            if existing == SCHEMA_VERSION:
                return existing

            for attempt in range(_MAX_LOCK_RETRIES):
                try:
                    conn.execute("PRAGMA journal_mode = WAL")
                    conn.execute("PRAGMA synchronous = FULL")
                    break
                except sqlite3.OperationalError as exc:
                    if _is_busy_error(exc) and attempt + 1 < _MAX_LOCK_RETRIES:
                        time.sleep(0.01 * (attempt + 1))
                        continue
                    raise

            with self._transaction(conn, immediate=True):
                rechecked = self._inspect_schema_version(conn, allow_empty=True, allow_migratable=True)
                if rechecked == SCHEMA_VERSION:
                    return rechecked
                now_iso = self._now_utc().isoformat()
                if rechecked == 1:
                    self._migrate_v1_to_v2(conn, now_iso)
                    return SCHEMA_VERSION
                for stmt in _SCHEMA_STATEMENTS:
                    conn.execute(stmt)
                conn.execute(
                    """
                    INSERT INTO schema_meta (id, schema_version, created_at_utc, updated_at_utc)
                    VALUES (1, ?, ?, ?)
                    """,
                    (SCHEMA_VERSION, now_iso, now_iso),
                )
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return SCHEMA_VERSION
        finally:
            conn.close()

    def schema_version(self) -> int:
        """Return the validated schema version of an initialized ledger database."""
        conn = self._connect_existing()
        try:
            version = self._inspect_schema_version(conn, allow_empty=False)
            assert version is not None
            return version
        finally:
            conn.close()

    def inspect_status(self) -> LedgerStatus:
        """Inspect ledger existence, accessibility, and schema state without creating or modifying files."""
        if self._db_path.is_dir():
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Configured ledger path is a directory, not a SQLite file: {self._db_path}",
                writable=False,
            )
        if not self._db_path.exists():
            return LedgerStatus(
                state=LedgerState.UNINITIALIZED,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Local forecast ledger has not been initialized yet ({self._db_path}).",
                writable=True,
            )
        if not self._db_path.is_file():
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Configured ledger path is not a regular file: {self._db_path}",
                writable=False,
            )
        if not os.access(self._db_path, os.R_OK):
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Ledger database file is not readable: {self._db_path}",
                writable=False,
            )
        writable = os.access(self._db_path, os.W_OK) and os.access(self._db_path.parent, os.W_OK)
        if not writable:
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=(
                    f"Ledger database or its parent directory is not writable: {self._db_path}. "
                    "Check filesystem permissions before recording."
                ),
                writable=False,
            )

        try:
            conn = self._connect_existing()
        except (sqlite3.Error, OSError) as exc:
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Could not open ledger database at {self._db_path}: {exc}",
                writable=False,
            )

        try:
            version = self._inspect_schema_version(conn, allow_empty=True, allow_migratable=True)
        except UnsupportedSchemaVersionError as exc:
            return LedgerStatus(
                state=LedgerState.UNSUPPORTED_VERSION,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=str(exc),
                writable=False,
            )
        except SchemaVersionError as exc:
            return LedgerStatus(
                state=LedgerState.INVALID_SCHEMA,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=str(exc),
                writable=False,
            )
        except (sqlite3.Error, OSError) as exc:
            return LedgerStatus(
                state=LedgerState.INACCESSIBLE,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Ledger file at {self._db_path} is not a valid readable SQLite database: {exc}",
                writable=False,
            )
        finally:
            conn.close()

        if version is None:
            return LedgerStatus(
                state=LedgerState.UNINITIALIZED,
                db_path=self._db_path,
                schema_version=None,
                target_schema_version=SCHEMA_VERSION,
                message=f"Ledger file at {self._db_path} is empty and requires explicit initialization.",
                writable=True,
            )
        if version < SCHEMA_VERSION:
            return LedgerStatus(
                state=LedgerState.NEEDS_MIGRATION,
                db_path=self._db_path,
                schema_version=version,
                target_schema_version=SCHEMA_VERSION,
                message=(
                    f"Ledger database at {self._db_path} uses schema v{version}; "
                    f"explicit migration to v{SCHEMA_VERSION} is required before use."
                ),
                writable=True,
            )
        return LedgerStatus(
            state=LedgerState.READY,
            db_path=self._db_path,
            schema_version=version,
            target_schema_version=SCHEMA_VERSION,
            message=f"Local forecast ledger ready (schema v{version}).",
            writable=True,
        )

    # ------------------------------------------------------------------ forecasts
    def _record_payload_in_tx(
        self,
        conn: sqlite3.Connection,
        payload: _ValidatedForecastPayload,
        *,
        batch_recorded_at_utc: datetime | None = None,
        expected_head_forecast_id: Any = _UNSET,
    ) -> tuple[ForecastWriteResult, datetime | None]:
        """Insert or deduplicate one validated forecast inside an active ``BEGIN IMMEDIATE`` transaction."""
        existing_event = conn.execute(
            "SELECT scheduled_date FROM events WHERE event_id = ?",
            (payload.event_id,),
        ).fetchone()
        if existing_event is not None and existing_event["scheduled_date"] != payload.scheduled_date.isoformat():
            raise ForecastValidationError(
                f"Event {payload.event_id!r} already exists with scheduled_date "
                f"{existing_event['scheduled_date']!r}, cannot record conflicting date "
                f"{payload.scheduled_date.isoformat()!r}"
            )

        latest_row = conn.execute(
            """
            SELECT * FROM forecasts
            WHERE matchup_id = ?
            ORDER BY revision_number DESC
            LIMIT 1
            """,
            (payload.matchup_id,),
        ).fetchone()

        if latest_row is not None and latest_row["dedup_fingerprint"] == payload.dedup_fingerprint:
            return (
                ForecastWriteResult(
                    record=self._row_to_forecast(latest_row),
                    created=False,
                    deduplicated=True,
                ),
                batch_recorded_at_utc,
            )

        if expected_head_forecast_id is not _UNSET:
            actual_head_id = None if latest_row is None else str(latest_row["forecast_id"])
            actual_rev = None if latest_row is None else int(latest_row["revision_number"])
            if actual_head_id != expected_head_forecast_id:
                raise StaleRevisionConflictError(
                    f"Matchup {payload.matchup_id!r} changed between preview and confirmation "
                    f"(expected head forecast_id={expected_head_forecast_id!r}, "
                    f"found {actual_head_id!r}, rev={actual_rev!r}). "
                    "Refresh the preview before recording.",
                    matchup_id=payload.matchup_id,
                    expected_head_forecast_id=expected_head_forecast_id,
                    actual_head_forecast_id=actual_head_id,
                    actual_revision_number=actual_rev,
                )

        # Generate authoritative recording timestamp and eligibility inside the write lock.
        recorded_at_utc = batch_recorded_at_utc if batch_recorded_at_utc is not None else self._now_utc()
        eligibility_status, exclusion_reason, is_replay = _evaluate_forecast_eligibility(
            payload, recorded_at_utc
        )
        now_iso = recorded_at_utc.isoformat()

        if existing_event is None:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.event_id,
                    payload.event_name,
                    payload.scheduled_date.isoformat(),
                    payload.event_start_utc.isoformat() if payload.event_start_utc is not None else None,
                    payload.event_source_ref,
                    now_iso,
                ),
            )

        existing_matchup = conn.execute(
            "SELECT matchup_id FROM matchups WHERE matchup_id = ?",
            (payload.matchup_id,),
        ).fetchone()
        if existing_matchup is None:
            conn.execute(
                """
                INSERT INTO matchups (
                    matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    payload.matchup_id,
                    payload.event_id,
                    payload.canonical_fighter_1_id,
                    payload.canonical_fighter_2_id,
                    now_iso,
                ),
            )

        forecast_id = f"fc_{uuid.uuid4().hex}"
        revision_number = 1 if latest_row is None else int(latest_row["revision_number"]) + 1
        supersedes_id = None if latest_row is None else str(latest_row["forecast_id"])

        m_ov = payload.method_overall
        j_a = payload.joint_a
        j_b = payload.joint_b
        g_a = payload.given_a_wins
        g_b = payload.given_b_wins

        conn.execute(
            """
            INSERT INTO forecasts (
                forecast_id, forecast_format_version, recorded_at_utc,
                event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                fighter_a_resolution_status, fighter_b_resolution_status,
                fighter_a_resolution_reason, fighter_b_resolution_reason,
                fighter_a_prior_fights, fighter_b_prior_fights,
                fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                weight_class, canonical_weight_class, scheduled_rounds, is_title,
                prob_a, prob_b,
                method_overall_ko_tko, method_overall_sub, method_overall_dec,
                joint_a_ko_tko, joint_a_sub, joint_a_dec,
                joint_b_ko_tko, joint_b_sub, joint_b_dec,
                given_a_ko_tko, given_a_sub, given_a_dec,
                given_b_ko_tko, given_b_sub, given_b_dec,
                round_distance_prob, round_probs_json,
                data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                model_trained_at_utc, model_artifact_fingerprint, model_artifact_manifest_json,
                model_type, model_version, app_git_revision,
                eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                is_historical_replay,
                revision_number, supersedes_forecast_id, dedup_fingerprint
            ) VALUES (
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?,
                ?, ?, ?
            )
            """,
            (
                forecast_id,
                payload.forecast_format_version,
                now_iso,
                payload.event_id,
                payload.event_name,
                payload.scheduled_date.isoformat(),
                payload.event_start_utc.isoformat() if payload.event_start_utc is not None else None,
                payload.event_source_ref,
                payload.matchup_id,
                payload.fighter_a_id,
                payload.fighter_b_id,
                payload.fighter_a_name,
                payload.fighter_b_name,
                payload.original_orientation.value,
                payload.fighter_a_resolution_status.value,
                payload.fighter_b_resolution_status.value,
                payload.fighter_a_resolution_reason,
                payload.fighter_b_resolution_reason,
                payload.fighter_a_prior_fights,
                payload.fighter_b_prior_fights,
                payload.fighter_a_history_cohort.value,
                payload.fighter_b_history_cohort.value,
                payload.matchup_cohort.value,
                payload.weight_class,
                payload.canonical_weight_class,
                payload.scheduled_rounds,
                1 if payload.is_title else 0,
                payload.prob_a,
                payload.prob_b,
                None if m_ov is None else m_ov["KO/TKO"],
                None if m_ov is None else m_ov["SUB"],
                None if m_ov is None else m_ov["DEC"],
                None if j_a is None else j_a["KO/TKO"],
                None if j_a is None else j_a["SUB"],
                None if j_a is None else j_a["DEC"],
                None if j_b is None else j_b["KO/TKO"],
                None if j_b is None else j_b["SUB"],
                None if j_b is None else j_b["DEC"],
                None if g_a is None else g_a["KO/TKO"],
                None if g_a is None else g_a["SUB"],
                None if g_a is None else g_a["DEC"],
                None if g_b is None else g_b["KO/TKO"],
                None if g_b is None else g_b["SUB"],
                None if g_b is None else g_b["DEC"],
                payload.round_distance_prob,
                None if payload.round_probs is None else json.dumps(list(payload.round_probs), separators=(",", ":")),
                payload.data_source_commit,
                payload.latest_historical_fight_date.isoformat(),
                payload.predictor_as_of_date.isoformat(),
                payload.model_trained_at_utc.isoformat() if payload.model_trained_at_utc is not None else None,
                payload.model_artifact_fingerprint,
                payload.model_artifact_manifest_json,
                payload.model_type,
                payload.model_version,
                payload.app_git_revision,
                eligibility_status.value,
                exclusion_reason,
                payload.eligibility_cutoff_utc.isoformat(),
                payload.eligibility_cutoff_source.value,
                1 if is_replay else 0,
                revision_number,
                supersedes_id,
                payload.dedup_fingerprint,
            ),
        )

        inserted = conn.execute(
            "SELECT * FROM forecasts WHERE forecast_id = ?",
            (forecast_id,),
        ).fetchone()
        assert inserted is not None
        return (
            ForecastWriteResult(
                record=self._row_to_forecast(inserted),
                created=True,
                deduplicated=False,
            ),
            recorded_at_utc,
        )

    def record_forecast(
        self,
        submission: ForecastSubmission,
        *,
        expected_head_forecast_id: Any = _UNSET,
    ) -> ForecastWriteResult:
        """Validate and append a forecast revision, deduplicating identical head retries atomically.

        Non-temporal validation runs outside the write lock. For new forecast rows,
        the authoritative ``recorded_at_utc`` and eligibility decision are computed
        inside the acquired ``BEGIN IMMEDIATE`` write transaction.

        When ``expected_head_forecast_id`` is provided (``None`` for a new matchup or
        the previewed head ``forecast_id``), a materially different concurrent revision
        raises ``StaleRevisionConflictError`` rather than creating an unintended
        superseding revision.
        """
        payload = _validate_forecast_payload(submission)
        if expected_head_forecast_id is not _UNSET and expected_head_forecast_id is not None:
            expected_head_forecast_id = _validate_fighter_id(
                expected_head_forecast_id, "expected_head_forecast_id"
            )

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=True):
                self._inspect_schema_version(conn, allow_empty=False)
                result, _ = self._record_payload_in_tx(
                    conn,
                    payload,
                    expected_head_forecast_id=expected_head_forecast_id,
                )
                return result
        finally:
            conn.close()

    def record_forecasts_batch(
        self,
        submissions: Sequence[ForecastSubmission],
        *,
        expected_head_forecast_ids: Mapping[str, str | None] | None = None,
    ) -> ForecastBatchWriteResult:
        """Atomically validate and record a batch of forecasts inside one write transaction.

        All non-temporal validation—including checking for conflicting submissions targeting
        the same ``matchup_id`` or conflicting event dates—runs before acquiring the SQLite
        write lock. Identical repeated submissions within a batch or against the current head
        deduplicate cleanly. Any validation, stale-revision conflict, integrity, or storage
        failure rolls back every newly inserted row in the batch while preserving all
        previously committed historical records.
        """
        if isinstance(submissions, (str, bytes)) or not isinstance(submissions, Sequence):
            raise ForecastValidationError("submissions must be a non-empty sequence of ForecastSubmission")
        submission_list = tuple(submissions)
        if not submission_list:
            raise ForecastValidationError("Batch must contain at least one forecast submission")

        validated_expected: dict[str, str | None] | None = None
        if expected_head_forecast_ids is not None:
            if not isinstance(expected_head_forecast_ids, Mapping):
                raise ForecastValidationError("expected_head_forecast_ids must be a mapping or None")
            validated_expected = {}
            for raw_mu_id, raw_head_id in expected_head_forecast_ids.items():
                mu_id = _validate_fighter_id(raw_mu_id, "expected_head_forecast_ids key")
                if raw_head_id is None:
                    validated_expected[mu_id] = None
                else:
                    validated_expected[mu_id] = _validate_fighter_id(
                        raw_head_id, f"expected_head_forecast_ids[{mu_id!r}]"
                    )

        payloads = [_validate_forecast_payload(sub) for sub in submission_list]

        seen_events: dict[str, date] = {}
        seen_matchups: dict[str, str] = {}
        for payload in payloads:
            prev_date = seen_events.get(payload.event_id)
            if prev_date is not None and prev_date != payload.scheduled_date:
                raise ForecastValidationError(
                    f"Batch contains conflicting scheduled dates for event {payload.event_id!r}: "
                    f"{prev_date.isoformat()!r} vs {payload.scheduled_date.isoformat()!r}"
                )
            seen_events[payload.event_id] = payload.scheduled_date

            prev_fp = seen_matchups.get(payload.matchup_id)
            if prev_fp is not None and prev_fp != payload.dedup_fingerprint:
                raise ForecastValidationError(
                    f"Batch contains conflicting submissions for matchup {payload.matchup_id!r} "
                    f"({payload.fighter_a_name} vs. {payload.fighter_b_name}); "
                    "cannot record multiple conflicting forecasts for the same matchup in one batch"
                )
            seen_matchups[payload.matchup_id] = payload.dedup_fingerprint

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=True):
                self._inspect_schema_version(conn, allow_empty=False)
                batch_recorded_at: datetime | None = None
                results: list[ForecastWriteResult] = []
                for payload in payloads:
                    expected_head: Any = _UNSET
                    if validated_expected is not None and payload.matchup_id in validated_expected:
                        expected_head = validated_expected[payload.matchup_id]
                    res, batch_recorded_at = self._record_payload_in_tx(
                        conn,
                        payload,
                        batch_recorded_at_utc=batch_recorded_at,
                        expected_head_forecast_id=expected_head,
                    )
                    results.append(res)
                return ForecastBatchWriteResult(
                    results=tuple(results),
                    recorded_at_utc=None if batch_recorded_at is None else batch_recorded_at.isoformat(),
                )
        finally:
            conn.close()

    def get_forecast(self, forecast_id: str) -> ForecastRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute(
                    "SELECT * FROM forecasts WHERE forecast_id = ?",
                    (forecast_id,),
                ).fetchone()
                return None if row is None else self._row_to_forecast(row)
        finally:
            conn.close()

    def get_matchup_forecasts(self, matchup_id: str) -> list[ForecastRecord]:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                rows = conn.execute(
                    "SELECT * FROM forecasts WHERE matchup_id = ? ORDER BY revision_number ASC",
                    (matchup_id,),
                ).fetchall()
                return [self._row_to_forecast(r) for r in rows]
        finally:
            conn.close()

    def get_latest_forecast(self, matchup_id: str) -> ForecastRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute(
                    "SELECT * FROM forecasts WHERE matchup_id = ? ORDER BY revision_number DESC LIMIT 1",
                    (matchup_id,),
                ).fetchone()
                return None if row is None else self._row_to_forecast(row)
        finally:
            conn.close()

    def get_latest_forecasts_for_matchups(self, matchup_ids: Sequence[str]) -> dict[str, ForecastRecord]:
        """Fetch the latest persisted forecast revision for each requested ``matchup_id`` in one read transaction."""
        unique_ids = list(dict.fromkeys(str(m) for m in matchup_ids if m))
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                if not unique_ids:
                    return {}
                placeholders = ", ".join("?" for _ in unique_ids)
                rows = conn.execute(
                    f"""
                    WITH heads AS (
                        SELECT matchup_id, MAX(revision_number) AS max_rev
                        FROM forecasts
                        WHERE matchup_id IN ({placeholders})
                        GROUP BY matchup_id
                    )
                    SELECT f.*
                    FROM forecasts f
                    JOIN heads h ON f.matchup_id = h.matchup_id AND f.revision_number = h.max_rev
                    """,
                    tuple(unique_ids),
                ).fetchall()
                return {str(r["matchup_id"]): self._row_to_forecast(r) for r in rows}
        finally:
            conn.close()

    def query_forecast_history(
        self,
        *,
        event_id: str | None = None,
        matchup_id: str | None = None,
        fighter_query: str | None = None,
        eligibility_status: EligibilityStatus | str | None = None,
        matchup_cohort: MatchupCohort | str | None = None,
        current_only: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> ForecastHistoryPage:
        """Query bounded, deterministically ordered forecast history with current/superseded flags.

        When ``matchup_id`` is provided, the ``heads`` CTE is scoped to that matchup and rows
        are deterministically ordered newest-revision-first (``revision_number DESC, forecast_id ASC``)
        with SQLite-level ``LIMIT``/``OFFSET`` pagination so full revision chains are never loaded
        just to render a single page.
        """
        if _is_bool_like(limit) or not isinstance(limit, numbers.Integral) or int(limit) < 1 or int(limit) > 500:
            raise LedgerError(f"limit must be an integer between 1 and 500, got {limit!r}")
        if _is_bool_like(offset) or not isinstance(offset, numbers.Integral) or int(offset) < 0:
            raise LedgerError(f"offset must be a non-negative integer, got {offset!r}")
        lim = int(limit)
        off = int(offset)

        cte_params: list[Any] = []
        clauses: list[str] = []
        params: list[Any] = []
        if matchup_id is not None:
            clean_mu = _validate_fighter_id(matchup_id, "matchup_id", exc_cls=LedgerError)
            cte_where = "WHERE matchup_id = ?"
            cte_params.append(clean_mu)
            clauses.append("f.matchup_id = ?")
            params.append(clean_mu)
        else:
            cte_where = ""

        if event_id is not None:
            clauses.append("f.event_id = ?")
            params.append(event_id)
        if fighter_query is not None:
            cleaned_q = _collapse_spaces(fighter_query)
            if cleaned_q:
                escaped = cleaned_q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                pattern = f"%{escaped}%"
                clauses.append(
                    "("
                    "LOWER(f.fighter_a_name) LIKE LOWER(?) ESCAPE '\\' "
                    "OR LOWER(f.fighter_b_name) LIKE LOWER(?) ESCAPE '\\' "
                    "OR LOWER(f.fighter_a_id) LIKE LOWER(?) ESCAPE '\\' "
                    "OR LOWER(f.fighter_b_id) LIKE LOWER(?) ESCAPE '\\'"
                    ")"
                )
                params.extend([pattern, pattern, pattern, pattern])
        if eligibility_status is not None:
            status_val = (
                eligibility_status.value
                if isinstance(eligibility_status, EligibilityStatus)
                else EligibilityStatus(eligibility_status).value
            )
            clauses.append("f.eligibility_status = ?")
            params.append(status_val)
        if matchup_cohort is not None:
            cohort_val = (
                matchup_cohort.value
                if isinstance(matchup_cohort, MatchupCohort)
                else MatchupCohort(matchup_cohort).value
            )
            clauses.append("f.matchup_cohort = ?")
            params.append(cohort_val)
        if current_only is True:
            clauses.append("f.revision_number = h.max_rev")
        elif current_only is False:
            clauses.append("f.revision_number < h.max_rev")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cte = (
            "WITH heads AS ("
            f"SELECT matchup_id, MAX(revision_number) AS max_rev "
            f"FROM forecasts {cte_where} GROUP BY matchup_id"
            ") "
        )
        order_by = (
            "f.revision_number DESC, f.forecast_id ASC"
            if matchup_id is not None
            else (
                "f.recorded_at_utc DESC, "
                "f.scheduled_date DESC, "
                "f.event_id ASC, "
                "f.matchup_id ASC, "
                "f.revision_number DESC, "
                "f.forecast_id ASC"
            )
        )

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                total_all = int(conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0])
                total_matching = int(
                    conn.execute(
                        f"{cte} SELECT COUNT(*) FROM forecasts f JOIN heads h ON f.matchup_id = h.matchup_id {where}",
                        tuple(cte_params + params),
                    ).fetchone()[0]
                )
                rows = conn.execute(
                    f"""
                    {cte}
                    SELECT f.*, h.max_rev AS latest_revision_number
                    FROM forecasts f
                    JOIN heads h ON f.matchup_id = h.matchup_id
                    {where}
                    ORDER BY {order_by}
                    LIMIT ? OFFSET ?
                    """,
                    tuple(cte_params + params + [lim, off]),
                ).fetchall()
                entries = tuple(
                    ForecastHistoryEntry(
                        record=self._row_to_forecast(r),
                        is_current_revision=(int(r["revision_number"]) == int(r["latest_revision_number"])),
                        latest_revision_number=int(r["latest_revision_number"]),
                    )
                    for r in rows
                )
                return ForecastHistoryPage(
                    entries=entries,
                    total_count=total_matching,
                    total_ledger_forecasts=total_all,
                    limit=lim,
                    offset=off,
                )
        finally:
            conn.close()

    def list_events(self) -> list[EventRecord]:
        """List all persisted events in deterministic newest-date-first order."""
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                rows = conn.execute(
                    "SELECT * FROM events ORDER BY scheduled_date DESC, event_id ASC"
                ).fetchall()
                return [
                    EventRecord(
                        event_id=r["event_id"],
                        event_name=r["event_name"],
                        scheduled_date=r["scheduled_date"],
                        event_start_utc=r["event_start_utc"],
                        event_source_ref=r["event_source_ref"],
                        created_at_utc=r["created_at_utc"],
                    )
                    for r in rows
                ]
        finally:
            conn.close()

    def list_forecasts(
        self,
        *,
        event_id: str | None = None,
        matchup_id: str | None = None,
        eligibility_status: EligibilityStatus | str | None = None,
        matchup_cohort: MatchupCohort | str | None = None,
    ) -> list[ForecastRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if event_id is not None:
            clauses.append("event_id = ?")
            params.append(event_id)
        if matchup_id is not None:
            clauses.append("matchup_id = ?")
            params.append(matchup_id)
        if eligibility_status is not None:
            status_val = (
                eligibility_status.value
                if isinstance(eligibility_status, EligibilityStatus)
                else EligibilityStatus(eligibility_status).value
            )
            clauses.append("eligibility_status = ?")
            params.append(status_val)
        if matchup_cohort is not None:
            cohort_val = (
                matchup_cohort.value
                if isinstance(matchup_cohort, MatchupCohort)
                else MatchupCohort(matchup_cohort).value
            )
            clauses.append("matchup_cohort = ?")
            params.append(cohort_val)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM forecasts {where} ORDER BY recorded_at_utc ASC, matchup_id ASC, revision_number ASC"

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                rows = conn.execute(sql, tuple(params)).fetchall()
                return [self._row_to_forecast(r) for r in rows]
        finally:
            conn.close()

    def get_event(self, event_id: str) -> EventRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
                if row is None:
                    return None
                return EventRecord(
                    event_id=row["event_id"],
                    event_name=row["event_name"],
                    scheduled_date=row["scheduled_date"],
                    event_start_utc=row["event_start_utc"],
                    event_source_ref=row["event_source_ref"],
                    created_at_utc=row["created_at_utc"],
                )
        finally:
            conn.close()

    def get_matchup(self, matchup_id: str) -> MatchupRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute("SELECT * FROM matchups WHERE matchup_id = ?", (matchup_id,)).fetchone()
                if row is None:
                    return None
                return MatchupRecord(
                    matchup_id=row["matchup_id"],
                    event_id=row["event_id"],
                    canonical_fighter_1_id=row["canonical_fighter_1_id"],
                    canonical_fighter_2_id=row["canonical_fighter_2_id"],
                    created_at_utc=row["created_at_utc"],
                )
        finally:
            conn.close()

    def list_matchups(self, *, event_id: str | None = None) -> list[MatchupRecord]:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                if event_id is not None:
                    rows = conn.execute(
                        "SELECT * FROM matchups WHERE event_id = ? ORDER BY matchup_id ASC",
                        (event_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM matchups ORDER BY event_id ASC, matchup_id ASC"
                    ).fetchall()
                return [
                    MatchupRecord(
                        matchup_id=r["matchup_id"],
                        event_id=r["event_id"],
                        canonical_fighter_1_id=r["canonical_fighter_1_id"],
                        canonical_fighter_2_id=r["canonical_fighter_2_id"],
                        created_at_utc=r["created_at_utc"],
                    )
                    for r in rows
                ]
        finally:
            conn.close()

    # ------------------------------------------------------------------ outcomes
    def record_outcome(
        self,
        submission: OutcomeSubmission,
        *,
        expected_head_outcome_id: Any = _UNSET,
        expected_head_forecast_id: Any = _UNSET,
        expected_replacement_head_outcome_id: Any = _UNSET,
        expected_replacement_head_forecast_id: Any = _UNSET,
        enforce_temporal_safeguards: bool = False,
        enforce_correction_policy: bool = False,
        enforce_scheduled_rounds: bool = False,
    ) -> OutcomeWriteResult:
        """Validate and append an outcome (or outcome correction) for an existing matchup.

        Non-temporal validation runs outside the write lock. Inside the acquired
        ``BEGIN IMMEDIATE`` write transaction, this method revalidates optimistic concurrency
        expectations for both the target matchup and (when linked) its replacement matchup
        (distinguishing an explicitly expected absent outcome ``None`` from an unspecified
        expectation), enforces optional scheduled-round/correction/temporal safeguards against
        the authoritative in-transaction UTC clock, and preserves existing idempotency guarantees.
        """
        payload = _validate_outcome_payload(submission)
        if expected_head_outcome_id is not _UNSET and expected_head_outcome_id is not None:
            expected_head_outcome_id = _validate_fighter_id(
                expected_head_outcome_id, "expected_head_outcome_id", exc_cls=OutcomeValidationError
            )
        if expected_head_forecast_id is not _UNSET and expected_head_forecast_id is not None:
            expected_head_forecast_id = _validate_fighter_id(
                expected_head_forecast_id, "expected_head_forecast_id", exc_cls=OutcomeValidationError
            )
        if (
            expected_replacement_head_outcome_id is not _UNSET
            or expected_replacement_head_forecast_id is not _UNSET
        ):
            if payload.replacement_matchup_id is None:
                raise OutcomeValidationError(
                    "expected_replacement_head_outcome_id and expected_replacement_head_forecast_id "
                    "may only be specified when replacement_matchup_id is set."
                )
        if (
            expected_replacement_head_outcome_id is not _UNSET
            and expected_replacement_head_outcome_id is not None
        ):
            expected_replacement_head_outcome_id = _validate_fighter_id(
                expected_replacement_head_outcome_id,
                "expected_replacement_head_outcome_id",
                exc_cls=OutcomeValidationError,
            )
        if (
            expected_replacement_head_forecast_id is not _UNSET
            and expected_replacement_head_forecast_id is not None
        ):
            expected_replacement_head_forecast_id = _validate_fighter_id(
                expected_replacement_head_forecast_id,
                "expected_replacement_head_forecast_id",
                exc_cls=OutcomeValidationError,
            )

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=True):
                self._inspect_schema_version(conn, allow_empty=False)

                matchup_row = conn.execute(
                    """
                    SELECT
                        m.matchup_id,
                        m.event_id,
                        m.canonical_fighter_1_id,
                        m.canonical_fighter_2_id,
                        e.scheduled_date,
                        e.event_start_utc
                    FROM matchups m
                    JOIN events e ON e.event_id = m.event_id
                    WHERE m.matchup_id = ?
                    """,
                    (payload.matchup_id,),
                ).fetchone()
                if matchup_row is None:
                    raise MatchupNotFoundError(f"Cannot record outcome: unknown matchup_id {payload.matchup_id!r}")

                participants = {
                    str(matchup_row["canonical_fighter_1_id"]),
                    str(matchup_row["canonical_fighter_2_id"]),
                }
                if payload.outcome_status is OutcomeStatus.WIN and payload.winner_fighter_id not in participants:
                    raise OutcomeValidationError(
                        f"winner_fighter_id {payload.winner_fighter_id!r} is not a participant in matchup "
                        f"{payload.matchup_id!r} (expected one of {sorted(participants)})"
                    )

                if payload.replacement_matchup_id is not None:
                    repl = conn.execute(
                        "SELECT matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id FROM matchups WHERE matchup_id = ?",
                        (payload.replacement_matchup_id,),
                    ).fetchone()
                    if repl is None:
                        raise MatchupNotFoundError(
                            f"replacement_matchup_id {payload.replacement_matchup_id!r} does not exist in matchups"
                        )
                    if str(repl["event_id"]) != str(matchup_row["event_id"]):
                        raise OutcomeValidationError(
                            f"replacement_matchup_id {payload.replacement_matchup_id!r} belongs to event "
                            f"{repl['event_id']!r}, expected same event as matchup {payload.matchup_id!r} "
                            f"({matchup_row['event_id']!r})"
                        )
                    repl_participants = {
                        str(repl["canonical_fighter_1_id"]),
                        str(repl["canonical_fighter_2_id"]),
                    }
                    shared = participants & repl_participants
                    if len(shared) != 1:
                        raise OutcomeValidationError(
                            f"replacement_matchup_id {payload.replacement_matchup_id!r} must share exactly one "
                            f"fighter identity with matchup {payload.matchup_id!r} (shared={sorted(shared)})"
                        )

                latest_fc_row = conn.execute(
                    """
                    SELECT forecast_id, revision_number, scheduled_rounds
                    FROM forecasts
                    WHERE matchup_id = ?
                    ORDER BY revision_number DESC
                    LIMIT 1
                    """,
                    (payload.matchup_id,),
                ).fetchone()

                if expected_head_forecast_id is not _UNSET:
                    actual_fc_id = None if latest_fc_row is None else str(latest_fc_row["forecast_id"])
                    actual_fc_rev = None if latest_fc_row is None else int(latest_fc_row["revision_number"])
                    if actual_fc_id != expected_head_forecast_id:
                        raise StaleOutcomeConflictError(
                            f"Forecast context for matchup {payload.matchup_id!r} changed between preview "
                            f"and confirmation (expected head forecast_id={expected_head_forecast_id!r}, "
                            f"found {actual_fc_id!r}, rev={actual_fc_rev!r}). Refresh the preview before recording.",
                            matchup_id=payload.matchup_id,
                            conflict_kind="forecast_head",
                            expected_head_forecast_id=expected_head_forecast_id,
                            actual_head_forecast_id=actual_fc_id,
                            actual_forecast_revision=actual_fc_rev,
                        )

                latest_row = conn.execute(
                    """
                    SELECT * FROM outcomes
                    WHERE matchup_id = ?
                    ORDER BY revision_number DESC
                    LIMIT 1
                    """,
                    (payload.matchup_id,),
                ).fetchone()
                existing_outcome = None if latest_row is None else self._row_to_outcome(latest_row)

                if expected_head_outcome_id is not _UNSET:
                    actual_oc_id = None if existing_outcome is None else existing_outcome.outcome_id
                    actual_oc_rev = None if existing_outcome is None else existing_outcome.revision_number
                    if actual_oc_id != expected_head_outcome_id:
                        raise StaleOutcomeConflictError(
                            f"Outcome state for matchup {payload.matchup_id!r} changed between preview "
                            f"and confirmation (expected head outcome_id={expected_head_outcome_id!r}, "
                            f"found {actual_oc_id!r}, rev={actual_oc_rev!r}). Refresh the preview before recording.",
                            matchup_id=payload.matchup_id,
                            conflict_kind="outcome_head",
                            expected_head_outcome_id=expected_head_outcome_id,
                            actual_head_outcome_id=actual_oc_id,
                            actual_outcome_revision=actual_oc_rev,
                        )

                if payload.replacement_matchup_id is not None:
                    if expected_replacement_head_forecast_id is not _UNSET:
                        repl_fc_row = conn.execute(
                            """
                            SELECT forecast_id, revision_number
                            FROM forecasts
                            WHERE matchup_id = ?
                            ORDER BY revision_number DESC
                            LIMIT 1
                            """,
                            (payload.replacement_matchup_id,),
                        ).fetchone()
                        actual_repl_fc_id = None if repl_fc_row is None else str(repl_fc_row["forecast_id"])
                        actual_repl_fc_rev = None if repl_fc_row is None else int(repl_fc_row["revision_number"])
                        if actual_repl_fc_id != expected_replacement_head_forecast_id:
                            raise StaleOutcomeConflictError(
                                f"Forecast context for linked replacement matchup {payload.replacement_matchup_id!r} "
                                f"changed between preview and confirmation "
                                f"(expected head forecast_id={expected_replacement_head_forecast_id!r}, "
                                f"found {actual_repl_fc_id!r}, rev={actual_repl_fc_rev!r}). "
                                "Refresh the preview before recording.",
                                matchup_id=payload.matchup_id,
                                conflict_kind="replacement_forecast_head",
                                replacement_matchup_id=payload.replacement_matchup_id,
                                expected_replacement_head_forecast_id=expected_replacement_head_forecast_id,
                                actual_replacement_head_forecast_id=actual_repl_fc_id,
                                actual_replacement_forecast_revision=actual_repl_fc_rev,
                            )

                    if expected_replacement_head_outcome_id is not _UNSET:
                        repl_oc_row = conn.execute(
                            """
                            SELECT outcome_id, revision_number, outcome_status
                            FROM outcomes
                            WHERE matchup_id = ?
                            ORDER BY revision_number DESC
                            LIMIT 1
                            """,
                            (payload.replacement_matchup_id,),
                        ).fetchone()
                        actual_repl_oc_id = None if repl_oc_row is None else str(repl_oc_row["outcome_id"])
                        actual_repl_oc_rev = None if repl_oc_row is None else int(repl_oc_row["revision_number"])
                        if actual_repl_oc_id != expected_replacement_head_outcome_id:
                            raise StaleOutcomeConflictError(
                                f"Outcome state for linked replacement matchup {payload.replacement_matchup_id!r} "
                                f"changed between preview and confirmation "
                                f"(expected head outcome_id={expected_replacement_head_outcome_id!r}, "
                                f"found {actual_repl_oc_id!r}, rev={actual_repl_oc_rev!r}). "
                                "Refresh the preview before recording.",
                                matchup_id=payload.matchup_id,
                                conflict_kind="replacement_outcome_head",
                                replacement_matchup_id=payload.replacement_matchup_id,
                                expected_replacement_head_outcome_id=expected_replacement_head_outcome_id,
                                actual_replacement_head_outcome_id=actual_repl_oc_id,
                                actual_replacement_outcome_revision=actual_repl_oc_rev,
                            )

                scheduled_rounds = None if latest_fc_row is None else int(latest_fc_row["scheduled_rounds"])
                if enforce_scheduled_rounds or enforce_correction_policy:
                    _validate_outcome_settlement_rules(
                        payload,
                        scheduled_rounds=scheduled_rounds,
                        existing_outcome=existing_outcome,
                        enforce_scheduled_rounds=enforce_scheduled_rounds,
                        enforce_correction_policy=enforce_correction_policy,
                        reject_identical_existing=(
                            enforce_correction_policy and expected_head_outcome_id is not _UNSET
                        ),
                    )

                if existing_outcome is not None and existing_outcome.dedup_fingerprint == payload.dedup_fingerprint:
                    return OutcomeWriteResult(
                        record=existing_outcome,
                        created=False,
                        deduplicated=True,
                    )

                # Generate authoritative recording timestamp inside the acquired write lock.
                now_utc = self._now_utc()
                if enforce_temporal_safeguards:
                    fc_starts = tuple(
                        r["event_start_utc"]
                        for r in conn.execute(
                            "SELECT DISTINCT event_start_utc FROM forecasts WHERE matchup_id = ?",
                            (payload.matchup_id,),
                        ).fetchall()
                    )
                    guard = evaluate_outcome_temporal_guard(
                        outcome_status=payload.outcome_status,
                        scheduled_date_raw=matchup_row["scheduled_date"],
                        event_start_utc_raw=matchup_row["event_start_utc"],
                        forecast_event_starts_raw=fc_starts,
                        now_utc=now_utc,
                    )
                    if not guard.allowed:
                        raise OutcomeValidationError(guard.reason)

                now_iso = now_utc.isoformat()
                outcome_id = f"oc_{uuid.uuid4().hex}"
                revision_number = 1 if existing_outcome is None else existing_outcome.revision_number + 1
                supersedes_id = None if existing_outcome is None else existing_outcome.outcome_id

                conn.execute(
                    """
                    INSERT INTO outcomes (
                        outcome_id, matchup_id, recorded_at_utc,
                        outcome_status, winner_fighter_id, outcome_method, end_round,
                        replacement_matchup_id, source_ref, correction_reason, notes,
                        revision_number, supersedes_outcome_id, dedup_fingerprint
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        outcome_id,
                        payload.matchup_id,
                        now_iso,
                        payload.outcome_status.value,
                        payload.winner_fighter_id,
                        payload.outcome_method,
                        payload.end_round,
                        payload.replacement_matchup_id,
                        payload.source_ref,
                        payload.correction_reason,
                        payload.notes,
                        revision_number,
                        supersedes_id,
                        payload.dedup_fingerprint,
                    ),
                )

                inserted = conn.execute(
                    "SELECT * FROM outcomes WHERE outcome_id = ?",
                    (outcome_id,),
                ).fetchone()
                assert inserted is not None
                return OutcomeWriteResult(
                    record=self._row_to_outcome(inserted),
                    created=True,
                    deduplicated=False,
                )
        finally:
            conn.close()

    def list_events_with_settlement_counts(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
    ) -> list[EventSettlementSummary]:
        """List recorded events with pending/settled matchup counts in deterministic newest-date-first order."""
        if _is_bool_like(limit) or not isinstance(limit, numbers.Integral) or int(limit) < 1 or int(limit) > 500:
            raise LedgerError(f"limit must be an integer between 1 and 500, got {limit!r}")
        if _is_bool_like(offset) or not isinstance(offset, numbers.Integral) or int(offset) < 0:
            raise LedgerError(f"offset must be a non-negative integer, got {offset!r}")
        lim, off = int(limit), int(offset)

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                rows = conn.execute(
                    """
                    WITH latest_outcomes AS (
                        SELECT o.matchup_id, o.outcome_status
                        FROM outcomes o
                        JOIN (
                            SELECT matchup_id, MAX(revision_number) AS max_rev
                            FROM outcomes
                            GROUP BY matchup_id
                        ) oh ON o.matchup_id = oh.matchup_id AND o.revision_number = oh.max_rev
                    )
                    SELECT
                        e.event_id,
                        e.event_name,
                        e.scheduled_date,
                        e.event_start_utc,
                        e.event_source_ref,
                        e.created_at_utc,
                        COUNT(m.matchup_id) AS total_matchups,
                        SUM(CASE WHEN lo.outcome_status IS NULL THEN 1 ELSE 0 END) AS pending_count,
                        SUM(CASE WHEN lo.outcome_status IS NOT NULL THEN 1 ELSE 0 END) AS settled_count,
                        SUM(CASE WHEN lo.outcome_status IN ('win', 'draw', 'no_contest') THEN 1 ELSE 0 END) AS completed_count,
                        SUM(CASE WHEN lo.outcome_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_count,
                        SUM(CASE WHEN lo.outcome_status = 'opponent_replaced' THEN 1 ELSE 0 END) AS replaced_count
                    FROM events e
                    JOIN matchups m ON m.event_id = e.event_id
                    LEFT JOIN latest_outcomes lo ON lo.matchup_id = m.matchup_id
                    GROUP BY e.event_id
                    ORDER BY e.scheduled_date DESC, e.event_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (lim, off),
                ).fetchall()
                return [
                    EventSettlementSummary(
                        event=EventRecord(
                            event_id=r["event_id"],
                            event_name=r["event_name"],
                            scheduled_date=r["scheduled_date"],
                            event_start_utc=r["event_start_utc"],
                            event_source_ref=r["event_source_ref"],
                            created_at_utc=r["created_at_utc"],
                        ),
                        total_matchups=int(r["total_matchups"]),
                        pending_count=int(r["pending_count"]),
                        settled_count=int(r["settled_count"]),
                        completed_count=int(r["completed_count"]),
                        cancelled_count=int(r["cancelled_count"]),
                        replaced_count=int(r["replaced_count"]),
                    )
                    for r in rows
                ]
        finally:
            conn.close()

    def query_settlement_matchups(
        self,
        event_id: str,
        *,
        status_filter: str = "all",
        limit: int = 50,
        offset: int = 0,
    ) -> SettlementMatchupPage:
        """Query a bounded, deterministically ordered page of recorded matchups for one event."""
        clean_ev = _validate_fighter_id(event_id, "event_id", exc_cls=LedgerError)
        if status_filter not in ("all", "pending", "settled"):
            raise LedgerError(f"status_filter must be 'all', 'pending', or 'settled', got {status_filter!r}")
        if _is_bool_like(limit) or not isinstance(limit, numbers.Integral) or int(limit) < 1 or int(limit) > 500:
            raise LedgerError(f"limit must be an integer between 1 and 500, got {limit!r}")
        if _is_bool_like(offset) or not isinstance(offset, numbers.Integral) or int(offset) < 0:
            raise LedgerError(f"offset must be a non-negative integer, got {offset!r}")
        lim, off = int(limit), int(offset)

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                ev_row = conn.execute(
                    "SELECT * FROM events WHERE event_id = ?",
                    (clean_ev,),
                ).fetchone()
                if ev_row is None:
                    return SettlementMatchupPage(
                        entries=(),
                        total_count=0,
                        total_event_matchups=0,
                        pending_count=0,
                        settled_count=0,
                        completed_count=0,
                        cancelled_count=0,
                        replaced_count=0,
                        limit=lim,
                        offset=off,
                    )
                event = EventRecord(
                    event_id=ev_row["event_id"],
                    event_name=ev_row["event_name"],
                    scheduled_date=ev_row["scheduled_date"],
                    event_start_utc=ev_row["event_start_utc"],
                    event_source_ref=ev_row["event_source_ref"],
                    created_at_utc=ev_row["created_at_utc"],
                )

                counts_row = conn.execute(
                    """
                    WITH event_matchups AS (
                        SELECT matchup_id FROM matchups WHERE event_id = ?
                    ),
                    latest_outcomes AS (
                        SELECT o.matchup_id, o.outcome_status
                        FROM outcomes o
                        JOIN (
                            SELECT matchup_id, MAX(revision_number) AS max_rev
                            FROM outcomes
                            WHERE matchup_id IN (SELECT matchup_id FROM event_matchups)
                            GROUP BY matchup_id
                        ) oh ON o.matchup_id = oh.matchup_id AND o.revision_number = oh.max_rev
                    )
                    SELECT
                        COUNT(em.matchup_id) AS total_matchups,
                        COALESCE(SUM(CASE WHEN lo.outcome_status IS NULL THEN 1 ELSE 0 END), 0) AS pending_count,
                        COALESCE(SUM(CASE WHEN lo.outcome_status IS NOT NULL THEN 1 ELSE 0 END), 0) AS settled_count,
                        COALESCE(SUM(CASE WHEN lo.outcome_status IN ('win', 'draw', 'no_contest') THEN 1 ELSE 0 END), 0) AS completed_count,
                        COALESCE(SUM(CASE WHEN lo.outcome_status = 'cancelled' THEN 1 ELSE 0 END), 0) AS cancelled_count,
                        COALESCE(SUM(CASE WHEN lo.outcome_status = 'opponent_replaced' THEN 1 ELSE 0 END), 0) AS replaced_count
                    FROM event_matchups em
                    LEFT JOIN latest_outcomes lo ON lo.matchup_id = em.matchup_id
                    """,
                    (clean_ev,),
                ).fetchone()
                assert counts_row is not None
                total_ev = int(counts_row["total_matchups"])
                pending_cnt = int(counts_row["pending_count"])
                settled_cnt = int(counts_row["settled_count"])
                completed_cnt = int(counts_row["completed_count"])
                cancelled_cnt = int(counts_row["cancelled_count"])
                replaced_cnt = int(counts_row["replaced_count"])

                filter_clause = ""
                if status_filter == "pending":
                    filter_clause = "AND os.outcome_rev_count IS NULL"
                    total_matching = pending_cnt
                elif status_filter == "settled":
                    filter_clause = "AND os.outcome_rev_count IS NOT NULL"
                    total_matching = settled_cnt
                else:
                    total_matching = total_ev

                fc_rows = conn.execute(
                    f"""
                    WITH fc_stats AS (
                        SELECT
                            matchup_id,
                            MAX(revision_number) AS max_rev,
                            COUNT(*) AS forecast_rev_count,
                            COUNT(DISTINCT original_orientation) AS orient_count
                        FROM forecasts
                        WHERE event_id = ?
                        GROUP BY matchup_id
                    ),
                    oc_stats AS (
                        SELECT
                            o.matchup_id,
                            COUNT(*) AS outcome_rev_count
                        FROM outcomes o
                        JOIN matchups m2 ON m2.matchup_id = o.matchup_id
                        WHERE m2.event_id = ?
                        GROUP BY o.matchup_id
                    )
                    SELECT
                        f.*,
                        m.canonical_fighter_1_id AS m_c1,
                        m.canonical_fighter_2_id AS m_c2,
                        m.created_at_utc AS m_created_at_utc,
                        fs.forecast_rev_count,
                        fs.orient_count,
                        COALESCE(os.outcome_rev_count, 0) AS outcome_rev_count
                    FROM matchups m
                    JOIN fc_stats fs ON fs.matchup_id = m.matchup_id
                    JOIN forecasts f ON f.matchup_id = fs.matchup_id AND f.revision_number = fs.max_rev
                    LEFT JOIN oc_stats os ON os.matchup_id = m.matchup_id
                    WHERE m.event_id = ?
                    {filter_clause}
                    ORDER BY m.created_at_utc ASC, m.matchup_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (clean_ev, clean_ev, clean_ev, lim, off),
                ).fetchall()

                page_mu_ids = [str(r["matchup_id"]) for r in fc_rows]
                latest_outcomes_by_mu: dict[str, OutcomeRecord] = {}
                if page_mu_ids:
                    placeholders = ", ".join("?" for _ in page_mu_ids)
                    oc_rows = conn.execute(
                        f"""
                        WITH oh AS (
                            SELECT matchup_id, MAX(revision_number) AS max_rev
                            FROM outcomes
                            WHERE matchup_id IN ({placeholders})
                            GROUP BY matchup_id
                        )
                        SELECT o.*
                        FROM outcomes o
                        JOIN oh ON o.matchup_id = oh.matchup_id AND o.revision_number = oh.max_rev
                        """,
                        tuple(page_mu_ids),
                    ).fetchall()
                    for orow in oc_rows:
                        latest_outcomes_by_mu[str(orow["matchup_id"])] = self._row_to_outcome(orow)

                entries = tuple(
                    SettlementMatchupSummary(
                        event=event,
                        matchup=MatchupRecord(
                            matchup_id=str(r["matchup_id"]),
                            event_id=str(r["event_id"]),
                            canonical_fighter_1_id=str(r["m_c1"]),
                            canonical_fighter_2_id=str(r["m_c2"]),
                            created_at_utc=str(r["m_created_at_utc"]),
                        ),
                        latest_forecast=self._row_to_forecast(r),
                        forecast_revision_count=int(r["forecast_rev_count"]),
                        has_mixed_orientation=(int(r["orient_count"]) > 1),
                        latest_outcome=latest_outcomes_by_mu.get(str(r["matchup_id"])),
                        outcome_revision_count=int(r["outcome_rev_count"]),
                    )
                    for r in fc_rows
                )
                return SettlementMatchupPage(
                    entries=entries,
                    total_count=total_matching,
                    total_event_matchups=total_ev,
                    pending_count=pending_cnt,
                    settled_count=settled_cnt,
                    completed_count=completed_cnt,
                    cancelled_count=cancelled_cnt,
                    replaced_count=replaced_cnt,
                    limit=lim,
                    offset=off,
                )
        finally:
            conn.close()

    def _describe_matchup_ids_in_tx(
        self,
        conn: sqlite3.Connection,
        matchup_ids: Sequence[str],
    ) -> dict[str, str]:
        """Resolve a bounded set of ``matchup_id`` values to human-readable labels within an open transaction."""
        unique_ids = list(dict.fromkeys(str(m) for m in matchup_ids if m))
        if not unique_ids:
            return {}
        placeholders = ", ".join("?" for _ in unique_ids)
        rows = conn.execute(
            f"""
            WITH fh AS (
                SELECT matchup_id, MAX(revision_number) AS max_rev
                FROM forecasts
                WHERE matchup_id IN ({placeholders})
                GROUP BY matchup_id
            )
            SELECT f.matchup_id, f.fighter_a_name, f.fighter_b_name
            FROM forecasts f
            JOIN fh ON f.matchup_id = fh.matchup_id AND f.revision_number = fh.max_rev
            """,
            tuple(unique_ids),
        ).fetchall()
        out = {
            str(r["matchup_id"]): f"{r['fighter_a_name']} vs. {r['fighter_b_name']} ({r['matchup_id']})"
            for r in rows
        }
        for mid in unique_ids:
            out.setdefault(mid, mid)
        return out

    def get_matchup_settlement_detail(self, matchup_id: str) -> MatchupSettlementDetail | None:
        """Fetch a consistent read snapshot of one matchup, its current outcome, and replacement candidates."""
        clean_mu = _validate_fighter_id(matchup_id, "matchup_id", exc_cls=LedgerError)
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                m_row = conn.execute(
                    "SELECT * FROM matchups WHERE matchup_id = ?",
                    (clean_mu,),
                ).fetchone()
                if m_row is None:
                    return None
                e_row = conn.execute(
                    "SELECT * FROM events WHERE event_id = ?",
                    (m_row["event_id"],),
                ).fetchone()
                if e_row is None:
                    return None

                fc_row = conn.execute(
                    "SELECT * FROM forecasts WHERE matchup_id = ? ORDER BY revision_number DESC LIMIT 1",
                    (clean_mu,),
                ).fetchone()
                if fc_row is None:
                    return None

                fc_agg = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS fc_count,
                        COUNT(DISTINCT original_orientation) AS orient_count,
                        COUNT(DISTINCT weight_class || '|' || scheduled_rounds || '|' || is_title) AS ctx_count
                    FROM forecasts
                    WHERE matchup_id = ?
                    """,
                    (clean_mu,),
                ).fetchone()
                assert fc_agg is not None

                fc_starts = tuple(
                    r["event_start_utc"]
                    for r in conn.execute(
                        "SELECT DISTINCT event_start_utc FROM forecasts WHERE matchup_id = ?",
                        (clean_mu,),
                    ).fetchall()
                )

                oc_count_row = conn.execute(
                    "SELECT COUNT(*) AS oc_count FROM outcomes WHERE matchup_id = ?",
                    (clean_mu,),
                ).fetchone()
                assert oc_count_row is not None
                oc_count = int(oc_count_row["oc_count"])

                oc_row = conn.execute(
                    "SELECT * FROM outcomes WHERE matchup_id = ? ORDER BY revision_number DESC LIMIT 1",
                    (clean_mu,),
                ).fetchone()
                latest_outcome = None if oc_row is None else self._row_to_outcome(oc_row)

                c1 = str(m_row["canonical_fighter_1_id"])
                c2 = str(m_row["canonical_fighter_2_id"])
                event_id = str(m_row["event_id"])

                repl_rows = conn.execute(
                    """
                    WITH ev_fc_heads AS (
                        SELECT matchup_id, MAX(revision_number) AS max_rev
                        FROM forecasts
                        WHERE event_id = ?
                        GROUP BY matchup_id
                    ),
                    ev_oc_heads AS (
                        SELECT
                            o.matchup_id,
                            o.outcome_id,
                            o.revision_number AS outcome_revision,
                            o.outcome_status
                        FROM outcomes o
                        JOIN (
                            SELECT o2.matchup_id, MAX(o2.revision_number) AS max_rev
                            FROM outcomes o2
                            JOIN matchups m2 ON m2.matchup_id = o2.matchup_id
                            WHERE m2.event_id = ?
                            GROUP BY o2.matchup_id
                        ) oh ON o.matchup_id = oh.matchup_id AND o.revision_number = oh.max_rev
                    )
                    SELECT
                        m.matchup_id,
                        m.event_id,
                        m.canonical_fighter_1_id,
                        m.canonical_fighter_2_id,
                        m.created_at_utc,
                        f.forecast_id AS latest_forecast_id,
                        f.revision_number AS latest_forecast_revision,
                        f.fighter_a_id,
                        f.fighter_a_name,
                        f.fighter_b_id,
                        f.fighter_b_name,
                        lo.outcome_id AS latest_outcome_id,
                        lo.outcome_revision AS latest_outcome_revision,
                        lo.outcome_status AS latest_outcome_status
                    FROM matchups m
                    JOIN ev_fc_heads fh ON fh.matchup_id = m.matchup_id
                    JOIN forecasts f ON f.matchup_id = fh.matchup_id AND f.revision_number = fh.max_rev
                    LEFT JOIN ev_oc_heads lo ON lo.matchup_id = m.matchup_id
                    WHERE m.event_id = ?
                      AND m.matchup_id <> ?
                      AND (
                          (m.canonical_fighter_1_id IN (?, ?))
                          +
                          (m.canonical_fighter_2_id IN (?, ?))
                      ) = 1
                    ORDER BY m.created_at_utc ASC, m.matchup_id ASC
                    LIMIT 200
                    """,
                    (event_id, event_id, event_id, clean_mu, c1, c2, c1, c2),
                ).fetchall()

                orig_ids = {c1, c2}
                candidates: list[ReplacementMatchupCandidate] = []
                for rr in repl_rows:
                    fa_id, fa_name = str(rr["fighter_a_id"]), str(rr["fighter_a_name"])
                    fb_id, fb_name = str(rr["fighter_b_id"]), str(rr["fighter_b_name"])
                    if fa_id in orig_ids:
                        shared_id, shared_name = fa_id, fa_name
                        new_id, new_name = fb_id, fb_name
                    else:
                        shared_id, shared_name = fb_id, fb_name
                        new_id, new_name = fa_id, fa_name
                    candidates.append(
                        ReplacementMatchupCandidate(
                            matchup=MatchupRecord(
                                matchup_id=str(rr["matchup_id"]),
                                event_id=str(rr["event_id"]),
                                canonical_fighter_1_id=str(rr["canonical_fighter_1_id"]),
                                canonical_fighter_2_id=str(rr["canonical_fighter_2_id"]),
                                created_at_utc=str(rr["created_at_utc"]),
                            ),
                            fighter_a_id=fa_id,
                            fighter_a_name=fa_name,
                            fighter_b_id=fb_id,
                            fighter_b_name=fb_name,
                            shared_fighter_id=shared_id,
                            shared_fighter_name=shared_name,
                            new_opponent_id=new_id,
                            new_opponent_name=new_name,
                            latest_outcome_status=(
                                None
                                if rr["latest_outcome_status"] is None
                                else OutcomeStatus(str(rr["latest_outcome_status"]))
                            ),
                            latest_forecast_id=str(rr["latest_forecast_id"]),
                            latest_forecast_revision=int(rr["latest_forecast_revision"]),
                            latest_outcome_id=(
                                None
                                if rr["latest_outcome_id"] is None
                                else str(rr["latest_outcome_id"])
                            ),
                            latest_outcome_revision=(
                                None
                                if rr["latest_outcome_revision"] is None
                                else int(rr["latest_outcome_revision"])
                            ),
                        )
                    )

                current_repl_summary: str | None = None
                if latest_outcome is not None and latest_outcome.replacement_matchup_id is not None:
                    desc_map = self._describe_matchup_ids_in_tx(conn, [latest_outcome.replacement_matchup_id])
                    current_repl_summary = desc_map.get(latest_outcome.replacement_matchup_id)

                return MatchupSettlementDetail(
                    event=EventRecord(
                        event_id=e_row["event_id"],
                        event_name=e_row["event_name"],
                        scheduled_date=e_row["scheduled_date"],
                        event_start_utc=e_row["event_start_utc"],
                        event_source_ref=e_row["event_source_ref"],
                        created_at_utc=e_row["created_at_utc"],
                    ),
                    matchup=MatchupRecord(
                        matchup_id=m_row["matchup_id"],
                        event_id=m_row["event_id"],
                        canonical_fighter_1_id=c1,
                        canonical_fighter_2_id=c2,
                        created_at_utc=m_row["created_at_utc"],
                    ),
                    latest_forecast=self._row_to_forecast(fc_row),
                    forecast_revision_count=int(fc_agg["fc_count"]),
                    has_mixed_orientation=(int(fc_agg["orient_count"]) > 1),
                    has_context_changes=(int(fc_agg["ctx_count"]) > 1),
                    forecast_event_starts=fc_starts,
                    latest_outcome=latest_outcome,
                    outcome_revision_count=oc_count,
                    replacement_candidates=tuple(candidates),
                    current_replacement_summary=current_repl_summary,
                )
        finally:
            conn.close()

    def query_outcome_history(
        self,
        matchup_id: str,
        *,
        limit: int = 25,
        offset: int = 0,
    ) -> OutcomeHistoryPage:
        """Query bounded, newest-revision-first outcome and correction history for one matchup."""
        clean_mu = _validate_fighter_id(matchup_id, "matchup_id", exc_cls=LedgerError)
        if _is_bool_like(limit) or not isinstance(limit, numbers.Integral) or int(limit) < 1 or int(limit) > 500:
            raise LedgerError(f"limit must be an integer between 1 and 500, got {limit!r}")
        if _is_bool_like(offset) or not isinstance(offset, numbers.Integral) or int(offset) < 0:
            raise LedgerError(f"offset must be a non-negative integer, got {offset!r}")
        lim, off = int(limit), int(offset)

        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                agg = conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(MAX(revision_number), 0) AS max_rev FROM outcomes WHERE matchup_id = ?",
                    (clean_mu,),
                ).fetchone()
                assert agg is not None
                total_count = int(agg["cnt"])
                max_rev = int(agg["max_rev"])

                rows = conn.execute(
                    """
                    SELECT * FROM outcomes
                    WHERE matchup_id = ?
                    ORDER BY revision_number DESC, outcome_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (clean_mu, lim, off),
                ).fetchall()
                records = [self._row_to_outcome(r) for r in rows]
                repl_ids = [rec.replacement_matchup_id for rec in records if rec.replacement_matchup_id is not None]
                repl_map = self._describe_matchup_ids_in_tx(conn, repl_ids) if repl_ids else {}

                entries = tuple(
                    OutcomeHistoryEntry(
                        record=rec,
                        is_current_revision=(rec.revision_number == max_rev and max_rev > 0),
                        latest_revision_number=max_rev,
                        replacement_summary=(
                            None
                            if rec.replacement_matchup_id is None
                            else repl_map.get(rec.replacement_matchup_id, rec.replacement_matchup_id)
                        ),
                    )
                    for rec in records
                )
                return OutcomeHistoryPage(
                    entries=entries,
                    total_count=total_count,
                    limit=lim,
                    offset=off,
                )
        finally:
            conn.close()

    def get_outcome(self, outcome_id: str) -> OutcomeRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute(
                    "SELECT * FROM outcomes WHERE outcome_id = ?",
                    (outcome_id,),
                ).fetchone()
                return None if row is None else self._row_to_outcome(row)
        finally:
            conn.close()

    def get_matchup_outcomes(self, matchup_id: str) -> list[OutcomeRecord]:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                rows = conn.execute(
                    "SELECT * FROM outcomes WHERE matchup_id = ? ORDER BY revision_number ASC",
                    (matchup_id,),
                ).fetchall()
                return [self._row_to_outcome(r) for r in rows]
        finally:
            conn.close()

    def get_latest_outcome(self, matchup_id: str) -> OutcomeRecord | None:
        conn = self._connect_existing()
        try:
            with self._transaction(conn, immediate=False):
                self._inspect_schema_version(conn, allow_empty=False)
                row = conn.execute(
                    "SELECT * FROM outcomes WHERE matchup_id = ? ORDER BY revision_number DESC LIMIT 1",
                    (matchup_id,),
                ).fetchone()
                return None if row is None else self._row_to_outcome(row)
        finally:
            conn.close()

    # ------------------------------------------------------------------ row mappers
    @staticmethod
    def _row_to_forecast(row: sqlite3.Row) -> ForecastRecord:
        method_overall = (
            None
            if row["method_overall_ko_tko"] is None
            else {
                "KO/TKO": float(row["method_overall_ko_tko"]),
                "SUB": float(row["method_overall_sub"]),
                "DEC": float(row["method_overall_dec"]),
            }
        )
        joint_a = (
            None
            if row["joint_a_ko_tko"] is None
            else {
                "KO/TKO": float(row["joint_a_ko_tko"]),
                "SUB": float(row["joint_a_sub"]),
                "DEC": float(row["joint_a_dec"]),
            }
        )
        joint_b = (
            None
            if row["joint_b_ko_tko"] is None
            else {
                "KO/TKO": float(row["joint_b_ko_tko"]),
                "SUB": float(row["joint_b_sub"]),
                "DEC": float(row["joint_b_dec"]),
            }
        )
        given_a = (
            None
            if row["given_a_ko_tko"] is None
            else {
                "KO/TKO": float(row["given_a_ko_tko"]),
                "SUB": float(row["given_a_sub"]),
                "DEC": float(row["given_a_dec"]),
            }
        )
        given_b = (
            None
            if row["given_b_ko_tko"] is None
            else {
                "KO/TKO": float(row["given_b_ko_tko"]),
                "SUB": float(row["given_b_sub"]),
                "DEC": float(row["given_b_dec"]),
            }
        )
        round_probs = (
            None
            if row["round_probs_json"] is None
            else tuple(float(v) for v in json.loads(row["round_probs_json"]))
        )
        manifest = tuple(
            ArtifactDigest.from_dict(item)
            for item in json.loads(row["model_artifact_manifest_json"])
        )

        return ForecastRecord(
            forecast_id=row["forecast_id"],
            forecast_format_version=row["forecast_format_version"],
            recorded_at_utc=row["recorded_at_utc"],
            event_id=row["event_id"],
            event_name=row["event_name"],
            scheduled_date=row["scheduled_date"],
            event_start_utc=row["event_start_utc"],
            event_source_ref=row["event_source_ref"],
            matchup_id=row["matchup_id"],
            fighter_a_id=row["fighter_a_id"],
            fighter_b_id=row["fighter_b_id"],
            fighter_a_name=row["fighter_a_name"],
            fighter_b_name=row["fighter_b_name"],
            original_orientation=FighterOrientation(row["original_orientation"]),
            fighter_a_resolution_status=ResolutionStatus(row["fighter_a_resolution_status"]),
            fighter_b_resolution_status=ResolutionStatus(row["fighter_b_resolution_status"]),
            fighter_a_resolution_reason=row["fighter_a_resolution_reason"],
            fighter_b_resolution_reason=row["fighter_b_resolution_reason"],
            fighter_a_prior_fights=int(row["fighter_a_prior_fights"]),
            fighter_b_prior_fights=int(row["fighter_b_prior_fights"]),
            fighter_a_history_cohort=FighterCohort(row["fighter_a_history_cohort"]),
            fighter_b_history_cohort=FighterCohort(row["fighter_b_history_cohort"]),
            matchup_cohort=MatchupCohort(row["matchup_cohort"]),
            weight_class=row["weight_class"],
            canonical_weight_class=row["canonical_weight_class"],
            scheduled_rounds=int(row["scheduled_rounds"]),
            is_title=bool(row["is_title"]),
            prob_a=float(row["prob_a"]),
            prob_b=float(row["prob_b"]),
            method_overall=method_overall,
            joint_a=joint_a,
            joint_b=joint_b,
            given_a_wins=given_a,
            given_b_wins=given_b,
            round_distance_prob=None if row["round_distance_prob"] is None else float(row["round_distance_prob"]),
            round_probs=round_probs,
            data_source_commit=row["data_source_commit"],
            latest_historical_fight_date=row["latest_historical_fight_date"],
            predictor_as_of_date=row["predictor_as_of_date"],
            model_trained_at_utc=row["model_trained_at_utc"],
            model_artifact_fingerprint=row["model_artifact_fingerprint"],
            model_artifact_manifest=manifest,
            model_type=row["model_type"],
            model_version=row["model_version"],
            app_git_revision=row["app_git_revision"],
            eligibility_status=EligibilityStatus(row["eligibility_status"]),
            exclusion_reason=row["exclusion_reason"],
            eligibility_cutoff_utc=row["eligibility_cutoff_utc"],
            eligibility_cutoff_source=CutoffSource(row["eligibility_cutoff_source"]),
            is_historical_replay=bool(row["is_historical_replay"]),
            revision_number=int(row["revision_number"]),
            supersedes_forecast_id=row["supersedes_forecast_id"],
            dedup_fingerprint=row["dedup_fingerprint"],
        )

    @staticmethod
    def _row_to_outcome(row: sqlite3.Row) -> OutcomeRecord:
        return OutcomeRecord(
            outcome_id=row["outcome_id"],
            matchup_id=row["matchup_id"],
            recorded_at_utc=row["recorded_at_utc"],
            outcome_status=OutcomeStatus(row["outcome_status"]),
            winner_fighter_id=row["winner_fighter_id"],
            outcome_method=row["outcome_method"],
            end_round=None if row["end_round"] is None else int(row["end_round"]),
            replacement_matchup_id=row["replacement_matchup_id"],
            source_ref=row["source_ref"],
            correction_reason=row["correction_reason"],
            notes=row["notes"],
            revision_number=int(row["revision_number"]),
            supersedes_outcome_id=row["supersedes_outcome_id"],
            dedup_fingerprint=row["dedup_fingerprint"],
        )
