"""Local-only forecast recording configuration, structured snapshots, and preview/commit orchestration.

This module isolates feature activation, server-side path handling, structured card
forecast snapshots, deterministic snapshot identities, provenance re-verification,
and atomic commit orchestration from Streamlit widget rendering.

When ``GIDIGBO_ENABLE_LOCAL_LEDGER`` is not explicitly enabled, none of the ledger
inspection, initialization, reading, or writing helpers execute.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from src.forecast_ledger import (
    BoutContext,
    EligibilityStatus,
    EventRef,
    ForecastBatchWriteResult,
    ForecastLedger,
    ForecastSubmission,
    ForecastSubmissionPreview,
    ForecastValidationError,
    ForecastWriteResult,
    LedgerError,
    MatchupCohort,
    ModelProvenance,
    ModelProvenanceError,
    ModelProvenanceMismatchError,
    DEFAULT_LEDGER_PATH,
    collect_model_provenance,
    derive_event_id,
    format_exclusion_reasons,
    get_predictor_provenance,
    inspect_forecast_submission,
)
from src.identity import BoutResolution, IdentityResolution, ResolutionStatus

__all__ = [
    "LOCAL_LEDGER_ENABLE_ENV",
    "LOCAL_LEDGER_PATH_ENV",
    "COHORT_LABELS",
    "StalePreviewError",
    "PreviewAction",
    "LocalLedgerConfig",
    "CardBoutSnapshot",
    "CardForecastSnapshot",
    "PreviewBoutItem",
    "RecordingPreview",
    "RecordedBoutOutcome",
    "RecordingResultSummary",
    "current_utc_clock",
    "is_local_ledger_enabled",
    "resolve_local_ledger_config",
    "open_local_ledger",
    "build_event_ref",
    "verify_predictor_for_recording",
    "build_card_forecast_snapshot",
    "build_recording_preview",
    "validate_pending_preview",
    "commit_recording_preview",
    "format_cohort_label",
]

LOCAL_LEDGER_ENABLE_ENV: str = "GIDIGBO_ENABLE_LOCAL_LEDGER"
LOCAL_LEDGER_PATH_ENV: str = "GIDIGBO_LOCAL_LEDGER_PATH"
_EXPLICIT_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

COHORT_LABELS: Mapping[MatchupCohort, str] = {
    MatchupCohort.KNOWN_WITH_HISTORY: "Primary (known fighters with UFC history)",
    MatchupCohort.KNOWN_ZERO_HISTORY: "Known UFCStats (0 prior UFC fights)",
    MatchupCohort.UNKNOWN_EXTERNAL: "Unknown-external (separate from primary cohort)",
}


class StalePreviewError(LedgerError):
    """Raised when a pending recording preview no longer matches the live card, selection, or provenance."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


class PreviewAction(str, Enum):
    NEW = "new"
    REVISION = "revision"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class LocalLedgerConfig:
    """Server-side local ledger activation and storage path settings (never browser-editable)."""

    enabled: bool
    db_path: Path | None
    using_custom_path: bool
    config_error: str | None = None

    @property
    def config_key(self) -> tuple[bool, str, str | None]:
        return (self.enabled, "" if self.db_path is None else str(self.db_path), self.config_error)


@dataclass(frozen=True)
class CardBoutSnapshot:
    """Structured per-bout snapshot combining identity resolution, full prediction, and ledger readiness."""

    card_position: int
    slot_key: str
    segment: str
    raw_fighter_1: str
    raw_fighter_2: str
    weight_class: str
    scheduled_rounds: int
    is_title: bool
    bout_resolution: BoutResolution
    predictable: bool
    recordable: bool
    block_reason: str | None
    duplicate_of_slot_key: str | None
    has_conflicting_duplicate: bool
    submission: ForecastSubmission | None
    preview: ForecastSubmissionPreview | None
    matchup_id: str | None
    dedup_fingerprint: str | None
    a_prior_fights: int | None
    b_prior_fights: int | None

    @property
    def matchup_label(self) -> str:
        if self.submission is not None:
            return f"{self.submission.fighter_a.display_name} vs. {self.submission.fighter_b.display_name}"
        return f"{self.raw_fighter_1 or '(missing)'} vs. {self.raw_fighter_2 or '(missing)'}"

    @property
    def context_label(self) -> str:
        return (
            f"{self.weight_class} · {self.scheduled_rounds} rds"
            + (" · title" if self.is_title else "")
        )


@dataclass(frozen=True)
class CardForecastSnapshot:
    """Complete deterministic snapshot of an upcoming fight card and bound predictor state."""

    event_key: str
    event_ref: EventRef
    event_id: str | None
    provenance: ModelProvenance | None
    provenance_error: str | None
    bouts: tuple[CardBoutSnapshot, ...]
    snapshot_digest: str
    conflicting_matchup_ids: tuple[str, ...]

    @property
    def predictable_bouts(self) -> tuple[CardBoutSnapshot, ...]:
        return tuple(b for b in self.bouts if b.predictable)

    @property
    def recordable_bouts(self) -> tuple[CardBoutSnapshot, ...]:
        return tuple(b for b in self.bouts if b.recordable)

    @property
    def non_conflicting_recordable_slot_keys(self) -> tuple[str, ...]:
        return tuple(b.slot_key for b in self.bouts if b.recordable and not b.has_conflicting_duplicate)

    @property
    def blocked_bouts(self) -> tuple[CardBoutSnapshot, ...]:
        return tuple(b for b in self.bouts if not b.recordable)

    @property
    def expected_prospective_eligible_count(self) -> int:
        return sum(
            1 for b in self.bouts
            if b.recordable
            and b.preview is not None
            and b.preview.expected_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
        )

    @property
    def expected_excluded_count(self) -> int:
        return sum(
            1 for b in self.bouts
            if b.recordable
            and b.preview is not None
            and b.preview.expected_eligibility_status is EligibilityStatus.EXCLUDED
        )

    @property
    def unknown_external_count(self) -> int:
        return sum(
            1 for b in self.bouts
            if b.recordable
            and b.preview is not None
            and b.preview.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL
        )

    def bout_by_slot_key(self, slot_key: str) -> CardBoutSnapshot | None:
        for b in self.bouts:
            if b.slot_key == slot_key:
                return b
        return None


@dataclass(frozen=True)
class PreviewBoutItem:
    """One selected bout inside a pending recording preview."""

    slot_key: str
    card_position: int
    matchup_label: str
    submission: ForecastSubmission
    preview: ForecastSubmissionPreview
    expected_action: PreviewAction
    existing_head_forecast_id: str | None
    existing_head_revision: int | None
    existing_head_recorded_at_utc: str | None
    existing_head_eligibility_status: EligibilityStatus | None
    existing_head_exclusion_reasons: tuple[str, ...]
    fighter_a_resolution_note: str
    fighter_b_resolution_note: str

    @property
    def is_duplicate(self) -> bool:
        return self.expected_action is PreviewAction.DUPLICATE

    @property
    def effective_eligibility_status(self) -> EligibilityStatus:
        """Persisted eligibility for known duplicates; provisional preview eligibility for new/revised writes."""
        if self.is_duplicate and self.existing_head_eligibility_status is not None:
            return self.existing_head_eligibility_status
        return self.preview.expected_eligibility_status

    @property
    def effective_exclusion_reasons(self) -> tuple[str, ...]:
        """Persisted exclusion reasons for known duplicates; provisional preview reasons for new/revised writes."""
        if self.is_duplicate and self.existing_head_eligibility_status is not None:
            return self.existing_head_exclusion_reasons
        return self.preview.expected_exclusion_reasons

    @property
    def expected_action_label(self) -> str:
        if self.expected_action is PreviewAction.NEW:
            return "New forecast (rev 1)"
        if self.expected_action is PreviewAction.DUPLICATE:
            rev = self.existing_head_revision or 1
            ts = f", recorded {self.existing_head_recorded_at_utc}" if self.existing_head_recorded_at_utc else ""
            return f"Duplicate of rev {rev}{ts}; no new revision will be created"
        next_rev = (self.existing_head_revision or 0) + 1
        return f"New revision (rev {next_rev}, supersedes rev {self.existing_head_revision})"


@dataclass(frozen=True)
class RecordingPreview:
    """Immutable pending recording preview bound to a deterministic card snapshot and DB heads."""

    ledger_config_key: tuple[bool, str, str | None]
    event_key: str
    event_id: str
    event_name: str
    scheduled_date: str
    event_source_ref: str | None
    card_snapshot_digest: str
    selected_slot_keys: tuple[str, ...]
    submissions_digest: str
    provenance: ModelProvenance
    items: tuple[PreviewBoutItem, ...]
    expected_head_forecast_ids: tuple[tuple[str, str | None], ...]
    blocked_count: int
    unselected_recordable_count: int
    preview_generated_at_utc: str

    @property
    def expected_head_map(self) -> dict[str, str | None]:
        return dict(self.expected_head_forecast_ids)

    @property
    def expected_new_count(self) -> int:
        return sum(1 for item in self.items if item.expected_action is PreviewAction.NEW)

    @property
    def expected_revision_count(self) -> int:
        return sum(1 for item in self.items if item.expected_action is PreviewAction.REVISION)

    @property
    def expected_duplicate_count(self) -> int:
        return sum(1 for item in self.items if item.expected_action is PreviewAction.DUPLICATE)

    @property
    def expected_prospective_eligible_count(self) -> int:
        return sum(
            1 for item in self.items
            if item.effective_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
        )

    @property
    def expected_excluded_count(self) -> int:
        return sum(
            1 for item in self.items
            if item.effective_eligibility_status is EligibilityStatus.EXCLUDED
        )

    @property
    def expected_new_or_revised_excluded_count(self) -> int:
        return sum(
            1 for item in self.items
            if (not item.is_duplicate)
            and item.effective_eligibility_status is EligibilityStatus.EXCLUDED
        )

    @property
    def existing_excluded_duplicate_count(self) -> int:
        return sum(
            1 for item in self.items
            if item.is_duplicate
            and item.effective_eligibility_status is EligibilityStatus.EXCLUDED
        )

    @property
    def unknown_external_count(self) -> int:
        return sum(
            1 for item in self.items
            if item.preview.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL
        )


@dataclass(frozen=True)
class RecordedBoutOutcome:
    """Per-bout persisted result paired with its preview eligibility expectation."""

    write_result: ForecastWriteResult
    preview_expected_eligibility: EligibilityStatus
    preview_expected_exclusion_reasons: tuple[str, ...]
    eligibility_changed_at_commit: bool


@dataclass(frozen=True)
class RecordingResultSummary:
    """Persisted recording summary constructed exclusively from committed ledger records."""

    ledger_config_key: tuple[bool, str, str | None]
    event_id: str
    event_name: str
    scheduled_date: str
    batch_recorded_at_utc: str | None
    outcomes: tuple[RecordedBoutOutcome, ...]
    new_forecast_count: int
    revision_count: int
    deduplicated_count: int
    prospective_eligible_count: int
    excluded_count: int
    unknown_external_count: int
    blocked_count: int
    unselected_recordable_count: int
    eligibility_changes: tuple[str, ...]


# ------------------------------------------------------------------ config & clock
def current_utc_clock() -> datetime:
    """Authoritative local UTC clock hook (monkeypatchable in offline tests)."""
    return datetime.now(timezone.utc)


def is_local_ledger_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return True only when ``GIDIGBO_ENABLE_LOCAL_LEDGER`` is set to an explicit enable value."""
    env = os.environ if environ is None else environ
    raw = env.get(LOCAL_LEDGER_ENABLE_ENV, "")
    return isinstance(raw, str) and raw.strip().lower() in _EXPLICIT_TRUE_VALUES


def resolve_local_ledger_config(environ: Mapping[str, str] | None = None) -> LocalLedgerConfig:
    """Resolve server-side local ledger settings without touching the filesystem."""
    env = os.environ if environ is None else environ
    if not is_local_ledger_enabled(env):
        return LocalLedgerConfig(
            enabled=False,
            db_path=None,
            using_custom_path=False,
            config_error=None,
        )

    raw_path = env.get(LOCAL_LEDGER_PATH_ENV, "")
    cleaned = raw_path.strip() if isinstance(raw_path, str) else ""
    if not cleaned:
        return LocalLedgerConfig(
            enabled=True,
            db_path=DEFAULT_LEDGER_PATH,
            using_custom_path=False,
            config_error=None,
        )

    if cleaned.lower() == ":memory:":
        return LocalLedgerConfig(
            enabled=True,
            db_path=None,
            using_custom_path=True,
            config_error=(
                f"{LOCAL_LEDGER_PATH_ENV} cannot be ':memory:'; "
                "configure a local filesystem SQLite path or unset it to use the default path."
            ),
        )

    return LocalLedgerConfig(
        enabled=True,
        db_path=Path(cleaned).expanduser(),
        using_custom_path=True,
        config_error=None,
    )


def open_local_ledger(
    config: LocalLedgerConfig,
    *,
    clock: Callable[[], datetime] | None = None,
) -> ForecastLedger:
    """Construct a ``ForecastLedger`` for an enabled config (performs no disk I/O)."""
    if not config.enabled:
        raise LedgerError("Local forecast ledger is disabled.")
    if config.config_error or config.db_path is None:
        raise LedgerError(config.config_error or "Local forecast ledger path is invalid.")
    return ForecastLedger(config.db_path, clock=clock or current_utc_clock)


def format_cohort_label(cohort: MatchupCohort) -> str:
    return COHORT_LABELS.get(cohort, cohort.value)


# ------------------------------------------------------------------ helpers
def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _format_resolution_note(res: IdentityResolution) -> str:
    status = res.status.value
    if res.status is ResolutionStatus.UNKNOWN:
        return f"unknown ({res.prediction_fighter_id}; neutral profile)"
    if res.reason:
        return f"{status} — {res.reason}"
    return status


def build_event_ref(
    event_name: str,
    scheduled_date: date | str,
    event_page: str | None = None,
) -> EventRef:
    """Build a canonical ``EventRef`` from upcoming event metadata."""
    clean_page = _clean_text(event_page)
    source_ref = f"wikipedia:{clean_page}" if clean_page else None
    return EventRef(
        event_name=_clean_text(event_name),
        scheduled_date=scheduled_date,
        event_start_utc=None,
        event_source_ref=source_ref,
    )


def _verify_recording_dataset_source_marker(
    data_dir: Path | str | None,
    expected_commit: str,
) -> str:
    """Positively verify a readable, non-empty, well-formed SOURCE_COMMIT marker matching ``expected_commit``."""
    if data_dir is None:
        raise ModelProvenanceError(
            "Loaded Predictor does not expose a processed dataset directory (data_dir) "
            "to verify SOURCE_COMMIT before recording."
        )
    base_dir = Path(data_dir)
    if not base_dir.is_dir():
        raise ModelProvenanceError(
            f"Processed dataset directory does not exist or is not a directory: {base_dir}"
        )
    marker = base_dir / "SOURCE_COMMIT"
    if not marker.exists():
        raise ModelProvenanceMismatchError(
            f"Dataset SOURCE_COMMIT marker is missing at {marker}. "
            "Local forecast recording requires a readable SOURCE_COMMIT marker matching the loaded predictor; "
            "restore or rebuild the processed dataset and refresh the preview."
        )
    if not marker.is_file():
        raise ModelProvenanceError(
            f"Dataset SOURCE_COMMIT marker path is not a regular file: {marker}"
        )
    try:
        raw = marker.read_bytes()
    except OSError as exc:
        raise ModelProvenanceError(
            f"Could not read dataset SOURCE_COMMIT marker at {marker}: {exc}"
        ) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelProvenanceError(
            f"Dataset SOURCE_COMMIT marker at {marker} is malformed (invalid UTF-8): {exc}"
        ) from exc

    cleaned = text.strip()
    if not cleaned:
        raise ModelProvenanceMismatchError(
            f"Dataset SOURCE_COMMIT marker at {marker} is empty or whitespace-only. "
            "Restore a valid SOURCE_COMMIT marker matching the loaded predictor before recording."
        )
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ModelProvenanceError(
            f"Dataset SOURCE_COMMIT marker at {marker} is malformed (contains unexpected whitespace or control characters)."
        )
    if cleaned != expected_commit:
        raise ModelProvenanceMismatchError(
            f"Loaded predictor data_source_commit ({expected_commit!r}) disagrees with "
            f"on-disk SOURCE_COMMIT at {marker} ({cleaned!r}). "
            "Reload Predictor from disk and refresh the preview before recording."
        )
    return cleaned


def verify_predictor_for_recording(
    predictor: Any,
    *,
    expected_provenance: ModelProvenance | None = None,
) -> ModelProvenance:
    """Verify current on-disk model artifacts and dataset attribution against a loaded ``Predictor``.

    Requires positive dataset source verification via a readable, non-empty, valid UTF-8
    ``SOURCE_COMMIT`` marker matching the predictor's bound ``data_source_commit``, in
    addition to verifying on-disk model artifacts via ``collect_model_provenance``.
    """
    bound_prov = get_predictor_provenance(predictor, verify_disk=False)
    models_dir = getattr(predictor, "models_dir", None)
    data_dir = getattr(predictor, "data_dir", None)
    if models_dir is None:
        raise ModelProvenanceError("Loaded Predictor does not expose models_dir for provenance verification.")

    _verify_recording_dataset_source_marker(data_dir, bound_prov.data_source_commit)

    verified = collect_model_provenance(
        models_dir,
        predictor=predictor,
        data_dir=data_dir,
    )
    if verified != bound_prov:
        raise ModelProvenanceMismatchError(
            "Verified model/dataset provenance no longer matches the loaded Predictor binding. "
            "Reload the model and refresh the preview before recording."
        )
    if expected_provenance is not None and verified != expected_provenance:
        raise ModelProvenanceMismatchError(
            "Model artifacts or dataset attribution changed since the forecast preview was prepared. "
            "Refresh the preview before recording."
        )
    return verified


def _provenance_digest_payload(prov: ModelProvenance | None, prov_error: str | None) -> Any:
    if prov is None:
        return {"present": False, "error": prov_error}
    return {
        "present": True,
        "model_artifact_fingerprint": prov.model_artifact_fingerprint,
        "manifest": [a.to_dict() for a in prov.artifacts],
        "model_type": prov.model_type,
        "model_version": prov.model_version,
        "data_source_commit": prov.data_source_commit,
        "latest_historical_fight_date": prov.latest_historical_fight_date,
        "predictor_as_of_date": prov.predictor_as_of_date,
        "model_trained_at_utc": prov.model_trained_at_utc,
        "app_git_revision": prov.app_git_revision,
    }


def _submissions_digest(items: Sequence[tuple[str, str]]) -> str:
    return _sha256_canonical([{"matchup_id": mu_id, "dedup_fingerprint": fp} for mu_id, fp in items])


# ------------------------------------------------------------------ snapshot builder
def build_card_forecast_snapshot(
    *,
    event_key: str,
    event_ref: EventRef,
    preds_df: pd.DataFrame,
    bouts: Sequence[BoutResolution],
    raw_predictions: Sequence[dict[str, Any] | None],
    predictor: Any,
    preview_time_utc: datetime | None = None,
) -> CardForecastSnapshot:
    """Build an immutable structured card snapshot from existing ``card_predictions`` outputs.

    Never performs a second inference and never parses rendered display strings.
    """
    if not (len(preds_df) == len(bouts) == len(raw_predictions)):
        raise ValueError(
            f"Mismatched card lengths: preds_df={len(preds_df)}, bouts={len(bouts)}, "
            f"raw_predictions={len(raw_predictions)}"
        )

    eval_dt = current_utc_clock() if preview_time_utc is None else preview_time_utc

    provenance: ModelProvenance | None = None
    provenance_error: str | None = None
    try:
        provenance = get_predictor_provenance(predictor, verify_disk=False)
    except ModelProvenanceError as exc:
        provenance_error = str(exc)

    event_id: str | None = None
    event_error: str | None = None
    try:
        event_id = (
            event_ref.event_id
            if event_ref.event_id is not None
            else derive_event_id(event_ref.scheduled_date, event_ref.event_name, event_ref.event_source_ref)
        )
    except ForecastValidationError as exc:
        event_error = str(exc)

    preliminary: list[dict[str, Any]] = []
    for pos, ((_, row), bout, raw_pred) in enumerate(
        zip(preds_df.iterrows(), bouts, raw_predictions), start=1
    ):
        slot_key = f"{bout.slot_key_1}_{bout.slot_key_2}"
        segment = _clean_text(row.get("segment", ""))
        raw_f1 = _clean_text(row.get("Fighter 1", ""))
        raw_f2 = _clean_text(row.get("Fighter 2", ""))
        raw_wc = _clean_text(row.get("Weight class", ""))
        sched_rounds = int(row["scheduled_rounds"])
        is_title = bool(row["is_title"])

        effective_wc = raw_wc
        if raw_pred is not None:
            pred_ctx = raw_pred.get("context") or ((raw_pred.get("method") or {}).get("context"))
            if isinstance(pred_ctx, Mapping) and pred_ctx.get("weight_class"):
                effective_wc = _clean_text(pred_ctx["weight_class"])

        submission: ForecastSubmission | None = None
        preview: ForecastSubmissionPreview | None = None
        recordable = False
        block_reason: str | None = None
        a_prior: int | None = None
        b_prior: int | None = None

        if not bout.predictable or raw_pred is None:
            block_reason = bout.block_reason or "Bout is not predictable."
        else:
            a_prior = int(raw_pred["a_prior_fights"]) if raw_pred.get("a_prior_fights") is not None else None
            b_prior = int(raw_pred["b_prior_fights"]) if raw_pred.get("b_prior_fights") is not None else None
            if provenance is None:
                block_reason = f"Invalid predictor provenance: {provenance_error or 'missing provenance'}"
            elif event_error is not None:
                block_reason = f"Invalid event metadata: {event_error}"
            else:
                try:
                    ctx = BoutContext(
                        weight_class=effective_wc,
                        scheduled_rounds=sched_rounds,
                        is_title=is_title,
                    )
                    submission = ForecastSubmission.from_prediction(
                        event=event_ref,
                        fighter_a=bout.res_1,
                        fighter_b=bout.res_2,
                        context=ctx,
                        prediction=raw_pred,
                        provenance=provenance,
                    )
                    preview = inspect_forecast_submission(submission, as_of_utc=eval_dt)
                    recordable = True
                except (ForecastValidationError, ModelProvenanceError) as exc:
                    submission = None
                    preview = None
                    recordable = False
                    block_reason = str(exc)

        preliminary.append({
            "card_position": pos,
            "slot_key": slot_key,
            "segment": segment,
            "raw_fighter_1": raw_f1,
            "raw_fighter_2": raw_f2,
            "weight_class": effective_wc or raw_wc,
            "scheduled_rounds": sched_rounds,
            "is_title": is_title,
            "bout_resolution": bout,
            "predictable": bool(bout.predictable and raw_pred is not None),
            "recordable": recordable,
            "block_reason": block_reason,
            "duplicate_of_slot_key": None,
            "has_conflicting_duplicate": False,
            "submission": submission,
            "preview": preview,
            "matchup_id": None if preview is None else preview.matchup_id,
            "dedup_fingerprint": None if preview is None else preview.dedup_fingerprint,
            "a_prior_fights": a_prior,
            "b_prior_fights": b_prior,
        })

    # Detect duplicate matchups across card rows:
    # - Exact duplicate (same matchup_id + same dedup_fingerprint): suppress repeat row so it cannot duplicate.
    # - Conflicting duplicate (same matchup_id + different dedup_fingerprint): flag both so user must pick at most one.
    first_by_matchup_fp: dict[tuple[str, str], dict[str, Any]] = {}
    distinct_fps_by_matchup: dict[str, set[str]] = {}
    for entry in preliminary:
        if not entry["recordable"]:
            continue
        mu_id = entry["matchup_id"]
        fp = entry["dedup_fingerprint"]
        assert mu_id is not None and fp is not None
        key = (mu_id, fp)
        if key in first_by_matchup_fp:
            first = first_by_matchup_fp[key]
            entry["recordable"] = False
            entry["duplicate_of_slot_key"] = first["slot_key"]
            entry["block_reason"] = (
                f"Repeated card row duplicating bout #{first['card_position']} "
                "(identical matchup and prediction — already represented above)."
            )
            continue
        first_by_matchup_fp[key] = entry
        distinct_fps_by_matchup.setdefault(mu_id, set()).add(fp)

    conflicting_matchup_ids = tuple(
        sorted(mu_id for mu_id, fps in distinct_fps_by_matchup.items() if len(fps) > 1)
    )
    conflicting_set = set(conflicting_matchup_ids)
    for entry in preliminary:
        if entry["recordable"] and entry["matchup_id"] in conflicting_set:
            entry["has_conflicting_duplicate"] = True

    bout_snapshots = tuple(CardBoutSnapshot(**entry) for entry in preliminary)

    digest_payload = {
        "v": "card_snapshot:1.0",
        "event_key": event_key,
        "event_id": event_id,
        "event_name": event_ref.event_name,
        "scheduled_date": (
            event_ref.scheduled_date.isoformat()
            if isinstance(event_ref.scheduled_date, date)
            else str(event_ref.scheduled_date)
        ),
        "event_source_ref": event_ref.event_source_ref,
        "provenance": _provenance_digest_payload(provenance, provenance_error),
        "bouts": [
            {
                "slot_key": b.slot_key,
                "card_position": b.card_position,
                "segment": b.segment,
                "raw_fighter_1": b.raw_fighter_1,
                "raw_fighter_2": b.raw_fighter_2,
                "weight_class": b.weight_class,
                "scheduled_rounds": b.scheduled_rounds,
                "is_title": b.is_title,
                "id_1": b.bout_resolution.res_1.prediction_fighter_id,
                "id_2": b.bout_resolution.res_2.prediction_fighter_id,
                "status_1": b.bout_resolution.res_1.status.value,
                "status_2": b.bout_resolution.res_2.status.value,
                "predictable": b.predictable,
                "recordable": b.recordable,
                "block_reason": b.block_reason,
                "duplicate_of_slot_key": b.duplicate_of_slot_key,
                "has_conflicting_duplicate": b.has_conflicting_duplicate,
                "matchup_id": b.matchup_id,
                "dedup_fingerprint": b.dedup_fingerprint,
            }
            for b in bout_snapshots
        ],
    }

    return CardForecastSnapshot(
        event_key=event_key,
        event_ref=event_ref,
        event_id=event_id,
        provenance=provenance,
        provenance_error=provenance_error,
        bouts=bout_snapshots,
        snapshot_digest=_sha256_canonical(digest_payload),
        conflicting_matchup_ids=conflicting_matchup_ids,
    )


# ------------------------------------------------------------------ preview & commit orchestration
def build_recording_preview(
    *,
    snapshot: CardForecastSnapshot,
    selected_slot_keys: Sequence[str],
    ledger: ForecastLedger,
    ledger_config: LocalLedgerConfig,
    predictor: Any,
    preview_time_utc: datetime | None = None,
) -> RecordingPreview:
    """Construct a verified, snapshot-bound ``RecordingPreview`` for explicitly selected bouts."""
    if not ledger_config.enabled or ledger_config.config_error:
        raise LedgerError(ledger_config.config_error or "Local forecast ledger is not enabled.")
    if snapshot.provenance is None or snapshot.event_id is None:
        raise ForecastValidationError(
            snapshot.provenance_error or "Cannot preview forecast recording without valid event and model provenance."
        )

    # Verify disk artifacts and dataset SOURCE_COMMIT match the loaded predictor before previewing.
    verified_prov = verify_predictor_for_recording(
        predictor,
        expected_provenance=snapshot.provenance,
    )

    selected_set = set(selected_slot_keys)
    selected_bouts = [b for b in snapshot.bouts if b.slot_key in selected_set]
    if not selected_bouts:
        raise ForecastValidationError("Select at least one recordable bout to preview.")

    unknown_keys = [sk for sk in selected_slot_keys if snapshot.bout_by_slot_key(sk) is None]
    if unknown_keys:
        raise ForecastValidationError(
            f"Selection contains bouts no longer present on the current card: {unknown_keys}"
        )

    non_recordable = [b.matchup_label for b in selected_bouts if not b.recordable or b.submission is None]
    if non_recordable:
        raise ForecastValidationError(
            f"Cannot preview blocked/non-recordable bout(s): {', '.join(non_recordable)}"
        )

    seen_matchups: dict[str, CardBoutSnapshot] = {}
    for bout in selected_bouts:
        assert bout.matchup_id is not None
        prev = seen_matchups.get(bout.matchup_id)
        if prev is not None:
            raise ForecastValidationError(
                f"Cannot select multiple conflicting card rows for the same matchup "
                f"({prev.matchup_label}, bouts #{prev.card_position} and #{bout.card_position}). "
                "Select at most one row for that matchup."
            )
        seen_matchups[bout.matchup_id] = bout

    eval_dt = current_utc_clock() if preview_time_utc is None else preview_time_utc
    matchup_ids = [b.matchup_id for b in selected_bouts if b.matchup_id is not None]
    existing_heads = ledger.get_latest_forecasts_for_matchups(matchup_ids)

    preview_items: list[PreviewBoutItem] = []
    expected_heads: list[tuple[str, str | None]] = []
    digest_pairs: list[tuple[str, str]] = []

    for bout in selected_bouts:
        assert bout.submission is not None and bout.matchup_id is not None
        fresh_preview = inspect_forecast_submission(bout.submission, as_of_utc=eval_dt)
        head = existing_heads.get(bout.matchup_id)
        if head is None:
            action = PreviewAction.NEW
        elif head.dedup_fingerprint == fresh_preview.dedup_fingerprint:
            action = PreviewAction.DUPLICATE
        else:
            action = PreviewAction.REVISION

        preview_items.append(
            PreviewBoutItem(
                slot_key=bout.slot_key,
                card_position=bout.card_position,
                matchup_label=bout.matchup_label,
                submission=bout.submission,
                preview=fresh_preview,
                expected_action=action,
                existing_head_forecast_id=None if head is None else head.forecast_id,
                existing_head_revision=None if head is None else head.revision_number,
                existing_head_recorded_at_utc=None if head is None else head.recorded_at_utc,
                existing_head_eligibility_status=None if head is None else head.eligibility_status,
                existing_head_exclusion_reasons=() if head is None else head.exclusion_reasons,
                fighter_a_resolution_note=_format_resolution_note(bout.bout_resolution.res_1),
                fighter_b_resolution_note=_format_resolution_note(bout.bout_resolution.res_2),
            )
        )
        expected_heads.append((bout.matchup_id, None if head is None else head.forecast_id))
        digest_pairs.append((bout.matchup_id, fresh_preview.dedup_fingerprint))

    ordered_slot_keys = tuple(b.slot_key for b in selected_bouts)
    unselected_recordable = len(snapshot.recordable_bouts) - len(selected_bouts)

    return RecordingPreview(
        ledger_config_key=ledger_config.config_key,
        event_key=snapshot.event_key,
        event_id=snapshot.event_id,
        event_name=snapshot.event_ref.event_name,
        scheduled_date=(
            snapshot.event_ref.scheduled_date.isoformat()
            if isinstance(snapshot.event_ref.scheduled_date, date)
            else str(snapshot.event_ref.scheduled_date)
        ),
        event_source_ref=snapshot.event_ref.event_source_ref,
        card_snapshot_digest=snapshot.snapshot_digest,
        selected_slot_keys=ordered_slot_keys,
        submissions_digest=_submissions_digest(digest_pairs),
        provenance=verified_prov,
        items=tuple(preview_items),
        expected_head_forecast_ids=tuple(expected_heads),
        blocked_count=len(snapshot.blocked_bouts),
        unselected_recordable_count=max(0, unselected_recordable),
        preview_generated_at_utc=eval_dt.isoformat(),
    )


def validate_pending_preview(
    pending: RecordingPreview,
    *,
    current_config: LocalLedgerConfig,
    current_snapshot: CardForecastSnapshot | None,
    current_selected_slot_keys: Sequence[str] | None,
) -> tuple[bool, list[str]]:
    """Check whether a pending ``RecordingPreview`` still exactly matches live state."""
    reasons: list[str] = []

    if pending.ledger_config_key != current_config.config_key:
        reasons.append("Local ledger configuration changed since preview.")
    if current_snapshot is None:
        reasons.append("Upcoming fight card is unavailable or empty.")
        return False, reasons

    if pending.event_key != current_snapshot.event_key or pending.event_id != current_snapshot.event_id:
        reasons.append("Selected event changed since preview.")

    if current_snapshot.provenance != pending.provenance:
        reasons.append("Loaded model artifacts or dataset provenance changed since preview.")

    if pending.card_snapshot_digest != current_snapshot.snapshot_digest:
        # Provide targeted explanation when event and provenance still match.
        if not reasons:
            reasons.append(
                "Fight card content, fighter identity resolution, bout context, or predictions changed since preview."
            )

    if current_selected_slot_keys is not None:
        live_selected_ordered = tuple(
            b.slot_key for b in current_snapshot.bouts if b.slot_key in set(current_selected_slot_keys)
        )
        if live_selected_ordered != pending.selected_slot_keys:
            reasons.append("Selected matchups changed since preview.")
        else:
            live_pairs: list[tuple[str, str]] = []
            for sk in live_selected_ordered:
                bout = current_snapshot.bout_by_slot_key(sk)
                if bout is None or not bout.recordable or bout.matchup_id is None or bout.dedup_fingerprint is None:
                    reasons.append("One or more previewed bouts are no longer recordable.")
                    break
                live_pairs.append((bout.matchup_id, bout.dedup_fingerprint))
            else:
                if _submissions_digest(live_pairs) != pending.submissions_digest:
                    reasons.append("Selected forecast payloads changed since preview.")

    return (len(reasons) == 0), reasons


def commit_recording_preview(
    pending: RecordingPreview,
    *,
    current_config: LocalLedgerConfig,
    current_snapshot: CardForecastSnapshot | None,
    current_selected_slot_keys: Sequence[str] | None,
    ledger: ForecastLedger,
    predictor: Any,
) -> RecordingResultSummary:
    """Verify snapshot safety and live provenance, then atomically commit a pending preview."""
    valid, reasons = validate_pending_preview(
        pending,
        current_config=current_config,
        current_snapshot=current_snapshot,
        current_selected_slot_keys=current_selected_slot_keys,
    )
    if not valid:
        raise StalePreviewError(
            "Pending forecast preview is stale and was not recorded: " + " ".join(reasons),
            reasons=reasons,
        )

    # Immediately before committing, re-verify on-disk model artifacts and SOURCE_COMMIT.
    verify_predictor_for_recording(
        predictor,
        expected_provenance=pending.provenance,
    )

    submissions = tuple(item.submission for item in pending.items)
    batch_result: ForecastBatchWriteResult = ledger.record_forecasts_batch(
        submissions,
        expected_head_forecast_ids=pending.expected_head_map,
    )

    outcomes: list[RecordedBoutOutcome] = []
    eligibility_changes: list[str] = []
    for item, write_res in zip(pending.items, batch_result.results):
        rec = write_res.record
        expected_elig = item.effective_eligibility_status
        expected_excl = item.effective_exclusion_reasons
        changed = (
            rec.eligibility_status is not expected_elig
            or rec.exclusion_reasons != expected_excl
        )
        if changed:
            prev_desc = expected_elig.value
            if expected_excl:
                prev_desc += f" ({format_exclusion_reasons(expected_excl)})"
            final_desc = rec.eligibility_status.value
            if rec.exclusion_reasons:
                final_desc += f" ({format_exclusion_reasons(rec.exclusion_reasons)})"
            eligibility_changes.append(
                f"{rec.fighter_a_name} vs. {rec.fighter_b_name} ({rec.forecast_id}): "
                f"preview expected {prev_desc}; persisted as {final_desc} at {rec.recorded_at_utc}."
            )
        outcomes.append(
            RecordedBoutOutcome(
                write_result=write_res,
                preview_expected_eligibility=expected_elig,
                preview_expected_exclusion_reasons=expected_excl,
                eligibility_changed_at_commit=changed,
            )
        )

    return RecordingResultSummary(
        ledger_config_key=pending.ledger_config_key,
        event_id=pending.event_id,
        event_name=pending.event_name,
        scheduled_date=pending.scheduled_date,
        batch_recorded_at_utc=batch_result.recorded_at_utc,
        outcomes=tuple(outcomes),
        new_forecast_count=batch_result.new_forecast_count,
        revision_count=batch_result.revision_count,
        deduplicated_count=batch_result.deduplicated_count,
        prospective_eligible_count=batch_result.prospective_eligible_count,
        excluded_count=batch_result.excluded_count,
        unknown_external_count=batch_result.unknown_external_count,
        blocked_count=pending.blocked_count,
        unselected_recordable_count=pending.unselected_recordable_count,
        eligibility_changes=tuple(eligibility_changes),
    )
