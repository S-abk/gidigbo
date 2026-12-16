"""Local-only outcome settlement and correction service (UI-independent).

Enforces all settlement validation, temporal safeguards, optimistic concurrency checks,
preview snapshot binding, and correction rules independently of Streamlit widgets.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

from src.forecast_ledger import (
    ALLOWED_METHODS_BY_OUTCOME_STATUS,
    ALLOWED_OUTCOME_METHODS,
    COMPETITIVE_OUTCOME_STATUSES,
    EventRecord,
    EventSettlementSummary,
    ForecastLedger,
    LedgerError,
    MatchupNotFoundError,
    MatchupRecord,
    MatchupSettlementDetail,
    OutcomeHistoryPage,
    OutcomeRecord,
    OutcomeStatus,
    OutcomeSubmission,
    OutcomeValidationError,
    OutcomeWriteResult,
    ReplacementMatchupCandidate,
    SettlementMatchupPage,
    SettlementTemporalPolicy,
    StaleOutcomeConflictError,
    TemporalGuardResult,
    _validate_outcome_payload,
    _validate_outcome_settlement_rules,
    evaluate_outcome_temporal_guard,
)

__all__ = [
    "OUTCOME_STATUS_LABELS",
    "OUTCOME_METHOD_LABELS",
    "SettlementAction",
    "StaleSettlementPreviewError",
    "SettlementDraft",
    "SettlementPreview",
    "SettlementCommitResult",
    "OutcomeSettlementService",
    "compute_draft_digest",
    "compute_verification_digest",
    "format_outcome_status_label",
    "format_outcome_method_label",
    "format_settlement_category",
    "format_fighter_identity",
    "format_outcome_summary",
    "format_replacement_candidate_label",
]

OUTCOME_STATUS_LABELS: Mapping[OutcomeStatus, str] = {
    OutcomeStatus.WIN: "Win",
    OutcomeStatus.DRAW: "Draw",
    OutcomeStatus.NO_CONTEST: "No contest",
    OutcomeStatus.CANCELLED: "Cancelled",
    OutcomeStatus.OPPONENT_REPLACED: "Opponent replaced",
}

OUTCOME_METHOD_LABELS: Mapping[str, str] = {
    "KO/TKO": "KO/TKO",
    "SUB": "Submission (SUB)",
    "DEC": "Decision (DEC)",
    "DQ": "Disqualification (DQ)",
    "OTHER": "Other / Overturned / Could Not Continue",
}


class SettlementAction(str, Enum):
    INITIAL_SETTLEMENT = "initial_settlement"
    CORRECTION = "correction"


class StaleSettlementPreviewError(LedgerError):
    """Raised when a pending settlement preview no longer matches form inputs, config, or ledger state."""

    def __init__(self, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.reasons: tuple[str, ...] = tuple(reasons)


@dataclass(frozen=True)
class SettlementDraft:
    """Operator-supplied draft for an initial outcome settlement or explicit correction."""

    event_id: str
    matchup_id: str
    is_correction: bool
    outcome_status: OutcomeStatus | str | None
    winner_fighter_id: str | None = None
    outcome_method: str | None = None
    end_round: int | None = None
    replacement_matchup_id: str | None = None
    source_ref: str = ""
    correction_reason: str | None = None
    notes: str | None = None
    verified_occurred: bool = False


@dataclass(frozen=True)
class SettlementPreview:
    """Immutable, concurrency-bound preview of a validated outcome settlement or correction."""

    ledger_config_key: tuple[bool, str, str | None]
    event: EventRecord
    matchup: MatchupRecord
    fighter_a_id: str
    fighter_a_name: str
    fighter_b_id: str
    fighter_b_name: str
    weight_class: str
    scheduled_rounds: int
    is_title: bool
    forecast_revision_count: int
    has_mixed_orientation: bool
    expected_head_forecast_id: str
    expected_head_forecast_revision: int
    expected_head_outcome_id: str | None
    expected_head_outcome_revision: int | None
    current_outcome: OutcomeRecord | None
    current_winner_name: str | None
    current_replacement_summary: str | None
    proposed_submission: OutcomeSubmission
    proposed_status: OutcomeStatus
    proposed_winner_name: str | None
    proposed_replacement_summary: str | None
    expected_action: SettlementAction
    next_revision_number: int
    temporal_guard: TemporalGuardResult
    verified_occurred: bool
    draft_digest: str
    preview_generated_at_utc: str
    expected_replacement_head_forecast_id: str | None = None
    expected_replacement_head_forecast_revision: int | None = None
    expected_replacement_head_outcome_id: str | None = None
    expected_replacement_head_outcome_revision: int | None = None

    @property
    def matchup_label(self) -> str:
        return f"{self.fighter_a_name} vs. {self.fighter_b_name}"

    @property
    def context_label(self) -> str:
        return (
            f"{self.weight_class} · {self.scheduled_rounds} rds"
            + (" · title" if self.is_title else "")
        )

    @property
    def fighter_names_by_id(self) -> dict[str, str]:
        return {
            self.fighter_a_id: self.fighter_a_name,
            self.fighter_b_id: self.fighter_b_name,
        }

    @property
    def expected_action_label(self) -> str:
        if self.expected_action is SettlementAction.INITIAL_SETTLEMENT:
            return "Initial outcome settlement (append rev 1)"
        return (
            f"Outcome correction (append rev {self.next_revision_number}, "
            f"supersedes rev {self.expected_head_outcome_revision} / {self.expected_head_outcome_id})"
        )


@dataclass(frozen=True)
class SettlementCommitResult:
    """Persisted settlement/correction summary built exclusively from committed ledger records."""

    ledger_config_key: tuple[bool, str, str | None]
    event_id: str
    event_name: str
    scheduled_date: str
    matchup_id: str
    matchup_label: str
    fighter_names_by_id: tuple[tuple[str, str], ...]
    expected_action: SettlementAction
    write_result: OutcomeWriteResult
    previous_outcome: OutcomeRecord | None
    replacement_summary: str | None
    temporal_policy: SettlementTemporalPolicy


# ------------------------------------------------------------------ formatting & digest helpers
def format_outcome_status_label(status: OutcomeStatus) -> str:
    return OUTCOME_STATUS_LABELS.get(status, status.value)


def format_outcome_method_label(method: str | None) -> str:
    if not method:
        return "Not specified"
    return OUTCOME_METHOD_LABELS.get(method, method)


def format_fighter_identity(name: str, fighter_id: str) -> str:
    return f"{name} ({fighter_id})"


def format_settlement_category(outcome: OutcomeRecord | None) -> str:
    """Distinguish pending outcomes from completed, cancelled, and replaced matchups."""
    if outcome is None:
        return "Pending"
    if outcome.outcome_status is OutcomeStatus.WIN:
        return "Completed · Win"
    if outcome.outcome_status is OutcomeStatus.DRAW:
        return "Completed · Draw"
    if outcome.outcome_status is OutcomeStatus.NO_CONTEST:
        return "Completed · No contest"
    if outcome.outcome_status is OutcomeStatus.CANCELLED:
        return "Cancelled"
    return "Opponent replaced"


def format_outcome_summary(
    outcome: OutcomeRecord,
    fighter_names_by_id: Mapping[str, str],
    replacement_summary: str | None = None,
) -> str:
    """Render a concise human-readable description of an ``OutcomeRecord``."""
    parts: list[str] = [format_outcome_status_label(outcome.outcome_status)]
    if outcome.outcome_status is OutcomeStatus.WIN and outcome.winner_fighter_id:
        winner_name = fighter_names_by_id.get(outcome.winner_fighter_id)
        winner_text = (
            format_fighter_identity(winner_name, outcome.winner_fighter_id)
            if winner_name
            else outcome.winner_fighter_id
        )
        parts.append(f"Winner: {winner_text}")
    if outcome.outcome_method:
        parts.append(outcome.outcome_method)
    if outcome.end_round is not None:
        parts.append(f"R{outcome.end_round}")
    if outcome.outcome_status is OutcomeStatus.OPPONENT_REPLACED:
        if replacement_summary:
            parts.append(f"Replacement: {replacement_summary}")
        elif outcome.replacement_matchup_id:
            parts.append(f"Replacement: {outcome.replacement_matchup_id}")
        else:
            parts.append("Replacement matchup: not linked")
    return " · ".join(parts)


def format_replacement_candidate_label(cand: ReplacementMatchupCandidate) -> str:
    status_suffix = (
        f" [{format_outcome_status_label(cand.latest_outcome_status)}]"
        if cand.latest_outcome_status is not None
        else " [Pending]"
    )
    return (
        f"{cand.fighter_a_name} vs. {cand.fighter_b_name} "
        f"(shared: {cand.shared_fighter_name} [{cand.shared_fighter_id}]; "
        f"new opponent: {cand.new_opponent_name} [{cand.new_opponent_id}]; "
        f"{cand.matchup.matchup_id}){status_suffix}"
    )


def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _status_token(value: OutcomeStatus | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, OutcomeStatus):
        return value.value
    return str(value)


def compute_verification_digest(draft: SettlementDraft) -> str:
    """Compute a deterministic SHA-256 digest over substantive settlement inputs, excluding ``verified_occurred``."""
    payload = {
        "v": "settlement_verification:1.0",
        "event_id": draft.event_id,
        "matchup_id": draft.matchup_id,
        "is_correction": bool(draft.is_correction),
        "outcome_status": _status_token(draft.outcome_status),
        "winner_fighter_id": draft.winner_fighter_id,
        "outcome_method": draft.outcome_method,
        "end_round": draft.end_round,
        "replacement_matchup_id": draft.replacement_matchup_id,
        "source_ref": draft.source_ref,
        "correction_reason": draft.correction_reason,
        "notes": draft.notes,
    }
    return _sha256_canonical(payload)


def compute_draft_digest(draft: SettlementDraft) -> str:
    """Compute a deterministic SHA-256 digest over all operator inputs in a ``SettlementDraft``."""
    payload = {
        "v": "settlement_draft:1.0",
        "event_id": draft.event_id,
        "matchup_id": draft.matchup_id,
        "is_correction": bool(draft.is_correction),
        "outcome_status": _status_token(draft.outcome_status),
        "winner_fighter_id": draft.winner_fighter_id,
        "outcome_method": draft.outcome_method,
        "end_round": draft.end_round,
        "replacement_matchup_id": draft.replacement_matchup_id,
        "source_ref": draft.source_ref,
        "correction_reason": draft.correction_reason,
        "notes": draft.notes,
        "verified_occurred": bool(draft.verified_occurred),
    }
    return _sha256_canonical(payload)


def _empty_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value == "":
        return None
    return value


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


# ------------------------------------------------------------------ service
class OutcomeSettlementService:
    """Application-layer service coordinating local outcome settlement and corrections."""

    def __init__(self, ledger: ForecastLedger) -> None:
        self._ledger = ledger

    @property
    def ledger(self) -> ForecastLedger:
        return self._ledger

    def list_events(self, *, limit: int = 200, offset: int = 0) -> list[EventSettlementSummary]:
        return self._ledger.list_events_with_settlement_counts(limit=limit, offset=offset)

    def list_event_matchups(
        self,
        event_id: str,
        *,
        status_filter: str = "all",
        limit: int = 50,
        offset: int = 0,
    ) -> SettlementMatchupPage:
        return self._ledger.query_settlement_matchups(
            event_id,
            status_filter=status_filter,
            limit=limit,
            offset=offset,
        )

    def get_matchup_detail(self, matchup_id: str) -> MatchupSettlementDetail | None:
        return self._ledger.get_matchup_settlement_detail(matchup_id)

    def get_outcome_history(
        self,
        matchup_id: str,
        *,
        limit: int = 25,
        offset: int = 0,
    ) -> OutcomeHistoryPage:
        return self._ledger.query_outcome_history(matchup_id, limit=limit, offset=offset)

    def evaluate_temporal_status(
        self,
        detail: MatchupSettlementDetail,
        outcome_status: OutcomeStatus | str,
    ) -> TemporalGuardResult:
        """Evaluate provisional temporal eligibility using the ledger's configured UTC clock."""
        return evaluate_outcome_temporal_guard(
            outcome_status=outcome_status,
            scheduled_date_raw=detail.event.scheduled_date,
            event_start_utc_raw=detail.event.event_start_utc,
            forecast_event_starts_raw=detail.forecast_event_starts,
            now_utc=self._ledger._now_utc(),
        )

    def build_preview(
        self,
        *,
        draft: SettlementDraft,
        ledger_config_key: tuple[bool, str, str | None],
    ) -> SettlementPreview:
        """Validate a ``SettlementDraft`` against live ledger state and return an immutable preview."""
        if not isinstance(draft, SettlementDraft):
            raise OutcomeValidationError("draft must be a SettlementDraft instance")
        if not isinstance(draft.matchup_id, str) or not draft.matchup_id.strip():
            raise OutcomeValidationError("Select a recorded matchup before previewing an outcome.")

        detail = self._ledger.get_matchup_settlement_detail(draft.matchup_id)
        if detail is None:
            raise MatchupNotFoundError(
                f"Cannot settle outcome: matchup {draft.matchup_id!r} was not found in the ledger."
            )
        if detail.event.event_id != draft.event_id:
            raise OutcomeValidationError(
                f"Matchup {draft.matchup_id!r} belongs to event {detail.event.event_id!r}, "
                f"not selected event {draft.event_id!r}."
            )

        current_outcome = detail.latest_outcome
        if current_outcome is not None and not draft.is_correction:
            raise OutcomeValidationError(
                f"Matchup {detail.matchup.matchup_id!r} is already settled (rev {current_outcome.revision_number}). "
                "Explicitly initiate an outcome correction to append a superseding revision."
            )
        if current_outcome is None and draft.is_correction:
            raise OutcomeValidationError(
                f"Cannot record a correction for matchup {detail.matchup.matchup_id!r} because no prior "
                "outcome has been recorded yet."
            )

        raw_status = draft.outcome_status
        if raw_status is None or (isinstance(raw_status, str) and not raw_status.strip()):
            raise OutcomeValidationError("Select an outcome status before previewing.")
        if isinstance(raw_status, OutcomeStatus):
            status = raw_status
        elif isinstance(raw_status, str):
            try:
                status = OutcomeStatus(raw_status.strip().lower())
            except ValueError as exc:
                raise OutcomeValidationError(f"Unsupported outcome status: {raw_status!r}") from exc
        else:
            raise OutcomeValidationError(f"Unsupported outcome status: {raw_status!r}")

        if not isinstance(draft.verified_occurred, bool) or not draft.verified_occurred:
            if status in COMPETITIVE_OUTCOME_STATUSES:
                raise OutcomeValidationError(
                    "Explicit operator confirmation is required confirming that this bout has actually "
                    "occurred and the official result has been verified."
                )
            raise OutcomeValidationError(
                "Explicit operator confirmation is required confirming that this cancellation or "
                "opponent replacement has been verified from the cited source."
            )

        winner_id = _empty_to_none(draft.winner_fighter_id)
        method = _empty_to_none(draft.outcome_method)
        repl_id = _empty_to_none(draft.replacement_matchup_id)
        notes = _blank_to_none(draft.notes)
        correction_reason = (
            _empty_to_none(draft.correction_reason)
            if not draft.is_correction
            else (
                None
                if draft.correction_reason is None
                else (draft.correction_reason if draft.correction_reason.strip() else None)
            )
        )

        submission = OutcomeSubmission(
            matchup_id=detail.matchup.matchup_id,
            outcome_status=status,
            winner_fighter_id=winner_id,
            outcome_method=method,
            end_round=draft.end_round,
            replacement_matchup_id=repl_id,
            source_ref=draft.source_ref,
            correction_reason=correction_reason,
            notes=notes,
        )

        payload = _validate_outcome_payload(submission)

        participants = {
            detail.matchup.canonical_fighter_1_id,
            detail.matchup.canonical_fighter_2_id,
        }
        if payload.outcome_status is OutcomeStatus.WIN and payload.winner_fighter_id not in participants:
            raise OutcomeValidationError(
                f"winner_fighter_id {payload.winner_fighter_id!r} is not a participant in matchup "
                f"{detail.matchup.matchup_id!r} (expected one of {sorted(participants)})."
            )

        # Validate replacement_matchup_id relationship against the consistent detail snapshot
        # and capture its forecast & outcome heads for optimistic concurrency validation.
        proposed_repl_summary: str | None = None
        expected_repl_fc_id: str | None = None
        expected_repl_fc_rev: int | None = None
        expected_repl_oc_id: str | None = None
        expected_repl_oc_rev: int | None = None
        if payload.replacement_matchup_id is not None:
            cand_by_id = {c.matchup.matchup_id: c for c in detail.replacement_candidates}
            matched_cand = cand_by_id.get(payload.replacement_matchup_id)
            if matched_cand is not None:
                if matched_cand.latest_forecast_id is None:
                    raise OutcomeValidationError(
                        f"Linked replacement matchup {payload.replacement_matchup_id!r} has no recorded forecast revision."
                    )
                proposed_repl_summary = format_replacement_candidate_label(matched_cand)
                expected_repl_fc_id = matched_cand.latest_forecast_id
                expected_repl_fc_rev = matched_cand.latest_forecast_revision
                expected_repl_oc_id = matched_cand.latest_outcome_id
                expected_repl_oc_rev = matched_cand.latest_outcome_revision
            else:
                repl_mu = self._ledger.get_matchup(payload.replacement_matchup_id)
                if repl_mu is None:
                    raise MatchupNotFoundError(
                        f"replacement_matchup_id {payload.replacement_matchup_id!r} does not exist in matchups."
                    )
                if repl_mu.event_id != detail.event.event_id:
                    raise OutcomeValidationError(
                        f"replacement_matchup_id {payload.replacement_matchup_id!r} belongs to event "
                        f"{repl_mu.event_id!r}, expected same event {detail.event.event_id!r}."
                    )
                repl_participants = {repl_mu.canonical_fighter_1_id, repl_mu.canonical_fighter_2_id}
                shared = participants & repl_participants
                raise OutcomeValidationError(
                    f"replacement_matchup_id {payload.replacement_matchup_id!r} must share exactly one "
                    f"fighter identity with matchup {detail.matchup.matchup_id!r} (shared={sorted(shared)})."
                )

        # Validate method/round/scheduled_rounds, source meaningfulness, correction reason & no-op prevention.
        _validate_outcome_settlement_rules(
            payload,
            scheduled_rounds=detail.latest_forecast.scheduled_rounds,
            existing_outcome=current_outcome,
            enforce_scheduled_rounds=True,
            enforce_correction_policy=True,
            reject_identical_existing=True,
        )

        # Evaluate provisional temporal guard using the ledger's UTC clock (re-enforced inside write lock!).
        eval_dt = self._ledger._now_utc()
        temporal_guard = evaluate_outcome_temporal_guard(
            outcome_status=payload.outcome_status,
            scheduled_date_raw=detail.event.scheduled_date,
            event_start_utc_raw=detail.event.event_start_utc,
            forecast_event_starts_raw=detail.forecast_event_starts,
            now_utc=eval_dt,
        )
        if not temporal_guard.allowed:
            raise OutcomeValidationError(temporal_guard.reason)

        fc = detail.latest_forecast
        names_by_id = {
            fc.fighter_a_id: fc.fighter_a_name,
            fc.fighter_b_id: fc.fighter_b_name,
        }
        current_winner_name = (
            None
            if current_outcome is None or current_outcome.winner_fighter_id is None
            else names_by_id.get(current_outcome.winner_fighter_id, current_outcome.winner_fighter_id)
        )
        proposed_winner_name = (
            None
            if payload.winner_fighter_id is None
            else names_by_id.get(payload.winner_fighter_id, payload.winner_fighter_id)
        )

        expected_action = (
            SettlementAction.CORRECTION
            if current_outcome is not None
            else SettlementAction.INITIAL_SETTLEMENT
        )
        next_rev = 1 if current_outcome is None else current_outcome.revision_number + 1

        normalized_submission = OutcomeSubmission(
            matchup_id=payload.matchup_id,
            outcome_status=payload.outcome_status,
            source_ref=payload.source_ref,
            winner_fighter_id=payload.winner_fighter_id,
            outcome_method=payload.outcome_method,
            end_round=payload.end_round,
            replacement_matchup_id=payload.replacement_matchup_id,
            correction_reason=payload.correction_reason,
            notes=payload.notes,
        )

        return SettlementPreview(
            ledger_config_key=ledger_config_key,
            event=detail.event,
            matchup=detail.matchup,
            fighter_a_id=fc.fighter_a_id,
            fighter_a_name=fc.fighter_a_name,
            fighter_b_id=fc.fighter_b_id,
            fighter_b_name=fc.fighter_b_name,
            weight_class=fc.weight_class,
            scheduled_rounds=fc.scheduled_rounds,
            is_title=fc.is_title,
            forecast_revision_count=detail.forecast_revision_count,
            has_mixed_orientation=detail.has_mixed_orientation,
            expected_head_forecast_id=fc.forecast_id,
            expected_head_forecast_revision=fc.revision_number,
            expected_head_outcome_id=None if current_outcome is None else current_outcome.outcome_id,
            expected_head_outcome_revision=None if current_outcome is None else current_outcome.revision_number,
            current_outcome=current_outcome,
            current_winner_name=current_winner_name,
            current_replacement_summary=detail.current_replacement_summary,
            proposed_submission=normalized_submission,
            proposed_status=payload.outcome_status,
            proposed_winner_name=proposed_winner_name,
            proposed_replacement_summary=proposed_repl_summary,
            expected_action=expected_action,
            next_revision_number=next_rev,
            temporal_guard=temporal_guard,
            verified_occurred=True,
            draft_digest=compute_draft_digest(draft),
            preview_generated_at_utc=eval_dt.isoformat(),
            expected_replacement_head_forecast_id=expected_repl_fc_id,
            expected_replacement_head_forecast_revision=expected_repl_fc_rev,
            expected_replacement_head_outcome_id=expected_repl_oc_id,
            expected_replacement_head_outcome_revision=expected_repl_oc_rev,
        )

    def validate_pending_preview(
        self,
        pending: SettlementPreview,
        *,
        current_config_key: tuple[bool, str, str | None],
        current_draft: SettlementDraft | None,
        check_ledger_state: bool = True,
    ) -> tuple[bool, list[str]]:
        """Check whether a pending ``SettlementPreview`` still matches live config, form inputs, and DB state."""
        reasons: list[str] = []

        if pending.ledger_config_key != current_config_key:
            reasons.append("Local ledger configuration changed since preview.")

        if current_draft is None:
            reasons.append("Selected event or matchup is no longer active.")
            return False, reasons

        if current_draft.event_id != pending.event.event_id:
            reasons.append("Selected event changed since preview.")
        if current_draft.matchup_id != pending.matchup.matchup_id:
            reasons.append("Selected matchup changed since preview.")
        if bool(current_draft.is_correction) != (pending.expected_action is SettlementAction.CORRECTION):
            reasons.append("Settlement mode (initial settlement vs. correction) changed since preview.")
        if not reasons and compute_draft_digest(current_draft) != pending.draft_digest:
            reasons.append("Outcome form inputs changed since preview.")

        if check_ledger_state and not reasons:
            detail = self._ledger.get_matchup_settlement_detail(pending.matchup.matchup_id)
            if detail is None:
                reasons.append("Selected matchup is no longer present in the ledger.")
            else:
                actual_oc_id = None if detail.latest_outcome is None else detail.latest_outcome.outcome_id
                if actual_oc_id != pending.expected_head_outcome_id:
                    reasons.append(
                        "Another session recorded or corrected an outcome for this matchup since preview."
                    )
                if detail.latest_forecast.forecast_id != pending.expected_head_forecast_id:
                    reasons.append(
                        "A newer forecast revision was recorded for this matchup since preview."
                    )
                repl_id = pending.proposed_submission.replacement_matchup_id
                if repl_id is not None:
                    cand_by_id = {c.matchup.matchup_id: c for c in detail.replacement_candidates}
                    matched_cand = cand_by_id.get(repl_id)
                    if matched_cand is None:
                        reasons.append(
                            f"Linked replacement matchup {repl_id!r} is no longer available as a valid replacement."
                        )
                    else:
                        if matched_cand.latest_forecast_id != pending.expected_replacement_head_forecast_id:
                            reasons.append(
                                "A newer forecast revision was recorded for the linked replacement matchup since preview."
                            )
                        if matched_cand.latest_outcome_id != pending.expected_replacement_head_outcome_id:
                            reasons.append(
                                "The linked replacement matchup's outcome state changed since preview."
                            )

        return (len(reasons) == 0), reasons

    def commit_preview(
        self,
        pending: SettlementPreview,
        *,
        current_config_key: tuple[bool, str, str | None],
        current_draft: SettlementDraft | None,
    ) -> SettlementCommitResult:
        """Verify preview validity and persist the outcome inside an optimistic-concurrency write transaction."""
        valid, reasons = self.validate_pending_preview(
            pending,
            current_config_key=current_config_key,
            current_draft=current_draft,
            check_ledger_state=True,
        )
        if not valid:
            raise StaleSettlementPreviewError(
                "Pending outcome preview is stale and was not recorded: " + " ".join(reasons),
                reasons=reasons,
            )

        record_kwargs: dict[str, Any] = {
            "expected_head_outcome_id": pending.expected_head_outcome_id,
            "expected_head_forecast_id": pending.expected_head_forecast_id,
            "enforce_temporal_safeguards": True,
            "enforce_correction_policy": True,
            "enforce_scheduled_rounds": True,
        }
        if pending.proposed_submission.replacement_matchup_id is not None:
            record_kwargs["expected_replacement_head_outcome_id"] = pending.expected_replacement_head_outcome_id
            record_kwargs["expected_replacement_head_forecast_id"] = pending.expected_replacement_head_forecast_id

        write_result = self._ledger.record_outcome(
            pending.proposed_submission,
            **record_kwargs,
        )

        return SettlementCommitResult(
            ledger_config_key=pending.ledger_config_key,
            event_id=pending.event.event_id,
            event_name=pending.event.event_name,
            scheduled_date=pending.event.scheduled_date,
            matchup_id=pending.matchup.matchup_id,
            matchup_label=pending.matchup_label,
            fighter_names_by_id=(
                (pending.fighter_a_id, pending.fighter_a_name),
                (pending.fighter_b_id, pending.fighter_b_name),
            ),
            expected_action=pending.expected_action,
            write_result=write_result,
            previous_outcome=pending.current_outcome,
            replacement_summary=pending.proposed_replacement_summary,
            temporal_policy=pending.temporal_guard.policy,
        )
