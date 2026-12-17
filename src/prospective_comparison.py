"""Read-only paired forecast selection. No inference or performance estimation."""
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
import math
from pathlib import Path
import re
import sqlite3

from . import prospective_evaluation as ev
from .forecast_ledger import (
    FighterOrientation, ForecastLedger, ForecastValidationError, MatchupCohort,
    OutcomeStatus, derive_matchup_id,
)
from .model_provenance import validate_sha256_hex


@dataclass(frozen=True)
class ComparisonConfig:
    reference_fingerprint: str
    candidate_fingerprint: str
    policy: ev.ForecastSelectionPolicy = ev.ForecastSelectionPolicy.FIRST_ELIGIBLE
    cohort: MatchupCohort = MatchupCohort.KNOWN_WITH_HISTORY
    event_ids: tuple[str, ...] | None = None
    max_gap_seconds: float | None = None

    def __post_init__(self):
        for fingerprint in (self.reference_fingerprint, self.candidate_fingerprint):
            if len(validate_sha256_hex(fingerprint)) != 64:
                raise ValueError("Expected a complete SHA-256 digest")
        if self.reference_fingerprint == self.candidate_fingerprint:
            raise ValueError("Comparison requires distinct fingerprints")
        object.__setattr__(self, "policy", ev.ForecastSelectionPolicy(self.policy))
        object.__setattr__(self, "cohort", MatchupCohort(self.cohort))
        object.__setattr__(self, "event_ids", ev._normalize_optional_filter(self.event_ids, "event_ids"))
        gap = self.max_gap_seconds
        if gap is not None and (type(gap) not in (int, float) or gap < 0 or not math.isfinite(gap)):
            raise ValueError("max_gap_seconds must be finite and nonnegative")


class Disposition(StrEnum):
    EVENT_FILTER = "event_filter"
    INVALID_RECORD = "invalid_record"
    INVALID_OUTCOME = "invalid_outcome"
    NEITHER = "neither"
    REFERENCE_ONLY = "reference_only"
    CANDIDATE_ONLY = "candidate_only"
    INCOMPATIBLE_CONTEXT = "incompatible_context"
    COHORT_MISMATCH = "cohort_mismatch"
    COHORT_FILTER = "cohort_filter"
    GAP_EXCEEDED = "gap_exceeded"
    PENDING = "pending"
    WIN = "win"
    DRAW = "draw"
    NO_CONTEST = "no_contest"
    CANCELLED = "cancelled"
    OPPONENT_REPLACED = "opponent_replaced"


@dataclass(frozen=True)
class SelectionAudit:
    revisions: int
    qualifying: int
    selected_id: str | None
    selected_revision: int | None
    forecast: ev.SelectedForecastRef | None
    reasons: tuple[str, ...]
    invalid_timestamps: int
    stored_excluded: int
    historical_replays: int
    cutoff_excluded: int
    post_outcome_excluded: int


@dataclass(frozen=True)
class PairedForecast:
    matchup_id: str
    event_id: str
    fighter_ids: tuple[str, str]
    reference: ev.SelectedForecastRef
    candidate: ev.SelectedForecastRef
    outcome: ev.OutcomeRef | None
    gap_seconds: float
    provenance_differences: tuple[str, ...]

    @property
    def probabilities(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """One (reference, candidate) tuple per canonical fighter."""
        a, b = self.fighter_ids
        return ((self.reference.probability_for(a), self.candidate.probability_for(a)),
                (self.reference.probability_for(b), self.candidate.probability_for(b)))


@dataclass(frozen=True)
class MatchupAudit:
    matchup_id: str
    event_id: str
    reference: SelectionAudit
    candidate: SelectionAudit
    outcome: ev.OutcomeRef | None
    disposition: Disposition
    reasons: tuple[str, ...]
    gap_seconds: float | None
    pair: PairedForecast | None


@dataclass(frozen=True)
class ComparisonCoverage:
    total_matchups: int
    reference_present: int
    candidate_present: int
    reference_only: int
    candidate_only: int
    neither: int
    both: int
    compatible_pairs: int
    excluded_revisions: int
    invalid_candidate_timestamps: int
    dispositions: tuple[tuple[Disposition, int], ...]

    def count(self, disposition: Disposition) -> int:
        return dict(self.dispositions)[disposition]


@dataclass(frozen=True)
class ComparisonReport:
    config: ComparisonConfig
    coverage: ComparisonCoverage
    matchups: tuple[MatchupAudit, ...]

    @property
    def pairs(self) -> tuple[PairedForecast, ...]:
        return tuple(m.pair for m in self.matchups if m.pair is not None)

    @property
    def competitive_pairs(self) -> tuple[PairedForecast, ...]:
        return tuple(p for p in self.pairs if p.outcome and p.outcome.outcome_status is OutcomeStatus.WIN)


def _selection(row: sqlite3.Row) -> SelectionAudit:
    ref, errors, _ = ev._parse_selected_forecast_from_row(row)
    if ref is None and not errors:
        errors.extend(ev._no_qualifying_forecast_reasons(row))
    if ref:
        expected = (FighterOrientation.CANONICAL if ref.fighter_a_id < ref.fighter_b_id
                    else FighterOrientation.REVERSED)
        if expected != ref.original_orientation:
            errors.append("orientation")
        if row["sf_event_id"] != row["event_id"]:
            errors.append("event_id")
    return SelectionAudit(row["forecast_revision_count"], row["qualifying_forecast_count"],
                          row["sf_forecast_id"], row["sf_revision_number"], ref,
                          tuple(errors), row["invalid_candidate_ts_count"],
                          row["stored_excluded_count"], row["historical_replay_count"],
                          row["cutoff_excluded_count"], row["post_outcome_excluded_count"])


def _compatible_weight_context(x: ev.SelectedForecastRef, y: ev.SelectedForecastRef) -> bool:
    """Compare recorded terms without guessing limits or converting units."""
    def label(ref: ev.SelectedForecastRef) -> str:
        raw = " ".join(ref.weight_class.casefold().split())
        return re.sub(r"\b(catch|open)[ -]?weight\b", r"\1 weight", raw)

    left, right = label(x), label(y)
    classes = {x.canonical_weight_class, y.canonical_weight_class}
    if classes <= {"Catch Weight", "Open Weight", "Other"}:
        # Joined spellings can be stored as Other even for a named catch/open bout.
        return left == right
    if len(classes) != 1:
        return False
    if left == right:
        return True

    # Permit conventional division labels only. Additional terms (including
    # any contracted limit) require full normalized equality above.
    division = re.escape(x.canonical_weight_class.casefold())
    named = re.compile(rf"(?:ufc )?(?:interim )?{division}(?: title| championship)?(?: bout)?")
    return bool(named.fullmatch(left) and named.fullmatch(right))


def _audit(left: sqlite3.Row, right: sqlite3.Row, config: ComparisonConfig,
           events: frozenset[str] | None) -> MatchupAudit:
    mid, event = left["matchup_id"], left["event_id"]
    if mid != right["matchup_id"] or left["lo_outcome_id"] != right["lo_outcome_id"]:
        raise ev.CorruptLedgerError("Inconsistent comparison snapshot")
    fighters = left["canonical_fighter_1_id"], left["canonical_fighter_2_id"]
    a, b = _selection(left), _selection(right)
    x, y = a.forecast, b.forecast
    _, outcome, error = ev._parse_outcome_from_row(left)
    if left["lo_invalid_outcome_ts_count"]:
        error = "invalid_outcome_timestamp"
    if outcome:
        win = outcome.outcome_status is OutcomeStatus.WIN
        if (win and outcome.winner_fighter_id not in fighters) or (
                not win and outcome.winner_fighter_id is not None):
            error = "invalid_winner"
    try:
        valid = fighters[0] < fighters[1] and derive_matchup_id(event, *fighters) == mid
    except (ForecastValidationError, TypeError):
        valid = False

    gap = None
    if x and y:
        gap = abs(ev._iso_to_utc_microseconds(x.recorded_at_utc)
                  - ev._iso_to_utc_microseconds(y.recorded_at_utc)) / 1_000_000

    def result(status: Disposition, *reasons: str, pair=None):
        return MatchupAudit(mid, event, a, b, outcome, status, reasons, gap, pair)

    if events is not None and event not in events:
        return result(Disposition.EVENT_FILTER)
    if not valid:
        return result(Disposition.INVALID_RECORD, "matchup_identity")
    if error:
        return result(Disposition.INVALID_OUTCOME, error)
    if a.invalid_timestamps or b.invalid_timestamps:
        return result(Disposition.INVALID_RECORD, "invalid_forecast_timestamp")
    if any(s.qualifying and s.reasons for s in (a, b)):
        return result(Disposition.INVALID_RECORD, "invalid_selection")
    if not x or not y:
        if x:
            return result(Disposition.REFERENCE_ONLY)
        return result(Disposition.CANDIDATE_ONLY if y else Disposition.NEITHER)

    differences = []
    if not _compatible_weight_context(x, y):
        differences.append("canonical_weight_class" if x.canonical_weight_class != y.canonical_weight_class
                           else "weight_context")
    differences.extend(key for key in ("scheduled_rounds", "is_title") if getattr(x, key) != getattr(y, key))
    if ev._iso_to_utc_microseconds(x.eligibility_cutoff_utc) != ev._iso_to_utc_microseconds(
            y.eligibility_cutoff_utc):
        differences.append("eligibility_cutoff_utc")
    if differences:
        return result(Disposition.INCOMPATIBLE_CONTEXT, *differences)
    if x.matchup_cohort != y.matchup_cohort:
        return result(Disposition.COHORT_MISMATCH)
    if x.matchup_cohort != config.cohort:
        return result(Disposition.COHORT_FILTER)
    if config.max_gap_seconds is not None and gap > config.max_gap_seconds:
        return result(Disposition.GAP_EXCEEDED)
    provenance = tuple(k for k in ("data_source_commit", "latest_historical_fight_date",
                                    "predictor_as_of_date") if getattr(x, k) != getattr(y, k))
    pair = PairedForecast(mid, event, fighters, x, y, outcome, gap, provenance)
    return result(Disposition(outcome.outcome_status.value) if outcome else Disposition.PENDING,
                  pair=pair)


def _coverage(rows: tuple[MatchupAudit, ...]) -> ComparisonCoverage:
    counts = Counter(m.disposition for m in rows)
    population = Counter((bool(m.reference.qualifying), bool(m.candidate.qualifying)) for m in rows)
    pairs = sum(m.pair is not None for m in rows)
    if (sum(population.values()) != len(rows) or sum(counts.values()) != len(rows)
            or pairs > population[True, True]
            or pairs != counts[Disposition.PENDING] + sum(counts[s.value] for s in OutcomeStatus)):
        raise ev.CorruptLedgerError("Comparison counts do not reconcile")
    return ComparisonCoverage(
        len(rows), sum(bool(m.reference.revisions) for m in rows),
        sum(bool(m.candidate.revisions) for m in rows),
        population[True, False], population[False, True], population[False, False],
        population[True, True], pairs,
        sum(s.revisions - s.qualifying for m in rows for s in (m.reference, m.candidate)),
        sum(s.invalid_timestamps for m in rows for s in (m.reference, m.candidate)),
        tuple((d, counts[d]) for d in Disposition),
    )


def select_paired_forecasts(ledger_or_path: ForecastLedger | Path | str,
                            config: ComparisonConfig) -> ComparisonReport:
    """Stream two identically ordered, fingerprint-restricted selections in one snapshot."""
    path = ev._resolve_db_path(ledger_or_path)
    events = None if config.event_ids is None else frozenset(config.event_ids)
    sql = ev._build_snapshot_matchup_sql(config.policy, restrict_fingerprint=True)
    with closing(ev._open_readonly_connection(path)) as conn, ev._readonly_snapshot_transaction(conn):
        ev._validate_schema_v2_readonly(conn, path)
        ev._validate_foreign_keys_readonly(conn, path)
        try:
            total = conn.execute("SELECT COUNT(*) FROM matchups").fetchone()[0]
            left = conn.execute(sql, (config.reference_fingerprint,))
            right = conn.execute(sql, (config.candidate_fingerprint,))
            rows = tuple(_audit(a, b, config, events) for a, b in zip(left, right, strict=True))
        except sqlite3.DatabaseError as exc:
            raise ev.CorruptLedgerError("Failed to read paired selections") from exc
        if len(rows) != total or len({m.matchup_id for m in rows}) != total:
            raise ev.CorruptLedgerError("Incomplete or duplicate matchup population")
    return ComparisonReport(config, _coverage(rows), rows)
