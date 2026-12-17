"""Paired winner estimates from one immutable forecast comparison snapshot."""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
import math

from . import prospective_comparison as selection
from . import prospective_evaluation as evaluation
from . import prospective_uncertainty as uncertainty
from .forecast_ledger import (
    FighterOrientation, ForecastValidationError, MatchupCohort, OutcomeStatus, derive_matchup_id,
)
from .prospective_comparison import ComparisonReport, Disposition, MatchupAudit, PairedForecast
from .prospective_evaluation import NEUTRAL_BRIER_BASELINE, SelectedForecastRef
from .prospective_uncertainty import BootstrapInterval, Evidence, UncertaintyConfig


class ComparisonEvidence(StrEnum):
    INCOMPLETE = "incomplete_paired_coverage"
    DATASET = "different_dataset_provenance"
    AS_OF = "different_predictor_as_of_dates"
    TIMING = "different_recording_times"
    GAP = "recording_gap_restriction"
    COHORT = "non_primary_cohort"
    TIES = "directional_ties"
    DEPENDENCE = "possible_cross_event_dependence"
    REPRESENTATIVENESS = "limited_representativeness"


class Interpretation(StrEnum):
    CANDIDATE = "interval_favors_candidate"
    REFERENCE = "interval_favors_reference"
    ZERO = "includes_zero"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class WinnerContribution:
    forecast_id: str
    revision_number: int
    winner_probability: float
    predicted_winner_id: str | None
    is_tie: bool
    correct: bool | None
    brier: float
    log_loss: float


@dataclass(frozen=True)
class PairedObservation:
    matchup_id: str
    event_id: str
    outcome_id: str
    outcome_revision: int
    winner_id: str
    reference: WinnerContribution
    candidate: WinnerContribution

    @property
    def accuracy_improvement(self) -> int | None:
        a, b = self.reference.correct, self.candidate.correct
        return None if a is None or b is None else int(b) - int(a)

    @property
    def brier_improvement(self) -> float:
        return self.reference.brier - self.candidate.brier

    @property
    def log_loss_improvement(self) -> float:
        return self.reference.log_loss - self.candidate.log_loss

    @property
    def brier_skill_improvement(self) -> float:
        return self.brier_improvement / NEUTRAL_BRIER_BASELINE


@dataclass(frozen=True)
class DirectionalAgreement:
    both_correct: int
    both_incorrect: int
    reference_only_correct: int
    candidate_only_correct: int
    reference_only_tied: int
    candidate_only_tied: int
    both_tied: int

    @property
    def directional_disagreement(self) -> int:
        return self.reference_only_correct + self.candidate_only_correct

    @property
    def both_directional(self) -> int:
        return self.both_correct + self.both_incorrect + self.directional_disagreement

    @property
    def disagreement_rate(self) -> float | None:
        return self.directional_disagreement / self.both_directional if self.both_directional else None


@dataclass(frozen=True)
class PairedMetric:
    reference: float | None
    candidate: float | None
    improvement: float | None
    observations: int
    events: int
    bootstrap: BootstrapInterval
    warnings: tuple[Evidence | ComparisonEvidence, ...]

    @property
    def interpretation(self) -> Interpretation:
        low, high = self.bootstrap.lower, self.bootstrap.upper
        if low is None or high is None:
            return Interpretation.UNAVAILABLE
        if low > 0:
            return Interpretation.CANDIDATE
        if high < 0:
            return Interpretation.REFERENCE
        return Interpretation.ZERO


@dataclass(frozen=True)
class PairedComparisonReport:
    comparison_config: selection.ComparisonConfig
    coverage: selection.ComparisonCoverage
    config: UncertaintyConfig
    observations: tuple[PairedObservation, ...]
    agreement: DirectionalAgreement
    warnings: tuple[ComparisonEvidence, ...]
    directional_accuracy: PairedMetric
    brier_score: PairedMetric
    log_loss: PairedMetric
    brier_skill_score: PairedMetric


def _validate_selection(row: MatchupAudit, side: selection.SelectionAudit,
                        fingerprint: str, first_outcome: int | None) -> None:
    if not 0 <= side.qualifying <= side.revisions or side.invalid_timestamps:
        raise ValueError("invalid qualifying revision count")
    ref = side.forecast
    if ref is None:
        if side.qualifying or side.selected_id is not None or side.selected_revision is not None:
            raise ValueError("missing selected forecast")
        return
    if (not side.qualifying or side.reasons or not ref.forecast_id
            or type(ref.revision_number) is not int or ref.revision_number < 1
            or type(side.selected_revision) is not int or side.selected_id != ref.forecast_id
            or side.selected_revision != ref.revision_number):
        raise ValueError("selected forecast contradicts revision audit")
    if ref.model_artifact_fingerprint != fingerprint:
        raise ValueError("selected forecast fingerprint contradicts configuration")
    a, b = ref.fighter_a_id, ref.fighter_b_id
    if ref.matchup_id != row.matchup_id or derive_matchup_id(row.event_id, a, b) != row.matchup_id:
        raise ValueError("event or forecast fighters contradict matchup identity")
    orientation = FighterOrientation.CANONICAL if a < b else FighterOrientation.REVERSED
    if ref.original_orientation is not orientation:
        raise ValueError("invalid forecast orientation")
    recorded = evaluation._iso_to_utc_microseconds(ref.recorded_at_utc)
    cutoff = evaluation._iso_to_utc_microseconds(ref.eligibility_cutoff_utc)
    if recorded is None or cutoff is None or recorded >= cutoff:
        raise ValueError("invalid recording time or eligibility cutoff")
    if ref.model_trained_at_utc is not None:
        trained = evaluation._iso_to_utc_microseconds(ref.model_trained_at_utc)
        if trained is None or trained > recorded or trained >= cutoff:
            raise ValueError("invalid model training time relative to recording or cutoff")
    if first_outcome is not None and recorded >= first_outcome:
        raise ValueError("forecast must precede first outcome")
    evaluation._validate_binary_probabilities(ref.prob_a, ref.prob_b)


def _validate_row(row: MatchupAudit, config: selection.ComparisonConfig,
                  forecast_ids: set[str], outcome_ids: set[str]) -> None:
    status = row.disposition
    if not isinstance(status, Disposition):
        raise ValueError("invalid audit disposition")
    filtered = config.event_ids is not None and row.event_id not in config.event_ids
    if filtered != (status is Disposition.EVENT_FILTER):
        raise ValueError("event filter contradicts disposition")
    # These exclusions can legitimately contain unparseable ledger records.
    if filtered or status in (Disposition.INVALID_RECORD, Disposition.INVALID_OUTCOME):
        if row.pair is not None:
            raise ValueError("excluded audit row contains a pair")
        if not filtered and not row.reasons:
            raise ValueError("invalid audit record lacks exclusion reason")
        return
    first = None
    outcome = row.outcome
    if outcome is not None:
        if not outcome.outcome_id or outcome.outcome_id in outcome_ids:
            raise ValueError("missing or duplicate outcome ID")
        outcome_ids.add(outcome.outcome_id)
        # Outcome counts cover the complete, contiguous history for this matchup.
        if (type(outcome.revision_number) is not int or outcome.revision_number < 1
                or type(outcome.outcome_revision_count) is not int
                or outcome.revision_number != outcome.outcome_revision_count):
            raise ValueError("latest outcome revision must equal the positive revision count")
        first = evaluation._iso_to_utc_microseconds(outcome.first_outcome_recorded_at_utc)
        latest = evaluation._iso_to_utc_microseconds(outcome.recorded_at_utc)
        if (first is None or latest is None or latest < first
                or (outcome.revision_number == 1 and latest != first)):
            raise ValueError("inconsistent first and authoritative outcome timestamps")

    for side, fingerprint in ((row.reference, config.reference_fingerprint),
                              (row.candidate, config.candidate_fingerprint)):
        _validate_selection(row, side, fingerprint, first)
        if side.forecast is not None:
            if side.forecast.forecast_id in forecast_ids:
                raise ValueError("duplicate selected forecast ID")
            forecast_ids.add(side.forecast.forecast_id)

    x, y = row.reference.forecast, row.candidate.forecast
    if x is None or y is None:
        expected = Disposition.NEITHER
        if x or y:
            expected = Disposition.REFERENCE_ONLY if x else Disposition.CANDIDATE_ONLY
        if status is not expected or row.pair is not None or row.gap_seconds is not None:
            raise ValueError("missing forecast contradicts disposition")
        return

    micros = evaluation._iso_to_utc_microseconds
    gap = abs(micros(x.recorded_at_utc) - micros(y.recorded_at_utc)) / 1_000_000
    if row.gap_seconds != gap:
        raise ValueError("inconsistent recording gap")
    # Forecast revisions span all releases, while each side counts one fingerprint.
    if x.revision_number == y.revision_number:
        raise ValueError("different releases cannot share a matchup forecast revision")
    if (not selection._compatible_weight_context(x, y) or x.scheduled_rounds != y.scheduled_rounds
            or x.is_title != y.is_title or micros(x.eligibility_cutoff_utc) != micros(y.eligibility_cutoff_utc)):
        expected = Disposition.INCOMPATIBLE_CONTEXT
    elif x.matchup_cohort != y.matchup_cohort:
        expected = Disposition.COHORT_MISMATCH
    elif x.matchup_cohort != config.cohort:
        expected = Disposition.COHORT_FILTER
    elif config.max_gap_seconds is not None and gap > config.max_gap_seconds:
        expected = Disposition.GAP_EXCEEDED
    else:
        expected = None
    if expected is not None:
        if status is not expected or row.pair is not None:
            raise ValueError("inconsistent exclusion disposition")
        return

    pair = row.pair
    if (pair is None or pair.matchup_id != row.matchup_id or pair.event_id != row.event_id
            or pair.reference != x or pair.candidate != y or pair.outcome != row.outcome
            or pair.gap_seconds != gap):
        raise ValueError("pair references contradict matchup audit")
    # Equal dataclasses can still substitute booleans or floats for integer revisions.
    if (type(pair.reference.revision_number) is not int
            or type(pair.candidate.revision_number) is not int
            or (pair.outcome is not None and (type(pair.outcome.revision_number) is not int
                                              or type(pair.outcome.outcome_revision_count) is not int))):
        raise ValueError("pair revision metadata must use integers")
    if (pair.fighter_ids != tuple(sorted((x.fighter_a_id, x.fighter_b_id)))
            or pair.fighter_ids != tuple(sorted((y.fighter_a_id, y.fighter_b_id)))):
        raise ValueError("inconsistent canonical fighter identities")
    fields = ("data_source_commit", "latest_historical_fight_date", "predictor_as_of_date")
    if pair.provenance_differences != tuple(k for k in fields if getattr(x, k) != getattr(y, k)):
        raise ValueError("inconsistent provenance differences")
    outcome = pair.outcome
    if outcome is None:
        if status is not Disposition.PENDING:
            raise ValueError("missing outcome for settled pair")
    else:
        if (not isinstance(outcome.outcome_status, OutcomeStatus)
                or outcome.outcome_status.value != status.value):
            raise ValueError("outcome contradicts audit disposition")
        winner = outcome.winner_fighter_id
        if status is Disposition.WIN:
            if winner not in pair.fighter_ids:
                raise ValueError("winner outside fighter pair")
        elif winner is not None:
            raise ValueError("noncompetitive outcome has a winner")


def _validated_pairs(report: ComparisonReport) -> tuple[PairedForecast, ...]:
    if report.config.reference_fingerprint == report.config.candidate_fingerprint:
        raise ValueError("distinct model fingerprints required")
    seen = set()
    forecast_ids, outcome_ids = set(), set()
    for row in report.matchups:
        if not row.matchup_id or row.matchup_id in seen:
            raise ValueError("missing or duplicate matchup ID")
        seen.add(row.matchup_id)
        try:
            _validate_row(row, report.config, forecast_ids, outcome_ids)
        except (ForecastValidationError, evaluation.EvaluationValidationError,
                AttributeError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid matchup {row.matchup_id}: {exc}") from exc
    pairs = report.competitive_pairs
    if (selection._coverage(report.matchups) != report.coverage
            or len(pairs) != report.coverage.count(Disposition.WIN)):
        raise ValueError("comparison coverage contradicts audit rows")
    return tuple(sorted(pairs, key=lambda p: (p.event_id, p.matchup_id)))


def _score(ref: SelectedForecastRef, winner: str) -> WinnerContribution:
    side, tie, correct, _, brier, loss = evaluation._evaluate_winner_observation(
        ref.prob_a, ref.prob_b, int(winner == ref.fighter_a_id))
    predicted = {"A": ref.fighter_a_id, "B": ref.fighter_b_id, None: None}[side]
    return WinnerContribution(ref.forecast_id, ref.revision_number, ref.probability_for(winner),
                              predicted, tie, correct, brier, loss)


def _observe(pair: PairedForecast) -> PairedObservation:
    outcome = pair.outcome
    winner = outcome.winner_fighter_id
    return PairedObservation(pair.matchup_id, pair.event_id, outcome.outcome_id,
                             outcome.revision_number, winner, _score(pair.reference, winner),
                             _score(pair.candidate, winner))


def _agreement(rows: tuple[PairedObservation, ...]) -> DirectionalAgreement:
    counts = Counter((r.reference.correct, r.candidate.correct) for r in rows)
    return DirectionalAgreement(
        counts[True, True], counts[False, False], counts[True, False], counts[False, True],
        counts[None, True] + counts[None, False], counts[True, None] + counts[False, None],
        counts[None, None],
    )


def _warnings(report: ComparisonReport, ties: bool) -> tuple[ComparisonEvidence, ...]:
    codes = [ComparisonEvidence.DEPENDENCE, ComparisonEvidence.REPRESENTATIVENESS]
    if report.coverage.count(Disposition.WIN) < report.coverage.total_matchups:
        codes.append(ComparisonEvidence.INCOMPLETE)
    refs = [ref for p in report.pairs for ref in (p.reference, p.candidate)]
    if len({(r.data_source_commit, r.latest_historical_fight_date) for r in refs}) > 1:
        codes.append(ComparisonEvidence.DATASET)
    if len({r.predictor_as_of_date for r in refs}) > 1:
        codes.append(ComparisonEvidence.AS_OF)
    if any(p.gap_seconds for p in report.pairs):
        codes.append(ComparisonEvidence.TIMING)
    if report.config.max_gap_seconds is not None:
        codes.append(ComparisonEvidence.GAP)
    if report.config.cohort is not MatchupCohort.KNOWN_WITH_HISTORY:
        codes.append(ComparisonEvidence.COHORT)
    if ties:
        codes.append(ComparisonEvidence.TIES)
    return tuple(codes)


def _skill(brier: PairedMetric) -> PairedMetric:
    if not brier.observations:
        return brier
    baseline = NEUTRAL_BRIER_BASELINE
    interval = brier.bootstrap
    if interval.lower is not None:
        # Differences scale positively, unlike absolute skill estimates.
        interval = replace(interval, lower=interval.lower / baseline, upper=interval.upper / baseline)
    return replace(brier, reference=1 - brier.reference / baseline,
                   candidate=1 - brier.candidate / baseline,
                   improvement=brier.improvement / baseline, bootstrap=interval)


def evaluate_paired_comparison(report: ComparisonReport, *,
                               config: UncertaintyConfig = UncertaintyConfig()) -> PairedComparisonReport:
    """Estimate candidate improvements on the same matchups for both releases."""
    if not isinstance(report, ComparisonReport) or not isinstance(config, UncertaintyConfig):
        raise ValueError("expected a ComparisonReport and UncertaintyConfig")
    rows = tuple(_observe(p) for p in _validated_pairs(report))
    agreement = _agreement(rows)
    warnings = _warnings(report, agreement.both_directional < len(rows))

    def metric(value: Callable[[WinnerContribution], float | None],
               improvement: Callable[[PairedObservation], float | None]) -> PairedMetric:
        reference, candidate = [], []
        groups = defaultdict(list)
        for row in rows:
            delta = improvement(row)
            if delta is None:
                continue
            reference.append(value(row.reference))
            candidate.append(value(row.candidate))
            groups[row.event_id].append(delta)
        n = len(reference)
        delta = math.fsum(d for group in groups.values() for d in group) / n if n else None
        empty = Evidence.NO_DIRECTIONAL if rows else Evidence.NO_EVALUATED
        summary = uncertainty._metric(groups, delta, config, empty)
        interval = summary.bootstrap
        codes = warnings + summary.warnings
        if interval.reason is not None:
            codes += (interval.reason,)
        return PairedMetric(math.fsum(reference) / n if n else None,
                            math.fsum(candidate) / n if n else None,
                            delta, n, summary.events, interval, codes)

    accuracy = metric(lambda c: c.correct, lambda r: r.accuracy_improvement)
    brier = metric(lambda c: c.brier, lambda r: r.brier_improvement)
    loss = metric(lambda c: c.log_loss, lambda r: r.log_loss_improvement)
    return PairedComparisonReport(report.config, report.coverage, config, rows, agreement,
                                  warnings, accuracy, brier, loss, _skill(brier))
