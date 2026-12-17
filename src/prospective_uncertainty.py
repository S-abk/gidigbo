"""Read-only winner uncertainty for one scope of a prospective evaluation."""

from collections import defaultdict
from dataclasses import dataclass, replace
from enum import StrEnum
import math
from random import Random
from statistics import NormalDist

from .forecast_ledger import MatchupCohort
from .prospective_evaluation import (
    COHORT_DISPLAY_ORDER,
    LOG_LOSS_CLIP_EPS,
    NEUTRAL_BRIER_BASELINE,
    CohortEvaluationSummary,
    CombinedCohortSummary,
    EvaluationClassification as Classification,
    EvaluationConfig,
    MatchupEvaluation,
    ProspectiveEvaluationReport,
    ProvenanceAuditSummary,
    WinnerMetrics,
)


class Evidence(StrEnum):
    NO_EVALUATED = "no_evaluated_observations"
    NO_DIRECTIONAL = "no_directional_observations"
    SINGLE_EVENT = "single_contributing_event"
    INSUFFICIENT_EVENTS = "insufficient_contributing_events"
    VERY_LIMITED = "very_limited_event_coverage"
    LIMITED = "limited_event_coverage"
    DEGENERATE = "degenerate_bootstrap_distribution"
    INSUFFICIENT_VALID = "insufficient_valid_bootstrap_replicates"
    MIXED = "mixed_model_evidence"
    POOLED = "explicitly_pooled_cohort_evidence"
    INDEPENDENCE = "matchup_independence_assumption"


def _critical_value(confidence: float) -> float:
    if type(confidence) not in (float, int) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one, exclusively")
    tail = (1 - confidence) / 2
    if tail == 0.5:
        raise ValueError("confidence too small for floating-point precision")
    return -NormalDist().inv_cdf(tail)


@dataclass(frozen=True)
class UncertaintyConfig:
    confidence: float = 0.95
    repetitions: int = 2000
    seed: int = 42
    minimum_events: int = 20

    def __post_init__(self) -> None:
        _critical_value(self.confidence)
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name in ("repetitions", "minimum_events"):
            value = getattr(self, name)
            if type(value) is not int or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")


@dataclass(frozen=True)
class Interval:
    method: str
    lower: float | None = None
    upper: float | None = None
    reason: Evidence | None = None
    warnings: tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class BootstrapInterval(Interval):
    requested: int = 0
    valid: int = 0
    invalid: int = 0


@dataclass(frozen=True)
class MetricUncertainty:
    estimate: float | None
    observations: int
    events: int
    bootstrap: BootstrapInterval
    warnings: tuple[Evidence, ...]


@dataclass(frozen=True)
class UncertaintyReport:
    evaluation_config: EvaluationConfig
    config: UncertaintyConfig
    cohorts: tuple[MatchupCohort, ...]
    evaluated_matchup_ids: tuple[str, ...]
    evaluated_provenance: ProvenanceAuditSummary
    winner_metrics: WinnerMetrics
    warnings: tuple[Evidence, ...]
    accuracy_wilson: Interval
    directional_accuracy: MetricUncertainty
    brier_score: MetricUncertainty
    log_loss: MetricUncertainty
    brier_skill_score: MetricUncertainty


def wilson_interval(correct: int, total: int, confidence: float = 0.95) -> Interval:
    """Two-sided matchup-level score interval assuming independent outcomes."""
    z = _critical_value(confidence)
    if type(correct) is not int or type(total) is not int or not 0 <= correct <= total:
        raise ValueError("expected integer counts with 0 <= correct <= total")
    base = Interval("matchup_level_wilson", warnings=(Evidence.INDEPENDENCE,))
    if not total:
        return replace(base, reason=Evidence.NO_DIRECTIONAL)
    p = correct / total
    center = correct + z * z / 2
    radius = z * math.sqrt(correct * (1 - p) + z * z / 4)
    scale = total + z * z
    return replace(base, lower=max(0., (center - radius) / scale) if correct else 0.,
                   upper=min(1., (center + radius) / scale) if correct < total else 1.)


def _percentile(values: list[float], q: float) -> float:
    position = (len(values) - 1) * q
    i = int(position)
    return values[i] + (position - i) * (values[math.ceil(position)] - values[i])


def _bootstrap(events: list[tuple[float, int]], config: UncertaintyConfig,
               empty: Evidence) -> BootstrapInterval:
    result = BootstrapInterval("event_cluster_percentile", requested=config.repetitions)
    size = len(events)
    if not size:
        return replace(result, reason=empty)
    if size < config.minimum_events:
        reason = Evidence.SINGLE_EVENT if size == 1 else Evidence.INSUFFICIENT_EVENTS
        return replace(result, reason=reason)

    rng = Random(config.seed)
    values = []
    for _ in range(config.repetitions):
        # Each draw carries both the event total and its matchup denominator.
        sample = rng.choices(events, k=size)
        value = math.fsum(s for s, _ in sample) / sum(n for _, n in sample)
        if math.isfinite(value):
            values.append(value)
    result = replace(result, valid=len(values), invalid=config.repetitions - len(values))
    if result.invalid:
        return replace(result, reason=Evidence.INSUFFICIENT_VALID)
    values.sort()
    tail = (1 - config.confidence) / 2
    low, high = _percentile(values, tail), _percentile(values, 1 - tail)
    # Identical rates with unequal cluster sizes can differ by rounding noise.
    if math.isclose(low, high, rel_tol=1e-15):
        return replace(result, reason=Evidence.DEGENERATE)
    return replace(result, lower=low, upper=high)


def _metric(groups: dict[str, list[float]], estimate: float | None,
            config: UncertaintyConfig, empty: Evidence) -> MetricUncertainty:
    events = [(math.fsum(groups[key]), len(groups[key])) for key in sorted(groups)]
    count = sum(n for _, n in events)
    mean = math.fsum(x for group in groups.values() for x in group) / count if count else None
    if mean != estimate:
        raise ValueError("winner estimate disagrees with evaluated contributions")
    warnings = ()
    if 0 < len(events) < 10:
        warnings = (Evidence.VERY_LIMITED,)
    elif 10 <= len(events) < 30:
        warnings = (Evidence.LIMITED,)
    return MetricUncertainty(estimate, count, len(events),
                             _bootstrap(events, config, empty), warnings)


def _skill(brier: MetricUncertainty, metrics: WinnerMetrics) -> MetricUncertainty:
    baseline = metrics.neutral_baselines.brier_score
    if baseline != NEUTRAL_BRIER_BASELINE:
        raise ValueError("unexpected neutral Brier baseline")
    estimate = None if brier.estimate is None else 1 - brier.estimate / baseline
    if estimate != metrics.brier_skill_score:
        raise ValueError("inconsistent Brier skill score")
    interval = brier.bootstrap
    if interval.lower is not None and interval.upper is not None:
        low, high = 1 - interval.upper / baseline, 1 - interval.lower / baseline
        if low == high:
            interval = replace(interval, lower=None, upper=None, reason=Evidence.DEGENERATE)
        else:
            interval = replace(interval, lower=low, upper=high)
    return replace(brier, estimate=estimate, bootstrap=interval)


def _observations(report: ProspectiveEvaluationReport,
                  summary: CohortEvaluationSummary | CombinedCohortSummary,
                  cohorts: tuple[MatchupCohort, ...]) -> list[MatchupEvaluation]:
    rows = {}
    seen = set()
    for row in report.matchups:
        if not isinstance(row.matchup_id, str) or not row.matchup_id.strip() or row.matchup_id in seen:
            raise ValueError("missing or duplicate matchup ID")
        seen.add(row.matchup_id)
        if row.cohort_classification is not Classification.EVALUATED:
            if row.classification is Classification.EVALUATED:
                raise ValueError("inconsistent evaluated classification")
            continue
        ref = row.selected_forecast
        if ref is None or ref.matchup_id != row.matchup_id or ref.matchup_cohort not in COHORT_DISPLAY_ORDER:
            raise ValueError("invalid evaluated forecast reference")
        expected = (Classification.EVALUATED if ref.matchup_cohort is report.primary_cohort
                    else Classification.EXCLUDED_COHORT)
        if row.classification is not expected:
            raise ValueError("inconsistent primary classification")
        if ref.matchup_cohort in cohorts:
            rows[row.matchup_id] = row

    ids = summary.evaluated_matchup_ids
    if (len(ids) != len(rows) or set(ids) != rows.keys()
            or len(ids) != summary.counts.evaluated_winner_observations):
        raise ValueError("evaluated IDs disagree with cohort classifications or counts")
    if not set(ids).issubset(summary.included_matchup_ids):
        raise ValueError("evaluated matchup outside included population")
    return [rows[key] for key in sorted(ids)]


def evaluate_uncertainty(report: ProspectiveEvaluationReport, *,
                         cohort: MatchupCohort | None = None, combined: bool = False,
                         config: UncertaintyConfig = UncertaintyConfig()) -> UncertaintyReport:
    """Summarize the primary benchmark by default. Pool only on explicit request."""
    if not isinstance(config, UncertaintyConfig):
        raise ValueError("expected an UncertaintyConfig")
    if report.policy != report.config.policy or report.primary_cohort != report.config.primary_cohort:
        raise ValueError("inconsistent evaluation config")
    if type(combined) is not bool or (cohort is not None and not isinstance(cohort, MatchupCohort)):
        raise ValueError("invalid cohort selection")
    if combined:
        summary = report.combined_summary
        if cohort is not None or summary is None or not summary.is_combined_all_cohorts:
            raise ValueError("combined requires an available combined summary and no cohort")
        cohorts = summary.included_cohorts
        if set(cohorts) != set(COHORT_DISPLAY_ORDER) or len(cohorts) != len(COHORT_DISPLAY_ORDER):
            raise ValueError("inconsistent combined cohorts")
    else:
        summary = report.primary_benchmark if cohort is None else report.cohort_summary(cohort)
        cohorts = (cohort or report.primary_cohort,)
        if summary.cohort is not cohorts[0]:
            raise ValueError("inconsistent cohort summary")

    rows = _observations(report, summary, cohorts)
    metrics = summary.winner_metrics
    included_events = set(summary.included_event_ids)
    forecasts = set(summary.selected_forecast_refs)
    outcomes = set(summary.latest_outcome_refs)
    accuracy = defaultdict(list)
    briers = defaultdict(list)
    losses = defaultdict(list)
    fingerprints = set()
    versions = set()
    for row in rows:
        event = row.event_id
        if not isinstance(event, str) or not event.strip() or row.latest_outcome is None:
            raise ValueError("missing evaluated event or outcome")
        ref, outcome = row.selected_forecast, row.latest_outcome
        if (event not in included_events or ref is None
                or (row.matchup_id, ref.forecast_id, ref.revision_number) not in forecasts
                or (row.matchup_id, outcome.outcome_id, outcome.revision_number) not in outcomes):
            raise ValueError("inconsistent event, forecast or outcome reference")
        fingerprints.add(ref.model_artifact_fingerprint)
        versions.add(ref.model_version)
        brier, loss = row.brier_contribution, row.log_loss_contribution
        if (type(brier) not in (int, float) or not 0 <= brier <= 1
                or type(loss) not in (int, float) or not 0 <= loss <= -math.log(LOG_LOSS_CLIP_EPS)):
            raise ValueError("invalid winner contribution")
        briers[event].append(brier)
        losses[event].append(loss)
        correct = row.is_directional_correct
        if row.is_directional_tie is False and type(correct) is bool:
            accuracy[event].append(int(correct))
        elif row.is_directional_tie is not True or correct is not None:
            raise ValueError("inconsistent directional flags")

    provenance = summary.evaluated_provenance
    if fingerprints != set(provenance.model_fingerprints) or versions != set(provenance.model_versions):
        raise ValueError("inconsistent evaluated model provenance")
    warnings = (Evidence.POOLED,) if combined else ()
    if provenance.has_mixed_models != (len(fingerprints) > 1 or len(versions) > 1):
        raise ValueError("inconsistent mixed-model flag")
    if provenance.has_mixed_models:
        warnings += (Evidence.MIXED,)
    n = len(rows)
    total = sum(map(len, accuracy.values()))
    hits = sum(map(sum, accuracy.values()))
    if (n, total, hits, total - hits, n - total) != (
        metrics.observation_count, metrics.accuracy_denominator, metrics.correct_directional_count,
        metrics.incorrect_directional_count, metrics.directional_tie_count,
    ):
        raise ValueError("inconsistent winner counts")
    empty = Evidence.NO_EVALUATED
    wilson = wilson_interval(hits, total, config.confidence)
    if not n:
        wilson = replace(wilson, reason=empty)
    directional = _metric(accuracy, metrics.directional_accuracy, config,
                          Evidence.NO_DIRECTIONAL if n else empty)
    brier_result = _metric(briers, metrics.brier_score, config, empty)
    return UncertaintyReport(
        report.config, config, cohorts, tuple(row.matchup_id for row in rows),
        provenance, metrics, warnings, wilson, directional, brier_result,
        _metric(losses, metrics.log_loss, config, empty), _skill(brier_result, metrics),
    )
