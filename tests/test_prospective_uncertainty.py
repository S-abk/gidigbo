"""Independent interval references and synthetic ledger integration."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import math
import random
from time import perf_counter

import pytest

from test_prospective_evaluation import _make_sub, _new_ledger, _prov
from src.forecast_ledger import (
    EventRef, MatchupCohort, OutcomeStatus, OutcomeSubmission, derive_event_id, derive_matchup_id,
)
from src.prospective_evaluation import (
    CohortEvaluationSummary, EvaluationClassification, EvaluationConfig, ForecastSelectionPolicy,
    _summarize_matchup_group, evaluate_prospective_ledger,
)
from src.prospective_uncertainty import (
    Evidence, UncertaintyConfig, evaluate_uncertainty, wilson_interval,
)


@pytest.mark.parametrize("hits,n,confidence,low,high", [
    (0, 10, .95, 0, .27753280),
    (5, 10, .95, .23659309, .76340691),
    (10, 10, .95, .72246720, 1),
    (9, 12, .95, .46769467, .91105833),
    (1, 1, .95, .20654931, 1),
    (5, 10, .90, .26927182, .73072818),
])
def test_wilson_score_references(hits, n, confidence, low, high):
    interval = wilson_interval(hits, n, confidence)
    assert (interval.lower, interval.upper) == pytest.approx((low, high), abs=1e-8)
    assert 0 <= interval.lower <= interval.upper <= 1
    assert interval.warnings == (Evidence.INDEPENDENCE,)
    assert interval.method == "matchup_level_wilson"


@pytest.mark.parametrize("args", [(-1, 1), (3, 2), (True, 1), (1, 1.), (0, -1)])
def test_bad_counts(args):
    with pytest.raises(ValueError):
        wilson_interval(*args)


@pytest.mark.parametrize("options", [
    dict(confidence=0), dict(confidence=1), dict(confidence=math.nan),
    dict(confidence=math.inf), dict(confidence="95"), dict(repetitions=1),
    dict(repetitions=5.), dict(minimum_events=1), dict(seed=True), dict(seed=2.5),
])
def test_bad_config(options):
    with pytest.raises(ValueError):
        UncertaintyConfig(**options)


def _win(ledger, record, winner, **kwargs):
    ledger.record_outcome(OutcomeSubmission(
        record.matchup_id, OutcomeStatus.WIN, "synthetic:result",
        winner_fighter_id=winner, outcome_method="DEC", **kwargs,
    ))


def _report(tmp_path, cards):
    """Each card lists probabilities assigned to the eventual winner."""
    ledger, clock, path = _new_ledger(tmp_path)
    pending = []
    for i, probs in enumerate(cards):
        event = EventRef(f"Card {i}", "2026-12-20", None, f"synthetic:card_{i}")
        for j, p in enumerate(probs):
            winner = f"a_{i}_{j}"
            record = ledger.record_forecast(_make_sub(
                event=event, fa_id=winner, fb_id=f"b_{i}_{j}", prob_a=p,
            )).record
            pending.append((record, winner))
    clock.advance(days=6)
    for record, winner in pending:
        _win(ledger, record, winner)
    return evaluate_prospective_ledger(path)


def test_empty_and_pending(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    for count in (0, 13):
        for i in range(count):
            ledger.record_forecast(_make_sub(fa_id=f"a_{i}", fa_prior=0 if i == 12 else 2))
        report = evaluate_prospective_ledger(path, EvaluationConfig(include_combined_summary=True))
        secondary = MatchupCohort.KNOWN_ZERO_HISTORY
        assert report.primary_benchmark.counts.pending_outcomes == min(count, 12)
        assert report.cohort_summary(secondary).counts.pending_outcomes == int(bool(count))
        for options in ({}, dict(cohort=secondary), dict(combined=True)):
            result = evaluate_uncertainty(report, **options)
            assert result.accuracy_wilson.reason == Evidence.NO_EVALUATED
            for metric in (result.directional_accuracy, result.brier_score,
                           result.log_loss, result.brier_skill_score):
                assert metric.estimate is None
                assert metric.bootstrap.reason == Evidence.NO_EVALUATED
                assert metric.bootstrap.lower is metric.bootstrap.upper is None


def test_whole_event_draws_and_linear_interpolation(tmp_path):
    report = _report(tmp_path, [[.75], [.25]*3])
    original = deepcopy(report)
    state = random.getstate()
    config = UncertaintyConfig(minimum_events=2, repetitions=3, confidence=.5)
    result = evaluate_uncertainty(report, config=config)
    # Seed 42 draws AB, AA, BB (up to event ordering). Sorted accuracy
    # replicates are 0, 1/4, 1. Quartiles interpolate halfway between them.
    accuracy = result.directional_accuracy
    assert accuracy.estimate == .25
    assert (accuracy.bootstrap.lower, accuracy.bootstrap.upper) == (.125, .625)
    # Brier replicates 1/16, 7/16, 9/16.
    score = result.brier_score.bootstrap
    assert (score.lower, score.upper) == (.25, .5)
    skill = result.brier_skill_score
    assert skill.estimate == -.75
    assert (skill.bootstrap.lower, skill.bootstrap.upper) == (-1, 0)
    a, b = -math.log(.75), -math.log(.25)
    pooled = (a + 3*b)/4
    loss = result.log_loss.bootstrap
    assert (loss.lower, loss.upper) == pytest.approx(((a+pooled)/2, (pooled+b)/2))
    assert (loss.requested, loss.valid, loss.invalid) == (3, 3, 0)
    reverse = replace(report, matchups=report.matchups[::-1],
                      primary_benchmark=replace(report.primary_benchmark,
                          evaluated_matchup_ids=report.evaluated_matchup_ids[::-1]))
    assert result == evaluate_uncertainty(reverse, config=config)
    assert result == evaluate_uncertainty(report, config=config)
    assert random.getstate() == state
    assert report == original
    with pytest.raises(FrozenInstanceError):
        result.config.seed = 1


def test_ties_and_metric_specific_threshold(tmp_path):
    report = _report(tmp_path, [[.5], [.5, .2], [.8]])
    result = evaluate_uncertainty(report, config=UncertaintyConfig(minimum_events=3))
    acc = result.directional_accuracy
    assert (acc.events, acc.observations, acc.estimate) == (2, 2, .5)
    assert acc.bootstrap.reason == Evidence.INSUFFICIENT_EVENTS
    assert acc.bootstrap.valid == acc.bootstrap.invalid == 0
    assert result.accuracy_wilson == wilson_interval(1, 2)
    for metric in (result.log_loss, result.brier_score, result.brier_skill_score):
        assert (metric.events, metric.observations) == (3, 4)
        assert metric.bootstrap.valid == 2000
        assert metric.bootstrap.lower < metric.bootstrap.upper


def test_all_ties(tmp_path):
    result = evaluate_uncertainty(_report(tmp_path, [[.5], [.5]*3]),
                                  config=UncertaintyConfig(minimum_events=2))
    assert result.accuracy_wilson.reason == Evidence.NO_DIRECTIONAL
    assert result.directional_accuracy.estimate is None
    assert result.directional_accuracy.bootstrap.reason == Evidence.NO_DIRECTIONAL
    assert result.brier_skill_score.estimate == 0
    assert result.brier_score.estimate == .25
    assert result.log_loss.bootstrap.reason == Evidence.DEGENERATE


def test_many_matchups_one_event(tmp_path):
    result = evaluate_uncertainty(_report(tmp_path, [[.2]*30]))
    assert result.directional_accuracy.estimate == 0
    assert result.accuracy_wilson.upper > 0
    assert result.brier_score.bootstrap.reason == Evidence.SINGLE_EVENT
    assert result.brier_score.warnings == (Evidence.VERY_LIMITED,)


def test_default_boundary_constant_scores(tmp_path):
    result = evaluate_uncertainty(_report(tmp_path, [[.8]]*20))
    for metric in (result.directional_accuracy, result.brier_score,
                   result.log_loss, result.brier_skill_score):
        assert metric.warnings == (Evidence.LIMITED,)
        assert metric.bootstrap.reason == Evidence.DEGENERATE
        assert metric.bootstrap.valid == 2000
        assert metric.bootstrap.lower is metric.bootstrap.upper is None


def test_revisions_corrections_filters_and_scopes(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    first = ledger.record_forecast(_make_sub()).record
    ledger.record_forecast(_make_sub(fa_id="f_002", fb_id="f_001",
                                     fa_name="Fighter Beta", fb_name="Fighter Alpha", prob_a=.9))
    other = ledger.record_forecast(_make_sub(
        fa_id="zero", fa_prior=0, prob_a=.6, provenance=_prov(fingerprint="b"*64),
    )).record
    cancelled = ledger.record_forecast(_make_sub(fa_id="cancelled")).record
    clock.advance(days=6)
    _win(ledger, first, "f_002")
    _win(ledger, first, "f_001", correction_reason="Corrected winner")
    _win(ledger, other, "f_002")
    ledger.record_outcome(OutcomeSubmission(cancelled.matchup_id, OutcomeStatus.CANCELLED, "test:c"))
    report = evaluate_prospective_ledger(path, EvaluationConfig(include_combined_summary=True))
    primary = evaluate_uncertainty(report)
    secondary = evaluate_uncertainty(report, cohort=MatchupCohort.KNOWN_ZERO_HISTORY)
    pooled = evaluate_uncertainty(report, combined=True)
    assert primary.evaluated_matchup_ids == (first.matchup_id,)
    assert secondary.evaluated_matchup_ids == (other.matchup_id,)
    assert len(pooled.evaluated_matchup_ids) == 2
    assert set(pooled.warnings) == {Evidence.POOLED, Evidence.MIXED}
    assert primary.warnings == secondary.warnings == ()
    assert pooled.evaluated_provenance == report.combined_summary.evaluated_provenance
    for result, expected in ((primary, .04), (secondary, .36), (pooled, .2)):
        assert result.brier_score.estimate == pytest.approx(expected)
        for name in ("directional_accuracy", "brier_score", "log_loss", "brier_skill_score"):
            assert getattr(result, name).estimate == getattr(result.winner_metrics, name)
    cfg = EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE,
                           model_artifact_fingerprints=("a"*64,))
    latest = evaluate_prospective_ledger(path, cfg)
    reversed_row, = [r for r in latest.matchups if r.matchup_id == first.matchup_id]
    assert reversed_row.selected_forecast.fighter_b_id == "f_001"
    assert (reversed_row.winner_side, reversed_row.winner_label_a) == ("B", 0)
    assert evaluate_uncertainty(latest).brier_score.estimate == pytest.approx(.81)
    assert evaluate_uncertainty(latest).evaluation_config == cfg
    assert not evaluate_uncertainty(latest, cohort=MatchupCohort.KNOWN_ZERO_HISTORY).evaluated_matchup_ids
    with pytest.raises(ValueError):
        evaluate_uncertainty(latest, combined=True)
    with pytest.raises(ValueError):
        evaluate_uncertainty(report, combined=True, cohort=report.primary_cohort)


def test_reject_inconsistent_reports(tmp_path):
    report = _report(tmp_path, [[.8]])
    row, = report.matchups
    for patch in (dict(event_id=""), dict(is_directional_correct=None),
                  dict(is_directional_tie=True), dict(brier_contribution=None),
                  dict(log_loss_contribution=math.inf), dict(brier_contribution=.3),
                  dict(cohort_classification=EvaluationClassification.PENDING_OUTCOME)):
        with pytest.raises(ValueError):
            evaluate_uncertainty(replace(report, matchups=(replace(row, **patch),)))
    for ids in ((), ("unknown",), (row.matchup_id,)*2):
        with pytest.raises(ValueError):
            evaluate_uncertainty(replace(report, primary_benchmark=replace(
                report.primary_benchmark, evaluated_matchup_ids=ids)))


def test_default_workload(tmp_path):
    # Expand two real evaluation records in memory to avoid 2000 SQLite writes.
    base = _report(tmp_path, [[.3, .7]])
    templates = {row.is_directional_correct: row for row in base.matchups}
    rows = []
    for i in range(100):
        name = f"Benchmark {i}"
        event = derive_event_id("2026-12-20", name)
        for j in range(10):
            row = templates[j >= i % 10]
            a, b = f"a_{i}_{j}", f"b_{i}_{j}"
            key = derive_matchup_id(event, a, b)
            rows.append(replace(
                row, event_id=event, event_name=name, matchup_id=key,
                canonical_fighter_1_id=a, canonical_fighter_2_id=b,
                selected_forecast=replace(row.selected_forecast, matchup_id=key,
                                          fighter_a_id=a, fighter_b_id=b, forecast_id=f"fc_{key}"),
                latest_outcome=replace(row.latest_outcome, winner_fighter_id=a, outcome_id=f"oc_{key}"),
            ))
    summary = CohortEvaluationSummary(
        base.primary_cohort, base.primary_benchmark.label, *_summarize_matchup_group(rows),
    )
    report = replace(base, matchups=tuple(rows), primary_benchmark=summary,
                     evaluated_matchup_ids=summary.evaluated_matchup_ids)
    start = perf_counter()
    result = evaluate_uncertainty(report)
    print(f"100 events, 1000 observations, 2000 repetitions: {perf_counter()-start:.4f}s")
    assert result.brier_score.events == 100
    assert result.directional_accuracy.observations == 1000
    assert result.directional_accuracy.bootstrap.valid == 2000
    assert not result.log_loss.warnings


def test_reassigned_event_identity(tmp_path):
    report = _report(tmp_path, [[.3], [.7]] * 10)
    accuracy = evaluate_uncertainty(report).directional_accuracy
    assert accuracy.events == 20 and accuracy.bootstrap.lower is not None
    first, second, *rest = report.matchups
    moved = replace(first, event_id=second.event_id)
    with pytest.raises(ValueError, match="matchup identity"):
        evaluate_uncertainty(replace(report, matchups=(moved, second, *rest)))


@pytest.mark.parametrize("status,winner", [
    (OutcomeStatus.CANCELLED, None),
    (OutcomeStatus.OPPONENT_REPLACED, None),
    (OutcomeStatus.DRAW, None),
    (OutcomeStatus.NO_CONTEST, None),
    (OutcomeStatus.WIN, None),
    (OutcomeStatus.WIN, "outsider"),
])
def test_contradictory_evaluated_outcome(tmp_path, status, winner):
    report = _report(tmp_path, [[.7]])
    row, = report.matchups
    outcome = replace(row.latest_outcome, outcome_status=status, winner_fighter_id=winner)
    with pytest.raises(ValueError, match="winner|WIN"):
        evaluate_uncertainty(replace(report, matchups=(replace(row, latest_outcome=outcome),)))


def test_evaluated_fighters_direction_and_revision_references(tmp_path):
    report = _report(tmp_path, [[.7, .5]])
    row, = [r for r in report.matchups if not r.is_directional_tie]
    tie, = [r for r in report.matchups if r.is_directional_tie]
    ref = row.selected_forecast
    for patch in (
        dict(canonical_fighter_1_id=ref.fighter_b_id, canonical_fighter_2_id=ref.fighter_a_id),
        dict(selected_forecast=replace(ref, fighter_b_id="outsider")),
        dict(selected_forecast=replace(ref, fighter_b_id=ref.fighter_a_id)),
        dict(selected_forecast=replace(ref, revision_number=2)),
        dict(latest_outcome=replace(row.latest_outcome, revision_number=2)),
        dict(latest_outcome=None),
        dict(winner_side="B"),
        dict(winner_label_a=0),
        dict(winner_label_a=True),
        dict(predicted_winner_side="B"),
        dict(predicted_winner_side=None),
        dict(predicted_winner_side="invalid"),
        dict(is_directional_correct=False),
    ):
        with pytest.raises(ValueError):
            evaluate_uncertainty(replace(report, matchups=(replace(row, **patch), tie)))
    with pytest.raises(ValueError, match="tie"):
        evaluate_uncertainty(replace(report, matchups=(row, replace(tie, predicted_winner_side="A"))))


def test_included_event_population_with_pending_and_cancelled_cards(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    win, pending, cancelled = [
        ledger.record_forecast(_make_sub(event=EventRef(name, "2026-12-20"))).record
        for name in ("Settled", "Pending", "Cancelled")
    ]
    clock.advance(days=6)
    _win(ledger, win, "f_001")
    ledger.record_outcome(OutcomeSubmission(cancelled.matchup_id, OutcomeStatus.CANCELLED, "test:c"))
    report = evaluate_prospective_ledger(path)
    summary = report.primary_benchmark
    assert len(summary.included_event_ids) == 3
    assert evaluate_uncertainty(report).directional_accuracy.events == 1
    for ids in ((win.event_id,), summary.included_event_ids + ("extra",),
                summary.included_event_ids + (pending.event_id,)):
        with pytest.raises(ValueError, match="included event"):
            evaluate_uncertainty(replace(report, primary_benchmark=replace(summary, included_event_ids=ids)))
    with pytest.raises(ValueError, match="included matchup"):
        evaluate_uncertainty(replace(report, primary_benchmark=replace(
            summary, included_matchup_ids=(win.matchup_id, cancelled.matchup_id))))
