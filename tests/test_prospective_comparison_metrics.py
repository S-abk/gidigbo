"""Paired winner comparisons from synthetic selections only."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import math
import random
from time import perf_counter

import pytest

from test_prospective_comparison import A, B, LATEST, put, read, win
from test_prospective_evaluation import _isolate_ledger_env, _make_sub, _new_ledger, _prov
from src.forecast_ledger import EventRef, MatchupCohort, OutcomeStatus, OutcomeSubmission
from src.prospective_comparison import ComparisonConfig, Disposition, select_paired_forecasts
from src.prospective_comparison_metrics import evaluate_paired_comparison as evaluate
from src.prospective_uncertainty import Evidence, UncertaintyConfig


def cards(tmp_path, events):
    ledger, clock, path = _new_ledger(tmp_path)
    pending = []
    for i, fights in enumerate(events):
        event = EventRef(f"Card {i}", "2026-12-20", None, f"test:card_{i}")
        for j, (a, b) in enumerate(fights):
            winner = f"a_{i}_{j}"
            args = dict(event=event, fa_id=winner, fb_id=f"b_{i}_{j}")
            pending.append((put(ledger, A, prob_a=a, **args), winner))
            put(ledger, B, prob_a=b, **args)
    clock.advance(days=6)
    for record, winner in pending:
        win(ledger, record, winner)
    return path


def metrics(result):
    return (result.directional_accuracy, result.brier_score, result.log_loss,
            result.brier_skill_score)


def test_independent_example(tmp_path):
    result = evaluate(read(cards(tmp_path, [[(.8, .6), (.4, .7), (.5, .9)]])))
    a, b, loss, skill = metrics(result)
    assert [m.observations for m in metrics(result)] == [2, 3, 3, 3]
    assert (a.reference, a.candidate, a.improvement) == (.5, 1, .5)
    assert (b.reference, b.candidate, b.improvement) == pytest.approx((.65/3, .26/3, .13))
    x, y = -math.log(.8*.4*.5)/3, -math.log(.6*.7*.9)/3
    assert (loss.reference, loss.candidate, loss.improvement) == pytest.approx((x, y, x-y))
    assert (skill.reference, skill.candidate, skill.improvement) == pytest.approx(
        (1-.65/3/.25, 1-.26/3/.25, .52))
    for metric in metrics(result):
        assert metric.events == 1 and metric.bootstrap.reason is Evidence.SINGLE_EVENT


def assert_empty(report):
    result = evaluate(report)
    assert result.observations == ()
    assert result.agreement.disagreement_rate is None
    for m in metrics(result):
        assert m.reference is m.candidate is m.improvement is None
        assert m.events == m.observations == 0
        assert m.interpretation == "unavailable"
        assert m.bootstrap.reason is Evidence.NO_EVALUATED
        assert (m.bootstrap.requested, m.bootstrap.valid, m.bootstrap.invalid) == (2000, 0, 0)


def test_empty_one_sided_pending_and_noncompetitive(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    assert_empty(read(path))
    ids = [put(ledger, A, fa_id=f"a{i}").matchup_id for i in range(13)]
    assert read(path).coverage.reference_only == 13
    assert_empty(read(path))
    for i in range(5):
        put(ledger, B, fa_id=f"a{i}")
    assert len(read(path).pairs) == 5
    assert_empty(read(path))
    clock.advance(days=6)
    for mid, status in zip(ids, (OutcomeStatus.DRAW, OutcomeStatus.CANCELLED,
                                 OutcomeStatus.NO_CONTEST, OutcomeStatus.OPPONENT_REPLACED)):
        replacement = ids[4] if status is OutcomeStatus.OPPONENT_REPLACED else None
        ledger.record_outcome(OutcomeSubmission(mid, status, "test:official",
                                                 replacement_matchup_id=replacement))
    assert_empty(read(path))


def test_all_tied(tmp_path):
    result = evaluate(read(cards(tmp_path, [[(.5, .5)]*2])))
    a = result.directional_accuracy
    assert a.improvement is a.reference is a.candidate is None
    assert a.bootstrap.reason is Evidence.NO_DIRECTIONAL
    assert result.agreement.both_tied == 2 and result.agreement.disagreement_rate is None
    assert result.brier_score.reference == .25 and result.log_loss.improvement == 0


def test_agreement_and_swap(tmp_path):
    path = cards(tmp_path, [[(.6, .8), (.3, .2), (.8, .1)], [(.2, .9)]*2,
                            [(.5, .8), (.4, .5), (.5, .5), (.5, .1)]])
    config = UncertaintyConfig(minimum_events=2)
    forward = evaluate(read(path), config=config)
    reverse = evaluate(select_paired_forecasts(path, ComparisonConfig(B, A)), config=config)
    assert [r.matchup_id for r in forward.observations] == [r.matchup_id for r in reverse.observations]
    g, h = forward.agreement, reverse.agreement
    assert g.both_correct == h.both_correct == g.both_incorrect == h.both_incorrect == 1
    assert g.reference_only_correct == h.candidate_only_correct == 1
    assert g.candidate_only_correct == h.reference_only_correct == 2
    assert g.reference_only_tied == h.candidate_only_tied == 2
    assert g.candidate_only_tied == h.reference_only_tied == g.both_tied == h.both_tied == 1
    assert g.both_directional == 5 and g.directional_disagreement == 3
    assert g.disagreement_rate == h.disagreement_rate == 3/5
    assert forward.directional_accuracy.improvement == 1/5
    assert "directional_ties" in forward.warnings
    for m, n in zip(metrics(forward), metrics(reverse)):
        assert (m.reference, m.candidate, m.improvement) == (n.candidate, n.reference, -n.improvement)
        assert (m.bootstrap.lower, m.bootstrap.upper) == pytest.approx(
            (-n.bootstrap.upper, -n.bootstrap.lower))


def test_boundaries_and_negative_skill(tmp_path):
    result = evaluate(read(cards(tmp_path, [[(1., 0.)]])))
    row, = result.observations
    assert row.candidate.winner_probability == 0
    assert row.reference.log_loss == 0
    assert row.log_loss_improvement == math.log(1e-15)
    assert row.accuracy_improvement == row.brier_improvement == -1
    assert row.brier_skill_improvement == -4
    assert result.brier_skill_score.candidate == -3


SMALL = UncertaintyConfig(minimum_events=2, repetitions=3, confidence=.5)


def test_event_draws_and_immutability(tmp_path):
    report = read(cards(tmp_path, [[(.25, .75)], [(.75, .25)]*3]))
    before = deepcopy(report)
    shuffled = replace(report, matchups=report.matchups[::-1])
    state = random.getstate()
    result = evaluate(report, config=SMALL)
    assert evaluate(report, config=SMALL) == result
    other = evaluate(shuffled, config=SMALL)
    assert other == result
    assert random.getstate() == state and report == before
    for obj in (result, result.agreement, result.observations[0], result.brier_score):
        with pytest.raises(FrozenInstanceError):
            obj.extra = True
    # Seed 42 samples AB, AA, BB. Ordered accuracy deltas -1, -1/2, +1.
    # Brier deltas are half those values, log loss deltas scale by ln(3).
    for m, factor in zip(metrics(result), [1, .5, math.log(3), 2]):
        assert m.improvement == pytest.approx(-.5 * factor)
        assert (m.bootstrap.lower, m.bootstrap.upper) == pytest.approx((-.75*factor, .25*factor))
        assert m.interpretation == "includes_zero"
        assert (m.bootstrap.valid, m.bootstrap.invalid) == (3, 0)


@pytest.mark.parametrize("swap", [False, True])
def test_signed_interpretation_and_zero_endpoint(tmp_path, swap):
    path = cards(tmp_path, [[(.25, .75)], [(.6, .9)]])
    report = select_paired_forecasts(path, ComparisonConfig(B, A) if swap else ComparisonConfig(A, B))
    result = evaluate(report, config=replace(SMALL, repetitions=100))
    assert result.brier_score.interpretation == (
        "interval_favors_reference" if swap else "interval_favors_candidate")
    a = result.directional_accuracy
    assert a.interpretation == "includes_zero"
    assert (a.bootstrap.upper if swap else a.bootstrap.lower) == 0


def test_thresholds_and_constant_improvement(tmp_path):
    report = read(cards(tmp_path, [[(.75, .75)]]*19 + [[(.5, .5)]]))
    result = evaluate(report)
    a, b, loss, skill = metrics(result)
    assert a.observations == a.events == 19 and a.bootstrap.reason is Evidence.INSUFFICIENT_EVENTS
    assert a.improvement == result.agreement.disagreement_rate == 0
    for m in (b, loss, skill):
        assert m.improvement == 0 and m.events == 20
        assert m.bootstrap.reason is Evidence.DEGENERATE and m.bootstrap.valid == 2000
        assert Evidence.LIMITED in m.warnings and Evidence.DEGENERATE in m.warnings


def test_nonfinite_replicates(tmp_path, monkeypatch):
    from src import prospective_uncertainty
    report = read(cards(tmp_path, [[(.6, .7)], [(.9, .4)]]))
    monkeypatch.setattr(prospective_uncertainty.Random, "choices",
                        lambda self, events, k: [(math.nan, 1)] * k)
    for metric in metrics(evaluate(report, config=SMALL)):
        assert metric.bootstrap.reason is Evidence.INSUFFICIENT_VALID
        assert (metric.bootstrap.invalid, metric.bootstrap.valid) == (3, 0)
        assert metric.interpretation == "unavailable"


def test_revisions_reversal_and_corrected_winner(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    first = put(ledger, A, prob_a=.8, prob_b=.2)
    second = put(ledger, B, fa_id="f_002", fb_id="f_001", prob_a=.9, prob_b=.1)
    last = put(ledger, A, prob_a=.1, prob_b=.9)
    clock.advance(days=6)
    win(ledger, first, "f_001")
    assert evaluate(read(path)).directional_accuracy.improvement == -1
    win(ledger, first, "f_002", correction_reason="Official correction")
    row, = evaluate(read(path)).observations
    assert row.outcome_revision == 2 and row.winner_id == "f_002"
    assert row.reference.forecast_id == first.forecast_id and row.candidate.forecast_id == second.forecast_id
    assert row.reference.winner_probability == .2  # differs from 1 - .8
    assert row.candidate.predicted_winner_id == "f_002" and row.accuracy_improvement == 1
    latest, = evaluate(read(path, policy=LATEST)).observations
    assert latest.reference.forecast_id == last.forecast_id and latest.reference.revision_number == 3
    assert latest.brier_improvement == latest.log_loss_improvement == latest.accuracy_improvement == 0


def test_filters_and_evidence(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A, fa_prior=0)
    clock.advance(seconds=5)
    ledger.record_forecast(_make_sub(fa_prior=0, provenance=_prov(
        fingerprint=B, data_source_commit="2"*40, as_of="2026-12-12")))
    other = put(ledger, A, fa_id="other")
    put(ledger, B, fa_id="other", wc="Heavyweight")
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    win(ledger, other, "other")
    assert_empty(read(path))
    cohort = MatchupCohort.KNOWN_ZERO_HISTORY
    assert_empty(read(path, cohort=cohort, max_gap_seconds=4))
    report = read(path, cohort=cohort, max_gap_seconds=5)
    result = evaluate(report)
    assert result.brier_score.observations == 1
    assert {"different_dataset_provenance", "different_predictor_as_of_dates",
            "different_recording_times", "non_primary_cohort", "recording_gap_restriction",
            "incomplete_paired_coverage"} <= set(result.warnings)
    assert Evidence.VERY_LIMITED in result.brier_score.warnings


@pytest.fixture
def settled(tmp_path):
    return read(cards(tmp_path, [[(.75, .25)]]))


def change_reference(row, **changes):
    ref = replace(row.reference.forecast, **changes)
    return replace(row, reference=replace(row.reference, forecast=ref),
                   pair=replace(row.pair, reference=ref))


@pytest.mark.parametrize("changes", [
    dict(model_artifact_fingerprint=B), dict(fighter_a_id="other"), dict(matchup_id="other"),
    dict(prob_a=math.nan), dict(prob_b=math.inf), dict(prob_b=.9), dict(prob_a=-.1),
    dict(revision_number=7), dict(forecast_id="other"),
])
def test_bad_forecast(settled, changes):
    with pytest.raises(ValueError, match="Invalid matchup"):
        evaluate(replace(settled, matchups=(change_reference(settled.matchups[0], **changes),)))


def test_bad_audit(settled):
    row, = settled.matchups
    pair = row.pair
    for bad in (replace(row, event_id="other", pair=replace(pair, event_id="other")),
                replace(row, pair=replace(pair, fighter_ids=pair.fighter_ids[::-1])),
                replace(row, pair=replace(pair, candidate=pair.reference)),
                replace(row, pair=replace(pair, outcome=None)),
                replace(row, disposition=Disposition.PENDING),
                replace(row, pair=None)):
        with pytest.raises(ValueError):
            evaluate(replace(settled, matchups=(bad,)))
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(replace(settled, matchups=(row, row)))
    with pytest.raises(ValueError, match="coverage"):
        evaluate(replace(settled, coverage=replace(settled.coverage, reference_only=3)))


@pytest.mark.parametrize("changes", [dict(winner_fighter_id="other"), dict(winner_fighter_id=None),
                                     dict(outcome_status=OutcomeStatus.DRAW)])
def test_contradictory_outcome(settled, changes):
    row, = settled.matchups
    outcome = replace(row.outcome, **changes)
    bad = replace(row, outcome=outcome, pair=replace(row.pair, outcome=outcome))
    with pytest.raises(ValueError, match="winner|outcome"):
        evaluate(replace(settled, matchups=(bad,)))


def test_default_workload(tmp_path):
    from src.forecast_ledger import derive_matchup_id
    from src.prospective_comparison import _coverage

    start = perf_counter()
    template = read(cards(tmp_path, [[(.75, .25)]]))
    base, = template.matchups
    rows = []
    for i in range(1000):
        event = f"event_{i // 10}"
        fighters = (f"a_{i}", f"b_{i}")
        mid = derive_matchup_id(event, *fighters)

        def side(audit, label, p):
            ref = replace(audit.forecast, forecast_id=f"{label}_{i}", matchup_id=mid,
                          fighter_a_id=fighters[0], fighter_b_id=fighters[1], prob_a=p, prob_b=1-p)
            return replace(audit, forecast=ref, selected_id=ref.forecast_id)

        x = side(base.reference, "a", .75)
        y = side(base.candidate, "b", .25 if i % 3 else .9)
        outcome = replace(base.outcome, outcome_id=f"outcome_{i}", winner_fighter_id=fighters[0])
        pair = replace(base.pair, event_id=event, matchup_id=mid, fighter_ids=fighters,
                       reference=x.forecast, candidate=y.forecast, outcome=outcome)
        rows.append(replace(base, event_id=event, matchup_id=mid, reference=x, candidate=y,
                            outcome=outcome, pair=pair))
    report = replace(template, matchups=tuple(rows), coverage=_coverage(tuple(rows)))
    ready = perf_counter()
    result = evaluate(report)
    elapsed = perf_counter() - ready
    print(f"100 events, 1000 pairs: fixture {ready-start:.4f}s, comparison {elapsed:.4f}s")
    for m in metrics(result):
        assert (m.events, m.observations, m.bootstrap.valid) == (100, 1000, 2000)
        assert m.bootstrap.invalid == 0 and m.bootstrap.upper < 0


def test_excluded_corrupt_records_stay_outside_scoring(tmp_path):
    from test_prospective_comparison import mutate

    path = cards(tmp_path, [[(.8, .6)]])
    mutate(path, "outcomes", "winner_fighter_id='other'")
    assert read(path).coverage.count("invalid_outcome") == 1
    assert_empty(read(path))
    mutate(path, "outcomes", "winner_fighter_id='a_0_0'")
    mutate(path, "forecasts", "original_orientation='reversed'")
    assert read(path).coverage.count("invalid_record") == 1
    assert_empty(read(path))
    assert_empty(read(path, event_ids=[]))


def test_constant_nonzero_and_directional_subset(tmp_path):
    path = cards(tmp_path, [[(.25, .75)], [(.25, .75)]*2, [(.5, .6)]])
    result = evaluate(read(path), config=SMALL)
    a = result.directional_accuracy
    assert a.events == 2 and a.observations == 3
    assert a.improvement == 1 and a.bootstrap.reason is Evidence.DEGENERATE
    assert result.brier_score.events == 3 and result.brier_score.observations == 4
    assert result.brier_score.improvement == pytest.approx((1.5 + .09) / 4)


def synchronized_reference(row, **changes):
    row = change_reference(row, **changes)
    ref = row.reference.forecast
    return replace(row, reference=replace(row.reference, selected_id=ref.forecast_id,
                                          selected_revision=ref.revision_number))


def synchronized_outcome(row, **changes):
    outcome = replace(row.outcome, **changes)
    return replace(row, outcome=outcome, pair=replace(row.pair, outcome=outcome))


@pytest.mark.parametrize("source", ["reference", "candidate", "outcome"])
def test_snapshot_reused_ids(tmp_path, source):
    report = read(cards(tmp_path, [[(.8, .7), (.6, .9)]]))
    first, second = report.matchups
    if source == "outcome":
        bad = synchronized_outcome(second, outcome_id=first.outcome.outcome_id)
    else:
        bad = synchronized_reference(second, forecast_id=getattr(first, source).selected_id)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(replace(report, matchups=(first, bad)))


@pytest.mark.parametrize("revision", [2, True, 1.0, 0, -1])
def test_snapshot_forecast_revision(settled, revision):
    row, = settled.matchups
    assert row.candidate.selected_revision == 2
    bad = synchronized_reference(row, revision_number=revision)
    with pytest.raises(ValueError, match="revision"):
        evaluate(replace(settled, matchups=(bad,)))


@pytest.mark.parametrize("changes", [
    dict(outcome_revision_count=2), dict(revision_number=2), dict(revision_number=True),
    dict(revision_number=1.0), dict(outcome_revision_count=True), dict(outcome_revision_count=1.0),
])
def test_snapshot_outcome_revision(settled, changes):
    bad = synchronized_outcome(settled.matchups[0], **changes)
    with pytest.raises(ValueError, match="revision"):
        evaluate(replace(settled, matchups=(bad,)))


@pytest.mark.parametrize("trained", [
    "2027-01-01T00:00:00Z", "2026-12-16T07:00:00.000001-05:00",
    "2026-12-20T00:00:00Z", "bad", "2026-12-16T12:00:00",
])
def test_snapshot_invalid_training(settled, trained):
    bad = change_reference(settled.matchups[0], model_trained_at_utc=trained)
    with pytest.raises(ValueError, match="training"):
        evaluate(replace(settled, matchups=(bad,)))


@pytest.mark.parametrize("changes", [
    dict(recorded_at_utc="2000-01-01T00:00:00Z"),
    dict(recorded_at_utc="2026-12-22T12:00:00.000001Z"),
    dict(recorded_at_utc="bad"), dict(first_outcome_recorded_at_utc="bad"),
    dict(recorded_at_utc="2026-12-16T07:00:00-05:00",
         first_outcome_recorded_at_utc="2026-12-16T12:00:00Z"),
])
def test_snapshot_invalid_outcome_time(settled, changes):
    bad = synchronized_outcome(settled.matchups[0], **changes)
    with pytest.raises(ValueError, match="outcome"):
        evaluate(replace(settled, matchups=(bad,)))


@pytest.mark.parametrize("trained", [None, "2026-12-16T07:00:00-05:00"])
def test_snapshot_equal_instants(settled, trained):
    row = change_reference(settled.matchups[0], model_trained_at_utc=trained)
    row = synchronized_outcome(row, recorded_at_utc="2026-12-22T13:00:00+01:00")
    assert evaluate(replace(settled, matchups=(row,))) == evaluate(settled)


@pytest.mark.parametrize("first,second", [(A, B), (B, A)])
def test_snapshot_global_revision_history(tmp_path, first, second):
    ledger, clock, path = _new_ledger(tmp_path)
    for model in (first, second, first):
        rec = put(ledger, model)
    for i in range(7):
        put(ledger, "c"*64, prob_a=.1 + .05*i)
    put(ledger, second, prob_a=.3)
    put(ledger, first, prob_a=.4)
    assert_empty(read(path, policy=LATEST))
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    clock.advance(microseconds=1)
    win(ledger, rec, "f_002", correction_reason="Updated scorecard")
    for report, expected in [(read(path), {1, 2}), (read(path, policy=LATEST), {11, 12})]:
        obs, = evaluate(report).observations
        assert {obs.reference.revision_number, obs.candidate.revision_number} == expected
        assert obs.outcome_revision == 2 and obs.winner_id == "f_002"


def test_snapshot_pair_revision_types(settled):
    # Dataclass equality alone treats True and 1.0 as equal to revision 1.
    row, = settled.matchups
    pair = row.pair
    for bad in (replace(pair, reference=replace(pair.reference, revision_number=True)),
                replace(pair, outcome=replace(pair.outcome, revision_number=1.0)),
                replace(pair, outcome=replace(pair.outcome, outcome_revision_count=True))):
        with pytest.raises(ValueError, match="revision"):
            evaluate(replace(settled, matchups=(replace(row, pair=bad),)))


def test_snapshot_correction_chronology(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A)
    put(ledger, B)
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    win(ledger, rec, "f_002", correction_reason="Updated scorecard")
    report = read(path)
    assert evaluate(report).observations[0].outcome_revision == 2
    bad = synchronized_outcome(report.matchups[0], recorded_at_utc="2026-12-22T11:59:59.999999Z")
    with pytest.raises(ValueError, match="outcome"):
        evaluate(replace(report, matchups=(bad,)))
