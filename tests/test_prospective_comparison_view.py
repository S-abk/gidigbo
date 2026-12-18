"""Paired display regression checks using the real statistical result."""
from dataclasses import replace

import pytest

from src.prospective_comparison import ComparisonConfig, select_paired_forecasts
from src.prospective_comparison_catalog import discover_catalog
from src.prospective_comparison_metrics import evaluate_paired_comparison as evaluate
from src.prospective_comparison_view import (
    agreement_rows, audit_details, metrics_view, population_note, release_labels,
)
from test_prospective_comparison import A, B, put, read, win
from test_prospective_comparison_metrics import cards, metrics
from test_prospective_evaluation import _isolate_ledger_env, _new_ledger


def test_colliding_labels(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, A[:-1] + "b")
    labels = release_labels(discover_catalog(path))
    assert len(set(labels.values())) == 2
    assert all(key in label for key, label in labels.items())


def test_three_pairs(tmp_path):
    result = evaluate(read(cards(tmp_path, [[(.8, .6), (.4, .7), (.5, .9)]])))
    rows, evidence = metrics_view(result)
    assert [(r["Reference"], r["Candidate"], r["Improvement"], r["Observations"])
            for r in rows] == [
        ("50.0%", "100.0%", "+50.0 pp", 2),
        ("0.2167", "0.0867", "+0.130", 3),
        ("0.6109", "0.3243", "+0.287", 3),
        ("+0.133", "+0.653", "+0.520", 3),
    ]
    assert all("Single contributing event" in d["Evidence"] for d in evidence)
    assert len(agreement_rows(result)) == 7
    assert sum(r["Pairs"] for r in agreement_rows(result)) == 3


@pytest.mark.parametrize("n", [19, 20, 30])
def test_metric_specific_intervals_and_swap(tmp_path, n):
    path = cards(tmp_path, [[(.5, .6)]] + [[(.2 if i % 2 else .8, .65)] for i in range(n-1)])
    forward = read(path)
    reverse = select_paired_forecasts(path, ComparisonConfig(B, A))
    assert forward.coverage.compatible_pairs == reverse.coverage.compatible_pairs == n
    a, b = map(evaluate, (forward, reverse))
    rows, _ = metrics_view(a)
    assert (rows[0]["95% improvement CI"] != "—") == (n > 20)
    assert (rows[1]["95% improvement CI"] != "—") == (n >= 20)
    assert rows[3]["Reference"].startswith("-")
    assert a.agreement.reference_only_tied == b.agreement.candidate_only_tied == 1
    assert a.agreement.candidate_only_correct == b.agreement.reference_only_correct
    for x, y in zip(metrics(a), metrics(b)):
        assert (x.reference, x.candidate) == (y.candidate, y.reference)
        assert x.improvement == -y.improvement
        if x.bootstrap.lower is not None:
            assert (x.bootstrap.lower, x.bootstrap.upper) == pytest.approx(
                (-y.bootstrap.upper, -y.bootstrap.lower))


def test_zero_endpoints_degenerate_and_missing(tmp_path):
    result = evaluate(read(cards(tmp_path, [[(.8, .8)]] * 20)))
    rows, details = metrics_view(result)
    assert rows[0]["Improvement"] == "0.0 pp"
    assert rows[1]["Improvement"] == "0.000"
    assert "Degenerate" in details[0]["Evidence"]
    acc = result.directional_accuracy
    for low, high, text in [(0., .2, "0.0 pp to +20.0 pp"), (-.2, 0., "-20.0 pp to 0.0 pp"),
                            (float("nan"), float("inf"), "—")]:
        ci = replace(acc.bootstrap, lower=low, upper=high, reason=None)
        changed = replace(result, directional_accuracy=replace(acc, bootstrap=ci))
        row = metrics_view(changed)[0][0]
        assert row["95% improvement CI"] == text
        assert row["Interval"] == ("Unavailable" if text == "—" else "Includes zero")


def test_corrected_orientation_and_incompatible_weights(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A, prob_a=.8, prob_b=.2)
    put(ledger, B, fa_id="f_002", fb_id="f_001", prob_a=.9, prob_b=.1)
    for model, weight in [(A, 160), (B, 165)]:
        put(ledger, model, fa_id="other", wc=f"Catch Weight ({weight} lb)")
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    clock.advance(days=1)
    win(ledger, rec, "f_002", correction_reason="Correction")
    report = read(path)
    obs, = evaluate(report).observations
    assert obs.outcome_revision == 2 and obs.winner_id == "f_002"
    for row in report.matchups:
        details = {r["Field"]: (r["Reference"], r["Candidate"])
                   for r in audit_details(row, obs if row.pair else None)}
        if row.pair:
            assert details["P(f_001)"] == ("0.8", "0.1")
            assert details["Correct"] == ("False", "True")
        else:
            assert details["Weight as recorded"] == ("Catch Weight (160 lb)", "Catch Weight (165 lb)")
            assert details["Canonical weight"] == ("Catch Weight", "Catch Weight")


def test_population_notes(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, B, fa_id="other", is_historical_replay=True)
    assert "no qualifying" in population_note(read(path))
    put(ledger, B, fa_id="different")
    assert "no common" in population_note(read(path))
    put(ledger, B, rounds=5)
    assert "incompatible" in population_note(read(path))


def test_small_brier_improvement_and_swap(tmp_path):
    path = cards(tmp_path, [[(.6, .600100 + i * .000001)] for i in range(24)])
    forward = evaluate(read(path))
    reverse = evaluate(select_paired_forecasts(path, ComparisonConfig(B, A)))
    brier = forward.brier_score
    assert brier.events == brier.observations == 24
    # Seeded draws index sorted event IDs, here derived from the cards fixture.
    assert (brier.improvement, brier.bootstrap.lower, brier.bootstrap.upper) == pytest.approx(
        (8.918751983333824e-5, 8.702146252083824e-5, 9.138689079167059e-5), abs=1e-13)
    for result, delta, interval, direction in [
        (forward, "+0.0000892", "+0.0000870 to +0.0000914", "Favors candidate"),
        (reverse, "-0.0000892", "-0.0000914 to -0.0000870", "Favors reference"),
    ]:
        row = metrics_view(result)[0][1]
        assert row["Improvement"] == delta
        assert row["95% improvement CI"] == interval
        assert row["Interval"] == direction


@pytest.fixture
def sample(tmp_path):
    return evaluate(read(cards(tmp_path, [[(.6, .600001)]])))


@pytest.mark.parametrize("low,high,expected", [
    (8.688816437292353e-5, 9.122028026668231e-5, "+0.0000869 to +0.0000912"),
    (-2e-5, 1e-5, "-0.0000200 to +0.0000100"),
    (-0., 1e-5, "0.0000000 to +0.0000100"),
    (-1e-5, 0., "-0.0000100 to 0.0000000"),
    (.12341, .12342, "+0.12341 to +0.12342"),
    (None, .1, "—"), (.1, None, "—"), (float("-inf"), .1, "—"), (.1, float("nan"), "—"),
])
def test_comparison_endpoints(sample, low, high, expected):
    metric = sample.brier_score
    ci = replace(metric.bootstrap, lower=low, upper=high, reason=None)
    result = replace(sample, brier_score=replace(metric, bootstrap=ci))
    row = metrics_view(result)[0][1]
    assert row["95% improvement CI"] == expected
    if expected == "—":
        assert row["Interval"] == "Unavailable"


@pytest.mark.parametrize("value,expected", [
    (-0., "0.000"), (0., "0.000"), (1e-25, "+1.00e-25"), (-1e-25, "-1.00e-25"),
    (None, "—"), (float("inf"), "—"), (float("nan"), "—"),
])
def test_comparison_deltas(sample, value, expected):
    metric = replace(sample.brier_score, improvement=value)
    assert metrics_view(replace(sample, brier_score=metric))[0][1]["Improvement"] == expected


def test_close_estimates_and_tiny_accuracy(sample):
    acc = sample.directional_accuracy
    ci = replace(acc.bootstrap, lower=-1e-7, upper=2e-7, reason=None)
    acc = replace(acc, reference=.5, candidate=.5000001, improvement=1e-7, bootstrap=ci)
    rows, _ = metrics_view(replace(sample, directional_accuracy=acc))
    assert (rows[0]["Reference"], rows[0]["Candidate"]) == ("50.00000%", "50.00001%")
    assert rows[0]["Improvement"] == "+0.0000100 pp"
    assert rows[0]["95% improvement CI"] == "-0.0000100 pp to +0.0000200 pp"
    for row in rows[1:]:
        assert row["Reference"] != row["Candidate"]


def test_adjacent_endpoints_in_percentage_points(sample):
    acc = sample.directional_accuracy
    ci = replace(acc.bootstrap, lower=.5, upper=.5000000000000001, reason=None)
    result = replace(sample, directional_accuracy=replace(acc, bootstrap=ci))
    low, high = metrics_view(result)[0][0]["95% improvement CI"].split(" to ")
    assert low != high
    assert all(value.startswith("+") and value.endswith(" pp") for value in (low, high))
