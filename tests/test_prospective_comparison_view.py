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
