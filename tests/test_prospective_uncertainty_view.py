"""Presentation of the real uncertainty engine's metric-specific evidence."""

from dataclasses import replace

import pytest

from src.prospective_uncertainty import Evidence, UncertaintyConfig, evaluate_uncertainty
from src.prospective_uncertainty_view import build_uncertainty_view
from test_prospective_uncertainty import _report


@pytest.mark.parametrize("events, coverage", [
    (1, "Very limited"), (19, "Limited"), (20, "Limited"), (29, "Limited"), (30, ""),
])
def test_event_boundaries_and_endpoints(tmp_path, events, coverage):
    result = evaluate_uncertainty(_report(tmp_path, [[.2 if i % 2 else .7] for i in range(events)]))
    view = build_uncertainty_view(result)
    assert view.notes == ((f"{coverage} event coverage.",) if coverage else ())
    for row, metric, fmt in zip(view.rows, (
        result.directional_accuracy, result.brier_score, result.log_loss, result.brier_skill_score,
    ), (".1%", ".4f", ".4f", "+.3f"), strict=True):
        assert row["Events"] == row["Observations"] == events
        assert row["Estimate"] == format(metric.estimate, fmt)
        interval = row["95% event bootstrap CI"]
        if events < 20:
            assert interval == ("One event" if events == 1 else "Too few events")
        else:
            ci = metric.bootstrap
            assert interval == f"{ci.lower:{fmt}} to {ci.upper:{fmt}}"
    assert "—" not in view.wilson
    assert ("Skipped" in view.replicates[0]["Bootstrap"]) == (events < 20)


def test_ties_and_degenerate_scores(tmp_path):
    report = _report(tmp_path, [[.5]] * 20)
    view = build_uncertainty_view(evaluate_uncertainty(report))
    accuracy, brier, _, skill = view.rows
    assert accuracy["Estimate"] == "—"
    assert accuracy["Events"] == accuracy["Observations"] == 0
    assert accuracy["95% event bootstrap CI"] == "No directional picks"
    assert "—" in view.wilson
    assert brier["Events"] == 20
    assert skill["Estimate"] == "0.000"
    assert skill["95% event bootstrap CI"] == "No bootstrap spread"
    assert view.replicates[-1]["Bootstrap"] == "2,000 valid · 0 invalid"


def test_config_zeros_partial_and_invalid_intervals(tmp_path):
    config = UncertaintyConfig(confidence=.9, repetitions=80, seed=8, minimum_events=2)
    result = evaluate_uncertainty(_report(tmp_path, [[.2], [.3]]), config=config)
    metric = result.brier_score
    partial = replace(metric.bootstrap, lower=0., upper=None)
    invalid = replace(metric.bootstrap, reason=Evidence.INSUFFICIENT_VALID, valid=79, invalid=1)
    view = build_uncertainty_view(replace(
        result, brier_score=replace(metric, estimate=float("nan"), bootstrap=partial),
        log_loss=replace(result.log_loss, estimate=float("inf"), bootstrap=invalid),
        brier_skill_score=replace(result.brier_skill_score, bootstrap=replace(
            result.brier_skill_score.bootstrap, lower=-1., upper=0.,
        )),
    ))
    accuracy, brier, loss, skill = view.rows
    key = "90% event bootstrap CI"
    assert accuracy["Estimate"] == "0.0%"
    assert "0.0% to " in view.wilson
    assert brier[key] == brier["Estimate"] == loss["Estimate"] == "—"
    assert loss[key] == "Too few valid replicates"
    assert view.replicates[2]["Bootstrap"] == "79 valid · 1 invalid"
    assert skill[key] == "-1.000 to 0.000"
    assert skill["Estimate"].startswith("-")
