"""Synthetic, independently calculated fixtures for historical paired scoring."""

from dataclasses import replace
from datetime import date
import math
import random

import numpy as np
import pytest

from src import calibration_diagnostics as diag
from src.chronological_benchmark import Fight
from src.prospective_uncertainty import Evidence, UncertaintyConfig


def pair(i, event, y, p, q):
    return diag.Observation(Fight(str(i), event, date(2023, 1, 1)), 1, y, p, q, 0., 0.)


def test_clipped_historical_metrics_and_threshold_ties():
    rows = (pair(1, "a", 1, 0., .5), pair(2, "b", 0, 1., .25), pair(3, "c", 1, .5, .75))
    result = diag.summarize(rows)
    low, high = 1e-6, 1 - 1e-6
    loss = -math.log(low * (1 - high) * .5) / 3
    brier = (2 * high**2 + .25) / 3
    assert result.reference.log_loss == pytest.approx(loss, abs=1e-14)
    assert result.reference.brier == pytest.approx(brier)
    assert result.reference.accuracy == 1 / 3
    assert result.reference.ties == result.candidate.ties == 1
    assert result.disagreements == 1
    assert result.log_loss.improvement == pytest.approx(loss + math.log(.5 * .75**2) / 3)
    assert result.brier.improvement == pytest.approx(brier - (.25 + .125) / 3)
    assert result.skill.improvement == 4 * result.brier.improvement
    assert result.accuracy.improvement == 2 / 3
    assert result.log_loss.bootstrap.reason == Evidence.INSUFFICIENT_EVENTS
    assert result.log_loss.interpretation == "unavailable"


@pytest.mark.parametrize("bad", [-.1, 1.01, math.inf, math.nan])
def test_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        pair(1, "a", 0, bad, .5)


def test_zero_tiny_negative_and_swapping():
    for change in (0., 1e-12, -.1):
        row = pair(1, "a", 1, .6, .6 + change)
        for key in ("log_loss", "brier", "skill"):
            delta = getattr(diag.summarize((row,)), key).improvement
            reverse = replace(row, reference=row.candidate, candidate=row.reference)
            assert getattr(diag.summarize((reverse,)), key).improvement == -delta
            assert np.sign(delta) == np.sign(change)


def test_matchup_weighted_whole_events_and_linear_percentiles():
    rows = (pair(1, "z", 1, .8, .2), pair(2, "a", 1, .4, .9),
            pair(3, "a", 0, .6, .1), pair(4, "k", 1, .6, .6))
    config = UncertaintyConfig(repetitions=79, minimum_events=3)
    before = random.getstate()
    result = diag.summarize(rows, config)
    assert random.getstate() == before
    assert diag.summarize(rows[::-1], config) == result
    rng = random.Random(42)
    draws = [rng.choices(["a", "k", "z"], k=3) for _ in range(79)]
    assert any(len(set(draw)) < 3 for draw in draws)
    for name, score in [
        ("log_loss", lambda p, y: -math.log(p if y else 1 - p)),
        ("brier", lambda p, y: (p - y)**2),
        ("skill", lambda p, y: 4 * (p - y)**2),
        ("accuracy", lambda p, y: -int((p >= .5) == y)),
    ]:
        def delta(r):
            return score(r.reference, r.label) - score(r.candidate, r.label)

        estimates = [np.mean([delta(r) for e in draw for r in rows if r.fight.event == e])
                     for draw in draws]
        metric = getattr(result, name)
        assert metric.improvement == pytest.approx(np.mean(list(map(delta, rows))))
        interval = metric.bootstrap
        assert (interval.valid, interval.invalid) == (79, 0)
        assert (interval.lower, interval.upper) == pytest.approx(np.percentile(estimates, [2.5, 97.5]))
        assert metric.interpretation == "includes_zero"
        assert replace(metric, bootstrap=replace(interval, lower=0.)).interpretation == "includes_zero"
        assert replace(metric, bootstrap=replace(interval, upper=0.)).interpretation == "includes_zero"


def test_degenerate_and_invalid_replicates(monkeypatch):
    rows = tuple(pair(i, str(i), 1, .5, .5) for i in range(20))
    interval = diag.summarize(rows).accuracy.bootstrap
    assert interval.reason == Evidence.DEGENERATE
    assert (interval.valid, interval.invalid) == (2000, 0)
    monkeypatch.setattr(random.Random, "choices", lambda self, events, k: [(math.nan, 1)] * k)
    invalid = diag.summarize(rows).log_loss.bootstrap
    assert invalid.reason == Evidence.INSUFFICIENT_VALID
    assert (invalid.valid, invalid.invalid) == (0, 2000)


def test_bins_include_left_edges_and_empty_bins():
    rows = tuple(pair(i, "a", i % 2, p, .5) for i, p in enumerate([0., .1, .3, .7, .9, 1.]))
    arm = diag.summarize(rows).reference
    assert [b.count for b in arm.bins] == [1, 1, 0, 1, 0, 0, 0, 1, 0, 2]
    assert arm.bins[2].gap is None
    last = arm.bins[-1]
    assert (last.lower, last.upper, last.frequency) == (.9, 1., .5)
    assert last.mean == pytest.approx((.9 + 1 - 1e-6) / 2)
    assert arm.ece == pytest.approx((1e-6 + .9 + .3 + .3 + 2 * last.gap) / 6)


@pytest.mark.parametrize("labels,probs,reason", [
    ([1, 1], [.2, .7], "one class"),
    ([0, 1], [.4, .4], "constant"),
    ([0, 1], [.8, .2], "separation"),
    ([0, 0, 1, 1], [.1, .4, .4, .9], "separation"),
])
def test_diagnostic_unavailable(labels, probs, reason):
    fit = diag.recalibration(np.array(labels), np.array(probs))
    assert fit.reason == reason
    assert fit.slope is fit.intercept is None


def test_joint_diagnostic_known_solution_and_failed_fit(monkeypatch):
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    p = np.array([.25] * 4 + [.75] * 4)
    fit = diag.recalibration(y, p)
    assert fit.intercept == pytest.approx(0., abs=1e-8)
    assert fit.slope == pytest.approx(1., abs=1e-8)

    def fail(*args):
        raise ValueError("failed")

    monkeypatch.setattr(diag.LogisticRegression, "fit", fail)
    assert diag.recalibration(y, p).reason == "fit failed"
