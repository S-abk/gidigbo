"""Structural tests only. No fitted estimator, labels or historical dataset required."""

import hashlib
from dataclasses import FrozenInstanceError
from datetime import date, datetime

import pandas as pd
import pytest

from src.chronological_benchmark import BenchmarkConfig, CalibrationFold, plan_benchmark


@pytest.fixture
def fights():
    return pd.DataFrame(
        [
            ("old", "Past", "2000-12-31", True),
            ("base", "First", "2001-01-01", True),
            ("last", "Last", "2021-12-31", True),
            ("start", "Winter", "2022-01-01", True),
            ("end", "Spring", "2022-06-30", True),
            ("z", "One", "2022-07-01", True),
            ("a", "One", "2022-07-01", True),
            ("b", "Two", "2022-07-01", True),
            ("draw", "Two", "2022-07-01", False),
            ("c", "Three", "2022-12-31", True),
            ("d", "Four", "2023-01-01", True),
            ("e", "Five", "2023-06-30", True),
            ("f", "Six", "2023-07-01", True),
            ("g", "Seven", "2023-12-31", True),
            ("test", "Future", "2024-01-01", True),
            ("later", "Later", "2025-02-01", True),
        ],
        columns=["fight_id", "event", "event_date", "is_binary"],
    )


def test_reverse_cross_fit_rejected(fights):
    # Reproduce the two directions synthetically, independent of future train.py changes.
    first = plan_benchmark(fights).folds[0]
    early, late = first.calibration, first.scoring
    assert early.max_date < late.min_date
    with pytest.raises(ValueError, match="precede"):
        CalibrationFold(late, early)
    with pytest.raises(ValueError, match="precede"):
        CalibrationFold(early, early)


def test_exact_half_open_populations_and_expansion(fights):
    plan = plan_benchmark(fights)
    assert plan.before_base.fight_ids == ("old",)
    assert plan.base.fight_ids == ("base", "last")
    assert plan.non_binary.fight_ids == ("draw",)
    assert plan.protected.fight_ids == ("test", "later")
    history = ("start", "end")
    assert len(plan.folds) == 3
    for fold, expected in zip(plan.folds, [("a", "b", "z", "c"), ("d", "e"), ("f", "g")], strict=True):
        assert fold.calibration.fight_ids == history
        assert fold.scoring.fight_ids == expected
        assert plan.base.max_date < fold.calibration.min_date
        assert fold.calibration.max_date < fold.scoring.min_date
        history += expected
    assert plan.pooled.fight_ids == history[2:]
    assert plan.pooled.min_date == date(2022, 7, 1)
    assert plan.pooled.max_date == date(2023, 12, 31)
    assert plan.folds[0].scoring.event_count == 3
    assert plan.pooled.event_count == 7
    assert plan.pooled.fight_count == 8
    parts = (plan.before_base, plan.non_binary, plan.base, plan.folds[0].calibration,
             plan.pooled, plan.protected)
    assert sorted(fid for p in parts for fid in p.fight_ids) == sorted(fights.fight_id)
    assert {f.event for p in parts for f in p.fights} == set(fights.event)


def test_explicit_boundaries_and_empty_optional_groups(fights):
    config = BenchmarkConfig(
        base_start=date(2021, 1, 1),
        calibration_start=date(2022, 6, 1),
        scoring_edges=(date(2022, 7, 1), date(2023, 1, 1)),
    )
    rows = fights[fights.fight_id.isin(["last", "end", "a", "d"])].copy()
    rows["event_date"] = pd.to_datetime(rows.event_date)
    plan = plan_benchmark(rows, config)
    assert plan.config == config
    assert plan.base.fight_ids == ("last",)
    assert plan.folds[0].calibration.fight_ids == ("end",)
    assert plan.pooled.fight_ids == ("a",)
    assert plan.protected.fight_ids == ("d",)
    assert plan.before_base.min_date is plan.non_binary.max_date is None


def test_order_index_and_digest(fights):
    plan = plan_benchmark(fights)
    shuffled = fights.sample(frac=1, random_state=42)
    shuffled.index = [5] * len(shuffled)
    assert plan_benchmark(shuffled) == plan
    expected = hashlib.sha256(b"a\nb\nc\nd\ne\nf\ng\nz").hexdigest()
    assert plan.pooled.digest == expected
    fights.loc[fights.fight_id == "a", "fight_id"] = "changed"
    changed = plan_benchmark(fights)
    assert changed.pooled.digest != expected
    assert changed.base.digest == plan.base.digest


def test_orientation_winner_and_mirrors(fights):
    original = fights.assign(fighter_1_id="red", fighter_2_id="blue", winner_side=1)
    reversed_rows = original.assign(fighter_1_id="blue", fighter_2_id="red", winner_side=2)
    assert plan_benchmark(original) == plan_benchmark(reversed_rows)
    assert plan_benchmark(original) == plan_benchmark(original.assign(winner_side=2))
    with pytest.raises(ValueError, match="duplicate fight_id"):
        plan_benchmark(pd.concat([original, reversed_rows[reversed_rows.fight_id == "a"]]))


def test_future_cannot_change_earlier_membership(fights):
    plan = plan_benchmark(fights)
    past = plan_benchmark(fights[fights.event_date < "2024-01-01"])
    assert past.protected.fight_count == 0
    assert (past.base, past.folds, past.pooled) == (plan.base, plan.folds, plan.pooled)
    fights.loc[fights.event_date >= "2024-01-01", "is_binary"] = False
    changed = plan_benchmark(fights)
    assert changed.folds == past.folds
    assert changed.pooled == past.pooled
    assert changed.protected.fight_count == 0
    fights.loc[fights.fight_id == "g", "fight_id"] = "other"
    assert plan_benchmark(fights).folds[:2] == past.folds[:2]
    fights.loc[fights.fight_id == "later", "event"] = "Winter"
    with pytest.raises(ValueError, match="conflicting dates"):
        plan_benchmark(fights)


@pytest.mark.parametrize("column", ["fight_id", "event", "event_date", "is_binary"])
def test_missing_or_ambiguous_column(fights, column):
    with pytest.raises(ValueError, match=column):
        plan_benchmark(fights.drop(columns=column))
    with pytest.raises(ValueError, match=column):
        plan_benchmark(pd.concat([fights, fights[[column]]], axis=1))


@pytest.mark.parametrize("column, value", [
    ("fight_id", None), ("fight_id", " "), ("fight_id", 12), ("fight_id", "a\nb"),
    ("event", ""), ("event", pd.NA), ("event", " One"), ("event", 42),
    ("event_date", pd.NaT), ("event_date", None), ("event_date", "2023-02-29"),
    ("event_date", "01/01/2022"), ("event_date", 20220701),
    ("event_date", datetime(2022, 7, 1, 1)), ("event_date", pd.Timestamp("2022-07-01", tz="UTC")),
    ("is_binary", None), ("is_binary", "False"), ("is_binary", 1),
])
def test_invalid_metadata(fights, column, value):
    rows = fights.astype(object)
    rows.loc[5, column] = value
    with pytest.raises(ValueError, match=column):
        plan_benchmark(rows)


def test_duplicate_id_across_events(fights):
    fights.loc[fights.fight_id == "test", "fight_id"] = "a"
    with pytest.raises(ValueError, match="duplicate fight_id"):
        plan_benchmark(fights)


def test_event_cannot_span_a_boundary(fights):
    fights.loc[fights.fight_id == "a", "event"] = "Spring"
    with pytest.raises(ValueError, match="conflicting dates"):
        plan_benchmark(fights)


def test_empty_input_with_columns(fights):
    with pytest.raises(ValueError, match="base"):
        plan_benchmark(fights.iloc[:0])


@pytest.mark.parametrize("ids, message", [
    (["base", "last"], "base"), (["start", "end"], "calibration"),
    (["a", "b", "z", "c"], "scoring"), (["d", "e"], "scoring"), (["f", "g"], "scoring"),
])
def test_required_binary_partitions(fights, ids, message):
    fights.loc[fights.fight_id.isin(ids), "is_binary"] = False
    with pytest.raises(ValueError, match=message):
        plan_benchmark(fights)


@pytest.mark.parametrize("changes", [
    {"base_start": date(2000, 12, 31)},
    {"base_start": date(2022, 1, 1)}, {"base_start": "2001-01-01"},
    {"calibration_start": date(2022, 8, 1)}, {"scoring_edges": ()},
    {"scoring_edges": [date(2023, 1, 1), date(2024, 1, 1)]},
    {"scoring_edges": (date(2023, 1, 1),)},
    {"scoring_edges": (date(2023, 7, 1), date(2023, 7, 1))},
    {"scoring_edges": (date(2023, 7, 1), date(2023, 1, 1))},
    {"scoring_edges": (date(2023, 7, 1), date(2024, 1, 2))},
    {"min_calibration_fights": 0}, {"min_calibration_fights": True},
])
def test_invalid_protocol(changes):
    with pytest.raises(ValueError):
        BenchmarkConfig(**changes)


def test_insufficient_initial_history(fights):
    with pytest.raises(ValueError, match="calibration"):
        plan_benchmark(fights, BenchmarkConfig(min_calibration_fights=3))


def test_immutable_snapshot(fights):
    plan = plan_benchmark(fights)
    fights.loc[:, "event"] = "mutated"
    assert plan.base.fights[0].event == "First"
    for obj, field in [(plan, "base"), (plan.config, "base_start"), (plan.folds[0], "scoring"),
                       (plan.base, "fights"), (plan.base.fights[0], "event")]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, field, None)
    with pytest.raises(TypeError):
        plan.folds[0].scoring.fights[0] = None
