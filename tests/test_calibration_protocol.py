"""Release checks for the forward winner evidence, without fitting any models."""
import copy
import json
import math
from datetime import date
from itertools import combinations

import pandas as pd
import pytest

from src import train
from src.calibration_selection import CalibrationSelection, LogLosses, Prediction, _losses
from src.chronological_benchmark import Fight, plan_benchmark
from src.config import MODELS_DIR
from src.quality_gate import check, check_release, load, main
from test_model_quality import _write_release_dir, make_synthetic_release


def test_shipped_legacy_or_clean_retrain():
    # The same suite runs after a clean retrain, which replaces the legacy JSON.
    meta, ev = load(MODELS_DIR)
    assert check(meta, ev) == []


@pytest.mark.parametrize("protocol", [None, {}, {"version": "forward_pooled_v2"}])
def test_invalid_protocol_cannot_downgrade_to_legacy(protocol):
    meta, ev, _ = make_synthetic_release()
    ev["calibration_protocol"] = protocol
    assert any("calibration_protocol" in f for f in check(meta, ev))


LR = "logistic_regression"
RF = "random_forest"
XGB = "xgboost"


@pytest.fixture(scope="module")
def trainer_evidence():
    """Exercise select_winner's actual report writer with controlled selector results."""
    blocks = [("2001-02-23", 4), ("2021-12-18", 4), ("2022-01-15", 4),
              ("2022-07-01", 2), ("2023-01-01", 3), ("2023-12-16", 5)]
    rows = pd.DataFrame([
        dict(fight_id=f"{day}-{i}", event=day, event_date=day, is_binary=True)
        for day, count in blocks for i in range(count)
    ])
    plan = plan_benchmark(rows)

    def select(model, *args, **kwargs):
        # 2, 3, 5 fights. The identity mean is .639 weighted, .630 unweighted.
        if model.kind == LR:
            folds = tuple(LogLosses(loss, .65) for loss in (.60, .63, .66))
            pooled = LogLosses(.639, .65)
        else:
            pooled = LogLosses(.66, .65) if model.kind == RF else LogLosses(.648, .648)
            folds = (pooled,) * 3
        return CalibrationSelection(model.kind, plan, folds, pooled, ())

    def unfit(kind, params, base):
        return train.FightModel(kind, params, train.make_model(kind, params))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "walk_forward_cv", lambda *_: .62)
        patch.setattr(train, "fit_fight_model", unfit)
        patch.setattr(train, "select_forward_calibration", select)
        patch.setattr(train, "mirrored_raw", lambda *_: (None, None))
        patch.setattr(train.Calibrator, "fit", lambda self, *_: self)
        models, report, protocol, selected = train.select_winner(rows[:8], rows[8:], rows, plan)
    assert selected == LR
    return json.dumps([report, protocol, type(models[selected].estimator).__name__], allow_nan=False)


@pytest.fixture
def release(trainer_evidence):
    report, protocol, estimator = json.loads(trainer_evidence)
    meta, ev, split = make_synthetic_release(train_n=8, val_n=14, method_train_n=4,
                                             method_val_n=12, round_val_n=11)
    meta["estimator_class"] = estimator
    ev.update(validation=report, calibration_protocol=protocol, selection_rule=(
        "minimize pooled forward-only validation log loss per fight for each family "
        "(exact calibration ties prefer none), then choose the lowest loss in grid order "
        "and prefer logistic regression if its excess loss is strictly below 0.002"
    ))
    return meta, ev, split


def _reject(release, field):
    meta, ev, _ = release
    failures = check(meta, ev)
    assert any(field in message for message in failures), failures


def test_forward_release_and_failure_interface(release, tmp_path):
    meta, ev, _ = release
    before = copy.deepcopy(release)
    assert check(meta, ev) == []
    assert release == before
    previous = _write_release_dir(tmp_path, "legacy")
    assert check_release(_write_release_dir(tmp_path, "valid", release), previous) == []
    ev["calibration_protocol"]["folds"][0]["scoring"]["start"] = "2022-06-30"
    failures = check_release(_write_release_dir(tmp_path, "invalid", release))
    assert any("calibration_protocol.folds[0].scoring" in f for f in failures)


@pytest.mark.parametrize("key", ["calibration_fold_log_loss", "estimator_backend",
                                 "pooled_fight_ids_sha256", "selection_rule"])
def test_single_remaining_marker_blocks_downgrade(release, key):
    legacy = make_synthetic_release()
    if key == "selection_rule":
        legacy[1][key] = release[1][key]
    else:
        legacy[1]["validation"][RF][key] = None
    _reject(legacy, "calibration_protocol")


def test_mixed_legacy_and_forward(release):
    _, ev, _ = release
    _, legacy, _ = make_synthetic_release()
    rule = ev["selection_rule"]
    ev["selection_rule"] = "lowest cross-fitted validation log loss; ties within 0.002 go to logistic regression"
    _reject(release, "selection_rule")
    ev["selection_rule"] = rule
    ev["validation"][XGB] = legacy["validation"][XGB]
    _reject(release, XGB)


@pytest.mark.parametrize("key", [
    "version", "metric", "direction", "pooling", "tie_break", "probability_clip",
    "family_order", "simplicity_margin", "base_start", "base", "calibration_start",
    "min_calibration_fights", "initial_history", "folds", "pooled",
])
def test_required_protocol_fields(release, key):
    del release[1]["calibration_protocol"][key]
    _reject(release, f"calibration_protocol.{key}")


@pytest.mark.parametrize(("key", "value"), [
    ("version", []), ("version", ""), ("metric", "accuracy"), ("direction", "maximize"),
    ("pooling", "equal weight per fold"), ("tie_break", "prefer sigmoid"),
    ("probability_clip", [1e-6, 1]), ("family_order", [RF, LR, XGB]),
    ("family_order", [LR, RF, RF]), ("simplicity_margin", .003),
    ("base_start", "2001-01-02"), ("calibration_start", "2022-01-02"),
    ("min_calibration_fights", True), ("min_calibration_fights", 2),
    ("initial_history", "folds[1].calibration"), ("folds", []), ("folds", {}),
    ("base", None), ("pooled", []),
])
def test_report_cannot_redefine_policy(release, key, value):
    release[1]["calibration_protocol"][key] = value
    _reject(release, f"calibration_protocol.{key}")


@pytest.mark.parametrize(("path", "value"), [
    ("base.start", "2000-12-31"), ("base.end", "2022-01-01"),
    ("base.start", "2001-02-29"), ("base.start", "20010223"), ("base.end", []),
    ("base.n_events", 1), ("base.n_events", 9), ("base.n_fights", 0),
    ("base.fight_ids_sha256", "a" * 63), ("pooled.fight_ids_sha256", "g" * 64),
    ("folds.0.scoring.fight_ids_sha256", "a" * 64 + "\n"),
    ("folds.1.calibration.fight_ids_sha256", None),
    ("folds.0.scoring_start", "2022-06-01"), ("folds.2.scoring_end_exclusive", "2024-01-02"),
    ("folds.0.calibration.end", "2022-07-01"), ("folds.0.scoring.end", "2023-01-01"),
    ("folds.2.scoring.start", "2023-12-17"), ("folds.2.scoring.end", "2024-01-01"),
    ("folds.1.calibration.start", "2022-01-16"), ("folds.2.calibration.end", "2023-01-02"),
    ("folds.1.calibration.n_fights", 7), ("folds.2.calibration.n_events", 4),
    ("folds.1.scoring.n_fights", 3.0), ("folds.0.scoring.n_events", True),
    ("pooled.n_fights", 11), ("pooled.n_events", 4),
    ("pooled.start", "2022-07-02"), ("pooled.end", "2023-12-17"),
])
def test_chronology_populations_and_membership(release, path, value):
    obj = release[1]["calibration_protocol"]
    *parents, key = path.split(".")
    for part in parents:
        obj = obj[int(part)] if part.isdigit() else obj[part]
    obj[key] = value
    _reject(release, "calibration_protocol." + parents[0])


@pytest.mark.parametrize(("split", "field", "value"), [
    ("train", "end", "2021-12-19"), ("validation", "n_fights", 15),
    ("validation", "start", "2022-01-14"), ("validation", "end", "2023-12-18"),
    ("test", "start", "2023-12-31"),
])
def test_agreeing_reports_must_still_match_protocol(release, split, field, value):
    for report in release[:2]:
        report["periods"][split][field] = value
    _reject(release, f"periods.{split}.{field}")


def test_minimum_training_boundary(release):
    release[0]["periods"]["min_train_date"] = "2000-01-01"
    _reject(release, "meta.periods.min_train_date")


@pytest.mark.parametrize("key", ["walk_forward_cv_log_loss", "calibration_method", "estimator_backend",
                                 "pooled_fight_ids_sha256", "calibration_crossfit_log_loss",
                                 "validation_log_loss_crossfit", "calibration_fold_log_loss"])
def test_all_families_need_complete_evidence(release, key):
    del release[1]["validation"][RF][key]
    _reject(release, key)


@pytest.mark.parametrize("fault", ["missing", "extra"])
def test_family_set(release, fault):
    entries = release[1]["validation"]
    if fault == "missing":
        del entries[RF]
    else:
        entries["extra"] = entries[RF]
    _reject(release, "evaluation.validation")


@pytest.mark.parametrize(("key", "value"), [
    ("pooled_fight_ids_sha256", "0" * 64), ("estimator_backend", "Pipeline"),
    ("estimator_backend", ["RandomForestClassifier"]), ("calibration_fold_log_loss", [{}]),
    ("calibration_crossfit_log_loss", {"none": .66, "sigmoid": .65, "extra": .64}),
    ("calibration_crossfit_log_loss", {"sigmoid": .65}),
    ("validation_log_loss_crossfit", math.nextafter(.65, 1)),
])
def test_contradictory_family_evidence(release, key, value):
    release[1]["validation"][RF][key] = value
    _reject(release, key)


@pytest.mark.parametrize("bad", [None, True, -1, "0.66", [], {}, math.nan, math.inf,
                                 -math.inf, 1e308, pytest.param(10**5000, id="huge")])
def test_invalid_fold_numbers(release, bad):
    release[1]["validation"][RF]["calibration_fold_log_loss"][1]["none"] = bad
    _reject(release, "none")


def test_extreme_structural_values(release):
    huge = 10**5000
    meta, ev, _ = release
    ev["calibration_protocol"]["folds"][0]["scoring"]["n_fights"] = huge
    ev["validation"][LR]["calibration_method"] = [huge]
    meta["production_fit"]["calibration"] = huge
    for field in ("scoring.n_fights", "calibration_method", "production_fit.calibration"):
        _reject(release, field)


@pytest.mark.parametrize("fault", ["missing", "extra", "reversed", "unweighted", "unselected"])
def test_both_candidates_reconcile_in_scoring_order(release, fault):
    entry = release[1]["validation"][LR]
    folds = entry["calibration_fold_log_loss"]
    if fault == "missing":
        del folds[1]["sigmoid"]
    elif fault == "extra":
        folds[0]["other"] = .64
    elif fault == "reversed":
        folds.reverse()
    elif fault == "unweighted":
        entry["calibration_crossfit_log_loss"]["none"] = entry["validation_log_loss_crossfit"] = .63
    else:
        entry["calibration_crossfit_log_loss"]["sigmoid"] += 1e-8
    _reject(release, f"validation[{LR}].calibration_")


@pytest.mark.parametrize("tiny_advantage", [True, False])
def test_decisions_use_stored_means_even_inside_reconciliation_tolerance(release, tiny_advantage):
    entry = release[1]["validation"][XGB]
    if tiny_advantage:
        score = math.nextafter(.648, 0)
        entry["calibration_crossfit_log_loss"]["sigmoid"] = entry["validation_log_loss_crossfit"] = score
        entry["calibration_method"] = "sigmoid"
    assert check(*release[:2]) == []
    entry["calibration_method"] = "none" if tiny_advantage else "sigmoid"
    _reject(release, f"validation[{XGB}].calibration_method")


def _constant(entry, score):
    pair = {"none": score, "sigmoid": score}
    entry.update(calibration_crossfit_log_loss=pair, calibration_method="none",
                 calibration_fold_log_loss=[pair.copy() for _ in range(3)],
                 validation_log_loss_crossfit=score)


def _declare(release, winner):
    meta, ev, _ = release
    ev["selected_model"] = meta["model_type"] = winner
    meta["test_metrics"] = next(row.copy() for row in ev["test_results"] if row["model"] == winner)
    meta["estimator_class"] = "Pipeline" if winner == LR else ev["validation"][winner]["estimator_backend"]


@pytest.mark.parametrize("fault", ["winner", "unselected", "membership"])
def test_review_reproductions_fail_complete_release(release, tmp_path, fault):
    ev = release[1]
    entry = ev["validation"][RF]
    folds = entry["calibration_fold_log_loss"]
    if fault == "winner":
        # Weights 2, 3, 5 give .528 and would displace logistic regression.
        folds[0]["none"] = 0.
        entry["calibration_crossfit_log_loss"]["none"] = .528
        entry.update(calibration_method="none", validation_log_loss_crossfit=.528)
        _declare(release, RF)
        field = "calibration_fold_log_loss[0].none"
    elif fault == "unselected":
        for pair in folds:
            pair["none"] = 1e100
        entry["calibration_crossfit_log_loss"]["none"] = 1e100
        field = "calibration_fold_log_loss[0].none"
    else:
        windows = ev["calibration_protocol"]["folds"]
        windows[2]["scoring"]["fight_ids_sha256"] = windows[0]["scoring"]["fight_ids_sha256"]
        field = "folds[2].scoring.fight_ids_sha256"
    failures = check_release(_write_release_dir(tmp_path, release=release))
    assert any(field in failure for failure in failures), failures


@pytest.mark.parametrize(("delta", "winner"), [
    (math.nextafter(.002, 0), LR), (.002, RF), (math.nextafter(.002, 1), RF),
])
def test_strict_margin_and_grid_tie_independent_of_object_key_order(release, delta, winner):
    entries = release[1]["validation"]
    # A binary offset keeps all three differences exactly representable.
    minimum = 2**-12
    assert (minimum + delta) - minimum == delta
    for family in entries:
        _constant(entries[family], minimum + delta if family == LR else minimum)
    release[1]["validation"] = dict(reversed(entries.items()))
    _declare(release, winner)
    assert check(*release[:2]) == []
    _declare(release, RF if winner == LR else LR)
    _reject(release, "evaluation.selected_model")
    _declare(release, XGB)
    _reject(release, "evaluation.selected_model")


@pytest.mark.parametrize("backend", ["XGBClassifier", "HistGradientBoostingClassifier"])
def test_selected_booster_must_match_observable_backend(release, backend):
    entry = release[1]["validation"][XGB]
    _constant(entry, .60)
    entry["estimator_backend"] = backend
    _declare(release, XGB)
    assert check(*release[:2]) == []
    release[0]["estimator_class"] = "HistGradientBoostingClassifier" if backend == "XGBClassifier" else "XGBClassifier"
    _reject(release, "meta.estimator_class")


def test_pipeline_and_refit(release):
    meta = release[0]
    meta["estimator_class"] = "RandomForestClassifier"
    _reject(release, "meta.estimator_class")
    meta["estimator_class"] = "Pipeline"
    meta["production_fit"]["calibration"] = "sigmoid"
    _reject(release, "meta.production_fit.calibration")
    del meta["production_fit"]["calibration"]
    _reject(release, "meta.production_fit.calibration")


def test_existing_ceiling_still_applies(release):
    for entry in release[1]["validation"].values():
        _constant(entry, .681)
    _reject(release, "0.68")


def test_misplaced_protocol_is_not_legacy(release):
    meta, ev, _ = make_synthetic_release()
    meta["calibration_protocol"] = release[1]["calibration_protocol"]
    _reject((meta, ev, None), "meta.calibration_protocol")


def test_cli_forward_failure(release, tmp_path, capsys):
    release[1]["calibration_protocol"]["version"] = "unknown"
    directory = _write_release_dir(tmp_path, release=release)
    with pytest.raises(SystemExit) as exc:
        main(["--models-dir", str(directory)])
    assert exc.value.code == 1
    assert "[quality_gate] FAIL: evaluation.calibration_protocol.version" in capsys.readouterr().out


def test_sigmoid_selection_and_non_refit(release):
    meta, ev, _ = release
    entry = ev["validation"][LR]
    for pair in [*entry["calibration_fold_log_loss"], entry["calibration_crossfit_log_loss"]]:
        pair["sigmoid"] = .61
    entry.update(calibration_method="sigmoid", validation_log_loss_crossfit=.61)
    meta["calibration_method"] = meta["production_fit"]["calibration"] = "sigmoid"
    assert check(meta, ev) == []
    meta["production_fit"].update(refit_on_all_data=False, end=ev["periods"]["validation"]["end"],
                                  n_fights=8, agreement_with_evaluated_on_test={
                                      "mean_abs_diff": 0., "same_favourite_rate": 1.})
    ev["method_model"]["production_fit"] = None
    assert check(meta, ev) == []
    meta["calibration_method"] = meta["production_fit"]["calibration"] = "none"
    entry.update(calibration_method="none", validation_log_loss_crossfit=.639)
    _reject(release, f"validation[{LR}].calibration_method")


@pytest.mark.parametrize("bad", [None, 0, [], {"none": .64}, {"sigmoid": True, "none": .64}])
def test_invalid_fold_pairs(release, bad):
    release[1]["validation"][XGB]["calibration_fold_log_loss"][2] = bad
    _reject(release, "calibration_fold_log_loss[2]")


def test_distinct_events_can_share_a_date(release):
    protocol = release[1]["calibration_protocol"]
    protocol["folds"][2]["scoring"]["n_events"] = 2
    protocol["pooled"]["n_events"] = 4
    assert check(*release[:2]) == []


@pytest.mark.parametrize("family", [LR, RF, XGB])
@pytest.mark.parametrize("candidate", ["none", "sigmoid"])
@pytest.mark.parametrize("pooled", [False, True], ids=["fold", "pool"])
@pytest.mark.parametrize("bad", [0., 1e-6, -math.log(1e-6) + 5e-13, 1e100])
def test_clipped_loss_bounds(release, family, candidate, pooled, bad):
    entry = release[1]["validation"][family]
    if pooled:
        entry["calibration_crossfit_log_loss"][candidate] = bad
        field = "calibration_crossfit_log_loss"
    else:
        entry["calibration_fold_log_loss"][2][candidate] = bad
        field = "calibration_fold_log_loss[2]"
    # A weighted-mean mismatch alone would not establish the bounds check.
    _reject(release, f"validation[{family}].{field}.{candidate}: expected clipped log loss")


@pytest.mark.parametrize("label", [0, 1])
@pytest.mark.parametrize("prediction", [0., 1.])
def test_selector_clipped_endpoints(release, label, prediction):
    # Pass saturated predictions through the actual float64 scorer.
    rows = tuple(Prediction(Fight(str(i), "event", date(2023, 1, 1)), 1, label,
                            prediction, prediction) for i in range(10))
    entry = release[1]["validation"][RF]
    _constant(entry, _losses(rows).none)
    for pair, fold in zip(entry["calibration_fold_log_loss"], (rows[:2], rows[2:5], rows[5:]), strict=True):
        losses = _losses(fold)
        pair.update(none=losses.none, sigmoid=losses.sigmoid)
    if prediction == label:
        _declare(release, RF)
    assert check(*release[:2]) == []


@pytest.mark.parametrize(("score", "winner"), [
    (math.nextafter(-math.log(1 - 1e-6), math.inf), RF),
    (math.nextafter(-math.log(1e-6), 0.), LR),
    (math.nextafter(-math.log1p(-1e-6), 0.), RF),
    (math.nextafter(-math.log(1e-6), math.inf), LR),
])
def test_interior_and_roundoff_at_clipped_limits(release, score, winner):
    _constant(release[1]["validation"][RF], score)
    _declare(release, winner)
    assert check(*release[:2]) == []


def test_clipping_bounds_are_specific_to_forward_calibration(release):
    release[1]["validation"][LR]["walk_forward_cv_log_loss"] = 0.
    assert check(*release[:2]) == []
    meta, ev, _ = make_synthetic_release()
    ev["validation"][RF]["calibration_crossfit_log_loss"]["none"] = 1e100
    assert check(meta, ev) == []


@pytest.mark.parametrize(("first", "second"), list(combinations(range(8), 2)))
def test_distinct_populations_cannot_reuse_digest(release, first, second):
    ev = release[1]
    protocol = ev["calibration_protocol"]
    populations = [protocol["base"]]
    for fold in protocol["folds"]:
        populations.extend([fold["calibration"], fold["scoring"]])
    populations.append(protocol["pooled"])
    populations[second]["fight_ids_sha256"] = populations[first]["fight_ids_sha256"]
    # Keep all references consistent even when the pool itself is corrupted.
    for entry in ev["validation"].values():
        entry["pooled_fight_ids_sha256"] = protocol["pooled"]["fight_ids_sha256"]
    _reject(release, "fight_ids_sha256: must differ from")


def test_trainer_references_are_deliberately_shared(release):
    ev = release[1]
    protocol = ev["calibration_protocol"]
    assert protocol["initial_history"] == "folds[0].calibration"
    assert {entry["pooled_fight_ids_sha256"] for entry in ev["validation"].values()} == {
        protocol["pooled"]["fight_ids_sha256"]
    }
    assert check(*release[:2]) == []
