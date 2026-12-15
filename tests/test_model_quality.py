"""Model-regression gates on the trained artifacts (separate from the code-correctness tests)."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import MODELS_DIR
from src.quality_gate import (
    BASELINE_MARGIN,
    MAX_REFIT_MEAN_ABS_DIFF,
    MAX_TEST_LOG_LOSS_INCREASE,
    MAX_VALIDATION_LOG_LOSS,
    METRIC_ROUNDING_TOLERANCE,
    MIN_FIGHTS,
    MIN_REFIT_SAME_FAVOURITE,
    REQUIRED_RELEASE_ARTIFACTS,
    ROUND_SPLIT_SUM_TOLERANCE,
    check,
    check_release,
    load,
    validate_round_split,
)


@pytest.fixture(scope="module")
def artifacts():
    if not (MODELS_DIR / "model_metadata.json").exists():
        pytest.skip("no trained model: run `python -m src.train` first")
    return load(MODELS_DIR)


@pytest.fixture(scope="module")
def round_split_data():
    path = MODELS_DIR / "round_split.json"
    if not path.exists():
        pytest.skip("no trained round_split.json: run `python -m src.train` first")
    return json.loads(path.read_text())


def _copy_artifacts(artifacts):
    meta, ev = artifacts
    return copy.deepcopy(meta), copy.deepcopy(ev)


def _selected_test_row(ev: dict) -> dict:
    sel = ev["selected_model"]
    return next(r for r in ev["test_results"] if r["model"] == sel)


def _set_selected_test_log_loss(meta: dict, ev: dict, value: float) -> None:
    _selected_test_row(ev)["log_loss"] = value
    meta["test_metrics"]["log_loss"] = value


def _copy_release_dir(tmp_path: Path, name: str = "models") -> Path:
    dest = tmp_path / name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_RELEASE_ARTIFACTS:
        shutil.copy2(MODELS_DIR / filename, dest / filename)
    return dest


def _assert_has_failure(fails: list[str], *substrings: str) -> None:
    assert any(
        all(s.lower() in f.lower() for s in substrings) for f in fails
    ), f"Expected a failure containing {substrings!r}, got: {fails}"


# ---------------------------------------------------------------------------
# Passing controls (real committed artifacts)
# ---------------------------------------------------------------------------
def test_current_model_passes_quality_gate(artifacts):
    meta, ev = artifacts
    assert check(meta, ev) == []


def test_current_release_and_self_comparison_pass(artifacts, round_split_data):
    meta, ev = artifacts
    assert check(meta, ev, prev_meta=meta, prev_eval=ev, round_split=round_split_data) == []
    assert check_release(MODELS_DIR) == []
    assert check_release(MODELS_DIR, previous_dir=MODELS_DIR) == []


def test_legitimate_optional_diagnostics_and_null_commit_pass(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    meta["data_source"]["commit"] = None
    ev.pop("test_diagnostics", None)
    ev.pop("importance", None)
    ev["method_model"]["test_joint_six_way"].pop("baseline_uniform_log_loss", None)
    assert check(meta, ev) == []


def test_distinct_task_sample_sizes_are_allowed(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    # Winner test n (1565) > method test n (1500) > round-of-finish test n (1400).
    ev["method_model"]["n_test"] = 1500
    for key in ("model", "baseline_overall_rates", "baseline_weight_class_rates"):
        ev["method_model"]["test"][key]["n"] = 1500
    ev["method_model"]["test_joint_six_way"]["n"] = 1500
    ev["method_model"]["round_of_finish"]["test"]["n"] = 1400
    assert check(meta, ev) == []


def test_non_refit_release_configuration_passes(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    meta["production_fit"] = {
        "start": meta["periods"]["train"]["start"],
        "end": meta["periods"]["validation"]["end"],
        "n_fights": meta["periods"]["train"]["n_fights"],
        "calibration": meta["calibration_method"],
        "refit_on_all_data": False,
    }
    ev["method_model"]["production_fit"] = None
    assert check(meta, ev) == []


def test_gate_catches_regressions(artifacts):
    meta, ev = artifacts
    worse_meta, worse_ev = copy.deepcopy(meta), copy.deepcopy(ev)
    worse_meta["data_source"]["n_fights"] = 100  # truncated upstream data
    for r in worse_ev["test_results"]:
        if r["model"] == worse_ev["selected_model"]:
            r["log_loss"] = 0.69  # no better than baselines
    worse_meta["production_fit"]["agreement_with_evaluated_on_test"] = {
        "mean_abs_diff": 0.2,
        "same_favourite_rate": 0.6,
    }
    fails = check(worse_meta, worse_ev, prev_meta=meta, prev_eval=ev)
    joined = " | ".join(fails)
    assert "baseline" in joined and "truncated" in joined and "shrank" in joined and "rose" in joined
    assert "differs from the evaluated" in joined and "same favourite" in joined


# ---------------------------------------------------------------------------
# Five confirmed reviewer defects (independent, isolated cases)
# ---------------------------------------------------------------------------
def test_defect_a_rejects_nan_winner_test_log_loss(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    _selected_test_row(ev)["log_loss"] = float("nan")
    fails = check(meta, ev)
    _assert_has_failure(fails, "test_results", "log_loss", "non-finite")


def test_defect_b_rejects_degraded_method_model(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test"]["model"]["log_loss"] = 5.0
    fails = check(meta, ev)
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_weight_class_rates")


def test_defect_c_rejects_degraded_joint_six_way_model(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test_joint_six_way"]["model_log_loss"] = 5.0
    fails = check(meta, ev)
    _assert_has_failure(
        fails,
        "test_joint_six_way.model_log_loss",
        "baseline_winner_model_x_method_rates_log_loss",
    )


def test_defect_d_rejects_degraded_round_of_finish_model(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = 5.0
    fails = check(meta, ev)
    _assert_has_failure(fails, "round_of_finish.test.model_log_loss", "naive_log_loss")


def test_defect_e_rejects_regressed_latest_fight_date_with_same_fight_count(artifacts):
    prev_meta, prev_ev = _copy_artifacts(artifacts)
    cand_meta, cand_ev = _copy_artifacts(artifacts)
    earlier_date = "2026-12-01"
    cand_meta["data_source"]["latest_fight_date"] = earlier_date
    cand_meta["production_fit"]["end"] = earlier_date
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(
        fails,
        "meta.data_source.latest_fight_date",
        "regressed",
        earlier_date,
        prev_meta["data_source"]["latest_fight_date"],
    )


def test_defect_e_isolated_consistent_earlier_release_rejected_only_by_freshness(artifacts):
    prev_meta, prev_ev = _copy_artifacts(artifacts)
    cand_meta, cand_ev = _copy_artifacts(artifacts)
    earlier_date = "2026-12-01"
    cand_meta["data_source"]["latest_fight_date"] = earlier_date
    cand_meta["production_fit"]["end"] = earlier_date
    cand_meta["periods"]["test"]["end"] = earlier_date
    cand_ev["periods"]["test"]["end"] = earlier_date
    cand_ev["method_model"]["production_fit"]["end"] = earlier_date
    # Standalone candidate is internally consistent and valid.
    assert check(cand_meta, cand_ev) == []
    # Comparing against the previous release rejects solely on date regression.
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.data_source.latest_fight_date", "regressed", earlier_date)


# ---------------------------------------------------------------------------
# Numerical validation: non-finite, booleans, strings, None, out-of-range
# ---------------------------------------------------------------------------
INVALID_LOG_LOSS_VALUES = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="pos_inf"),
    pytest.param(float("-inf"), id="neg_inf"),
    pytest.param(None, id="none"),
    pytest.param(True, id="bool_true"),
    pytest.param(False, id="bool_false"),
    pytest.param("0.63", id="string"),
    pytest.param(-0.001, id="negative"),
]


@pytest.mark.parametrize("bad_value", INVALID_LOG_LOSS_VALUES)
def test_rejects_invalid_winner_test_log_loss(artifacts, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    _selected_test_row(ev)["log_loss"] = bad_value
    fails = check(meta, ev)
    _assert_has_failure(fails, f"evaluation.test_results[{ev['selected_model']}].log_loss")


@pytest.mark.parametrize("bad_value", INVALID_LOG_LOSS_VALUES)
def test_rejects_invalid_validation_log_loss(artifacts, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    ev["validation"][sel]["validation_log_loss_crossfit"] = bad_value
    fails = check(meta, ev)
    _assert_has_failure(fails, f"evaluation.validation[{sel}].validation_log_loss_crossfit")


@pytest.mark.parametrize("bad_value", INVALID_LOG_LOSS_VALUES)
def test_rejects_invalid_method_joint_and_round_log_loss(artifacts, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test"]["model"]["log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test.model.log_loss")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test_joint_six_way"]["model_log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test_joint_six_way.model_log_loss")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.round_of_finish.test.model_log_loss")


@pytest.mark.parametrize("metric", ["accuracy", "brier", "roc_auc"])
@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), None, True, False, "0.5", -0.01, 1.01],
)
def test_rejects_invalid_unit_interval_winner_metrics(artifacts, metric, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    _selected_test_row(ev)[metric] = bad_value
    fails = check(meta, ev)
    _assert_has_failure(fails, f"evaluation.test_results[{sel}].{metric}")


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), None, True, "0.5", -0.1, 1.1])
def test_rejects_invalid_method_accuracy(artifacts, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test"]["model"]["accuracy"] = bad_value
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.method_model.test.model.accuracy")


@pytest.mark.parametrize("field", ["mean_abs_diff", "same_favourite_rate"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), None, True, "0.02", -0.01, 1.01])
def test_rejects_invalid_production_agreement_values(artifacts, field, bad_value):
    meta, ev = _copy_artifacts(artifacts)
    meta["production_fit"]["agreement_with_evaluated_on_test"][field] = bad_value
    fails = check(meta, ev)
    _assert_has_failure(fails, f"meta.production_fit.agreement_with_evaluated_on_test.{field}")


@pytest.mark.parametrize("bad_n", [0, -10, True, False, 1565.5, "1565", None, float("nan"), float("inf")])
def test_rejects_invalid_sample_counts(artifacts, bad_n):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    _selected_test_row(ev)["n"] = bad_n
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{sel}].n")

    meta, ev = _copy_artifacts(artifacts)
    meta["data_source"]["n_fights"] = bad_n
    _assert_has_failure(check(meta, ev), "meta.data_source.n_fights")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["round_of_finish"]["test"]["n"] = bad_n
    _assert_has_failure(check(meta, ev), "evaluation.method_model.round_of_finish.test.n")


# ---------------------------------------------------------------------------
# Missing fields, malformed nested structures, selected model, baselines
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_sel", [None, "", "   ", 123, True, "baseline_win_pct_diff", "unknown_model"])
def test_rejects_missing_or_malformed_selected_model(artifacts, bad_sel):
    meta, ev = _copy_artifacts(artifacts)
    ev["selected_model"] = bad_sel
    fails = check(meta, ev)
    assert fails
    if bad_sel == "unknown_model":
        _assert_has_failure(fails, "evaluation.test_results", "missing test result row", "unknown_model")
        _assert_has_failure(fails, "evaluation.validation", "missing validation entry", "unknown_model")
    else:
        _assert_has_failure(fails, "evaluation.selected_model")


def test_rejects_missing_selected_model_key(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    del ev["selected_model"]
    _assert_has_failure(check(meta, ev), "evaluation.selected_model", "missing")


@pytest.mark.parametrize("missing_key", ["log_loss", "accuracy", "brier", "roc_auc", "n"])
def test_rejects_missing_required_winner_test_metrics(artifacts, missing_key):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    del _selected_test_row(ev)[missing_key]
    fails = check(meta, ev)
    _assert_has_failure(fails, f"evaluation.test_results[{sel}].{missing_key}", "missing")


@pytest.mark.parametrize(
    "missing_key",
    [
        "validation_log_loss_crossfit",
        "walk_forward_cv_log_loss",
        "calibration_method",
        "calibration_crossfit_log_loss",
    ],
)
def test_rejects_missing_required_validation_metrics(artifacts, missing_key):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    del ev["validation"][sel][missing_key]
    fails = check(meta, ev)
    _assert_has_failure(fails, f"evaluation.validation[{sel}].{missing_key}", "missing")


@pytest.mark.parametrize("baseline_name", ["baseline_win_pct_diff", "baseline_experience_record"])
def test_rejects_missing_required_winner_baseline_row(artifacts, baseline_name):
    meta, ev = _copy_artifacts(artifacts)
    ev["test_results"] = [r for r in ev["test_results"] if r["model"] != baseline_name]
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.test_results", "missing required baseline row", baseline_name)


def test_rejects_all_naive_baselines_missing_without_empty_min_error(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["test_results"] = [
        r for r in ev["test_results"] if not r["model"].startswith("baseline_") or r["model"] == "baseline_always_50"
    ]
    fails = check(meta, ev)
    _assert_has_failure(fails, "missing required baseline row", "baseline_win_pct_diff")
    _assert_has_failure(fails, "missing required baseline row", "baseline_experience_record")


def test_rejects_nan_in_winner_baseline_log_loss(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    for r in ev["test_results"]:
        if r["model"] == "baseline_win_pct_diff":
            r["log_loss"] = float("nan")
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.test_results[baseline_win_pct_diff].log_loss", "non-finite")


def test_rejects_duplicate_model_in_test_results(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["test_results"].append(copy.deepcopy(_selected_test_row(ev)))
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.test_results", "duplicate model entry")


def test_rejects_inconsistent_sample_sizes_across_test_results(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    for r in ev["test_results"]:
        if r["model"] == "baseline_win_pct_diff":
            r["n"] = r["n"] - 1
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.test_results", "inconsistent sample sizes")


@pytest.mark.parametrize(
    "mutator, expected_field",
    [
        (lambda m, e: (None, e), "meta"),
        (lambda m, e: (m, []), "evaluation"),
        (lambda m, e: (m.__setitem__("data_source", None) or m, e), "meta.data_source"),
        (lambda m, e: (m.__setitem__("production_fit", "bad") or m, e), "meta.production_fit"),
        (
            lambda m, e: (
                m["production_fit"].__setitem__("agreement_with_evaluated_on_test", [0.01, 0.95]) or m,
                e,
            ),
            "meta.production_fit.agreement_with_evaluated_on_test",
        ),
        (lambda m, e: (m, e.__setitem__("test_results", {}) or e), "evaluation.test_results"),
        (lambda m, e: (m, e.__setitem__("test_results", [None]) or e), "evaluation.test_results[0]"),
        (lambda m, e: (m, e.__setitem__("validation", []) or e), "evaluation.validation"),
        (
            lambda m, e: (m, e["validation"].__setitem__(e["selected_model"], None) or e),
            "evaluation.validation[logistic_regression]",
        ),
        (lambda m, e: (m, e.__setitem__("method_model", None) or e), "evaluation.method_model"),
        (lambda m, e: (m, e["method_model"].__setitem__("test", []) or e), "evaluation.method_model.test"),
        (
            lambda m, e: (m, e["method_model"]["test"].__setitem__("model", "bad") or e),
            "evaluation.method_model.test.model",
        ),
        (
            lambda m, e: (m, e["method_model"].__setitem__("test_joint_six_way", "bad") or e),
            "evaluation.method_model.test_joint_six_way",
        ),
        (
            lambda m, e: (m, e["method_model"].__setitem__("round_of_finish", []) or e),
            "evaluation.method_model.round_of_finish",
        ),
        (
            lambda m, e: (m, e["method_model"]["round_of_finish"].__setitem__("test", None) or e),
            "evaluation.method_model.round_of_finish.test",
        ),
    ],
)
def test_malformed_nested_structures_return_clear_failures_without_crashing(artifacts, mutator, expected_field):
    meta, ev = _copy_artifacts(artifacts)
    bad_meta, bad_ev = mutator(meta, ev)
    fails = check(bad_meta, bad_ev)
    _assert_has_failure(fails, expected_field)


def test_missing_production_fit_cannot_silently_bypass_agreement_checks(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    del meta["production_fit"]
    _assert_has_failure(check(meta, ev), "meta.production_fit", "missing")

    meta, ev = _copy_artifacts(artifacts)
    meta["production_fit"]["refit_on_all_data"] = "true"
    _assert_has_failure(check(meta, ev), "meta.production_fit.refit_on_all_data", "boolean")

    meta, ev = _copy_artifacts(artifacts)
    del meta["production_fit"]["agreement_with_evaluated_on_test"]
    _assert_has_failure(check(meta, ev), "agreement_with_evaluated_on_test", "unchecked")


# ---------------------------------------------------------------------------
# Winner model thresholds and boundaries
# ---------------------------------------------------------------------------
def test_winner_min_fights_boundary(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    # Adjust dependent counts so the candidate is coherent at exactly MIN_FIGHTS.
    meta["data_source"]["n_fights"] = MIN_FIGHTS
    meta["data_source"]["n_binary_outcome_fights"] = MIN_FIGHTS
    meta["periods"]["train"]["n_fights"] = 5000
    ev["periods"]["train"]["n_fights"] = 5000
    meta["production_fit"]["n_fights"] = 7575
    assert check(meta, ev) == []

    meta["data_source"]["n_fights"] = MIN_FIGHTS - 1
    meta["data_source"]["n_binary_outcome_fights"] = MIN_FIGHTS - 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.data_source.n_fights", "truncated")


def test_winner_baseline_margin_boundary(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    best_baseline = min(
        r["log_loss"]
        for r in ev["test_results"]
        if r["model"].startswith("baseline_") and r["model"] != "baseline_always_50"
    )
    _set_selected_test_log_loss(meta, ev, best_baseline - BASELINE_MARGIN)
    assert check(meta, ev) == []

    _set_selected_test_log_loss(meta, ev, best_baseline - BASELINE_MARGIN + 0.0002)
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "baseline", "does not beat")


def test_winner_validation_log_loss_boundary(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    sel = ev["selected_model"]
    cal = ev["validation"][sel]["calibration_method"]
    ev["validation"][sel]["validation_log_loss_crossfit"] = MAX_VALIDATION_LOG_LOSS
    ev["validation"][sel]["calibration_crossfit_log_loss"][cal] = MAX_VALIDATION_LOG_LOSS
    assert check(meta, ev) == []

    ev["validation"][sel]["validation_log_loss_crossfit"] = MAX_VALIDATION_LOG_LOSS + 0.0001
    ev["validation"][sel]["calibration_crossfit_log_loss"][cal] = MAX_VALIDATION_LOG_LOSS + 0.0001
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "validation_log_loss_crossfit", f"> {MAX_VALIDATION_LOG_LOSS}")


def test_production_agreement_boundaries(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    meta["production_fit"]["agreement_with_evaluated_on_test"] = {
        "mean_abs_diff": MAX_REFIT_MEAN_ABS_DIFF,
        "same_favourite_rate": MIN_REFIT_SAME_FAVOURITE,
    }
    assert check(meta, ev) == []

    meta["production_fit"]["agreement_with_evaluated_on_test"]["mean_abs_diff"] = MAX_REFIT_MEAN_ABS_DIFF + 0.0001
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "mean_abs_diff", "differs from the evaluated")

    meta["production_fit"]["agreement_with_evaluated_on_test"]["mean_abs_diff"] = MAX_REFIT_MEAN_ABS_DIFF
    meta["production_fit"]["agreement_with_evaluated_on_test"]["same_favourite_rate"] = MIN_REFIT_SAME_FAVOURITE - 0.0001
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "same_favourite_rate", "same favourite")


def test_previous_release_log_loss_increase_boundary(artifacts):
    prev_meta, prev_ev = _copy_artifacts(artifacts)
    cand_meta, cand_ev = _copy_artifacts(artifacts)
    prev_ll = _selected_test_row(prev_ev)["log_loss"]

    _set_selected_test_log_loss(cand_meta, cand_ev, prev_ll + MAX_TEST_LOG_LOSS_INCREASE)
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev) == []

    _set_selected_test_log_loss(cand_meta, cand_ev, prev_ll + MAX_TEST_LOG_LOSS_INCREASE + 0.0002)
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test log loss rose")


# ---------------------------------------------------------------------------
# Dataset freshness, ISO dates, equal-date updates, previous-release validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_date",
    ["20261212", "12/12/2026", "2026-12-12T00:00:00", "2026-02-30", "2026-13-01", "", None, 20261212],
)
def test_rejects_invalid_dataset_iso_dates(artifacts, bad_date):
    meta, ev = _copy_artifacts(artifacts)
    meta["data_source"]["latest_fight_date"] = bad_date
    fails = check(meta, ev)
    _assert_has_failure(fails, "meta.data_source.latest_fight_date", "iso date")


def test_rejects_production_fit_end_mismatch_with_latest_fight_date(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    meta["production_fit"]["end"] = "2026-12-01"
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.production_fit.end", "2026-12-01", meta["data_source"]["latest_fight_date"])


def test_rejects_non_chronological_periods(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    meta["periods"]["validation"]["start"] = meta["periods"]["train"]["end"]
    ev["periods"]["validation"]["start"] = ev["periods"]["train"]["end"]
    fails = check(meta, ev)
    _assert_has_failure(fails, "train.end", "must precede validation.start")


def test_equal_date_corrected_dataset_with_same_fight_count_passes(artifacts):
    prev_meta, prev_ev = _copy_artifacts(artifacts)
    cand_meta, cand_ev = _copy_artifacts(artifacts)
    # Corrected statistics arrive without a new UFC event (same date, same fight count, slightly changed loss).
    new_ll = round(_selected_test_row(cand_ev)["log_loss"] + 0.001, 4)
    _set_selected_test_log_loss(cand_meta, cand_ev, new_ll)
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev) == []


def test_previous_release_partial_or_malformed_data_fails_clearly(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    _assert_has_failure(check(meta, ev, prev_meta=meta, prev_eval=None), "both prev_meta and prev_eval")
    _assert_has_failure(check(meta, ev, prev_meta=None, prev_eval=ev), "both prev_meta and prev_eval")

    fails_empty = check(meta, ev, prev_meta={}, prev_eval={})
    _assert_has_failure(fails_empty, "prev_meta.data_source", "missing")
    _assert_has_failure(fails_empty, "prev_eval.selected_model", "missing")
    _assert_has_failure(fails_empty, "prev_eval.test_results", "missing")

    bad_prev_meta, bad_prev_ev = _copy_artifacts(artifacts)
    bad_prev_meta["data_source"]["latest_fight_date"] = "not-a-date"
    _selected_test_row(bad_prev_ev)["log_loss"] = float("nan")
    fails_bad = check(meta, ev, prev_meta=bad_prev_meta, prev_eval=bad_prev_ev)
    _assert_has_failure(fails_bad, "prev_meta.data_source.latest_fight_date")
    _assert_has_failure(fails_bad, "prev_eval.test_results", "log_loss", "non-finite")


# ---------------------------------------------------------------------------
# Method of victory, six-way joint outcomes, and round of finish
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "delete_path, expected_field",
    [
        (("method_model",), "evaluation.method_model"),
        (("method_model", "test"), "evaluation.method_model.test"),
        (("method_model", "test", "model"), "evaluation.method_model.test.model"),
        (("method_model", "test", "baseline_overall_rates"), "evaluation.method_model.test.baseline_overall_rates"),
        (
            ("method_model", "test", "baseline_weight_class_rates"),
            "evaluation.method_model.test.baseline_weight_class_rates",
        ),
        (("method_model", "test_joint_six_way"), "evaluation.method_model.test_joint_six_way"),
        (("method_model", "round_of_finish"), "evaluation.method_model.round_of_finish"),
        (("method_model", "round_of_finish", "test"), "evaluation.method_model.round_of_finish.test"),
        (("method_model", "round_of_finish", "split_evaluated"), "evaluation.method_model.round_of_finish.split_evaluated"),
        (("method_model", "production_fit"), "evaluation.method_model.production_fit"),
    ],
)
def test_rejects_missing_method_joint_and_round_sections(artifacts, delete_path, expected_field):
    meta, ev = _copy_artifacts(artifacts)
    cursor = ev
    for key in delete_path[:-1]:
        cursor = cursor[key]
    del cursor[delete_path[-1]]
    fails = check(meta, ev)
    _assert_has_failure(fails, expected_field, "missing")


def test_method_model_must_strictly_outperform_strongest_baseline(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    wc_ll = ev["method_model"]["test"]["baseline_weight_class_rates"]["log_loss"]
    # Equal to strongest baseline fails (does not outperform).
    ev["method_model"]["test"]["model"]["log_loss"] = wc_ll
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_weight_class_rates")

    # When baseline_overall_rates is stronger, beating only weight-class baseline still fails.
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test"]["baseline_overall_rates"]["log_loss"] = 0.95
    ev["method_model"]["test"]["baseline_weight_class_rates"]["log_loss"] = 1.02
    ev["method_model"]["test"]["model"]["log_loss"] = 0.98
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_overall_rates")


def test_method_and_joint_sample_size_mismatches_fail(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test"]["baseline_weight_class_rates"]["n"] -= 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.baseline_weight_class_rates.n", "does not match")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test_joint_six_way"]["n"] -= 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.n", "does not match")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["round_of_finish"]["test"]["n"] = ev["method_model"]["test"]["model"]["n"] + 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.test.n", "expected <=")


def test_joint_six_way_baseline_policy_and_uniform_handling(artifacts):
    # Beating uniform (1.7918) while losing to winner_model_x_method_rates (1.6479) must fail.
    meta, ev = _copy_artifacts(artifacts)
    base_ll = ev["method_model"]["test_joint_six_way"]["baseline_winner_model_x_method_rates_log_loss"]
    ev["method_model"]["test_joint_six_way"]["model_log_loss"] = base_ll
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.model_log_loss", "baseline_winner_model_x_method_rates_log_loss")

    # Missing required winner_model_x_method_rates baseline must NOT fall back to uniform.
    meta, ev = _copy_artifacts(artifacts)
    del ev["method_model"]["test_joint_six_way"]["baseline_winner_model_x_method_rates_log_loss"]
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "baseline_winner_model_x_method_rates_log_loss", "missing")

    # Invalid uniform benchmark must fail when present.
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test_joint_six_way"]["baseline_uniform_log_loss"] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.baseline_uniform_log_loss", "non-finite")


def test_round_of_finish_must_strictly_outperform_naive_baseline(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    naive_ll = ev["method_model"]["round_of_finish"]["test"]["naive_log_loss"]
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = naive_ll
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.test.model_log_loss", "naive_log_loss")


# ---------------------------------------------------------------------------
# Round distributions (round_split.json and split_evaluated)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_split, expected_substr",
    [
        (None, "expected object"),
        ([], "expected object"),
        ({"3": [0.5, 0.3, 0.2]}, "missing required round distribution"),
        ({"5": [0.2] * 5}, "missing required round distribution"),
        ({"3": [0.5, 0.5], "5": [0.2] * 5}, "expected 3 entries"),
        ({"3": [0.5, 0.3, 0.2], "5": [0.25] * 4}, "expected 5 entries"),
        ({"3": "0.5,0.3,0.2", "5": [0.2] * 5}, "expected list"),
        ({"3": [-0.1, 0.6, 0.5], "5": [0.2] * 5}, "finite number in [0, 1]"),
        ({"3": [1.1, 0.0, 0.0], "5": [0.2] * 5}, "finite number in [0, 1]"),
        ({"3": [float("nan"), 0.5, 0.5], "5": [0.2] * 5}, "non-finite"),
        ({"3": [float("inf"), 0.0, 0.0], "5": [0.2] * 5}, "non-finite"),
        ({"3": [float("-inf"), 0.5, 0.5], "5": [0.2] * 5}, "non-finite"),
        ({"3": [True, 0.0, 0.0], "5": [0.2] * 5}, "finite number in [0, 1]"),
        ({"3": ["0.5", 0.3, 0.2], "5": [0.2] * 5}, "finite number in [0, 1]"),
        ({"3": [0.5, 0.3, 0.21], "5": [0.2] * 5}, "probabilities sum to"),
        ({"3": [0.5, 0.3, 0.2], "5": [0.2, 0.2, 0.2, 0.2, 0.199]}, "probabilities sum to"),
    ],
)
def test_invalid_round_split_rejected_without_mutating_input(bad_split, expected_substr):
    snapshot = copy.deepcopy(bad_split)
    fails = validate_round_split(bad_split)
    _assert_has_failure(fails, expected_substr)
    if isinstance(bad_split, dict) and isinstance(bad_split.get("3"), list) and not any(
        isinstance(x, float) and x != x for x in bad_split["3"]
    ):
        assert bad_split == snapshot


def test_round_split_sum_tolerance_boundary(tmp_path):
    release_dir = _copy_release_dir(tmp_path)
    split_path = release_dir / "round_split.json"

    # Within floating-point tolerance passes.
    valid_boundary = {"3": [0.5, 0.3, 0.2 + ROUND_SPLIT_SUM_TOLERANCE / 2], "5": [0.2] * 5}
    split_path.write_text(json.dumps(valid_boundary))
    assert check_release(release_dir) == []

    # Beyond tolerance fails (and file is not modified).
    invalid_boundary = {"3": [0.5, 0.3, 0.2 + ROUND_SPLIT_SUM_TOLERANCE * 2], "5": [0.2] * 5}
    split_path.write_text(json.dumps(invalid_boundary))
    fails = check_release(release_dir)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_split.json['3']", "probabilities sum to")
    assert json.loads(split_path.read_text()) == invalid_boundary


def test_invalid_evaluated_round_split_and_method_shares_fail(artifacts):
    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["round_of_finish"]["split_evaluated"]["5"] = [0.2, 0.2, 0.2, 0.2, 0.5]
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.split_evaluated['5']", "probabilities sum to")

    meta, ev = _copy_artifacts(artifacts)
    ev["method_model"]["test_mean_predicted"]["DEC"] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test_mean_predicted['DEC']", "non-finite")


def test_release_gate_does_not_unpickle_joblib_artifacts(tmp_path):
    release_dir = _copy_release_dir(tmp_path)
    # Replace serialized binaries with arbitrary non-pickle bytes; gate must not call joblib.load().
    for joblib_name in (
        "model.joblib",
        "evaluated_model.joblib",
        "method_model.joblib",
        "evaluated_method_model.joblib",
    ):
        (release_dir / joblib_name).write_bytes(b"not-a-valid-pickle-stream")
    assert check_release(release_dir) == []


# ---------------------------------------------------------------------------
# Artifact presence/integrity and metadata-vs-evaluation consistency
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("artifact_name", REQUIRED_RELEASE_ARTIFACTS)
def test_missing_required_release_artifact_fails(tmp_path, artifact_name):
    release_dir = _copy_release_dir(tmp_path)
    (release_dir / artifact_name).unlink()
    fails = check_release(release_dir)
    _assert_has_failure(fails, f"artifact {artifact_name}", "missing")


@pytest.mark.parametrize("artifact_name", REQUIRED_RELEASE_ARTIFACTS)
def test_empty_required_release_artifact_fails(tmp_path, artifact_name):
    release_dir = _copy_release_dir(tmp_path)
    (release_dir / artifact_name).write_bytes(b"")
    fails = check_release(release_dir)
    _assert_has_failure(fails, f"artifact {artifact_name}", "empty")


@pytest.mark.parametrize("json_name", ["model_metadata.json", "evaluation.json", "round_split.json"])
def test_malformed_json_and_non_object_json_artifacts_fail_cleanly(tmp_path, json_name):
    release_dir = _copy_release_dir(tmp_path, "malformed")
    (release_dir / json_name).write_text("{not valid json")
    _assert_has_failure(check_release(release_dir), json_name, "malformed json")

    release_dir_list = _copy_release_dir(tmp_path, "non_object")
    (release_dir_list / json_name).write_text("[]")
    _assert_has_failure(check_release(release_dir_list), json_name, "expected json object")

    release_dir_binary = _copy_release_dir(tmp_path, "invalid_utf8")
    (release_dir_binary / json_name).write_bytes(b"\xff\xfe\x00\x01")
    _assert_has_failure(check_release(release_dir_binary), json_name, "could not read")


def test_metadata_and_evaluation_inconsistencies_fail(artifacts):
    # Selected model mismatch.
    meta, ev = _copy_artifacts(artifacts)
    meta["model_type"] = "xgboost"
    _assert_has_failure(check(meta, ev), "meta.model_type", "does not match evaluation.selected_model")

    meta, ev = _copy_artifacts(artifacts)
    meta["test_metrics"]["model"] = "xgboost"
    _assert_has_failure(check(meta, ev), "meta.test_metrics.model", "does not match evaluation.selected_model")

    # Calibration method mismatch.
    meta, ev = _copy_artifacts(artifacts)
    meta["calibration_method"] = "sigmoid"
    fails = check(meta, ev)
    _assert_has_failure(fails, "meta.calibration_method", "does not match")
    _assert_has_failure(fails, "meta.production_fit.calibration", "does not match")

    # Sample size mismatch between metadata and evaluation.
    meta, ev = _copy_artifacts(artifacts)
    meta["test_metrics"]["n"] = meta["test_metrics"]["n"] - 1
    _assert_has_failure(check(meta, ev), "meta.test_metrics.n", "does not match")

    # Period mismatch between metadata and evaluation.
    meta, ev = _copy_artifacts(artifacts)
    meta["periods"]["test"]["start"] = "2024-01-14"
    _assert_has_failure(check(meta, ev), "meta.periods.test.start", "does not match evaluation.periods.test.start")


@pytest.mark.parametrize("metric", ["accuracy", "log_loss", "brier", "roc_auc"])
def test_metadata_test_metric_rounding_tolerance_boundary(artifacts, metric):
    meta, ev = _copy_artifacts(artifacts)
    eval_val = _selected_test_row(ev)[metric]

    # Within documented rounding tolerance passes.
    meta["test_metrics"][metric] = eval_val + METRIC_ROUNDING_TOLERANCE * 0.5
    assert check(meta, ev) == []

    # Exceeding rounding tolerance fails.
    meta["test_metrics"][metric] = eval_val + METRIC_ROUNDING_TOLERANCE * 2.0
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, f"meta.test_metrics.{metric}", "differs from")

    # Non-finite metadata metric fails cleanly.
    meta["test_metrics"][metric] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, f"meta.test_metrics.{metric}", "non-finite")


# ---------------------------------------------------------------------------
# CLI exit codes and diagnostics
# ---------------------------------------------------------------------------
def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.quality_gate", *args],
        cwd=MODELS_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_succeeds_on_committed_release_and_self_comparison():
    res = _run_cli()
    assert res.returncode == 0
    assert "[quality_gate] pass" in res.stdout

    res_prev = _run_cli("--previous-dir", str(MODELS_DIR))
    assert res_prev.returncode == 0
    assert "[quality_gate] pass" in res_prev.stdout


def test_cli_fails_with_actionable_diagnostics_on_invalid_release(tmp_path):
    # Valid temporary copy passes.
    cand_dir = _copy_release_dir(tmp_path, "cand")
    prev_dir = _copy_release_dir(tmp_path, "prev")
    assert _run_cli("--models-dir", str(cand_dir), "--previous-dir", str(prev_dir)).returncode == 0

    # Missing required artifact exits nonzero with clear diagnostic and no traceback.
    (cand_dir / "method_model.joblib").unlink()
    res_missing = _run_cli("--models-dir", str(cand_dir))
    assert res_missing.returncode != 0
    assert "[quality_gate] FAIL:" in res_missing.stdout
    assert "method_model.joblib" in res_missing.stdout
    assert "Traceback" not in res_missing.stderr

    # Malformed JSON exits nonzero with clear diagnostic and no traceback.
    shutil.copy2(MODELS_DIR / "method_model.joblib", cand_dir / "method_model.joblib")
    (cand_dir / "evaluation.json").write_text("{corrupt")
    res_json = _run_cli("--models-dir", str(cand_dir))
    assert res_json.returncode != 0
    assert "[quality_gate] FAIL:" in res_json.stdout
    assert "malformed JSON" in res_json.stdout
    assert "Traceback" not in res_json.stderr

    # Invalid round_split.json exits nonzero with clear diagnostic.
    shutil.copy2(MODELS_DIR / "evaluation.json", cand_dir / "evaluation.json")
    (cand_dir / "round_split.json").write_text(json.dumps({"3": [0.5, 0.5, 0.5], "5": [0.2] * 5}))
    res_split = _run_cli("--models-dir", str(cand_dir))
    assert res_split.returncode != 0
    assert "[quality_gate] FAIL:" in res_split.stdout
    assert "round_split.json['3']" in res_split.stdout
    assert "Traceback" not in res_split.stderr

    # Regressed previous-release comparison exits nonzero cleanly.
    shutil.copy2(MODELS_DIR / "round_split.json", cand_dir / "round_split.json")
    cand_meta = json.loads((cand_dir / "model_metadata.json").read_text())
    cand_ev = json.loads((cand_dir / "evaluation.json").read_text())
    earlier = "2026-12-01"
    cand_meta["data_source"]["latest_fight_date"] = earlier
    cand_meta["production_fit"]["end"] = earlier
    cand_meta["periods"]["test"]["end"] = earlier
    cand_ev["periods"]["test"]["end"] = earlier
    cand_ev["method_model"]["production_fit"]["end"] = earlier
    (cand_dir / "model_metadata.json").write_text(json.dumps(cand_meta))
    (cand_dir / "evaluation.json").write_text(json.dumps(cand_ev))
    res_regressed = _run_cli("--models-dir", str(cand_dir), "--previous-dir", str(prev_dir))
    assert res_regressed.returncode != 0
    assert "[quality_gate] FAIL:" in res_regressed.stdout
    assert "latest_fight_date" in res_regressed.stdout
    assert "regressed" in res_regressed.stdout
    assert "Traceback" not in res_regressed.stderr

    # Missing or malformed previous directory exits nonzero cleanly.
    shutil.copy2(MODELS_DIR / "model_metadata.json", cand_dir / "model_metadata.json")
    shutil.copy2(MODELS_DIR / "evaluation.json", cand_dir / "evaluation.json")
    res_bad_prev = _run_cli("--models-dir", str(cand_dir), "--previous-dir", str(tmp_path / "does_not_exist"))
    assert res_bad_prev.returncode != 0
    assert "[quality_gate] FAIL:" in res_bad_prev.stdout
    assert "previous_dir" in res_bad_prev.stdout
    assert "Traceback" not in res_bad_prev.stderr

    (prev_dir / "model_metadata.json").write_text("{corrupt")
    res_corrupt_prev = _run_cli("--models-dir", str(cand_dir), "--previous-dir", str(prev_dir))
    assert res_corrupt_prev.returncode != 0
    assert "[quality_gate] FAIL:" in res_corrupt_prev.stdout
    assert "previous_dir/model_metadata.json" in res_corrupt_prev.stdout
    assert "malformed JSON" in res_corrupt_prev.stdout
    assert "Traceback" not in res_corrupt_prev.stderr
