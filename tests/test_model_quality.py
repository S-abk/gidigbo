"""Model-regression gates on trained artifacts and deterministic release policies."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import date, timedelta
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

VALID_COMMIT = "32a944381ee622963a979cc40fa6a9c12d401f4e"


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


def make_synthetic_release(
    *,
    selected_model: str = "logistic_regression",
    calibration_method: str = "none",
    n_fights: int = 9200,
    n_binary: int = 9000,
    train_n: int = 6000,
    val_n: int = 1000,
    test_n: int = 1600,
    method_train_n: int = 5000,
    method_val_n: int = 990,
    method_test_n: int = 1580,
    round_val_n: int = 980,
    round_test_n: int = 1560,
    latest_date: str = "2026-06-15",
    test_log_loss: float = 0.6200,
    baseline_win_pct_ll: float = 0.6700,
    baseline_exp_ll: float = 0.6720,
    val_log_loss: float = 0.6450,
    method_model_ll: float = 0.9200,
    method_overall_ll: float = 1.0200,
    method_wc_ll: float = 1.0000,
    joint_model_ll: float = 1.5500,
    joint_base_ll: float = 1.6500,
    joint_uniform_ll: float = 1.7918,
    round_test_model_ll: float = 1.1800,
    round_test_naive_ll: float = 1.2200,
    refit_on_all_data: bool = True,
    mean_abs_diff: float = 0.018,
    same_favourite_rate: float = 0.95,
    commit: str | None = VALID_COMMIT,
) -> tuple[dict, dict, dict]:
    """Build an internally coherent synthetic release matching src.train output."""
    periods = {
        "train": {"start": "2001-02-23", "end": "2021-12-18", "n_fights": train_n},
        "validation": {"start": "2022-01-15", "end": "2023-12-16", "n_fights": val_n},
        "test": {"start": "2024-01-13", "end": latest_date, "n_fights": test_n},
        "min_train_date": "2001-01-01",
    }

    alt_cal = "sigmoid" if calibration_method == "none" else "none"
    validation = {}
    for family, offset in (("logistic_regression", 0.0), ("random_forest", 0.010), ("xgboost", 0.004)):
        fam_val_ll = val_log_loss if family == selected_model else min(0.675, val_log_loss + offset + 0.005)
        fam_cal = calibration_method if family == selected_model else "sigmoid"
        fam_alt = "none" if fam_cal == "sigmoid" else "sigmoid"
        validation[family] = {
            "walk_forward_cv_log_loss": fam_val_ll + 0.005,
            "calibration_method": fam_cal,
            "calibration_crossfit_log_loss": {
                fam_cal: fam_val_ll,
                fam_alt: fam_val_ll + 0.001,
            },
            "validation_log_loss_crossfit": fam_val_ll,
        }
    validation[selected_model]["calibration_crossfit_log_loss"] = {
        calibration_method: val_log_loss,
        alt_cal: val_log_loss + 0.001,
    }

    sel_metrics = {
        "model": selected_model,
        "n": test_n,
        "accuracy": 0.6510,
        "log_loss": test_log_loss,
        "brier": 0.2200,
        "roc_auc": 0.7010,
    }
    test_results = [
        {
            "model": "baseline_always_50",
            "accuracy": 0.5000,
            "log_loss": 0.6931,
            "brier": 0.2500,
            "roc_auc": 0.5000,
            "n": test_n,
        },
        {
            "model": "baseline_win_pct_diff",
            "accuracy": 0.6030,
            "log_loss": baseline_win_pct_ll,
            "brier": 0.2385,
            "roc_auc": 0.6340,
            "n": test_n,
        },
        {
            "model": "baseline_experience_record",
            "accuracy": 0.6020,
            "log_loss": baseline_exp_ll,
            "brier": 0.2393,
            "roc_auc": 0.6295,
            "n": test_n,
        },
    ]
    for family, offset in (("logistic_regression", 0.0), ("random_forest", 0.010), ("xgboost", 0.003)):
        if family == selected_model:
            row = {k: sel_metrics[k] for k in ("model", "accuracy", "log_loss", "brier", "roc_auc", "n")}
        else:
            row = {
                "model": family,
                "accuracy": 0.6300,
                "log_loss": round(test_log_loss + offset + 0.004, 4),
                "brier": 0.2240,
                "roc_auc": 0.6850,
                "n": test_n,
            }
        test_results.append(row)

    if refit_on_all_data:
        production_fit = {
            "start": periods["train"]["start"],
            "end": latest_date,
            "n_fights": train_n + val_n + test_n,
            "calibration": calibration_method,
            "refit_on_all_data": True,
            "agreement_with_evaluated_on_test": {
                "mean_abs_diff": mean_abs_diff,
                "same_favourite_rate": same_favourite_rate,
            },
        }
        method_production_fit = {
            "start": "2010-01-02",
            "end": latest_date,
            "n_fights": method_train_n + method_val_n + method_test_n,
            "C": 0.001,
        }
    else:
        production_fit = {
            "start": periods["train"]["start"],
            "end": periods["validation"]["end"],
            "n_fights": train_n,
            "calibration": calibration_method,
            "refit_on_all_data": False,
            "agreement_with_evaluated_on_test": {
                "mean_abs_diff": 0.0,
                "same_favourite_rate": 1.0,
            },
        }
        method_production_fit = None

    split_data = {
        "3": [0.52, 0.32, 0.16],
        "5": [0.36, 0.27, 0.17, 0.11, 0.09],
    }

    meta = {
        "trained_at_utc": "2026-06-16T09:00:00+00:00",
        "model_type": selected_model,
        "estimator_class": "Pipeline",
        "calibration_method": calibration_method,
        "periods": copy.deepcopy(periods),
        "n_training_examples": train_n,
        "n_training_rows_mirrored": 2 * train_n,
        "random_seed": 42,
        "data_source": {
            "repo": "https://github.com/Greco1899/scrape_ufc_stats",
            "commit": commit,
            "latest_fight_date": latest_date,
            "n_fights": n_fights,
            "n_binary_outcome_fights": n_binary,
        },
        "test_metrics": copy.deepcopy(sel_metrics),
        "production_fit": production_fit,
    }

    evaluation = {
        "selected_model": selected_model,
        "validation": validation,
        "test_results": test_results,
        "periods": copy.deepcopy(periods),
        "method_model": {
            "classes": ["KO/TKO", "SUB", "DEC"],
            "C": 0.001,
            "min_train_date": "2010-01-01",
            "n_train": method_train_n,
            "n_validation": method_val_n,
            "n_test": method_test_n,
            "holdout_log_loss_by_C": {"0.001": 0.952, "0.01": 0.958},
            "validation_log_loss": 0.985,
            "test": {
                "model": {"n": method_test_n, "log_loss": method_model_ll, "accuracy": 0.55},
                "baseline_overall_rates": {"n": method_test_n, "log_loss": method_overall_ll, "accuracy": 0.49},
                "baseline_weight_class_rates": {"n": method_test_n, "log_loss": method_wc_ll, "accuracy": 0.51},
            },
            "test_mean_predicted": {"KO/TKO": 0.34, "SUB": 0.17, "DEC": 0.49},
            "test_actual_share": {"KO/TKO": 0.34, "SUB": 0.17, "DEC": 0.49},
            "test_joint_six_way": {
                "n": method_test_n,
                "model_log_loss": joint_model_ll,
                "baseline_uniform_log_loss": joint_uniform_ll,
                "baseline_winner_model_x_method_rates_log_loss": joint_base_ll,
            },
            "round_of_finish": {
                "validation": {
                    "n": round_val_n,
                    "model_log_loss": 1.200,
                    "naive_log_loss": 1.240,
                },
                "test": {
                    "n": round_test_n,
                    "model_log_loss": round_test_model_ll,
                    "naive_log_loss": round_test_naive_ll,
                },
                "split_evaluated": copy.deepcopy(split_data),
            },
            "production_fit": method_production_fit,
        },
    }
    return meta, evaluation, split_data


def _write_release_dir(
    tmp_path: Path,
    name: str = "models",
    release: tuple[dict, dict, dict] | None = None,
) -> Path:
    meta, ev, split_data = release if release is not None else make_synthetic_release()
    dest = tmp_path / name
    dest.mkdir(parents=True, exist_ok=True)
    for joblib_name in (
        "model.joblib",
        "evaluated_model.joblib",
        "method_model.joblib",
        "evaluated_method_model.joblib",
    ):
        (dest / joblib_name).write_bytes(b"placeholder-model-artifact")
    (dest / "model_metadata.json").write_text(json.dumps(meta))
    (dest / "evaluation.json").write_text(json.dumps(ev))
    (dest / "round_split.json").write_text(json.dumps(split_data))
    return dest


def _selected_test_row(ev: dict) -> dict:
    sel = ev["selected_model"]
    return next(r for r in ev["test_results"] if r["model"] == sel)


def _set_selected_test_log_loss(meta: dict, ev: dict, value: float) -> None:
    _selected_test_row(ev)["log_loss"] = value
    meta["test_metrics"]["log_loss"] = value


def _assert_has_failure(fails: list[str], *substrings: str) -> None:
    assert any(
        all(s.lower() in f.lower() for s in substrings) for f in fails
    ), f"Expected a failure containing {substrings!r}, got: {fails}"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.quality_gate", *args],
        cwd=MODELS_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Real committed-artifact integration tests
# ---------------------------------------------------------------------------
def test_current_model_passes_quality_gate(artifacts):
    meta, ev = artifacts
    assert check(meta, ev) == []


def test_current_release_and_self_comparison_pass(artifacts, round_split_data):
    meta, ev = artifacts
    assert check(meta, ev, prev_meta=meta, prev_eval=ev, round_split=round_split_data) == []
    assert check_release(MODELS_DIR) == []
    assert check_release(MODELS_DIR, previous_dir=MODELS_DIR) == []


def test_cli_succeeds_on_committed_release_and_self_comparison():
    res = _run_cli()
    assert res.returncode == 0
    assert "[quality_gate] pass" in res.stdout

    res_prev = _run_cli("--previous-dir", str(MODELS_DIR))
    assert res_prev.returncode == 0
    assert "[quality_gate] pass" in res_prev.stdout


# ---------------------------------------------------------------------------
# Passing controls & future weekly refresh simulations (M2-R3, M2-R5)
# ---------------------------------------------------------------------------
def test_gate_catches_regressions():
    prev_meta, prev_ev, _ = make_synthetic_release(
        n_fights=9200,
        n_binary=9000,
        test_log_loss=0.6300,
        baseline_win_pct_ll=0.6700,
        baseline_exp_ll=0.6720,
        refit_on_all_data=True,
        mean_abs_diff=0.018,
        same_favourite_rate=0.95,
    )
    assert check(prev_meta, prev_ev) == []

    worse_meta, worse_ev = copy.deepcopy(prev_meta), copy.deepcopy(prev_ev)
    worse_meta["data_source"]["n_fights"] = 100  # truncated (< MIN_FIGHTS) and shrank (< 9200)
    _set_selected_test_log_loss(worse_meta, worse_ev, 0.6900)  # fails baseline margin and rises > 0.020 vs 0.6300
    worse_meta["production_fit"]["agreement_with_evaluated_on_test"] = {
        "mean_abs_diff": 0.2,
        "same_favourite_rate": 0.6,
    }

    fails = check(worse_meta, worse_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "baseline", "does not beat")
    _assert_has_failure(fails, "meta.data_source.n_fights", "truncated")
    _assert_has_failure(fails, "meta.data_source.n_fights", "shrank")
    _assert_has_failure(fails, "test log loss rose", "0.6300", "0.6900")
    _assert_has_failure(fails, "mean_abs_diff", "differs from the evaluated")
    _assert_has_failure(fails, "same_favourite_rate", "same favourite")


def test_legitimate_optional_diagnostics_and_null_commit_pass():
    meta, ev, split = make_synthetic_release(commit=None)
    ev.pop("test_diagnostics", None)
    ev.pop("importance", None)
    ev["method_model"]["test_joint_six_way"].pop("baseline_uniform_log_loss", None)
    assert check(meta, ev, round_split=split) == []


def test_distinct_task_sample_sizes_are_allowed():
    meta, ev, split = make_synthetic_release(
        n_fights=10000,
        n_binary=9800,
        train_n=6000,
        val_n=1000,
        test_n=1800,
        method_train_n=5000,
        method_val_n=990,
        method_test_n=1750,
        round_val_n=975,
        round_test_n=1700,
    )
    assert check(meta, ev, round_split=split) == []


def test_valid_non_refit_release_configurations_pass():
    # Exact src.train output when PRODUCTION_REFIT=False (agreement = {0.0, 1.0}, method_fit = None).
    meta, ev, split = make_synthetic_release(refit_on_all_data=False)
    assert check(meta, ev, round_split=split) == []
    assert check(meta, ev, prev_meta=meta, prev_eval=ev, round_split=split) == []

    # Non-refit release omitting optional agreement_with_evaluated_on_test also passes.
    meta_no_agree = copy.deepcopy(meta)
    del meta_no_agree["production_fit"]["agreement_with_evaluated_on_test"]
    assert check(meta_no_agree, ev, round_split=split) == []
    assert check(meta_no_agree, ev, prev_meta=meta_no_agree, prev_eval=ev, round_split=split) == []


def test_future_refresh_larger_growing_test_dataset_passes():
    prev_meta, prev_ev, _ = make_synthetic_release(
        n_fights=9200,
        n_binary=9000,
        test_n=1600,
        method_test_n=1580,
        round_test_n=1560,
        latest_date="2026-06-15",
    )
    # Simulated 2028 refresh where test split has grown to 2,500 fights (far beyond 1,991).
    cand_meta, cand_ev, cand_split = make_synthetic_release(
        n_fights=10500,
        n_binary=10250,
        train_n=6000,
        val_n=1000,
        test_n=2500,
        method_train_n=5000,
        method_val_n=990,
        method_test_n=2460,
        round_val_n=980,
        round_test_n=2420,
        latest_date="2028-09-20",
    )
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev, round_split=cand_split) == []


def test_future_refresh_different_selected_model_family_and_cross_family_comparison_pass():
    lr_meta, lr_ev, lr_split = make_synthetic_release(
        selected_model="logistic_regression",
        calibration_method="none",
        test_log_loss=0.6300,
        latest_date="2026-06-15",
    )
    xgb_meta, xgb_ev, xgb_split = make_synthetic_release(
        selected_model="xgboost",
        calibration_method="sigmoid",
        test_log_loss=0.6250,
        n_fights=9300,
        n_binary=9100,
        test_n=1700,
        method_test_n=1680,
        round_test_n=1660,
        latest_date="2026-09-15",
    )
    assert check(xgb_meta, xgb_ev, prev_meta=lr_meta, prev_eval=lr_ev, round_split=xgb_split) == []
    # Reverse family transition also succeeds when dataset is fresh and log loss stays within threshold.
    lr_next_meta, lr_next_ev, _ = make_synthetic_release(
        selected_model="logistic_regression",
        calibration_method="none",
        test_log_loss=0.6350,
        n_fights=9400,
        n_binary=9200,
        test_n=1800,
        method_test_n=1780,
        round_test_n=1760,
        latest_date="2026-12-15",
    )
    assert check(lr_next_meta, lr_next_ev, prev_meta=xgb_meta, prev_eval=xgb_ev, round_split=lr_split) == []


def test_future_refresh_valid_weaker_model_performance_passes():
    prev_meta, prev_ev, _ = make_synthetic_release(
        test_log_loss=0.6400,
        baseline_win_pct_ll=0.6700,
        val_log_loss=0.6600,
        latest_date="2026-06-15",
    )
    cand_meta, cand_ev, cand_split = make_synthetic_release(
        test_log_loss=0.6450,
        baseline_win_pct_ll=0.6700,
        val_log_loss=0.6650,
        n_fights=9250,
        n_binary=9050,
        test_n=1650,
        method_test_n=1630,
        round_test_n=1610,
        latest_date="2026-07-20",
    )
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev, round_split=cand_split) == []

    # Valid weaker model near the baseline margin (0.6710 <= 0.6850 - 0.0100) also passes.
    weak_meta, weak_ev, weak_split = make_synthetic_release(
        test_log_loss=0.6710,
        baseline_win_pct_ll=0.6850,
        baseline_exp_ll=0.6850,
        val_log_loss=0.6750,
    )
    assert check(weak_meta, weak_ev, round_split=weak_split) == []
    assert check(weak_meta, weak_ev, prev_meta=weak_meta, prev_eval=weak_ev, round_split=weak_split) == []


def test_equal_date_corrected_dataset_with_same_fight_count_passes():
    prev_meta, prev_ev, _ = make_synthetic_release(test_log_loss=0.6250, latest_date="2026-06-15")
    cand_meta, cand_ev, cand_split = make_synthetic_release(test_log_loss=0.6260, latest_date="2026-06-15")
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev, round_split=cand_split) == []


# ---------------------------------------------------------------------------
# Five original confirmed defects (A-E)
# ---------------------------------------------------------------------------
def test_defect_a_rejects_nan_winner_test_log_loss():
    meta, ev, _ = make_synthetic_release()
    _selected_test_row(ev)["log_loss"] = float("nan")
    fails = check(meta, ev)
    _assert_has_failure(fails, "test_results", "log_loss", "non-finite")


def test_defect_b_rejects_degraded_method_model():
    meta, ev, _ = make_synthetic_release(method_overall_ll=1.02, method_wc_ll=1.00)
    ev["method_model"]["test"]["model"]["log_loss"] = 5.0
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_weight_class_rates")


def test_defect_c_rejects_degraded_joint_six_way_model():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test_joint_six_way"]["model_log_loss"] = 5.0
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(
        fails,
        "test_joint_six_way.model_log_loss",
        "baseline_winner_model_x_method_rates_log_loss",
    )


def test_defect_d_rejects_degraded_round_of_finish_model():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = 5.0
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.test.model_log_loss", "naive_log_loss")


def test_defect_e_rejects_regressed_latest_fight_date_with_same_fight_count():
    prev_meta, prev_ev, _ = make_synthetic_release(latest_date="2026-06-15")
    cand_meta, cand_ev, _ = make_synthetic_release(latest_date="2026-06-15")
    earlier_date = "2026-06-01"
    cand_meta["data_source"]["latest_fight_date"] = earlier_date
    cand_meta["production_fit"]["end"] = earlier_date
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "meta.data_source.latest_fight_date", "regressed", earlier_date, "2026-06-15")


def test_defect_e_isolated_consistent_earlier_release_rejected_only_by_freshness():
    prev_meta, prev_ev, _ = make_synthetic_release(latest_date="2026-06-15")
    cand_meta, cand_ev, _ = make_synthetic_release(latest_date="2026-06-01")
    assert check(cand_meta, cand_ev) == []
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.data_source.latest_fight_date", "regressed", "2026-06-01", "2026-06-15")


# ---------------------------------------------------------------------------
# Independent review finding M2-R1: previous-release comparison integrity
# ---------------------------------------------------------------------------
def test_m2_r1_valid_previous_release_rejects_degraded_candidate():
    prev_meta, prev_ev, _ = make_synthetic_release(test_log_loss=0.6314, baseline_win_pct_ll=0.6700)
    cand_meta, cand_ev, _ = make_synthetic_release(test_log_loss=0.6550, baseline_win_pct_ll=0.6700)
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test log loss rose", "0.6314", "0.6550")


@pytest.mark.parametrize("baseline_sel", ["baseline_always_50", "baseline_win_pct_diff"])
def test_m2_r1_rejects_corrupted_previous_baseline_selection(baseline_sel):
    prev_meta, prev_ev, _ = make_synthetic_release(test_log_loss=0.6314, baseline_win_pct_ll=0.6700)
    cand_meta, cand_ev, _ = make_synthetic_release(test_log_loss=0.6550, baseline_win_pct_ll=0.6700)
    prev_ev["selected_model"] = baseline_sel
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "prev_eval.selected_model", "baseline")


def test_m2_r1_rejects_previous_selected_model_metadata_mismatch():
    prev_meta, prev_ev, _ = make_synthetic_release(
        selected_model="logistic_regression", test_log_loss=0.6314, baseline_win_pct_ll=0.6700
    )
    cand_meta, cand_ev, _ = make_synthetic_release(
        selected_model="logistic_regression", test_log_loss=0.6550, baseline_win_pct_ll=0.6700
    )
    prev_ev["selected_model"] = "random_forest"
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "prev_meta.model_type", "does not match prev_eval.selected_model")
    _assert_has_failure(fails, "prev_meta.test_metrics.model", "does not match prev_eval.selected_model")


def test_m2_r1_rejects_previous_log_loss_metadata_evaluation_mismatch():
    prev_meta, prev_ev, _ = make_synthetic_release(test_log_loss=0.6314, baseline_win_pct_ll=0.6700)
    cand_meta, cand_ev, _ = make_synthetic_release(test_log_loss=0.6550, baseline_win_pct_ll=0.6700)
    _selected_test_row(prev_ev)["log_loss"] = 0.7000
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "prev_meta.test_metrics.log_loss", "differs from")


def test_m2_r1_rejects_previous_sample_size_mismatch_and_missing_fields():
    cand_meta, cand_ev, _ = make_synthetic_release()

    # Sample size mismatch between previous metadata and previous evaluation.
    prev_meta, prev_ev, _ = make_synthetic_release()
    prev_meta["test_metrics"]["n"] -= 1
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "prev_meta.test_metrics.n", "does not match")

    # Missing n in previous evaluation test_results row.
    prev_meta, prev_ev, _ = make_synthetic_release()
    del _selected_test_row(prev_ev)["n"]
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, f"prev_eval.test_results[{prev_ev['selected_model']}].n", "missing")

    # Missing previous model_type / test_metrics.
    prev_meta, prev_ev, _ = make_synthetic_release()
    del prev_meta["model_type"]
    del prev_meta["test_metrics"]
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "prev_meta.model_type", "missing")
    _assert_has_failure(fails, "prev_meta.test_metrics", "missing")

    # Baseline disguised as prev_meta.model_type and prev_meta.test_metrics.model.
    prev_meta, prev_ev, _ = make_synthetic_release()
    prev_meta["model_type"] = "baseline_always_50"
    prev_meta["test_metrics"]["model"] = "baseline_always_50"
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails, "prev_meta.model_type", "baseline")
    _assert_has_failure(fails, "prev_meta.test_metrics.model", "baseline")


def test_m2_r1_legacy_previous_release_without_new_candidate_sections_passes():
    cand_meta, cand_ev, _ = make_synthetic_release(test_log_loss=0.6250)
    prev_meta = {
        "model_type": "logistic_regression",
        "data_source": {"n_fights": 9100, "latest_fight_date": "2026-05-01"},
        "test_metrics": {"model": "logistic_regression", "n": 1500, "log_loss": 0.6300},
    }
    prev_eval = {
        "selected_model": "logistic_regression",
        "test_results": [{"model": "logistic_regression", "log_loss": 0.6300, "n": 1500}],
    }
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_eval) == []


# ---------------------------------------------------------------------------
# Independent review finding M2-R2: production fit & training count consistency
# ---------------------------------------------------------------------------
def test_m2_r2_rejects_inconsistent_winner_production_fit_and_training_counts():
    meta, ev, _ = make_synthetic_release()
    meta["production_fit"]["n_fights"] = 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.production_fit.n_fights", "train + validation + test")

    meta, ev, _ = make_synthetic_release()
    meta["production_fit"]["start"] = "2005-01-01"
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.production_fit.start", "meta.periods.train.start")

    meta, ev, _ = make_synthetic_release()
    meta["n_training_examples"] = meta["periods"]["train"]["n_fights"] - 10
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.n_training_examples", "meta.periods.train.n_fights")

    meta, ev, _ = make_synthetic_release()
    meta["n_training_rows_mirrored"] = meta["n_training_examples"]
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.n_training_rows_mirrored", "2 * training examples")


def test_m2_r2_rejects_inconsistent_method_production_fit_and_split_counts():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["production_fit"]["n_fights"] = 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "evaluation.method_model.production_fit.n_fights", "n_train + n_validation + n_test")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["n_train"] = 1_000_000
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.method_model.n_train", "winner training split count")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["n_validation"] = meta["periods"]["validation"]["n_fights"] + 1
    ev["method_model"]["production_fit"]["n_fights"] = (
        ev["method_model"]["n_train"] + ev["method_model"]["n_validation"] + ev["method_model"]["n_test"]
    )
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "evaluation.method_model.n_validation", "winner validation split count")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["production_fit"]["start"] = "2009-12-31"
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "evaluation.method_model.production_fit.start", "min_train_date")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["production_fit"]["end"] = "2023-12-16"
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "evaluation.method_model.production_fit.end", "test period start")


def test_m2_r2_rejects_contradictory_non_refit_configurations():
    # Combined reviewer mutation: refit_on_all_data=False with full-refit metadata and bad agreement.
    meta, ev, _ = make_synthetic_release(refit_on_all_data=True)
    meta["production_fit"]["refit_on_all_data"] = False
    meta["production_fit"]["agreement_with_evaluated_on_test"]["same_favourite_rate"] = 0.10
    fails = check(meta, ev)
    _assert_has_failure(fails, "meta.production_fit.n_fights", "non-refit")
    _assert_has_failure(fails, "meta.production_fit.end", "validation.end")
    _assert_has_failure(fails, "evaluation.method_model.production_fit", "expected null")
    _assert_has_failure(fails, "same_favourite_rate", "non-refit")

    # Isolated bad agreement on an otherwise valid non-refit release.
    meta, ev, _ = make_synthetic_release(refit_on_all_data=False)
    meta["production_fit"]["agreement_with_evaluated_on_test"]["same_favourite_rate"] = 0.10
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "same_favourite_rate", "non-refit")

    # Isolated nonzero mean_abs_diff (stale refit value) on a non-refit release.
    meta, ev, _ = make_synthetic_release(refit_on_all_data=False)
    meta["production_fit"]["agreement_with_evaluated_on_test"]["mean_abs_diff"] = 0.019
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "mean_abs_diff", "non-refit")

    # Isolated non-null method_model.production_fit on a non-refit release.
    meta, ev, _ = make_synthetic_release(refit_on_all_data=False)
    ev["method_model"]["production_fit"] = {
        "start": "2010-01-02",
        "end": meta["data_source"]["latest_fight_date"],
        "n_fights": 7570,
        "C": 0.001,
    }
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "evaluation.method_model.production_fit", "expected null")


# ---------------------------------------------------------------------------
# Independent review finding M2-R4: extreme numeric inputs (no OverflowError)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "extreme_val",
    [10**400, -(10**400), 10**5000, -(10**5000)],
    ids=["pos_1e400", "neg_1e400", "pos_1e5000", "neg_1e5000"],
)
def test_m2_r4_rejects_extreme_integer_metrics_without_overflow_error(extreme_val):
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test"]["model"]["log_loss"] = extreme_val
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test.model.log_loss", "overflow")

    meta, ev, _ = make_synthetic_release()
    _selected_test_row(ev)["log_loss"] = extreme_val
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{ev['selected_model']}].log_loss", "overflow")

    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    ev["validation"][sel]["validation_log_loss_crossfit"] = extreme_val
    _assert_has_failure(check(meta, ev), f"evaluation.validation[{sel}].validation_log_loss_crossfit", "overflow")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = extreme_val
    _assert_has_failure(check(meta, ev), "evaluation.method_model.round_of_finish.test.model_log_loss", "overflow")

    fails_split = validate_round_split({"3": [extreme_val, 0.3, 0.2], "5": [0.2] * 5})
    _assert_has_failure(fails_split, "round_split.json['3'][0]", "overflow")


def test_m2_r4_rejects_extreme_negative_int_sample_size_without_digit_limit_error():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["n"] = -(10**5000)
    fails = check(meta, ev)
    _assert_has_failure(fails, "evaluation.method_model.round_of_finish.test.n", "integer >= 1")


@pytest.mark.parametrize("extreme_val", [10**400, -(10**400)], ids=["pos_1e400", "neg_1e400"])
def test_m2_r4_cli_rejects_extreme_integer_without_traceback(tmp_path, extreme_val):
    cand_dir = _write_release_dir(tmp_path, "extreme")
    ev = json.loads((cand_dir / "evaluation.json").read_text())
    ev["method_model"]["test"]["model"]["log_loss"] = extreme_val
    (cand_dir / "evaluation.json").write_text(json.dumps(ev))
    res = _run_cli("--models-dir", str(cand_dir))
    assert res.returncode != 0
    assert "[quality_gate] FAIL:" in res.stdout
    assert "evaluation.method_model.test.model.log_loss" in res.stdout
    assert "overflow" in res.stdout.lower()
    assert "Traceback" not in res.stderr
    assert "OverflowError" not in res.stderr


# ---------------------------------------------------------------------------
# Independent review finding M2-R6: oversized JSON literals & int diagnostics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("json_name", ["model_metadata.json", "evaluation.json", "round_split.json"])
def test_m2_r6_rejects_5001_digit_json_literal_cleanly(tmp_path, json_name):
    valid_dir = _write_release_dir(tmp_path, "valid")
    assert check_release(valid_dir) == []

    oversized_dir = _write_release_dir(tmp_path, f"oversized_{json_name.replace('.', '_')}")
    oversized_text = '{"oversized": ' + ("9" * 5001) + "}"
    (oversized_dir / json_name).write_text(oversized_text, encoding="utf-8")

    fails = check_release(oversized_dir)
    _assert_has_failure(fails, json_name, "invalid numeric literal", "5001 digits")


def test_m2_r6_rejects_5001_digit_json_literal_in_previous_dir(tmp_path):
    cand_dir = _write_release_dir(tmp_path, "cand")
    prev_dir = _write_release_dir(tmp_path, "prev")
    assert check_release(cand_dir, previous_dir=prev_dir) == []

    (prev_dir / "evaluation.json").write_text('{"oversized": ' + ("9" * 5001) + "}", encoding="utf-8")
    fails = check_release(cand_dir, previous_dir=prev_dir)
    _assert_has_failure(fails, "previous_dir/evaluation.json", "invalid numeric literal", "5001 digits")


def test_m2_r6_rejects_oversized_positive_and_negative_training_counts():
    huge_pos = 10**5000
    huge_neg = -(10**5000)

    # Large positive production training count (refit=True and refit=False).
    for refit in (True, False):
        meta, ev, _ = make_synthetic_release(refit_on_all_data=refit)
        meta["production_fit"]["n_fights"] = huge_pos
        fails = check(meta, ev)
        _assert_has_failure(fails, "meta.production_fit.n_fights", "<+int (")

    # Large negative training counts.
    meta, ev, _ = make_synthetic_release()
    meta["production_fit"]["n_fights"] = huge_neg
    _assert_has_failure(check(meta, ev), "meta.production_fit.n_fights", "<-int (", "integer >= 1")

    meta, ev, _ = make_synthetic_release()
    meta["n_training_examples"] = huge_neg
    _assert_has_failure(check(meta, ev), "meta.n_training_examples", "<-int (", "integer >= 1")

    # Related count-validation diagnostics with huge positive integers.
    count_mutations = [
        (lambda m, e: m["data_source"].__setitem__("n_binary_outcome_fights", huge_pos), "meta.data_source.n_binary_outcome_fights"),
        (lambda m, e: m.__setitem__("n_training_examples", huge_pos), "meta.n_training_examples"),
        (lambda m, e: m.__setitem__("n_training_rows_mirrored", huge_pos), "meta.n_training_rows_mirrored"),
        (lambda m, e: m["periods"]["train"].__setitem__("n_fights", huge_pos), "meta.periods"),
        (lambda m, e: _selected_test_row(e).__setitem__("n", huge_pos), "evaluation.test_results"),
        (lambda m, e: e["method_model"]["production_fit"].__setitem__("n_fights", huge_pos), "evaluation.method_model.production_fit.n_fights"),
        (lambda m, e: e["method_model"].__setitem__("n_train", huge_pos), "evaluation.method_model.n_train"),
        (lambda m, e: e["method_model"]["test_joint_six_way"].__setitem__("n", huge_pos), "evaluation.method_model.test_joint_six_way.n"),
        (lambda m, e: e["method_model"]["round_of_finish"]["test"].__setitem__("n", huge_pos), "evaluation.method_model.round_of_finish.test.n"),
    ]
    for mutate, expected_field in count_mutations:
        meta, ev, _ = make_synthetic_release()
        mutate(meta, ev)
        fails = check(meta, ev)
        _assert_has_failure(fails, expected_field, "<+int (")

    # Previous release oversized fight count comparison.
    prev_meta, prev_ev, _ = make_synthetic_release()
    cand_meta, cand_ev, _ = make_synthetic_release()
    prev_meta["data_source"]["n_fights"] = huge_pos
    fails_prev = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    _assert_has_failure(fails_prev, "meta.data_source.n_fights", "shrank", "<+int (")


def test_m2_r6_cli_rejects_5001_digit_json_without_traceback_and_accepts_valid_release(tmp_path):
    valid_dir = _write_release_dir(tmp_path, "valid")
    res_ok = _run_cli("--models-dir", str(valid_dir))
    assert res_ok.returncode == 0
    assert "[quality_gate] pass" in res_ok.stdout
    assert "Traceback" not in res_ok.stderr

    bad_dir = _write_release_dir(tmp_path, "oversized_cli")
    (bad_dir / "model_metadata.json").write_text(
        '{"production_fit": {"n_fights": ' + ("9" * 5001) + "}}",
        encoding="utf-8",
    )
    res_fail = _run_cli("--models-dir", str(bad_dir))
    assert res_fail.returncode != 0
    assert "[quality_gate] FAIL:" in res_fail.stdout
    assert "model_metadata.json" in res_fail.stdout
    assert "invalid numeric literal" in res_fail.stdout
    assert "Traceback" not in res_fail.stderr
    assert "ValueError" not in res_fail.stderr


# ---------------------------------------------------------------------------
# Source commit format validation (nonblocking review observation)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_commit",
    ["", "not-a-sha", "32a9443", "32A944381EE622963A979CC40FA6A9C12D401F4E", "g" * 40, 12345, True],
)
def test_rejects_invalid_non_null_source_commit(bad_commit):
    meta, ev, _ = make_synthetic_release()
    meta["data_source"]["commit"] = bad_commit
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.data_source.commit", "hex git sha")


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
def test_rejects_invalid_winner_test_log_loss(bad_value):
    meta, ev, _ = make_synthetic_release()
    _selected_test_row(ev)["log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{ev['selected_model']}].log_loss")


@pytest.mark.parametrize("bad_value", INVALID_LOG_LOSS_VALUES)
def test_rejects_invalid_validation_log_loss(bad_value):
    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    ev["validation"][sel]["validation_log_loss_crossfit"] = bad_value
    _assert_has_failure(check(meta, ev), f"evaluation.validation[{sel}].validation_log_loss_crossfit")


@pytest.mark.parametrize("bad_value", INVALID_LOG_LOSS_VALUES)
def test_rejects_invalid_method_joint_and_round_log_loss(bad_value):
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test"]["model"]["log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test.model.log_loss")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test_joint_six_way"]["model_log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test_joint_six_way.model_log_loss")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["model_log_loss"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.round_of_finish.test.model_log_loss")


@pytest.mark.parametrize("metric", ["accuracy", "brier", "roc_auc"])
@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), None, True, False, "0.5", -0.01, 1.01],
)
def test_rejects_invalid_unit_interval_winner_metrics(metric, bad_value):
    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    _selected_test_row(ev)[metric] = bad_value
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{sel}].{metric}")


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), None, True, "0.5", -0.1, 1.1])
def test_rejects_invalid_method_accuracy(bad_value):
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test"]["model"]["accuracy"] = bad_value
    _assert_has_failure(check(meta, ev), "evaluation.method_model.test.model.accuracy")


@pytest.mark.parametrize("field", ["mean_abs_diff", "same_favourite_rate"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), None, True, "0.02", -0.01, 1.01])
def test_rejects_invalid_production_agreement_values(field, bad_value):
    meta, ev, _ = make_synthetic_release()
    meta["production_fit"]["agreement_with_evaluated_on_test"][field] = bad_value
    _assert_has_failure(check(meta, ev), f"meta.production_fit.agreement_with_evaluated_on_test.{field}")


@pytest.mark.parametrize("bad_n", [0, -10, True, False, 1565.5, "1565", None, float("nan"), float("inf")])
def test_rejects_invalid_sample_counts(bad_n):
    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    _selected_test_row(ev)["n"] = bad_n
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{sel}].n")

    meta, ev, _ = make_synthetic_release()
    meta["data_source"]["n_fights"] = bad_n
    _assert_has_failure(check(meta, ev), "meta.data_source.n_fights")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["n"] = bad_n
    _assert_has_failure(check(meta, ev), "evaluation.method_model.round_of_finish.test.n")


# ---------------------------------------------------------------------------
# Missing fields, malformed nested structures, selected model, baselines
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_sel", [None, "", "   ", 123, True, "baseline_win_pct_diff", "unknown_model"])
def test_rejects_missing_or_malformed_selected_model(bad_sel):
    meta, ev, _ = make_synthetic_release()
    ev["selected_model"] = bad_sel
    fails = check(meta, ev)
    assert fails
    if bad_sel == "unknown_model":
        _assert_has_failure(fails, "evaluation.test_results", "missing test result row", "unknown_model")
        _assert_has_failure(fails, "evaluation.validation", "missing validation entry", "unknown_model")
    else:
        _assert_has_failure(fails, "evaluation.selected_model")


def test_rejects_missing_selected_model_key():
    meta, ev, _ = make_synthetic_release()
    del ev["selected_model"]
    _assert_has_failure(check(meta, ev), "evaluation.selected_model", "missing")


@pytest.mark.parametrize("missing_key", ["log_loss", "accuracy", "brier", "roc_auc", "n"])
def test_rejects_missing_required_winner_test_metrics(missing_key):
    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    del _selected_test_row(ev)[missing_key]
    _assert_has_failure(check(meta, ev), f"evaluation.test_results[{sel}].{missing_key}", "missing")


@pytest.mark.parametrize(
    "missing_key",
    [
        "validation_log_loss_crossfit",
        "walk_forward_cv_log_loss",
        "calibration_method",
        "calibration_crossfit_log_loss",
    ],
)
def test_rejects_missing_required_validation_metrics(missing_key):
    meta, ev, _ = make_synthetic_release()
    sel = ev["selected_model"]
    del ev["validation"][sel][missing_key]
    _assert_has_failure(check(meta, ev), f"evaluation.validation[{sel}].{missing_key}", "missing")


@pytest.mark.parametrize("baseline_name", ["baseline_win_pct_diff", "baseline_experience_record"])
def test_rejects_missing_required_winner_baseline_row(baseline_name):
    meta, ev, _ = make_synthetic_release()
    ev["test_results"] = [r for r in ev["test_results"] if r["model"] != baseline_name]
    _assert_has_failure(check(meta, ev), "evaluation.test_results", "missing required baseline row", baseline_name)


def test_rejects_all_naive_baselines_missing_without_empty_min_error():
    meta, ev, _ = make_synthetic_release()
    ev["test_results"] = [
        r for r in ev["test_results"] if not r["model"].startswith("baseline_") or r["model"] == "baseline_always_50"
    ]
    fails = check(meta, ev)
    _assert_has_failure(fails, "missing required baseline row", "baseline_win_pct_diff")
    _assert_has_failure(fails, "missing required baseline row", "baseline_experience_record")


def test_rejects_nan_in_winner_baseline_log_loss():
    meta, ev, _ = make_synthetic_release()
    for r in ev["test_results"]:
        if r["model"] == "baseline_win_pct_diff":
            r["log_loss"] = float("nan")
    _assert_has_failure(check(meta, ev), "evaluation.test_results[baseline_win_pct_diff].log_loss", "non-finite")


def test_rejects_duplicate_model_in_test_results():
    meta, ev, _ = make_synthetic_release()
    ev["test_results"].append(copy.deepcopy(_selected_test_row(ev)))
    _assert_has_failure(check(meta, ev), "evaluation.test_results", "duplicate model entry")


def test_rejects_inconsistent_sample_sizes_across_test_results():
    meta, ev, _ = make_synthetic_release()
    for r in ev["test_results"]:
        if r["model"] == "baseline_win_pct_diff":
            r["n"] = r["n"] - 1
    _assert_has_failure(check(meta, ev), "evaluation.test_results", "inconsistent sample sizes")


@pytest.mark.parametrize("selected_family", ["logistic_regression", "xgboost"])
@pytest.mark.parametrize(
    "mutator, expected_field_fn",
    [
        (lambda m, e: (None, e), lambda sel: "meta"),
        (lambda m, e: (m, []), lambda sel: "evaluation"),
        (lambda m, e: (m.__setitem__("data_source", None) or m, e), lambda sel: "meta.data_source"),
        (lambda m, e: (m.__setitem__("production_fit", "bad") or m, e), lambda sel: "meta.production_fit"),
        (
            lambda m, e: (
                m["production_fit"].__setitem__("agreement_with_evaluated_on_test", [0.01, 0.95]) or m,
                e,
            ),
            lambda sel: "meta.production_fit.agreement_with_evaluated_on_test",
        ),
        (lambda m, e: (m, e.__setitem__("test_results", {}) or e), lambda sel: "evaluation.test_results"),
        (lambda m, e: (m, e.__setitem__("test_results", [None]) or e), lambda sel: "evaluation.test_results[0]"),
        (lambda m, e: (m, e.__setitem__("validation", []) or e), lambda sel: "evaluation.validation"),
        (
            lambda m, e: (m, e["validation"].__setitem__(e["selected_model"], None) or e),
            lambda sel: f"evaluation.validation[{sel}]",
        ),
        (lambda m, e: (m, e.__setitem__("method_model", None) or e), lambda sel: "evaluation.method_model"),
        (lambda m, e: (m, e["method_model"].__setitem__("test", []) or e), lambda sel: "evaluation.method_model.test"),
        (
            lambda m, e: (m, e["method_model"]["test"].__setitem__("model", "bad") or e),
            lambda sel: "evaluation.method_model.test.model",
        ),
        (
            lambda m, e: (m, e["method_model"].__setitem__("test_joint_six_way", "bad") or e),
            lambda sel: "evaluation.method_model.test_joint_six_way",
        ),
        (
            lambda m, e: (m, e["method_model"].__setitem__("round_of_finish", []) or e),
            lambda sel: "evaluation.method_model.round_of_finish",
        ),
        (
            lambda m, e: (m, e["method_model"]["round_of_finish"].__setitem__("test", None) or e),
            lambda sel: "evaluation.method_model.round_of_finish.test",
        ),
    ],
)
def test_malformed_nested_structures_return_clear_failures_without_crashing(
    selected_family, mutator, expected_field_fn
):
    meta, ev, _ = make_synthetic_release(selected_model=selected_family)
    bad_meta, bad_ev = mutator(meta, ev)
    fails = check(bad_meta, bad_ev)
    _assert_has_failure(fails, expected_field_fn(selected_family))


def test_missing_production_fit_cannot_silently_bypass_agreement_checks():
    meta, ev, _ = make_synthetic_release()
    del meta["production_fit"]
    _assert_has_failure(check(meta, ev), "meta.production_fit", "missing")

    meta, ev, _ = make_synthetic_release()
    meta["production_fit"]["refit_on_all_data"] = "true"
    _assert_has_failure(check(meta, ev), "meta.production_fit.refit_on_all_data", "boolean")

    meta, ev, _ = make_synthetic_release()
    del meta["production_fit"]["agreement_with_evaluated_on_test"]
    _assert_has_failure(check(meta, ev), "agreement_with_evaluated_on_test", "unchecked")


# ---------------------------------------------------------------------------
# Winner model thresholds and boundaries (deterministic synthetic fixtures)
# ---------------------------------------------------------------------------
def test_winner_min_fights_boundary():
    # Coherent synthetic dataset at exactly MIN_FIGHTS (independent of live split counts).
    meta, ev, _ = make_synthetic_release(
        n_fights=MIN_FIGHTS,
        n_binary=MIN_FIGHTS - 100,
        train_n=5000,
        val_n=1000,
        test_n=1800,
        method_train_n=4200,
        method_val_n=990,
        method_test_n=1780,
        round_val_n=975,
        round_test_n=1750,
    )
    assert check(meta, ev) == []

    meta["data_source"]["n_fights"] = MIN_FIGHTS - 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.data_source.n_fights", "truncated")


def test_winner_baseline_margin_boundary():
    best_baseline = 0.6700
    meta, ev, _ = make_synthetic_release(
        baseline_win_pct_ll=best_baseline,
        baseline_exp_ll=best_baseline + 0.002,
        test_log_loss=best_baseline - BASELINE_MARGIN,
    )
    assert check(meta, ev) == []

    _set_selected_test_log_loss(meta, ev, best_baseline - BASELINE_MARGIN + 0.0002)
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "baseline", "does not beat")


def test_winner_validation_log_loss_boundary():
    meta, ev, _ = make_synthetic_release(val_log_loss=MAX_VALIDATION_LOG_LOSS)
    assert check(meta, ev) == []

    meta_bad, ev_bad, _ = make_synthetic_release(val_log_loss=MAX_VALIDATION_LOG_LOSS + 0.0001)
    fails = check(meta_bad, ev_bad)
    assert len(fails) == 1
    _assert_has_failure(fails, "validation_log_loss_crossfit", f"> {MAX_VALIDATION_LOG_LOSS}")


def test_production_agreement_boundaries():
    meta, ev, _ = make_synthetic_release(
        mean_abs_diff=MAX_REFIT_MEAN_ABS_DIFF,
        same_favourite_rate=MIN_REFIT_SAME_FAVOURITE,
    )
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


def test_previous_release_log_loss_increase_boundary():
    # Controlled headroom: prev_ll (0.6200) + MAX_TEST_LOG_LOSS_INCREASE (0.0200) = 0.6400
    # stays strictly below baseline_win_pct_ll - BASELINE_MARGIN (0.6700 - 0.0100 = 0.6600).
    prev_ll = 0.6200
    prev_meta, prev_ev, _ = make_synthetic_release(test_log_loss=prev_ll, baseline_win_pct_ll=0.6700)
    cand_meta, cand_ev, _ = make_synthetic_release(
        test_log_loss=prev_ll + MAX_TEST_LOG_LOSS_INCREASE, baseline_win_pct_ll=0.6700
    )
    assert check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev) == []

    _set_selected_test_log_loss(cand_meta, cand_ev, prev_ll + MAX_TEST_LOG_LOSS_INCREASE + 0.0002)
    fails = check(cand_meta, cand_ev, prev_meta=prev_meta, prev_eval=prev_ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test log loss rose")


# ---------------------------------------------------------------------------
# Dataset freshness, ISO dates, and malformed previous-release handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_date",
    ["20261212", "12/12/2026", "2026-12-12T00:00:00", "2026-02-30", "2026-13-01", "", None, 20261212],
)
def test_rejects_invalid_dataset_iso_dates(bad_date):
    meta, ev, _ = make_synthetic_release()
    meta["data_source"]["latest_fight_date"] = bad_date
    _assert_has_failure(check(meta, ev), "meta.data_source.latest_fight_date", "iso date")


def test_rejects_production_fit_end_mismatch_with_latest_fight_date():
    meta, ev, _ = make_synthetic_release(latest_date="2026-06-15")
    earlier = str(date.fromisoformat(meta["data_source"]["latest_fight_date"]) - timedelta(days=7))
    meta["production_fit"]["end"] = earlier
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "meta.production_fit.end", earlier, "2026-06-15")


def test_rejects_non_chronological_periods():
    meta, ev, _ = make_synthetic_release()
    meta["periods"]["validation"]["start"] = meta["periods"]["train"]["end"]
    ev["periods"]["validation"]["start"] = ev["periods"]["train"]["end"]
    _assert_has_failure(check(meta, ev), "train.end", "must precede validation.start")


def test_previous_release_partial_or_malformed_data_fails_clearly():
    meta, ev, _ = make_synthetic_release()
    _assert_has_failure(check(meta, ev, prev_meta=meta, prev_eval=None), "both prev_meta and prev_eval")
    _assert_has_failure(check(meta, ev, prev_meta=None, prev_eval=ev), "both prev_meta and prev_eval")

    fails_empty = check(meta, ev, prev_meta={}, prev_eval={})
    _assert_has_failure(fails_empty, "prev_meta.data_source", "missing")
    _assert_has_failure(fails_empty, "prev_meta.model_type", "missing")
    _assert_has_failure(fails_empty, "prev_meta.test_metrics", "missing")
    _assert_has_failure(fails_empty, "prev_eval.selected_model", "missing")
    _assert_has_failure(fails_empty, "prev_eval.test_results", "missing")

    bad_prev_meta, bad_prev_ev, _ = make_synthetic_release()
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
def test_rejects_missing_method_joint_and_round_sections(delete_path, expected_field):
    meta, ev, _ = make_synthetic_release()
    cursor = ev
    for key in delete_path[:-1]:
        cursor = cursor[key]
    del cursor[delete_path[-1]]
    _assert_has_failure(check(meta, ev), expected_field, "missing")


def test_method_model_must_strictly_outperform_strongest_baseline():
    # Weight-class baseline is strongest (1.00 < 1.02); equal log loss must fail.
    meta, ev, _ = make_synthetic_release(method_overall_ll=1.02, method_wc_ll=1.00, method_model_ll=1.00)
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_weight_class_rates")

    # Overall baseline is strongest (0.95 < 1.02); beating only weight-class baseline still fails.
    meta, ev, _ = make_synthetic_release(method_overall_ll=0.95, method_wc_ll=1.02, method_model_ll=0.98)
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.model.log_loss", "baseline_overall_rates")


def test_method_and_joint_sample_size_mismatches_fail():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test"]["baseline_weight_class_rates"]["n"] -= 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test.baseline_weight_class_rates.n", "does not match")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test_joint_six_way"]["n"] -= 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.n", "does not match")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["test"]["n"] = ev["method_model"]["test"]["model"]["n"] + 1
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.test.n", "expected <=")


def test_joint_six_way_baseline_policy_and_uniform_handling():
    # Beating uniform (1.7918) while tying winner_model_x_method_rates (1.65) must fail.
    meta, ev, _ = make_synthetic_release(joint_model_ll=1.65, joint_base_ll=1.65, joint_uniform_ll=1.7918)
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.model_log_loss", "baseline_winner_model_x_method_rates_log_loss")

    # Missing required winner_model_x_method_rates baseline must NOT fall back to uniform.
    meta, ev, _ = make_synthetic_release()
    del ev["method_model"]["test_joint_six_way"]["baseline_winner_model_x_method_rates_log_loss"]
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "baseline_winner_model_x_method_rates_log_loss", "missing")

    # Invalid uniform benchmark must fail when present.
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test_joint_six_way"]["baseline_uniform_log_loss"] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "test_joint_six_way.baseline_uniform_log_loss", "non-finite")


def test_round_of_finish_must_strictly_outperform_naive_baseline():
    meta, ev, _ = make_synthetic_release(round_test_model_ll=1.22, round_test_naive_ll=1.22)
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
    release_dir = _write_release_dir(tmp_path)
    split_path = release_dir / "round_split.json"

    valid_boundary = {"3": [0.5, 0.3, 0.2 + ROUND_SPLIT_SUM_TOLERANCE / 2], "5": [0.2] * 5}
    split_path.write_text(json.dumps(valid_boundary))
    assert check_release(release_dir) == []

    invalid_boundary = {"3": [0.5, 0.3, 0.2 + ROUND_SPLIT_SUM_TOLERANCE * 2], "5": [0.2] * 5}
    split_path.write_text(json.dumps(invalid_boundary))
    fails = check_release(release_dir)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_split.json['3']", "probabilities sum to")
    assert json.loads(split_path.read_text()) == invalid_boundary


def test_invalid_evaluated_round_split_and_method_shares_fail():
    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["round_of_finish"]["split_evaluated"]["5"] = [0.2, 0.2, 0.2, 0.2, 0.5]
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "round_of_finish.split_evaluated['5']", "probabilities sum to")

    meta, ev, _ = make_synthetic_release()
    ev["method_model"]["test_mean_predicted"]["DEC"] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, "method_model.test_mean_predicted['DEC']", "non-finite")


def test_release_gate_does_not_unpickle_joblib_artifacts(tmp_path):
    release_dir = _write_release_dir(tmp_path)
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
    release_dir = _write_release_dir(tmp_path)
    (release_dir / artifact_name).unlink()
    _assert_has_failure(check_release(release_dir), f"artifact {artifact_name}", "missing")


@pytest.mark.parametrize("artifact_name", REQUIRED_RELEASE_ARTIFACTS)
def test_empty_required_release_artifact_fails(tmp_path, artifact_name):
    release_dir = _write_release_dir(tmp_path)
    (release_dir / artifact_name).write_bytes(b"")
    _assert_has_failure(check_release(release_dir), f"artifact {artifact_name}", "empty")


@pytest.mark.parametrize("json_name", ["model_metadata.json", "evaluation.json", "round_split.json"])
def test_malformed_json_and_non_object_json_artifacts_fail_cleanly(tmp_path, json_name):
    release_dir = _write_release_dir(tmp_path, "malformed")
    (release_dir / json_name).write_text("{not valid json")
    _assert_has_failure(check_release(release_dir), json_name, "malformed json")

    release_dir_list = _write_release_dir(tmp_path, "non_object")
    (release_dir_list / json_name).write_text("[]")
    _assert_has_failure(check_release(release_dir_list), json_name, "expected json object")

    release_dir_binary = _write_release_dir(tmp_path, "invalid_utf8")
    (release_dir_binary / json_name).write_bytes(b"\xff\xfe\x00\x01")
    _assert_has_failure(check_release(release_dir_binary), json_name, "could not read")


@pytest.mark.parametrize("selected_family", ["logistic_regression", "xgboost"])
def test_metadata_and_evaluation_inconsistencies_fail(selected_family):
    other_family = "xgboost" if selected_family == "logistic_regression" else "logistic_regression"
    cal = "none" if selected_family == "logistic_regression" else "sigmoid"
    other_cal = "sigmoid" if cal == "none" else "none"

    meta, ev, _ = make_synthetic_release(selected_model=selected_family, calibration_method=cal)
    meta["model_type"] = other_family
    _assert_has_failure(check(meta, ev), "meta.model_type", "does not match evaluation.selected_model")

    meta, ev, _ = make_synthetic_release(selected_model=selected_family, calibration_method=cal)
    meta["test_metrics"]["model"] = other_family
    _assert_has_failure(check(meta, ev), "meta.test_metrics.model", "does not match evaluation.selected_model")

    meta, ev, _ = make_synthetic_release(selected_model=selected_family, calibration_method=cal)
    meta["calibration_method"] = other_cal
    fails = check(meta, ev)
    _assert_has_failure(fails, "meta.calibration_method", "does not match")
    _assert_has_failure(fails, "meta.production_fit.calibration", "does not match")

    meta, ev, _ = make_synthetic_release(selected_model=selected_family, calibration_method=cal)
    meta["test_metrics"]["n"] = meta["test_metrics"]["n"] - 1
    _assert_has_failure(check(meta, ev), "meta.test_metrics.n", "does not match")

    meta, ev, _ = make_synthetic_release(selected_model=selected_family, calibration_method=cal)
    shifted_start = str(date.fromisoformat(meta["periods"]["test"]["start"]) + timedelta(days=1))
    meta["periods"]["test"]["start"] = shifted_start
    _assert_has_failure(check(meta, ev), "meta.periods.test.start", "does not match evaluation.periods.test.start")


@pytest.mark.parametrize("metric", ["accuracy", "log_loss", "brier", "roc_auc"])
def test_metadata_test_metric_rounding_tolerance_boundary(metric):
    meta, ev, _ = make_synthetic_release()
    eval_val = _selected_test_row(ev)[metric]

    meta["test_metrics"][metric] = eval_val + METRIC_ROUNDING_TOLERANCE * 0.5
    assert check(meta, ev) == []

    meta["test_metrics"][metric] = eval_val + METRIC_ROUNDING_TOLERANCE * 2.0
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, f"meta.test_metrics.{metric}", "differs from")

    meta["test_metrics"][metric] = float("nan")
    fails = check(meta, ev)
    assert len(fails) == 1
    _assert_has_failure(fails, f"meta.test_metrics.{metric}", "non-finite")


# ---------------------------------------------------------------------------
# CLI negative exit codes and actionable diagnostics (temp directories)
# ---------------------------------------------------------------------------
def test_cli_fails_with_actionable_diagnostics_on_invalid_release(tmp_path):
    prev_dir = _write_release_dir(tmp_path, "prev", make_synthetic_release(latest_date="2026-06-15"))
    cand_dir = _write_release_dir(tmp_path, "cand", make_synthetic_release(latest_date="2026-06-15"))
    assert _run_cli("--models-dir", str(cand_dir), "--previous-dir", str(prev_dir)).returncode == 0

    # Missing required artifact exits nonzero with clear diagnostic and no traceback.
    (cand_dir / "method_model.joblib").unlink()
    res_missing = _run_cli("--models-dir", str(cand_dir))
    assert res_missing.returncode != 0
    assert "[quality_gate] FAIL:" in res_missing.stdout
    assert "method_model.joblib" in res_missing.stdout
    assert "Traceback" not in res_missing.stderr

    # Malformed JSON exits nonzero with clear diagnostic and no traceback.
    (cand_dir / "method_model.joblib").write_bytes(b"placeholder-model-artifact")
    (cand_dir / "evaluation.json").write_text("{corrupt")
    res_json = _run_cli("--models-dir", str(cand_dir))
    assert res_json.returncode != 0
    assert "[quality_gate] FAIL:" in res_json.stdout
    assert "malformed JSON" in res_json.stdout
    assert "Traceback" not in res_json.stderr

    # Invalid round_split.json exits nonzero with clear diagnostic.
    cand_dir = _write_release_dir(tmp_path, "cand_bad_split", make_synthetic_release(latest_date="2026-06-15"))
    (cand_dir / "round_split.json").write_text(json.dumps({"3": [0.5, 0.5, 0.5], "5": [0.2] * 5}))
    res_split = _run_cli("--models-dir", str(cand_dir))
    assert res_split.returncode != 0
    assert "[quality_gate] FAIL:" in res_split.stdout
    assert "round_split.json['3']" in res_split.stdout
    assert "Traceback" not in res_split.stderr

    # Regressed previous-release date exits nonzero cleanly.
    regressed_dir = _write_release_dir(tmp_path, "cand_regressed", make_synthetic_release(latest_date="2026-06-01"))
    res_regressed = _run_cli("--models-dir", str(regressed_dir), "--previous-dir", str(prev_dir))
    assert res_regressed.returncode != 0
    assert "[quality_gate] FAIL:" in res_regressed.stdout
    assert "latest_fight_date" in res_regressed.stdout
    assert "regressed" in res_regressed.stdout
    assert "Traceback" not in res_regressed.stderr

    # Missing or malformed previous directory exits nonzero cleanly.
    valid_dir = _write_release_dir(tmp_path, "cand_valid", make_synthetic_release(latest_date="2026-06-15"))
    res_bad_prev = _run_cli("--models-dir", str(valid_dir), "--previous-dir", str(tmp_path / "does_not_exist"))
    assert res_bad_prev.returncode != 0
    assert "[quality_gate] FAIL:" in res_bad_prev.stdout
    assert "previous_dir" in res_bad_prev.stdout
    assert "Traceback" not in res_bad_prev.stderr

    (prev_dir / "model_metadata.json").write_text("{corrupt")
    res_corrupt_prev = _run_cli("--models-dir", str(valid_dir), "--previous-dir", str(prev_dir))
    assert res_corrupt_prev.returncode != 0
    assert "[quality_gate] FAIL:" in res_corrupt_prev.stdout
    assert "previous_dir/model_metadata.json" in res_corrupt_prev.stdout
    assert "malformed JSON" in res_corrupt_prev.stdout
    assert "Traceback" not in res_corrupt_prev.stderr
