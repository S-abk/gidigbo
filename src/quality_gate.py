"""Model-quality gate: refuse to ship a model that got clearly worse or was built on bad data.

Used by tests/test_model_quality.py (absolute checks, every CI run) and by the scheduled
refresh workflow, which also compares against the previously committed model before it
commits anything:

  python -m src.quality_gate --previous-dir /path/to/previous/models
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

from src.calibration_protocol import validate_calibration_protocol
from src.config import MODELS_DIR

# ---------------------------------------------------------------------------
# Policy thresholds and release-artifact requirements (centralized)
# ---------------------------------------------------------------------------
MIN_FIGHTS = 8000                  # the dataset had 8,909 dated fights in Oct 2026; far fewer = truncated data
BASELINE_MARGIN = 0.01             # selected model must beat the best naive baseline's test log loss by this
MAX_VALIDATION_LOG_LOSS = 0.68     # a coin flip is 0.693
MAX_TEST_LOG_LOSS_INCREASE = 0.02  # vs the previously committed model (test period grows each refresh)
MAX_REFIT_MEAN_ABS_DIFF = 0.05     # deployed refit vs evaluated model on test fights (0.019 in Oct 2026)
MIN_REFIT_SAME_FAVOURITE = 0.90    # ... and how often they pick the same favourite (95.4% in Oct 2026)

REQUIRED_WINNER_BASELINES = ("baseline_win_pct_diff", "baseline_experience_record")
REQUIRED_METHOD_BASELINES = ("baseline_overall_rates", "baseline_weight_class_rates")
METHOD_CLASSES = ("KO/TKO", "SUB", "DEC")
SUPPORTED_ROUND_COUNTS = (3, 5)

# Floating-point tolerances:
# - round_split.json stores unrounded floats normalized to sum to 1.0.
# - method_model test_mean_predicted / test_actual_share are rounded to 4 decimals (max sum drift <= 1.5e-4).
# - evaluation.test_results rounds metrics to 4 decimals via results_table().round(4) (max diff <= 5e-5).
# - non-refit releases deploy the evaluated model itself, so agreement is exact up to float precision.
ROUND_SPLIT_SUM_TOLERANCE = 1e-6
METHOD_SHARE_SUM_TOLERANCE = 1e-3
METRIC_ROUNDING_TOLERANCE = 1e-4
NON_REFIT_AGREEMENT_TOLERANCE = 1e-9

# The seven release artifacts committed by the automated refresh workflow.
# Deployment release gates require all seven files (distinct from runtime Predictor,
# which can degrade gracefully if the optional method model is absent).
REQUIRED_RELEASE_ARTIFACTS = (
    "model.joblib",
    "evaluated_model.joblib",
    "method_model.joblib",
    "evaluated_method_model.joblib",
    "round_split.json",
    "model_metadata.json",
    "evaluation.json",
)

_MISSING = object()
_UNSET = object()
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


# ---------------------------------------------------------------------------
# Low-level field validators
# ---------------------------------------------------------------------------
def _to_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) else None


def _fmt_int(value: int) -> str:
    if value.bit_length() > 256:
        return f"<{'-' if value < 0 else '+'}int ({value.bit_length()} bits)>"
    return str(value)


def _describe(value: Any) -> str:
    """Even a malformed container can contain integers beyond Python's digit limit."""
    try:
        return repr(value)
    except (ValueError, RecursionError):
        return f"<unprintable {type(value).__name__}>"


def _validate_finite_float(
    value: Any,
    field: str,
    fails: list[str],
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
    expected_desc: str,
) -> float | None:
    if value is _MISSING:
        fails.append(f"{field}: missing required value (expected {expected_desc})")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fails.append(f"{field}: got {_describe(value)} (expected {expected_desc})")
        return None
    try:
        fval = float(value)
    except OverflowError:
        sign = "-" if value < 0 else "+"
        fails.append(
            f"{field}: got extreme numeric value overflowing finite float "
            f"(sign {sign}, {value.bit_length()} bits; expected {expected_desc})"
        )
        return None
    if not math.isfinite(fval):
        fails.append(f"{field}: got non-finite value {fval!r} (expected {expected_desc})")
        return None
    if min_value is not None:
        if (min_inclusive and fval < min_value) or (not min_inclusive and fval <= min_value):
            fails.append(f"{field}: got {fval!r} (expected {expected_desc})")
            return None
    if max_value is not None:
        if (max_inclusive and fval > max_value) or (not max_inclusive and fval >= max_value):
            fails.append(f"{field}: got {fval!r} (expected {expected_desc})")
            return None
    return fval


def _validate_log_loss(value: Any, field: str, fails: list[str]) -> float | None:
    return _validate_finite_float(value, field, fails, min_value=0.0, expected_desc="finite number >= 0")


def _validate_unit_interval(value: Any, field: str, fails: list[str]) -> float | None:
    return _validate_finite_float(
        value, field, fails, min_value=0.0, max_value=1.0, expected_desc="finite number in [0, 1]"
    )


def _validate_positive_float(value: Any, field: str, fails: list[str]) -> float | None:
    return _validate_finite_float(
        value, field, fails, min_value=0.0, min_inclusive=False, expected_desc="finite number > 0"
    )


def _validate_int(value: Any, field: str, fails: list[str], *, min_value: int = 1) -> int | None:
    expected = f"integer >= {min_value}"
    if value is _MISSING:
        fails.append(f"{field}: missing required value (expected {expected})")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        fails.append(f"{field}: got {_describe(value)} (expected {expected})")
        return None
    if value < min_value:
        fails.append(f"{field}: got {_fmt_int(value)} (expected {expected})")
        return None
    return value


def _validate_bool(value: Any, field: str, fails: list[str]) -> bool | None:
    if value is _MISSING:
        fails.append(f"{field}: missing required value (expected boolean)")
        return None
    if not isinstance(value, bool):
        fails.append(f"{field}: got {_describe(value)} (expected boolean)")
        return None
    return value


def _validate_non_empty_str(value: Any, field: str, fails: list[str]) -> str | None:
    if value is _MISSING:
        fails.append(f"{field}: missing required value (expected non-empty string)")
        return None
    if not isinstance(value, str) or not value.strip():
        fails.append(f"{field}: got {_describe(value)} (expected non-empty string)")
        return None
    return value


def _validate_selected_model_name(value: Any, field: str, fails: list[str]) -> str | None:
    name = _validate_non_empty_str(value, field, fails)
    if name is not None and name.startswith("baseline_"):
        fails.append(f"{field}: got {name!r} (expected a trained model name, not a baseline)")
        return None
    return name


def _parse_iso_date(value: Any, field: str, fails: list[str]) -> date | None:
    if value is _MISSING:
        fails.append(f"{field}: missing required value (expected ISO date YYYY-MM-DD)")
        return None
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        fails.append(f"{field}: got {_describe(value)} (expected ISO date YYYY-MM-DD)")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        fails.append(f"{field}: invalid calendar date {_describe(value)} (expected valid ISO date YYYY-MM-DD)")
        return None


def _get_mapping(container: dict, key: str, field: str, fails: list[str]) -> dict | None:
    if key not in container:
        fails.append(f"{field}: missing required object")
        return None
    value = container[key]
    if not isinstance(value, dict):
        fails.append(f"{field}: got {type(value).__name__} ({_describe(value)}), expected object")
        return None
    return value


def _get_list(
    container: dict, key: str, field: str, fails: list[str], *, non_empty: bool = False
) -> list | None:
    if key not in container:
        fails.append(f"{field}: missing required list")
        return None
    value = container[key]
    if not isinstance(value, list):
        fails.append(f"{field}: got {type(value).__name__} ({_describe(value)}), expected list")
        return None
    if non_empty and not value:
        fails.append(f"{field}: got empty list (expected non-empty list)")
        return None
    return value


# ---------------------------------------------------------------------------
# Artifact loading and structural validation
# ---------------------------------------------------------------------------
def load(models_dir: Path) -> tuple[dict, dict]:
    return (
        json.loads((models_dir / "model_metadata.json").read_text()),
        json.loads((models_dir / "evaluation.json").read_text()),
    )


def _load_json_object(path: Path, label: str, fails: list[str]) -> dict | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        fails.append(f"{label}: could not read {path} ({exc})")
        return None
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        fails.append(f"{label}: malformed JSON at {path} ({exc})")
        return None
    except ValueError as exc:
        fails.append(f"{label}: invalid numeric literal in JSON at {path} ({exc})")
        return None
    if not isinstance(parsed, dict):
        fails.append(f"{label}: got top-level {type(parsed).__name__}, expected JSON object")
        return None
    return parsed


def validate_release_artifacts(models_dir: Path) -> list[str]:
    """Validate that all required release artifacts exist as non-empty files.

    Serialized model files (.joblib) are checked for presence and non-zero size
    without unpickling/loading arbitrary binaries.
    """
    if not models_dir.exists() or not models_dir.is_dir():
        return [f"models_dir: {models_dir} does not exist or is not a directory"]
    fails: list[str] = []
    for filename in REQUIRED_RELEASE_ARTIFACTS:
        path = models_dir / filename
        if not path.exists():
            fails.append(f"artifact {filename}: missing required release artifact at {path}")
        elif not path.is_file():
            fails.append(f"artifact {filename}: expected regular file at {path}")
        elif path.stat().st_size <= 0:
            fails.append(f"artifact {filename}: file is empty (0 bytes) at {path}")
    return fails


def validate_round_split(round_split: Any, *, field_prefix: str = "round_split.json") -> list[str]:
    """Validate round-of-finish conditional distributions for 3- and 5-round bouts."""
    if not isinstance(round_split, dict):
        return [
            f"{field_prefix}: got {type(round_split).__name__} ({_describe(round_split)}), "
            "expected object mapping round counts to probability lists"
        ]
    fails: list[str] = []
    for k in SUPPORTED_ROUND_COUNTS:
        key = str(k)
        entry_field = f"{field_prefix}[{key!r}]"
        if key not in round_split:
            fails.append(f"{entry_field}: missing required round distribution for {k}-round bouts")
            continue
        probs = round_split[key]
        if not isinstance(probs, list):
            fails.append(f"{entry_field}: got {type(probs).__name__} ({_describe(probs)}), expected list of {k} probabilities")
            continue
        if len(probs) != k:
            fails.append(f"{entry_field}: got {len(probs)} entries, expected {k} entries")
        valid_vals: list[float] = []
        for idx, prob in enumerate(probs):
            v = _validate_unit_interval(prob, f"{entry_field}[{idx}]", fails)
            if v is not None:
                valid_vals.append(v)
        if len(probs) == k and len(valid_vals) == k:
            total = sum(valid_vals)
            if abs(total - 1.0) > ROUND_SPLIT_SUM_TOLERANCE:
                fails.append(
                    f"{entry_field}: probabilities sum to {total:.8f} "
                    f"(expected 1.0 within +/-{ROUND_SPLIT_SUM_TOLERANCE})"
                )
    return fails


# ---------------------------------------------------------------------------
# Domain validators for model_metadata.json and evaluation.json
# ---------------------------------------------------------------------------
def _check_data_source(
    meta: dict, fails: list[str], *, prefix: str = "meta.data_source", enforce_min_fights: bool = True
) -> tuple[int | None, int | None, date | None]:
    ds = _get_mapping(meta, "data_source", prefix, fails)
    if ds is None:
        return None, None, None
    n_fights = _validate_int(ds.get("n_fights", _MISSING), f"{prefix}.n_fights", fails, min_value=1)
    if enforce_min_fights and n_fights is not None and n_fights < MIN_FIGHTS:
        fails.append(
            f"{prefix}.n_fights: only {_fmt_int(n_fights)} fights in the dataset (< {MIN_FIGHTS}); "
            "upstream data looks truncated"
        )
    n_binary: int | None = None
    if enforce_min_fights:
        n_binary = _validate_int(
            ds.get("n_binary_outcome_fights", _MISSING),
            f"{prefix}.n_binary_outcome_fights",
            fails,
            min_value=1,
        )
        if n_fights is not None and n_binary is not None and n_binary > n_fights:
            fails.append(
                f"{prefix}.n_binary_outcome_fights: got {_fmt_int(n_binary)} > {prefix}.n_fights ({_fmt_int(n_fights)}) "
                f"(expected <= {_fmt_int(n_fights)})"
            )
        if "commit" in ds and ds["commit"] is not None:
            commit = ds["commit"]
            if not isinstance(commit, str) or not _GIT_SHA_RE.match(commit):
                fails.append(
                    f"{prefix}.commit: got {_describe(commit)} (expected 40-character lowercase hex git SHA or null)"
                )
    latest_date = _parse_iso_date(ds.get("latest_fight_date", _MISSING), f"{prefix}.latest_fight_date", fails)
    return n_fights, n_binary, latest_date


def _check_periods(
    container: dict,
    prefix: str,
    latest_date: date | None,
    n_binary: int | None,
    n_fights: int | None,
    fails: list[str],
) -> dict[str, dict[str, Any]] | None:
    periods = _get_mapping(container, "periods", prefix, fails)
    if periods is None:
        return None
    parsed: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "validation", "test"):
        split_field = f"{prefix}.{split_name}"
        split_obj = _get_mapping(periods, split_name, split_field, fails)
        if split_obj is None:
            continue
        start = _parse_iso_date(split_obj.get("start", _MISSING), f"{split_field}.start", fails)
        end = _parse_iso_date(split_obj.get("end", _MISSING), f"{split_field}.end", fails)
        count = _validate_int(split_obj.get("n_fights", _MISSING), f"{split_field}.n_fights", fails, min_value=1)
        if start is not None and end is not None and start > end:
            fails.append(f"{split_field}: start date {start} is after end date {end} (expected start <= end)")
        parsed[split_name] = {"start": start, "end": end, "n_fights": count}

    if "min_train_date" in periods:
        parsed["min_train_date"] = _parse_iso_date(periods["min_train_date"], f"{prefix}.min_train_date", fails)

    train_end = parsed.get("train", {}).get("end")
    val_start = parsed.get("validation", {}).get("start")
    val_end = parsed.get("validation", {}).get("end")
    test_start = parsed.get("test", {}).get("start")
    test_end = parsed.get("test", {}).get("end")

    if train_end is not None and val_start is not None and not (train_end < val_start):
        fails.append(
            f"{prefix}: train.end ({train_end}) must precede validation.start ({val_start}) "
            "(expected chronological split)"
        )
    if val_end is not None and test_start is not None and not (val_end < test_start):
        fails.append(
            f"{prefix}: validation.end ({val_end}) must precede test.start ({test_start}) "
            "(expected chronological split)"
        )
    if test_end is not None and latest_date is not None and test_end > latest_date:
        fails.append(
            f"{prefix}.test.end: got {test_end} > meta.data_source.latest_fight_date ({latest_date}) "
            f"(expected <= {latest_date})"
        )

    split_counts = [parsed.get(k, {}).get("n_fights") for k in ("train", "validation", "test")]
    if all(c is not None for c in split_counts):
        total_split = sum(split_counts)  # type: ignore[arg-type]
        if n_binary is not None and total_split > n_binary:
            fails.append(
                f"{prefix}: sum of split fight counts ({_fmt_int(total_split)}) > "
                f"meta.data_source.n_binary_outcome_fights ({_fmt_int(n_binary)}) (expected <= {_fmt_int(n_binary)})"
            )
        elif n_fights is not None and total_split > n_fights:
            fails.append(
                f"{prefix}: sum of split fight counts ({_fmt_int(total_split)}) > "
                f"meta.data_source.n_fights ({_fmt_int(n_fights)}) (expected <= {_fmt_int(n_fights)})"
            )
    return parsed


def _parse_test_results(
    evaluation: dict,
    prefix: str,
    fails: list[str],
    *,
    validate_all_metrics: bool,
    validate_n: bool = False,
) -> tuple[dict[str, dict[str, Any]], int | None]:
    raw_rows = _get_list(evaluation, "test_results", prefix, fails, non_empty=True)
    if raw_rows is None:
        return {}, None

    rows_by_model: dict[str, dict[str, Any]] = {}
    sample_sizes: dict[str, int] = {}
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            fails.append(f"{prefix}[{idx}]: got {type(row).__name__} ({_describe(row)}), expected object")
            continue
        name = _validate_non_empty_str(row.get("model", _MISSING), f"{prefix}[{idx}].model", fails)
        if name is None:
            continue
        if name in rows_by_model:
            fails.append(f"{prefix}: duplicate model entry {name!r}")
            continue
        row_prefix = f"{prefix}[{name}]"
        ll = _validate_log_loss(row.get("log_loss", _MISSING), f"{row_prefix}.log_loss", fails)
        parsed: dict[str, Any] = {"log_loss": ll}
        if validate_all_metrics or validate_n:
            n_val = _validate_int(row.get("n", _MISSING), f"{row_prefix}.n", fails, min_value=1)
            parsed["n"] = n_val
            if n_val is not None:
                sample_sizes[name] = n_val
        if validate_all_metrics:
            acc = _validate_unit_interval(row.get("accuracy", _MISSING), f"{row_prefix}.accuracy", fails)
            brier = _validate_unit_interval(row.get("brier", _MISSING), f"{row_prefix}.brier", fails)
            auc = _validate_unit_interval(row.get("roc_auc", _MISSING), f"{row_prefix}.roc_auc", fails)
            parsed.update({"accuracy": acc, "brier": brier, "roc_auc": auc})
        rows_by_model[name] = parsed

    common_n: int | None = None
    if sample_sizes:
        unique_ns = set(sample_sizes.values())
        if len(unique_ns) > 1:
            formatted_sizes = ", ".join(f"{name!r}: {_fmt_int(n_val)}" for name, n_val in sample_sizes.items())
            fails.append(
                f"{prefix}: inconsistent sample sizes n across test_results rows ({{{formatted_sizes}}}); "
                "expected identical n for all models evaluated on the same test split"
            )
        else:
            common_n = next(iter(unique_ns))
    return rows_by_model, common_n


def _check_winner_model(evaluation: dict, fails: list[str]) -> dict[str, Any]:
    sel = _validate_selected_model_name(evaluation.get("selected_model", _MISSING), "evaluation.selected_model", fails)

    rows_by_model, common_test_n = _parse_test_results(
        evaluation, "evaluation.test_results", fails, validate_all_metrics=True
    )

    for baseline_name in REQUIRED_WINNER_BASELINES:
        if baseline_name not in rows_by_model:
            fails.append(f"evaluation.test_results: missing required baseline row {baseline_name!r}")

    valid_naive_baselines = {
        name: row["log_loss"]
        for name, row in rows_by_model.items()
        if name.startswith("baseline_") and name != "baseline_always_50" and row["log_loss"] is not None
    }

    sel_row: dict[str, Any] | None = None
    sel_test_ll: float | None = None
    if sel is not None:
        if sel not in rows_by_model:
            fails.append(f"evaluation.test_results: missing test result row for selected_model {sel!r}")
        else:
            sel_row = rows_by_model[sel]
            sel_test_ll = sel_row["log_loss"]
            if sel_test_ll is not None and valid_naive_baselines:
                best_name, best_baseline = min(valid_naive_baselines.items(), key=lambda kv: kv[1])
                if sel_test_ll > best_baseline - BASELINE_MARGIN:
                    fails.append(
                        f"evaluation.test_results[{sel}].log_loss: selected model test log loss "
                        f"{sel_test_ll:.4f} does not beat the best naive baseline {best_name} "
                        f"({best_baseline:.4f}) by {BASELINE_MARGIN} "
                        f"(expected <= {best_baseline - BASELINE_MARGIN:.4f})"
                    )

    validation = _get_mapping(evaluation, "validation", "evaluation.validation", fails)
    sel_val_cal: str | None = None
    if validation is not None:
        if not validation:
            fails.append("evaluation.validation: got empty object (expected validation results by model)")
        parsed_val: dict[str, dict[str, Any]] = {}
        for model_name, entry in validation.items():
            entry_prefix = f"evaluation.validation[{model_name}]"
            if not isinstance(entry, dict):
                fails.append(f"{entry_prefix}: got {type(entry).__name__} ({_describe(entry)}), expected object")
                continue
            val_ll = _validate_log_loss(
                entry.get("validation_log_loss_crossfit", _MISSING),
                f"{entry_prefix}.validation_log_loss_crossfit",
                fails,
            )
            _validate_log_loss(
                entry.get("walk_forward_cv_log_loss", _MISSING),
                f"{entry_prefix}.walk_forward_cv_log_loss",
                fails,
            )
            cal_method = _validate_non_empty_str(
                entry.get("calibration_method", _MISSING),
                f"{entry_prefix}.calibration_method",
                fails,
            )
            cal_scores = _get_mapping(
                entry,
                "calibration_crossfit_log_loss",
                f"{entry_prefix}.calibration_crossfit_log_loss",
                fails,
            )
            if cal_scores is not None:
                if not cal_scores:
                    fails.append(
                        f"{entry_prefix}.calibration_crossfit_log_loss: got empty object "
                        "(expected calibration scores)"
                    )
                for cm, cval in cal_scores.items():
                    _validate_log_loss(
                        cval,
                        f"{entry_prefix}.calibration_crossfit_log_loss[{cm}]",
                        fails,
                    )
                if cal_method is not None:
                    if cal_method not in cal_scores:
                        fails.append(
                            f"{entry_prefix}.calibration_crossfit_log_loss: missing entry for "
                            f"calibration_method {cal_method!r}"
                        )
                    else:
                        chosen_score = _to_finite_float(cal_scores[cal_method])
                        if val_ll is not None and chosen_score is not None and abs(val_ll - chosen_score) > 1e-9:
                            fails.append(
                                f"{entry_prefix}.validation_log_loss_crossfit: got {val_ll!r}, "
                                f"expected to match calibration_crossfit_log_loss[{cal_method!r}] "
                                f"({chosen_score!r})"
                            )
            parsed_val[model_name] = {"val_ll": val_ll, "calibration_method": cal_method}

        if sel is not None:
            if sel not in validation:
                fails.append(f"evaluation.validation: missing validation entry for selected_model {sel!r}")
            elif sel in parsed_val:
                sel_val_cal = parsed_val[sel]["calibration_method"]
                sel_val_ll = parsed_val[sel]["val_ll"]
                if sel_val_ll is not None and sel_val_ll > MAX_VALIDATION_LOG_LOSS:
                    fails.append(
                        f"evaluation.validation[{sel}].validation_log_loss_crossfit: "
                        f"validation log loss {sel_val_ll:.4f} > {MAX_VALIDATION_LOG_LOSS} "
                        f"(expected <= {MAX_VALIDATION_LOG_LOSS})"
                    )

    return {
        "selected_model": sel,
        "selected_row": sel_row,
        "test_log_loss": sel_test_ll,
        "test_n": sel_row["n"] if sel_row is not None else common_test_n,
        "validation_calibration_method": sel_val_cal,
    }


def _check_agreement(agree: dict, fails: list[str], *, refit_on_all_data: bool) -> None:
    prefix = "meta.production_fit.agreement_with_evaluated_on_test"
    mad = _validate_unit_interval(agree.get("mean_abs_diff", _MISSING), f"{prefix}.mean_abs_diff", fails)
    sfr = _validate_unit_interval(
        agree.get("same_favourite_rate", _MISSING), f"{prefix}.same_favourite_rate", fails
    )
    if refit_on_all_data:
        if mad is not None and mad > MAX_REFIT_MEAN_ABS_DIFF:
            fails.append(
                f"{prefix}.mean_abs_diff: deployed refit differs from the evaluated model by "
                f"{mad:.3f} on average (> {MAX_REFIT_MEAN_ABS_DIFF}, expected <= {MAX_REFIT_MEAN_ABS_DIFF})"
            )
        if sfr is not None and sfr < MIN_REFIT_SAME_FAVOURITE:
            fails.append(
                f"{prefix}.same_favourite_rate: deployed refit picks the same favourite only "
                f"{sfr:.1%} of the time (< {MIN_REFIT_SAME_FAVOURITE:.0%}, expected >= {MIN_REFIT_SAME_FAVOURITE:.0%})"
            )
    else:
        # When refit_on_all_data is False, src.train deploys the evaluated model itself,
        # so deployed and evaluated predictions on test fights must agree identically.
        if mad is not None and mad > NON_REFIT_AGREEMENT_TOLERANCE:
            fails.append(
                f"{prefix}.mean_abs_diff: non-refit deployed model differs from evaluated model by "
                f"{mad:.6f} (expected <= {NON_REFIT_AGREEMENT_TOLERANCE})"
            )
        if sfr is not None and sfr < 1.0 - NON_REFIT_AGREEMENT_TOLERANCE:
            fails.append(
                f"{prefix}.same_favourite_rate: non-refit deployed model same_favourite_rate is "
                f"{sfr:.6f} (expected 1.0 within {NON_REFIT_AGREEMENT_TOLERANCE})"
            )


def _check_production_fit(
    meta: dict,
    latest_date: date | None,
    n_fights: int | None,
    periods: dict[str, dict[str, Any]] | None,
    fails: list[str],
) -> bool | None:
    train_p = periods.get("train") if periods else None
    val_p = periods.get("validation") if periods else None
    test_p = periods.get("test") if periods else None
    train_n = train_p["n_fights"] if train_p else None
    val_n = val_p["n_fights"] if val_p else None
    test_n = test_p["n_fights"] if test_p else None

    n_train_ex: int | None = None
    if "n_training_examples" in meta:
        n_train_ex = _validate_int(meta["n_training_examples"], "meta.n_training_examples", fails, min_value=1)
        if n_train_ex is not None and train_n is not None and n_train_ex != train_n:
            fails.append(
                f"meta.n_training_examples: got {_fmt_int(n_train_ex)}, does not match "
                f"meta.periods.train.n_fights ({_fmt_int(train_n)})"
            )
    if "n_training_rows_mirrored" in meta:
        n_mirrored = _validate_int(
            meta["n_training_rows_mirrored"], "meta.n_training_rows_mirrored", fails, min_value=1
        )
        base_n = train_n if train_n is not None else n_train_ex
        if n_mirrored is not None and base_n is not None and n_mirrored != 2 * base_n:
            fails.append(
                f"meta.n_training_rows_mirrored: got {_fmt_int(n_mirrored)}, expected 2 * training examples ({_fmt_int(2 * base_n)})"
            )

    pf = _get_mapping(meta, "production_fit", "meta.production_fit", fails)
    if pf is None:
        return None
    refit = _validate_bool(pf.get("refit_on_all_data", _MISSING), "meta.production_fit.refit_on_all_data", fails)
    pf_start = _parse_iso_date(pf.get("start", _MISSING), "meta.production_fit.start", fails)
    pf_end = _parse_iso_date(pf.get("end", _MISSING), "meta.production_fit.end", fails)
    pf_n = _validate_int(pf.get("n_fights", _MISSING), "meta.production_fit.n_fights", fails, min_value=1)

    if pf_start is not None and pf_end is not None and pf_start > pf_end:
        fails.append(
            f"meta.production_fit: start date {pf_start} is after end date {pf_end} (expected start <= end)"
        )
    if pf_n is not None and n_fights is not None and pf_n > n_fights:
        fails.append(
            f"meta.production_fit.n_fights: got {_fmt_int(pf_n)} > meta.data_source.n_fights ({_fmt_int(n_fights)}) "
            f"(expected <= {_fmt_int(n_fights)})"
        )
    if train_p and train_p["start"] is not None and pf_start is not None and pf_start != train_p["start"]:
        fails.append(
            f"meta.production_fit.start: got {pf_start}, does not match meta.periods.train.start ({train_p['start']})"
        )

    agree = pf.get("agreement_with_evaluated_on_test", _MISSING)
    if refit is True:
        if pf_end is not None and latest_date is not None and pf_end != latest_date:
            fails.append(
                f"meta.production_fit.end: production model fit ends {pf_end} but data runs to "
                f"{latest_date} (expected == {latest_date})"
            )
        elif pf_end is not None and test_p and test_p["end"] is not None and pf_end != test_p["end"]:
            fails.append(
                f"meta.production_fit.end: got {pf_end}, does not match meta.periods.test.end ({test_p['end']})"
            )
        if pf_n is not None and train_n is not None and val_n is not None and test_n is not None:
            expected_refit_n = train_n + val_n + test_n
            if pf_n != expected_refit_n:
                fails.append(
                    f"meta.production_fit.n_fights: got {_fmt_int(pf_n)}, does not match "
                    f"train + validation + test split counts ({_fmt_int(expected_refit_n)})"
                )
        if agree is _MISSING or agree is None:
            fails.append(
                "meta.production_fit.agreement_with_evaluated_on_test: "
                "no deployed-vs-evaluated agreement recorded; the deployed refit is unchecked"
            )
        elif not isinstance(agree, dict):
            fails.append(
                "meta.production_fit.agreement_with_evaluated_on_test: "
                f"got {type(agree).__name__} ({_describe(agree)}), expected object"
            )
        else:
            _check_agreement(agree, fails, refit_on_all_data=True)
    elif refit is False:
        if pf_end is not None and latest_date is not None and pf_end > latest_date:
            fails.append(
                f"meta.production_fit.end: got {pf_end} > meta.data_source.latest_fight_date ({latest_date}) "
                f"(expected <= {latest_date})"
            )
        if pf_end is not None and val_p and val_p["end"] is not None and pf_end != val_p["end"]:
            fails.append(
                f"meta.production_fit.end: non-refit model ends {pf_end}, does not match "
                f"meta.periods.validation.end ({val_p['end']})"
            )
        if pf_n is not None and train_n is not None and pf_n != train_n:
            fails.append(
                f"meta.production_fit.n_fights: non-refit count is {_fmt_int(pf_n)}, does not match "
                f"meta.periods.train.n_fights ({_fmt_int(train_n)})"
            )
        if agree is not _MISSING and agree is not None:
            if not isinstance(agree, dict):
                fails.append(
                    "meta.production_fit.agreement_with_evaluated_on_test: "
                    f"got {type(agree).__name__} ({_describe(agree)}), expected object"
                )
            else:
                _check_agreement(agree, fails, refit_on_all_data=False)
    return refit


def _reconcile_selected_test_metrics(
    meta: dict,
    sel: str | None,
    sel_row: dict[str, Any] | None,
    fails: list[str],
    *,
    meta_prefix: str,
    eval_prefix: str,
    metrics: tuple[str, ...],
) -> bool:
    """Validate and reconcile model_type and test_metrics against selected test_results."""
    reconciled = True
    meta_model = _validate_selected_model_name(meta.get("model_type", _MISSING), f"{meta_prefix}.model_type", fails)
    if meta_model is not None and sel is not None and meta_model != sel:
        fails.append(f"{meta_prefix}.model_type: got {meta_model!r}, does not match {eval_prefix}.selected_model ({sel!r})")
        reconciled = False

    tm = _get_mapping(meta, "test_metrics", f"{meta_prefix}.test_metrics", fails)
    if tm is None:
        return False

    tm_model = _validate_selected_model_name(tm.get("model", _MISSING), f"{meta_prefix}.test_metrics.model", fails)
    tm_n = _validate_int(tm.get("n", _MISSING), f"{meta_prefix}.test_metrics.n", fails, min_value=1)
    tm_vals: dict[str, float | None] = {}
    for metric_name in metrics:
        validator = _validate_log_loss if metric_name == "log_loss" else _validate_unit_interval
        tm_vals[metric_name] = validator(tm.get(metric_name, _MISSING), f"{meta_prefix}.test_metrics.{metric_name}", fails)
    if meta_model is None or tm_model is None or tm_n is None or any(v is None for v in tm_vals.values()):
        reconciled = False

    if tm_model is not None and sel is not None and tm_model != sel:
        fails.append(
            f"{meta_prefix}.test_metrics.model: got {tm_model!r}, does not match {eval_prefix}.selected_model ({sel!r})"
        )
        reconciled = False
    elif tm_model is not None and meta_model is not None and tm_model != meta_model:
        fails.append(
            f"{meta_prefix}.test_metrics.model: got {tm_model!r}, does not match {meta_prefix}.model_type ({meta_model!r})"
        )
        reconciled = False

    if sel_row is not None:
        eval_n = sel_row.get("n")
        if tm_n is not None and eval_n is not None and tm_n != eval_n:
            fails.append(
                f"{meta_prefix}.test_metrics.n: got {_fmt_int(tm_n)}, does not match "
                f"{eval_prefix}.test_results[{sel}].n ({_fmt_int(eval_n)})"
            )
            reconciled = False
        for metric_name, meta_val in tm_vals.items():
            eval_val = sel_row.get(metric_name)
            if meta_val is not None and eval_val is not None:
                diff = abs(meta_val - eval_val)
                if diff > METRIC_ROUNDING_TOLERANCE:
                    fails.append(
                        f"{meta_prefix}.test_metrics.{metric_name}: got {meta_val:.6f}, differs from "
                        f"{eval_prefix}.test_results[{sel}].{metric_name} ({eval_val:.6f}) by "
                        f"{diff:.6f} (expected within +/-{METRIC_ROUNDING_TOLERANCE})"
                    )
                    reconciled = False
    return reconciled


def _check_metadata_consistency(
    meta: dict,
    winner: dict[str, Any],
    meta_periods: dict[str, dict[str, Any]] | None,
    eval_periods: dict[str, dict[str, Any]] | None,
    fails: list[str],
) -> None:
    sel = winner["selected_model"]
    _reconcile_selected_test_metrics(
        meta,
        sel,
        winner["selected_row"],
        fails,
        meta_prefix="meta",
        eval_prefix="evaluation",
        metrics=("accuracy", "log_loss", "brier", "roc_auc"),
    )

    meta_cal = _validate_non_empty_str(
        meta.get("calibration_method", _MISSING), "meta.calibration_method", fails
    )
    val_cal = winner["validation_calibration_method"]
    if meta_cal is not None and val_cal is not None and meta_cal != val_cal:
        fails.append(
            f"meta.calibration_method: got {meta_cal!r}, does not match "
            f"evaluation.validation[{sel}].calibration_method ({val_cal!r})"
        )
    pf = meta.get("production_fit")
    if isinstance(pf, dict) and "calibration" in pf:
        pf_cal = _validate_non_empty_str(pf["calibration"], "meta.production_fit.calibration", fails)
        if meta_cal is not None and pf_cal is not None and pf_cal != meta_cal:
            fails.append(
                f"meta.production_fit.calibration: got {pf_cal!r}, does not match "
                f"meta.calibration_method ({meta_cal!r})"
            )

    if meta_periods is not None and eval_periods is not None:
        for split_name in ("train", "validation", "test"):
            mp = meta_periods.get(split_name)
            ep = eval_periods.get(split_name)
            if mp is None or ep is None:
                continue
            for key in ("start", "end", "n_fights"):
                if mp[key] is not None and ep[key] is not None and mp[key] != ep[key]:
                    mp_val = _fmt_int(mp[key]) if key == "n_fights" else mp[key]
                    ep_val = _fmt_int(ep[key]) if key == "n_fights" else ep[key]
                    fails.append(
                        f"meta.periods.{split_name}.{key}: got {mp_val}, does not match "
                        f"evaluation.periods.{split_name}.{key} ({ep_val})"
                    )

    if eval_periods is not None and winner["test_n"] is not None:
        eval_test_n = eval_periods.get("test", {}).get("n_fights")
        if eval_test_n is not None and eval_test_n != winner["test_n"]:
            fails.append(
                f"evaluation.periods.test.n_fights: got {_fmt_int(eval_test_n)}, does not match "
                f"evaluation.test_results sample size n ({_fmt_int(winner['test_n'])})"
            )


def _check_method_share_dict(mm: dict, key: str, fails: list[str]) -> None:
    if key not in mm:
        return
    prefix = f"evaluation.method_model.{key}"
    shares = mm[key]
    if not isinstance(shares, dict):
        fails.append(f"{prefix}: got {type(shares).__name__} ({_describe(shares)}), expected object")
        return
    vals: list[float] = []
    for cls in METHOD_CLASSES:
        v = _validate_unit_interval(shares.get(cls, _MISSING), f"{prefix}[{cls!r}]", fails)
        if v is not None:
            vals.append(v)
    if len(vals) == len(METHOD_CLASSES):
        total = sum(vals)
        if abs(total - 1.0) > METHOD_SHARE_SUM_TOLERANCE:
            fails.append(
                f"{prefix}: class shares sum to {total:.6f} "
                f"(expected 1.0 within +/-{METHOD_SHARE_SUM_TOLERANCE})"
            )


def _check_method_production_fit(
    mm: dict,
    mm_c: float | None,
    mm_min_date: date | None,
    expected_refit_n: int | None,
    periods: dict[str, dict[str, Any]] | None,
    latest_date: date | None,
    refit_on_all_data: bool | None,
    n_fights: int | None,
    fails: list[str],
) -> None:
    prefix = "evaluation.method_model.production_fit"
    raw = mm.get("production_fit", _MISSING)
    if refit_on_all_data is False:
        if raw is not _MISSING and raw is not None:
            fails.append(
                f"{prefix}: expected null when meta.production_fit.refit_on_all_data is False "
                f"(got {type(raw).__name__})"
            )
        return
    if raw is _MISSING or raw is None:
        if refit_on_all_data is True:
            fails.append(f"{prefix}: missing required object when meta.production_fit.refit_on_all_data is True")
        return
    if not isinstance(raw, dict):
        fails.append(f"{prefix}: got {type(raw).__name__} ({_describe(raw)}), expected object")
        return
    mpf_start = _parse_iso_date(raw.get("start", _MISSING), f"{prefix}.start", fails)
    mpf_end = _parse_iso_date(raw.get("end", _MISSING), f"{prefix}.end", fails)
    mpf_n = _validate_int(raw.get("n_fights", _MISSING), f"{prefix}.n_fights", fails, min_value=1)
    mpf_c = _validate_positive_float(raw.get("C", _MISSING), f"{prefix}.C", fails)

    if mpf_start is not None and mpf_end is not None and mpf_start > mpf_end:
        fails.append(f"{prefix}: start date {mpf_start} is after end date {mpf_end} (expected start <= end)")
    if mpf_start is not None and mm_min_date is not None and mpf_start < mm_min_date:
        fails.append(
            f"{prefix}.start: got {mpf_start} < evaluation.method_model.min_train_date ({mm_min_date}) "
            f"(expected >= {mm_min_date})"
        )
    if mpf_end is not None and latest_date is not None and mpf_end > latest_date:
        fails.append(
            f"{prefix}.end: got {mpf_end} > meta.data_source.latest_fight_date ({latest_date}) "
            f"(expected <= {latest_date})"
        )
    test_p = periods.get("test") if periods else None
    if mpf_end is not None and test_p is not None:
        if test_p["start"] is not None and mpf_end < test_p["start"]:
            fails.append(
                f"{prefix}.end: got {mpf_end} < test period start ({test_p['start']}) "
                f"(expected >= {test_p['start']})"
            )
        if test_p["end"] is not None and mpf_end > test_p["end"]:
            fails.append(
                f"{prefix}.end: got {mpf_end} > test period end ({test_p['end']}) "
                f"(expected <= {test_p['end']})"
            )
    if mpf_n is not None and n_fights is not None and mpf_n > n_fights:
        fails.append(
            f"{prefix}.n_fights: got {_fmt_int(mpf_n)} > meta.data_source.n_fights ({_fmt_int(n_fights)}) "
            f"(expected <= {_fmt_int(n_fights)})"
        )
    if mpf_n is not None and expected_refit_n is not None and mpf_n != expected_refit_n:
        fails.append(
            f"{prefix}.n_fights: got {_fmt_int(mpf_n)}, does not match "
            f"n_train + n_validation + n_test ({_fmt_int(expected_refit_n)})"
        )
    if mpf_c is not None and mm_c is not None and abs(mpf_c - mm_c) > 1e-12:
        fails.append(
            f"{prefix}.C: got {mpf_c!r}, does not match evaluation.method_model.C ({mm_c!r})"
        )


def _check_joint_six_way(mm: dict, method_test_n: int | None, fails: list[str]) -> None:
    prefix = "evaluation.method_model.test_joint_six_way"
    joint = _get_mapping(mm, "test_joint_six_way", prefix, fails)
    if joint is None:
        return
    j_n = _validate_int(joint.get("n", _MISSING), f"{prefix}.n", fails, min_value=1)
    j_model_ll = _validate_log_loss(joint.get("model_log_loss", _MISSING), f"{prefix}.model_log_loss", fails)
    j_base_ll = _validate_log_loss(
        joint.get("baseline_winner_model_x_method_rates_log_loss", _MISSING),
        f"{prefix}.baseline_winner_model_x_method_rates_log_loss",
        fails,
    )
    if "baseline_uniform_log_loss" in joint:
        _validate_log_loss(
            joint["baseline_uniform_log_loss"],
            f"{prefix}.baseline_uniform_log_loss",
            fails,
        )
    if j_n is not None and method_test_n is not None and j_n != method_test_n:
        fails.append(
            f"{prefix}.n: got {_fmt_int(j_n)}, does not match evaluation.method_model test sample size ({_fmt_int(method_test_n)})"
        )
    if j_model_ll is not None and j_base_ll is not None and j_model_ll >= j_base_ll:
        fails.append(
            f"{prefix}.model_log_loss: got {j_model_ll:.4f}, does not outperform "
            f"baseline_winner_model_x_method_rates_log_loss ({j_base_ll:.4f}) (expected < {j_base_ll:.4f})"
        )


def _check_round_of_finish(
    mm: dict, method_test_n: int | None, method_val_n: int | None, fails: list[str]
) -> None:
    prefix = "evaluation.method_model.round_of_finish"
    rof = _get_mapping(mm, "round_of_finish", prefix, fails)
    if rof is None:
        return

    rof_test = _get_mapping(rof, "test", f"{prefix}.test", fails)
    if rof_test is not None:
        rt_n = _validate_int(rof_test.get("n", _MISSING), f"{prefix}.test.n", fails, min_value=1)
        rt_model_ll = _validate_log_loss(
            rof_test.get("model_log_loss", _MISSING), f"{prefix}.test.model_log_loss", fails
        )
        rt_naive_ll = _validate_log_loss(
            rof_test.get("naive_log_loss", _MISSING), f"{prefix}.test.naive_log_loss", fails
        )
        if rt_n is not None and method_test_n is not None and rt_n > method_test_n:
            fails.append(
                f"{prefix}.test.n: got {_fmt_int(rt_n)} > evaluation.method_model test sample size ({_fmt_int(method_test_n)}) "
                f"(expected <= {_fmt_int(method_test_n)})"
            )
        if rt_model_ll is not None and rt_naive_ll is not None and rt_model_ll >= rt_naive_ll:
            fails.append(
                f"{prefix}.test.model_log_loss: got {rt_model_ll:.4f}, does not outperform "
                f"naive_log_loss ({rt_naive_ll:.4f}) (expected < {rt_naive_ll:.4f})"
            )

    rof_val = _get_mapping(rof, "validation", f"{prefix}.validation", fails)
    if rof_val is not None:
        rv_n = _validate_int(rof_val.get("n", _MISSING), f"{prefix}.validation.n", fails, min_value=1)
        _validate_log_loss(
            rof_val.get("model_log_loss", _MISSING), f"{prefix}.validation.model_log_loss", fails
        )
        _validate_log_loss(
            rof_val.get("naive_log_loss", _MISSING), f"{prefix}.validation.naive_log_loss", fails
        )
        if rv_n is not None and method_val_n is not None and rv_n > method_val_n:
            fails.append(
                f"{prefix}.validation.n: got {_fmt_int(rv_n)} > evaluation.method_model.n_validation ({_fmt_int(method_val_n)}) "
                f"(expected <= {_fmt_int(method_val_n)})"
            )

    if "split_evaluated" not in rof:
        fails.append(f"{prefix}.split_evaluated: missing required object")
    else:
        fails.extend(validate_round_split(rof["split_evaluated"], field_prefix=f"{prefix}.split_evaluated"))


def _check_method_model(
    evaluation: dict,
    winner_test_n: int | None,
    periods: dict[str, dict[str, Any]] | None,
    latest_date: date | None,
    refit_on_all_data: bool | None,
    n_binary: int | None,
    n_fights: int | None,
    fails: list[str],
) -> None:
    prefix = "evaluation.method_model"
    mm = _get_mapping(evaluation, "method_model", prefix, fails)
    if mm is None:
        return

    classes = _get_list(mm, "classes", f"{prefix}.classes", fails, non_empty=True)
    if classes is not None and classes != list(METHOD_CLASSES):
        fails.append(f"{prefix}.classes: got {_describe(classes)}, expected {list(METHOD_CLASSES)!r}")

    mm_c = _validate_positive_float(mm.get("C", _MISSING), f"{prefix}.C", fails)
    mm_min_date = _parse_iso_date(mm["min_train_date"], f"{prefix}.min_train_date", fails) if "min_train_date" in mm else None
    n_train = _validate_int(mm.get("n_train", _MISSING), f"{prefix}.n_train", fails, min_value=1)
    n_val = _validate_int(mm.get("n_validation", _MISSING), f"{prefix}.n_validation", fails, min_value=1)
    n_test = _validate_int(mm.get("n_test", _MISSING), f"{prefix}.n_test", fails, min_value=1)
    _validate_log_loss(mm.get("validation_log_loss", _MISSING), f"{prefix}.validation_log_loss", fails)

    winner_min_date = periods.get("min_train_date") if periods else None
    winner_train_n = periods.get("train", {}).get("n_fights") if periods else None
    winner_val_n = periods.get("validation", {}).get("n_fights") if periods else None

    if n_train is not None:
        if (
            winner_train_n is not None
            and (mm_min_date is None or winner_min_date is None or mm_min_date >= winner_min_date)
            and n_train > winner_train_n
        ):
            fails.append(
                f"{prefix}.n_train: got {_fmt_int(n_train)} > winner training split count ({_fmt_int(winner_train_n)}) "
                f"(expected <= {_fmt_int(winner_train_n)})"
            )
        elif n_binary is not None and n_train > n_binary:
            fails.append(
                f"{prefix}.n_train: got {_fmt_int(n_train)} > meta.data_source.n_binary_outcome_fights ({_fmt_int(n_binary)}) "
                f"(expected <= {_fmt_int(n_binary)})"
            )
        elif n_fights is not None and n_train > n_fights:
            fails.append(
                f"{prefix}.n_train: got {_fmt_int(n_train)} > meta.data_source.n_fights ({_fmt_int(n_fights)}) "
                f"(expected <= {_fmt_int(n_fights)})"
            )
    if n_val is not None and winner_val_n is not None and n_val > winner_val_n:
        fails.append(
            f"{prefix}.n_validation: got {_fmt_int(n_val)} > winner validation split count ({_fmt_int(winner_val_n)}) "
            f"(expected <= {_fmt_int(winner_val_n)})"
        )
    if n_test is not None and winner_test_n is not None and n_test > winner_test_n:
        fails.append(
            f"{prefix}.n_test: got {_fmt_int(n_test)} > winner test sample size ({_fmt_int(winner_test_n)}) "
            f"(expected <= {_fmt_int(winner_test_n)})"
        )

    if "holdout_log_loss_by_C" in mm:
        holdout = mm["holdout_log_loss_by_C"]
        if not isinstance(holdout, dict) or not holdout:
            fails.append(f"{prefix}.holdout_log_loss_by_C: got {_describe(holdout)}, expected non-empty object")
        else:
            for c_key, c_loss in holdout.items():
                _validate_log_loss(c_loss, f"{prefix}.holdout_log_loss_by_C[{c_key!r}]", fails)

    _check_method_share_dict(mm, "test_mean_predicted", fails)
    _check_method_share_dict(mm, "test_actual_share", fails)

    mm_test = _get_mapping(mm, "test", f"{prefix}.test", fails)
    model_test_n: int | None = None
    if mm_test is not None:
        parsed_entries: dict[str, dict[str, Any]] = {}
        for entry_name in ("model", *REQUIRED_METHOD_BASELINES):
            entry_prefix = f"{prefix}.test.{entry_name}"
            entry = _get_mapping(mm_test, entry_name, entry_prefix, fails)
            if entry is None:
                continue
            parsed_entries[entry_name] = {
                "n": _validate_int(entry.get("n", _MISSING), f"{entry_prefix}.n", fails, min_value=1),
                "log_loss": _validate_log_loss(
                    entry.get("log_loss", _MISSING), f"{entry_prefix}.log_loss", fails
                ),
                "accuracy": _validate_unit_interval(
                    entry.get("accuracy", _MISSING), f"{entry_prefix}.accuracy", fails
                ),
            }

        model_entry = parsed_entries.get("model")
        model_test_n = model_entry["n"] if model_entry is not None else None
        ref_n = model_test_n if model_test_n is not None else n_test

        if n_test is not None and model_test_n is not None and n_test != model_test_n:
            fails.append(
                f"{prefix}.test.model.n: got {_fmt_int(model_test_n)}, does not match {prefix}.n_test ({_fmt_int(n_test)})"
            )
        for baseline_name in REQUIRED_METHOD_BASELINES:
            b_entry = parsed_entries.get(baseline_name)
            if b_entry is not None and b_entry["n"] is not None and ref_n is not None and b_entry["n"] != ref_n:
                fails.append(
                    f"{prefix}.test.{baseline_name}.n: got {_fmt_int(b_entry['n'])}, does not match "
                    f"method test sample size ({_fmt_int(ref_n)})"
                )

        valid_baselines = {
            bname: parsed_entries[bname]["log_loss"]
            for bname in REQUIRED_METHOD_BASELINES
            if bname in parsed_entries and parsed_entries[bname]["log_loss"] is not None
        }
        model_ll = model_entry["log_loss"] if model_entry is not None else None
        if model_ll is not None and valid_baselines:
            strongest_name, strongest_ll = min(valid_baselines.items(), key=lambda kv: kv[1])
            if model_ll >= strongest_ll:
                fails.append(
                    f"{prefix}.test.model.log_loss: got {model_ll:.4f}, does not outperform "
                    f"strongest baseline {strongest_name} ({strongest_ll:.4f}) (expected < {strongest_ll:.4f})"
                )

    effective_method_test_n = model_test_n if model_test_n is not None else n_test
    expected_method_refit_n = (
        n_train + n_val + n_test
        if n_train is not None and n_val is not None and n_test is not None
        else None
    )
    _check_joint_six_way(mm, effective_method_test_n, fails)
    _check_round_of_finish(mm, effective_method_test_n, n_val, fails)
    _check_method_production_fit(
        mm, mm_c, mm_min_date, expected_method_refit_n, periods, latest_date, refit_on_all_data, n_fights, fails
    )


def _check_previous_release(
    prev_meta: Any,
    prev_eval: Any,
    cand_n_fights: int | None,
    cand_latest_date: date | None,
    cand_sel: str | None,
    cand_test_ll: float | None,
    fails: list[str],
) -> None:
    if prev_meta is None or prev_eval is None:
        fails.append(
            "previous release comparison: both prev_meta and prev_eval must be provided together"
        )
        return

    prev_n: int | None = None
    prev_latest_date: date | None = None
    prev_sel: str | None = None
    prev_sel_row: dict[str, Any] | None = None
    prev_ll: float | None = None

    if not isinstance(prev_eval, dict):
        fails.append(f"prev_eval: got {type(prev_eval).__name__} ({_describe(prev_eval)}), expected object")
    else:
        prev_sel = _validate_selected_model_name(
            prev_eval.get("selected_model", _MISSING), "prev_eval.selected_model", fails
        )
        prev_rows, _ = _parse_test_results(
            prev_eval, "prev_eval.test_results", fails, validate_all_metrics=False, validate_n=True
        )
        if prev_sel is not None:
            if prev_sel not in prev_rows:
                fails.append(
                    f"prev_eval.test_results: missing test result row for prev_eval.selected_model {prev_sel!r}"
                )
            else:
                prev_sel_row = prev_rows[prev_sel]
                prev_ll = prev_sel_row["log_loss"]

    prev_reconciled = False
    if not isinstance(prev_meta, dict):
        fails.append(f"prev_meta: got {type(prev_meta).__name__} ({_describe(prev_meta)}), expected object")
    else:
        prev_n, _, prev_latest_date = _check_data_source(
            prev_meta, fails, prefix="prev_meta.data_source", enforce_min_fights=False
        )
        prev_reconciled = _reconcile_selected_test_metrics(
            prev_meta,
            prev_sel,
            prev_sel_row,
            fails,
            meta_prefix="prev_meta",
            eval_prefix="prev_eval",
            metrics=("log_loss",),
        )

    if cand_n_fights is not None and prev_n is not None and cand_n_fights < prev_n:
        fails.append(
            f"meta.data_source.n_fights: dataset shrank from {_fmt_int(prev_n)} to {_fmt_int(cand_n_fights)} fights "
            f"(expected >= {_fmt_int(prev_n)})"
        )
    if cand_latest_date is not None and prev_latest_date is not None and cand_latest_date < prev_latest_date:
        fails.append(
            f"meta.data_source.latest_fight_date: dataset latest_fight_date regressed from "
            f"{prev_latest_date} to {cand_latest_date} (expected >= {prev_latest_date})"
        )
    if (
        prev_reconciled
        and cand_test_ll is not None
        and prev_ll is not None
        and cand_test_ll > prev_ll + MAX_TEST_LOG_LOSS_INCREASE
    ):
        label = f"evaluation.test_results[{cand_sel}].log_loss" if cand_sel else "evaluation.test_results.log_loss"
        fails.append(
            f"{label}: test log loss rose from {prev_ll:.4f} to {cand_test_ll:.4f} "
            f"(> {MAX_TEST_LOG_LOSS_INCREASE}, expected <= {prev_ll + MAX_TEST_LOG_LOSS_INCREASE:.4f})"
        )


# ---------------------------------------------------------------------------
# Public entrypoints
# ---------------------------------------------------------------------------
def check(
    meta: dict,
    evaluation: dict,
    prev_meta: dict | None = None,
    prev_eval: dict | None = None,
    *,
    round_split: Any = _UNSET,
) -> list[str]:
    """Return a list of human-readable failures (empty = pass)."""
    fails: list[str] = []

    meta_ok = isinstance(meta, dict)
    if not meta_ok:
        fails.append(f"meta: got {type(meta).__name__} ({_describe(meta)}), expected object")
    eval_ok = isinstance(evaluation, dict)
    if not eval_ok:
        fails.append(f"evaluation: got {type(evaluation).__name__} ({_describe(evaluation)}), expected object")

    n_fights: int | None = None
    n_binary: int | None = None
    latest_date: date | None = None
    meta_periods: dict[str, dict[str, Any]] | None = None
    refit_on_all_data: bool | None = None

    if meta_ok:
        n_fights, n_binary, latest_date = _check_data_source(meta, fails)
        meta_periods = _check_periods(meta, "meta.periods", latest_date, n_binary, n_fights, fails)
        refit_on_all_data = _check_production_fit(meta, latest_date, n_fights, meta_periods, fails)

    winner: dict[str, Any] = {
        "selected_model": None,
        "selected_row": None,
        "test_log_loss": None,
        "test_n": None,
        "validation_calibration_method": None,
    }
    eval_periods: dict[str, dict[str, Any]] | None = None
    if eval_ok:
        winner = _check_winner_model(evaluation, fails)
        eval_periods = _check_periods(evaluation, "evaluation.periods", latest_date, n_binary, n_fights, fails)
        _check_method_model(
            evaluation,
            winner["test_n"],
            eval_periods if eval_periods is not None else meta_periods,
            latest_date,
            refit_on_all_data,
            n_binary,
            n_fights,
            fails,
        )

    if meta_ok and eval_ok:
        _check_metadata_consistency(meta, winner, meta_periods, eval_periods, fails)
        fails.extend(validate_calibration_protocol(meta, evaluation))

    if round_split is not _UNSET:
        fails.extend(validate_round_split(round_split, field_prefix="round_split.json"))

    if prev_meta is not None or prev_eval is not None:
        _check_previous_release(
            prev_meta,
            prev_eval,
            n_fights,
            latest_date,
            winner["selected_model"],
            winner["test_log_loss"],
            fails,
        )

    return fails


def check_release(models_dir: Path = MODELS_DIR, previous_dir: Path | None = None) -> list[str]:
    """Validate a complete release directory (artifacts, JSON schemas, metrics, optional previous release)."""
    fails = validate_release_artifacts(models_dir)
    if not models_dir.exists() or not models_dir.is_dir():
        return fails

    meta_path = models_dir / "model_metadata.json"
    eval_path = models_dir / "evaluation.json"
    split_path = models_dir / "round_split.json"

    meta = (
        _load_json_object(meta_path, "model_metadata.json", fails)
        if meta_path.is_file() and meta_path.stat().st_size > 0
        else None
    )
    evaluation = (
        _load_json_object(eval_path, "evaluation.json", fails)
        if eval_path.is_file() and eval_path.stat().st_size > 0
        else None
    )
    split_data = (
        _load_json_object(split_path, "round_split.json", fails)
        if split_path.is_file() and split_path.stat().st_size > 0
        else None
    )

    prev_meta: dict | None = None
    prev_eval: dict | None = None
    if previous_dir is not None:
        if not previous_dir.exists() or not previous_dir.is_dir():
            fails.append(f"previous_dir: {previous_dir} does not exist or is not a directory")
        else:
            prev_meta = _load_json_object(
                previous_dir / "model_metadata.json", "previous_dir/model_metadata.json", fails
            )
            prev_eval = _load_json_object(
                previous_dir / "evaluation.json", "previous_dir/evaluation.json", fails
            )

    if meta is not None and evaluation is not None:
        compare_prev = previous_dir is not None and prev_meta is not None and prev_eval is not None
        fails.extend(
            check(
                meta,
                evaluation,
                prev_meta if compare_prev else None,
                prev_eval if compare_prev else None,
                round_split=split_data if split_data is not None else _UNSET,
            )
        )
    elif split_data is not None:
        fails.extend(validate_round_split(split_data, field_prefix="round_split.json"))

    return fails


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="models/ directory containing the candidate release artifacts",
    )
    ap.add_argument(
        "--previous-dir",
        type=Path,
        help="models/ directory of the currently committed model",
    )
    args = ap.parse_args(argv)
    fails = check_release(args.models_dir, args.previous_dir)
    for f in fails:
        print(f"[quality_gate] FAIL: {f}")
    if fails:
        sys.exit(1)
    print("[quality_gate] pass")


if __name__ == "__main__":
    main()
