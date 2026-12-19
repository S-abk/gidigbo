"""Internal consistency of winner calibration evidence. No models or data required."""
from __future__ import annotations

import math
import re
import sys
from datetime import date
from itertools import pairwise

# Freeze the v1 contract independently of both the report and the training stack.
_PROTOCOL = "evaluation.calibration_protocol"
_BASE = "2001-01-01"
_CALIBRATION = "2022-01-01"
_EDGES = ("2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01")
_MARGIN = 0.002
_CLIP_LOW = 1e-6
_CLIP_HIGH = 1 - _CLIP_LOW
# The winning probability is p or 1-p. Evaluate both orientations since
# subtraction in binary64 need not recover the opposite clipping endpoint.
_MIN_LOSS = min(-math.log(_CLIP_HIGH), -math.log1p(-_CLIP_LOW))
_MAX_LOSS = -math.log(min(_CLIP_LOW, 1 - _CLIP_HIGH))
# Allow a few dozen last-place units for log, pairwise summation and division
# at each endpoint separately. These limits never enter selection decisions.
_LOWER_BOUND = _MIN_LOSS - 64 * math.ulp(_MIN_LOSS)
_UPPER_BOUND = _MAX_LOSS + 64 * math.ulp(_MAX_LOSS)
_BACKENDS = {
    "logistic_regression": ("LogisticRegression",),
    "random_forest": ("RandomForestClassifier",),
    "xgboost": ("XGBClassifier", "HistGradientBoostingClassifier"),
}
_METHODS = ("none", "sigmoid")
_FAMILY_MARKERS = ("estimator_backend", "calibration_fold_log_loss", "pooled_fight_ids_sha256")
_RULE = (
    "minimize pooled forward-only validation log loss per fight for each family "
    "(exact calibration ties prefer none), then choose the lowest loss in grid order "
    "and prefer logistic regression if its excess loss is strictly below 0.002"
)
# Float64 means grouped by fold can differ from the single pooled reduction
# in the last bits. Use the published full-precision loss check only here.
_LOSS_ABS_TOL = 1e-12


class _Invalid(ValueError):
    """First broken invariant in the protocol, with its JSON path."""


def _object(value: object, path: str) -> dict:
    if not isinstance(value, dict):
        raise _Invalid(f"{path}: expected an object")
    return value


def _folds(value: object, path: str) -> list:
    if not isinstance(value, list) or len(value) != len(_EDGES) - 1:
        raise _Invalid(f"{path}: expected {len(_EDGES) - 1} folds in scoring order")
    return value


def _expect(obj: dict, path: str, **fields) -> None:
    for key, expected in fields.items():
        actual = obj.get(key)
        if type(actual) is not type(expected) or actual != expected:
            raise _Invalid(f"{path}.{key}: expected {expected!r}")


def _day(value: object, path: str) -> str:
    if isinstance(value, str):
        try:
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
    raise _Invalid(f"{path}: expected a valid YYYY-MM-DD date")


def _population(value: object, path: str, lower: str, upper: str, seen: dict[str, str]) -> dict:
    pop = _object(value, path)
    start = _day(pop.get("start"), f"{path}.start")
    end = _day(pop.get("end"), f"{path}.end")
    if not lower <= start <= end < upper:
        raise _Invalid(f"{path}: expected {lower} <= start <= end < {upper}")
    for key in ("n_fights", "n_events"):
        n = pop.get(key)
        # The planner counts members of Python collections with len().
        if type(n) is not int or not 1 <= n <= sys.maxsize:
            raise _Invalid(f"{path}.{key}: expected a positive integer population size")
    if pop["n_events"] > pop["n_fights"] or (start != end and pop["n_events"] < 2):
        raise _Invalid(f"{path}.n_events: inconsistent with observed dates or n_fights")
    digest = pop.get("fight_ids_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise _Invalid(f"{path}.fight_ids_sha256: expected a lowercase SHA-256 digest")
    if digest in seen:
        raise _Invalid(f"{path}.fight_ids_sha256: must differ from {seen[digest]}.fight_ids_sha256")
    seen[digest] = path
    return pop


def _schedule(protocol: dict) -> tuple[dict, dict, list[int]]:
    """Reconcile disjoint windows and return the observed train/validation splits and weights."""
    _expect(protocol, _PROTOCOL, version="forward_pooled_v1",
            metric="pooled natural log loss per fight", direction="minimize",
            pooling="one equal weight per scored fight across all folds",
            tie_break="prefer none on exact equality", probability_clip=[_CLIP_LOW, _CLIP_HIGH],
            family_order=list(_BACKENDS), simplicity_margin=_MARGIN,
            base_start=_BASE, calibration_start=_CALIBRATION, min_calibration_fights=1,
            initial_history="folds[0].calibration")
    # All eight v1 populations differ. The initial-history and family pool
    # references point to existing populations and are checked separately.
    seen: dict[str, str] = {}
    base = _population(protocol.get("base"), f"{_PROTOCOL}.base", _BASE, _CALIBRATION, seen)
    folds = _folds(protocol.get("folds"), f"{_PROTOCOL}.folds")
    scores = []
    history = {}
    for i, (lower, upper) in enumerate(pairwise(_EDGES)):
        path = f"{_PROTOCOL}.folds[{i}]"
        fold = _object(folds[i], path)
        _expect(fold, path, scoring_start=lower, scoring_end_exclusive=upper)
        fit = _population(fold.get("calibration"), f"{path}.calibration", _CALIBRATION, lower, seen)
        score = _population(fold.get("scoring"), f"{path}.scoring", lower, upper, seen)
        if history:
            _expect(fit, f"{path}.calibration", **history)
        # Each event has one date, so counts add across disjoint windows.
        history = dict(start=fit["start"], end=score["end"],
                       n_fights=fit["n_fights"] + score["n_fights"],
                       n_events=fit["n_events"] + score["n_events"])
        scores.append(score)

    pool = _population(protocol.get("pooled"), f"{_PROTOCOL}.pooled", _EDGES[0], _EDGES[-1], seen)
    weights = [s["n_fights"] for s in scores]
    _expect(pool, f"{_PROTOCOL}.pooled", start=scores[0]["start"], end=scores[-1]["end"],
            n_fights=sum(weights), n_events=sum(s["n_events"] for s in scores))
    fields = ("start", "end", "n_fights")
    train = {key: base[key] for key in fields}
    validation = {key: history[key] for key in fields}
    return train, validation, weights


def _loss(value: object, path: str) -> float:
    # Compare before conversion so even integers too large for float fail cleanly.
    if type(value) not in (int, float) or not _LOWER_BOUND <= value <= _UPPER_BOUND:
        raise _Invalid(f"{path}: expected clipped log loss in [{_LOWER_BOUND}, {_UPPER_BOUND}]")
    return value


def _losses(value: object, path: str) -> dict:
    pair = _object(value, path)
    if pair.keys() != set(_METHODS):
        raise _Invalid(f"{path}: expected exactly none and sigmoid losses")
    return {method: _loss(pair[method], f"{path}.{method}") for method in _METHODS}


def _family(entry: dict, family: str, weights: list[int], digest: str) -> tuple[str, float]:
    path = f"evaluation.validation[{family}]"
    if entry.get("estimator_backend") not in _BACKENDS[family]:
        raise _Invalid(f"{path}.estimator_backend: expected one of {_BACKENDS[family]}")
    _expect(entry, path, pooled_fight_ids_sha256=digest)
    fold_path = f"{path}.calibration_fold_log_loss"
    folds = _folds(entry.get("calibration_fold_log_loss"), fold_path)
    pairs = [_losses(row, f"{fold_path}[{i}]") for i, row in enumerate(folds)]
    pooled_path = f"{path}.calibration_crossfit_log_loss"
    pooled = _losses(entry.get("calibration_crossfit_log_loss"), pooled_path)
    for method in _METHODS:
        try:
            mean = math.fsum(row[method] * n for row, n in zip(pairs, weights, strict=True)) / sum(weights)
        except OverflowError:
            raise _Invalid(f"{fold_path}.{method}: weighted loss overflow") from None
        if not math.isclose(pooled[method], mean, rel_tol=0, abs_tol=_LOSS_ABS_TOL):
            raise _Invalid(f"{pooled_path}.{method}: expected fight-weighted fold loss {mean!r}")

    # Compare the stored means directly, never rounded or reconstructed means.
    method = "sigmoid" if pooled["sigmoid"] < pooled["none"] else "none"
    _expect(entry, path, calibration_method=method)
    selected_path = f"{path}.validation_log_loss_crossfit"
    if _loss(entry.get("validation_log_loss_crossfit"), selected_path) != pooled[method]:
        raise _Invalid(f"{selected_path}: expected the exact pooled {method} loss")
    return method, pooled[method]


def _validate_forward(meta: dict, ev: dict) -> None:
    protocol = _object(ev["calibration_protocol"], _PROTOCOL)
    train, validation, weights = _schedule(protocol)
    if "selection_rule" in ev:
        _expect(ev, "evaluation", selection_rule=_RULE)
    for name, report in (("evaluation", ev), ("meta", meta)):
        path = f"{name}.periods"
        periods = _object(report.get("periods"), path)
        _expect(periods, path, min_train_date=_BASE)
        for split, expected in (("train", train), ("validation", validation)):
            field = f"{path}.{split}"
            _expect(_object(periods.get(split), field), field, **expected)
        test = _object(periods.get("test"), f"{path}.test")
        if _day(test.get("start"), f"{path}.test.start") < _EDGES[-1]:
            raise _Invalid(f"{path}.test.start: expected protected test on or after {_EDGES[-1]}")

    entries = _object(ev.get("validation"), "evaluation.validation")
    if entries.keys() != _BACKENDS.keys():
        raise _Invalid(f"evaluation.validation: expected exactly {list(_BACKENDS)}")
    results = {}
    for family in _BACKENDS:
        entry = _object(entries[family], f"evaluation.validation[{family}]")
        results[family] = _family(entry, family, weights, protocol["pooled"]["fight_ids_sha256"])

    best = min(_BACKENDS, key=lambda family: results[family][1])
    if results["logistic_regression"][1] - results[best][1] < _MARGIN:
        best = "logistic_regression"
    method = results[best][0]
    _expect(ev, "evaluation", selected_model=best)
    # The logistic classifier is the final step of the serialized estimator.
    estimator = "Pipeline" if best == "logistic_regression" else entries[best]["estimator_backend"]
    _expect(meta, "meta", model_type=best, estimator_class=estimator, calibration_method=method)
    fit = _object(meta.get("production_fit"), "meta.production_fit")
    _expect(fit, "meta.production_fit", calibration=method)


def _forward_marker(meta: dict, evaluation: dict) -> str | None:
    rule = evaluation.get("selection_rule")
    if isinstance(rule, str) and "forward" in rule.casefold():
        return "evaluation.selection_rule"
    # A misplaced protocol or flattened evidence is not a legacy report either.
    for path, obj in (("evaluation", evaluation), ("meta", meta)):
        for key in ("calibration_protocol", "calibration_protocol_version", "initial_history", *_FAMILY_MARKERS):
            if key in obj:
                return f"{path}.{key}"
        if obj.get("version") == "forward_pooled_v1":
            return f"{path}.version"
    entries = evaluation.get("validation")
    if isinstance(entries, dict):
        for family, entry in entries.items():
            if isinstance(entry, dict):
                for key in _FAMILY_MARKERS:
                    if key in entry:
                        return f"evaluation.validation[{family}].{key}"
    return None


def validate_calibration_protocol(meta: dict, evaluation: dict) -> list[str]:
    """Augment the common quality checks, preserving unversioned legacy evidence."""
    if "calibration_protocol" not in evaluation:
        marker = _forward_marker(meta, evaluation)
        return [f"{_PROTOCOL}: missing for {marker}"] if marker else []
    try:
        _validate_forward(meta, evaluation)
    except _Invalid as exc:
        return [str(exc)]
    return []
