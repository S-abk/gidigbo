"""Synthetic contracts for the in-memory selector. No model or dataset fixtures."""

from dataclasses import FrozenInstanceError, replace
from datetime import date
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from src import calibration_selection as selection
from src.chronological_benchmark import BenchmarkConfig, plan_benchmark
from src.evaluate import metrics
from src.features import MODEL_FEATURES, orientation_flip
from src.modeling import Calibrator, FightModel, swap
from src.train import mirrored_raw


class Frozen:
    classes_ = np.array([0, 1])
    calls = 0

    def predict_proba(self, x):
        self.calls += 1  # Even prediction caches must stay off the caller's estimator.
        assert list(x) == MODEL_FEATURES
        z = .7 + x.height_in_diff.to_numpy() / 3
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def fit(self, *args):
        pytest.fail("base fit")


@pytest.fixture
def case():
    rows = []
    for day, n in [("2021-01-01", 2), ("2022-01-01", 4), ("2022-07-01", 2),
                   ("2023-01-01", 3), ("2023-07-01", 5), ("2024-01-01", 1)]:
        for i in range(n):
            rows.append((f"{day}-{i}", day + ("a" if i < 2 else "b"), day, True))
    rows.extend([("draw", "2022-07-01a", "2022-07-01", False), ("old", "old", "1999-01-01", True)])
    meta = pd.DataFrame(rows, columns=["fight_id", "event", "event_date", "is_binary"])
    plan = plan_benchmark(meta, BenchmarkConfig())
    base = meta.iloc[:2, :3].copy()
    x = meta.iloc[2:16, :3].copy().reset_index(drop=True)
    x[MODEL_FEATURES] = 0.
    x["height_in_diff"] = np.arange(1., len(x) + 1)
    x["min_prior_fights"] = 2.
    x["fighter_a_id"], x["fighter_b_id"] = "a", "b"
    x["label"] = [0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1]
    flip = orientation_flip(x.fight_id)
    meta.loc[2:15, "fighter_1_id"] = np.where(flip, "b", "a")
    meta.loc[2:15, "fighter_2_id"] = np.where(flip, "a", "b")
    meta.loc[2:15, "winner_side"] = np.where(flip == x.label, 2, 1)
    return dict(model=FightModel("any", {}, Frozen()), features=x, metadata=meta,
                base_training=base, expected_plan=plan)


def set_labels(case, indices, value):
    x, meta = case["features"], case["metadata"]
    x.loc[indices, "label"] = value
    changed = meta.fight_id.isin(x.loc[indices, "fight_id"])
    meta.loc[changed, "winner_side"] = np.where(orientation_flip(meta.loc[changed, "fight_id"]) == value, 2, 1)


def test_expanding_paired_replay_and_independent_loss(case, monkeypatch):
    fits = []
    original = Calibrator.fit

    def record(self, p, y):
        fits.append((self, p.copy(), y.copy()))
        return original(self, p, y)

    monkeypatch.setattr(Calibrator, "fit", record)
    result = selection.select_forward_calibration(**case)
    plan = case["expected_plan"]
    assert result.plan == plan and result.family == "any"
    assert plan.base.max_date < plan.folds[0].calibration.min_date
    assert tuple(r.fight for r in result.predictions) == plan.pooled.fights
    assert (plan.pooled.fight_count, plan.pooled.event_count) == (10, 5)
    assert len(fits) == len({id(c) for c, _, _ in fits}) == 3
    table = case["features"].set_index("fight_id")
    model = case["model"]
    totals = [[], []]
    for i, (fold, (cal, raw, y), losses) in enumerate(zip(plan.folds, fits, result.fold_losses, strict=True)):
        assert cal.method == "sigmoid"
        assert fold.calibration.fight_count == [4, 6, 9][i]
        assert fold.scoring.fight_count == [2, 3, 5][i]
        assert fold.calibration.max_date < fold.scoring.min_date
        assert not set(fold.calibration.fight_ids).intersection(fold.scoring.fight_ids)
        assert not {f.event for f in fold.calibration.fights}.intersection(f.event for f in fold.scoring.fights)
        if i:
            prior = plan.folds[i - 1]
            assert fold.calibration.fights == prior.calibration.fights + prior.scoring.fights
        history = table.loc[list(fold.calibration.fight_ids)]
        np.testing.assert_array_equal(y, np.r_[history.label, 1 - history.label])
        np.testing.assert_array_equal(raw, np.r_[model.raw_proba(history), model.raw_proba(swap(history))])
        score = table.loc[list(fold.scoring.fight_ids)]
        rows = [r for r in result.predictions if r.fold == i + 1]
        assert tuple(r.fight for r in rows) == fold.scoring.fights
        assert [r.label for r in rows] == list(score.label)
        ab, ba = model.raw_proba(score), model.raw_proba(swap(score))
        p = (ab + 1 - ba) / 2
        q = (cal.transform(ab) + 1 - cal.transform(ba)) / 2
        assert not np.allclose(q, cal.transform(p))
        for j, (method, expected) in enumerate([("none", p), ("sigmoid", q)]):
            got = [getattr(r, method) for r in rows]
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)
            reverse = FightModel("any", {}, Frozen(), cal if j else None).predict_proba_symmetric(swap(score))
            np.testing.assert_allclose(got + reverse, 1, rtol=0, atol=1e-12)
            terms = [-math.log(v if label else 1 - v) for v, label in zip(expected, score.label, strict=True)]
            assert getattr(losses, method) == pytest.approx(math.fsum(terms) / len(rows), abs=1e-14)
            totals[j].extend(terms)
    for method, terms in zip(("none", "sigmoid"), totals, strict=True):
        pooled = getattr(result.pooled, method)
        assert pooled == pytest.approx(math.fsum(terms) / 10, abs=1e-14)
        assert pooled != pytest.approx(np.mean([getattr(f, method) for f in result.fold_losses]))
    assert result.pooled.improvement == result.pooled.none - result.pooled.sigmoid


def test_future_labels_cannot_affect_earlier_scores_or_current_predictions(case):
    first = selection.select_forward_calibration(**case)
    set_labels(case, [9, 10, 11, 12, 13], 0)
    second = selection.select_forward_calibration(**case)
    assert first.fold_losses[:2] == second.fold_losses[:2]
    assert first.fold_losses[2] != second.fold_losses[2]
    assert [(r.none, r.sigmoid) for r in first.predictions] == [(r.none, r.sigmoid) for r in second.predictions]


def test_deterministic_immutable_no_writes(case, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def reject_write(*args, **kwargs):
        pytest.fail("unexpected artifact write")

    monkeypatch.setattr(joblib, "dump", reject_write)
    monkeypatch.setattr(Path, "write_text", reject_write)
    monkeypatch.setattr(Path, "write_bytes", reject_write)
    model = case["model"]
    base, cal = model.estimator, model.calibrator
    frames = {k: v.copy() for k, v in case.items() if isinstance(v, pd.DataFrame)}
    result = selection.select_forward_calibration(**case)
    for key, original in frames.items():
        pd.testing.assert_frame_equal(case[key], original)
        case[key] = original.sample(frac=1, random_state=12)
        case[key].index = [0] * len(original)
    shuffled = selection.select_forward_calibration(**case)
    assert shuffled == result and hash(shuffled) == hash(result)
    assert model.estimator is base and base.calls == 0 and model.params == {}
    assert model.calibrator is cal and cal.method == "none" and cal._model is None
    assert not list(tmp_path.iterdir())
    for obj, key in [(result, "family"), (result.pooled, "none"), (result.predictions[0], "label"),
                     (result.plan.base.fights[0], "event")]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, key, None)


def test_explicit_config_one_fold_without_supplied_plan(case):
    case.pop("expected_plan")
    case["config"] = BenchmarkConfig(scoring_edges=(date(2022, 7, 1), date(2023, 1, 1)))
    case["features"] = case["features"].iloc[:6]
    result = selection.select_forward_calibration(**case)
    assert result.plan.config == case["config"]
    assert result.fold_losses == (result.pooled,)
    assert len(result.predictions) == 2


class Float32Tree:
    classes_ = np.array([0, 1])

    def predict_proba(self, x):
        h = x.height_in_diff.to_numpy()
        v = np.where(abs(h) == 6, np.float32(.500337), np.float32(.5005))
        p = np.where(h > 0, v, 1 - v).astype(np.float32)
        return np.column_stack([1 - p, p])


@pytest.fixture
def one_fold(case):
    case.pop("expected_plan")
    case["config"] = BenchmarkConfig(scoring_edges=(date(2022, 7, 1), date(2023, 1, 1)))
    case["features"] = case["features"].iloc[:6].copy()
    case["model"] = FightModel("xgboost", {}, Float32Tree())
    return case


def native_fold(model, table):
    raw, labels = mirrored_raw(model, table.iloc[:4])
    cal = Calibrator("sigmoid").fit(raw, labels)
    candidate = FightModel(model.kind, {}, model.estimator, cal)
    score = table.iloc[4:]
    predictions = (model.predict_proba_symmetric(score), candidate.predict_proba_symmetric(score))
    return raw, labels, cal, predictions


def test_float32_near_half_native_selection(one_fold):
    table = one_fold["features"]
    _, _, _, predictions = native_fold(one_fold["model"], table)
    y = table.label.to_numpy()[4:]
    identity, sigmoid = [metrics(y, p)["log_loss"] for p in predictions]
    result = selection.select_forward_calibration(**one_fold)
    assert result.method == ("sigmoid" if sigmoid < identity else "none")
    for method, p in zip(("none", "sigmoid"), predictions, strict=True):
        np.testing.assert_array_equal([getattr(r, method) for r in result.predictions], p)
        assert getattr(result.pooled, method) == metrics(y, p.astype(np.float64))["log_loss"]


class Grid(Frozen):
    """One pair of independent oriented probabilities per fixture fight."""

    def __init__(self, forward, reverse, dtype=np.float32):
        self.values = np.array([forward, reverse], dtype=dtype)

    def predict_proba(self, x):
        self.calls += 1
        h = x.height_in_diff.to_numpy(dtype=int)
        p = self.values[(h < 0).astype(int), abs(h) - 1]
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("forward,reverse", [
    pytest.param([.21, .42, .63, .84, .3, .7], [.91, .8, .61, .2, .34, .1], id="asymmetric"),
    pytest.param([.75] * 6, [.4] * 6, id="discrete"),
    pytest.param([0, 1, 1e-7, 1 - 1e-7, 1e-7, 1 - 1e-7],
                 [1, 0, 1 - 1e-7, 1e-7, 1 - 1e-7, 1e-7], id="endpoints"),
])
def test_native_grid_fit_and_predictions(one_fold, dtype, forward, reverse, monkeypatch):
    table = one_fold["features"]
    model = one_fold["model"]
    model.estimator = Grid(forward, reverse, dtype)
    raw, labels, cal, predictions = native_fold(model, table)
    assert raw.dtype == predictions[0].dtype == dtype
    calls = model.estimator.calls
    fit, transform = Calibrator.fit, Calibrator.transform
    transformed = set()

    def check_fit(self, p, y):
        np.testing.assert_array_equal(p, raw, strict=True)
        np.testing.assert_array_equal(y, labels)
        fit(self, p, y)
        np.testing.assert_array_equal(self._model.coef_, cal._model.coef_)
        np.testing.assert_array_equal(self._model.intercept_, cal._model.intercept_)
        return self

    def check_transform(self, p):
        assert p.dtype == dtype
        transformed.add(self.method)
        return transform(self, p)

    monkeypatch.setattr(Calibrator, "fit", check_fit)
    monkeypatch.setattr(Calibrator, "transform", check_transform)
    result = selection.select_forward_calibration(**one_fold)
    assert transformed == {"none", "sigmoid"}
    assert selection.select_forward_calibration(**one_fold) == result
    assert model.estimator.calls == calls and model.calibrator._model is None
    np.testing.assert_array_equal([(r.none, r.sigmoid) for r in result.predictions],
                                  np.column_stack(predictions))
    losses = [metrics(table.label.to_numpy()[4:], p.astype(np.float64))["log_loss"] for p in predictions]
    assert result.pooled == selection.LogLosses(*losses)
    assert result.fold_losses == (result.pooled,)
    assert result.method == ("sigmoid" if losses[1] < losses[0] else "none")


@pytest.mark.parametrize("value,method", [(.5, "none"), (.3, "sigmoid")])
def test_float32_reversal_and_tiny_loss_difference(one_fold, value, method):
    # Identical .3 inputs give a native symmetric mean one float32 step below .5.
    # With opposite labels the excess loss is real but disappears in float32.
    model = one_fold["model"]
    model.estimator = Grid([value] * 6, [value] * 6)
    score = one_fold["features"].iloc[4:]
    p = model.predict_proba_symmetric(score)
    reverse = model.predict_proba_symmetric(swap(score))
    result = selection.select_forward_calibration(**one_fold)
    assert result.method == method
    np.testing.assert_array_equal([r.none for r in result.predictions], p)
    assert all(r.sigmoid == .5 for r in result.predictions)
    if value == .5:
        assert result.pooled.improvement == 0
    else:
        assert 1e-12 < abs(float(p[0]) + float(reverse[0]) - 1) <= np.finfo(np.float32).eps
        assert 0 < result.pooled.improvement < 1e-12


@pytest.mark.parametrize("dtype,delta", [(np.float32, 2e-7), (np.float64, 2e-12)])
def test_small_reversal_violation(one_fold, monkeypatch, dtype, delta):
    original = FightModel.predict_proba_symmetric
    one_fold["model"].estimator = Grid([.5] * 6, [.5] * 6, dtype)

    def corrupt(self, x):
        p = original(self, x)
        if x.height_in_diff.iloc[0] < 0:
            p[0] += delta
        return p

    monkeypatch.setattr(FightModel, "predict_proba_symmetric", corrupt)
    with pytest.raises(ValueError, match="reversal"):
        selection.select_forward_calibration(**one_fold)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1e-8, 1.0000001, .5000002])
def test_invalid_float32_binary_row(one_fold, monkeypatch, bad):
    def corrupt(self, x):
        p = np.full((len(x), 2), .5, dtype=np.float32)
        p[0, 0] = bad
        return p

    monkeypatch.setattr(Float32Tree, "predict_proba", corrupt)
    with pytest.raises(ValueError, match="probabilities"):
        selection.select_forward_calibration(**one_fold)


@pytest.mark.parametrize("fault", ["reverse", "overlap", "repeat", "order", "omitted", "protected",
                                    "event", "config", "invalid config", "empty"])
def test_forged_schedule_rejected_before_prediction(case, fault, monkeypatch):
    plan = case["expected_plan"]
    first, second, third = plan.folds
    if fault == "reverse":
        object.__setattr__(second, "scoring", first.calibration)
    elif fault == "overlap":
        object.__setattr__(first, "calibration", second.calibration)
    elif fault == "repeat":
        plan = replace(plan, folds=(first, first, third))
    elif fault == "order":
        plan = replace(plan, pooled=replace(plan.pooled, fights=plan.pooled.fights[::-1]))
    elif fault == "omitted":
        plan = replace(plan, folds=(first, third))
    elif fault == "protected":
        plan = replace(plan, folds=(first, second, replace(third, scoring=plan.protected)))
    elif fault == "event":
        object.__setattr__(first.scoring.fights[0], "event", "wrong")
    elif fault == "config":
        plan = replace(plan, config=replace(plan.config, min_calibration_fights=2))
    elif fault == "invalid config":
        object.__setattr__(plan.config, "scoring_edges", plan.config.scoring_edges[::-1])
        case["config"] = plan.config
    else:
        plan = replace(plan, folds=())
    monkeypatch.setattr(Frozen, "predict_proba", lambda *_: pytest.fail("unexpected prediction"))
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**{**case, "expected_plan": plan})


@pytest.mark.parametrize("frame", ["metadata", "features", "base_training"])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "bad ID", "event", "date", "same event"])
def test_invalid_joins(case, frame, fault):
    df = case[frame]
    if fault == "missing":
        case[frame] = df.iloc[1:]
    elif fault == "duplicate":
        case[frame] = pd.concat([df, df.iloc[:1]])
    else:
        column, value = {"bad ID": ("fight_id", None), "event": ("event", "wrong"),
                         "date": ("event_date", "2022-07-01"), "same event": ("event", "2023-01-01a")}[fault]
        df.loc[0, column] = value
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("extra", ["old", "draw", "2024-01-01-0", "2021-01-01-0"])
def test_excluded_feature_rows_never_predicted(case, extra, monkeypatch):
    row = case["features"].iloc[:1].copy()
    columns = ["fight_id", "event", "event_date"]
    row[columns] = case["metadata"].loc[case["metadata"].fight_id == extra, columns].to_numpy()
    case["features"] = pd.concat([case["features"], row])
    monkeypatch.setattr(Frozen, "predict_proba", lambda *_: pytest.fail("unexpected prediction"))
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("frame,column", [("features", MODEL_FEATURES[0]), ("features", "label"),
                                          ("base_training", "fight_id"), ("metadata", "winner_side")])
@pytest.mark.parametrize("duplicate", [False, True])
def test_required_columns(case, frame, column, duplicate):
    df = case[frame]
    case[frame] = pd.concat([df, df[[column]]], axis=1) if duplicate else df.drop(columns=column)
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("column,bad", [("label", v) for v in [2, -1, .5, np.nan, "1", 1]] +
                         [(MODEL_FEATURES[-1], v) for v in [np.inf, -np.inf, np.nan, "1", 1j]] +
                         [("fighter_a_id", "b"), ("fighter_b_id", "unknown"), ("winner_side", 3),
                          ("fighter_1_id", ""), ("fighter_2_id", None)])
def test_invalid_features_and_orientation(case, column, bad):
    df = case["features"] if column in case["features"] else case["metadata"]
    values = df[column].tolist()
    values[0 if df is case["features"] else 2] = bad
    df[column] = values
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("history_label,winner", [(1, "sigmoid"), (0, "none")])
def test_genuine_wins_with_discrete_probabilities(case, history_label, winner, dtype, monkeypatch):
    def discrete(self, x):
        p = np.where(x.height_in_diff > 0, .75, .4).astype(dtype)
        return np.column_stack([1 - p, p])

    monkeypatch.setattr(Frozen, "predict_proba", discrete)
    set_labels(case, range(4), history_label)
    set_labels(case, range(4, 14), 1)
    result = selection.select_forward_calibration(**case)
    assert result.method == winner
    assert result.pooled.improvement * (1 if winner == "sigmoid" else -1) > 0


def test_extreme_probabilities_clipped_only_for_loss(case, monkeypatch):
    def extreme(self, x):
        p = (x.height_in_diff.to_numpy() > 0).astype(np.float32)
        return np.column_stack([1 - p, p])

    monkeypatch.setattr(Frozen, "predict_proba", extreme)
    result = selection.select_forward_calibration(**case)
    assert all(r.none == 1 for r in result.predictions)
    terms = [-math.log(1 - 1e-6 if r.label else 1 - (1 - 1e-6)) for r in result.predictions]
    assert result.pooled.none == pytest.approx(math.fsum(terms) / 10, abs=1e-14)


@pytest.mark.parametrize("delta,selected", [(0., "none"), (1e-12, "sigmoid"), (-1e-12, "none")])
def test_exact_tie_and_tiny_differences(case, delta, selected, monkeypatch):
    set_labels(case, range(4, 14), 1)

    def transform(self, p):
        return p if self.method == "none" else p + delta * np.sign(p - .5)

    monkeypatch.setattr(Calibrator, "transform", transform)
    result = selection.select_forward_calibration(**case)
    assert result.method == selected
    assert abs(result.pooled.improvement) < 1e-10
    assert np.sign(result.pooled.improvement) == np.sign(delta)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic", "hidden fit", "classes", "schema"])
def test_invalid_reference(case, method):
    model = case["model"]
    if method == "hidden fit":
        model.calibrator._model = object()
    elif method == "classes":
        model.estimator.classes_ = np.array([1, 0])
    elif method == "schema":
        model.estimator.feature_names_in_ = np.array(MODEL_FEATURES[::-1])
    else:
        model.calibrator = Calibrator(method)
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("fault", ["nan", "inf", "range", "missing", "rank", "extra", "sum", "complex"])
def test_invalid_raw_output(case, fault, monkeypatch):
    def corrupt(self, x):
        p = np.full((len(x), 2), .5)
        if fault in ("nan", "inf", "range", "sum"):
            p[0, 0] = {"nan": np.nan, "inf": np.inf, "range": 1.01, "sum": .01}[fault]
            return p
        return {"missing": p[:-1], "rank": p[:, 0], "extra": p[:, [0, 1, 1]], "complex": p + 1j}[fault]

    monkeypatch.setattr(Frozen, "predict_proba", corrupt)
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("bad", [np.nan, -np.inf, -.01, 1.01, "shape"])
def test_invalid_calibrated_orientation_before_averaging(case, bad, monkeypatch):
    def transform(self, p):
        if self.method == "none":
            return p
        return p[:, None] if bad == "shape" else np.full_like(p, bad)

    monkeypatch.setattr(Calibrator, "transform", transform)
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


def test_reversal_violation(case, monkeypatch):
    original = FightModel.predict_proba_symmetric
    monkeypatch.setattr(FightModel, "predict_proba_symmetric", lambda self, x: original(self, x) * .9)
    with pytest.raises(ValueError, match="reversal"):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("fault", ["labels", "features"])
def test_mirroring_corruption(case, monkeypatch, fault):
    original = selection.mirror

    def corrupt(x, y):
        features, labels = original(x, y)
        if fault == "labels":
            labels[-1] = labels[len(y) - 1]
        else:
            features.loc[len(x), "min_prior_fights"] += 1
        return features, labels

    monkeypatch.setattr(selection, "mirror", corrupt)
    with pytest.raises(ValueError):
        selection.select_forward_calibration(**case)


@pytest.mark.parametrize("fault", ["exception", "warning", "iteration", "classes", "coef", "intercept", "fallback"])
def test_failed_sigmoid_aborts_selection(case, monkeypatch, fault):
    original = Calibrator.fit

    def fail(self, p, y):
        if fault == "exception":
            raise RuntimeError("fit failed")
        if fault == "warning":
            warnings.warn("iteration limit", ConvergenceWarning)
        if fault == "fallback":
            return Calibrator()
        original(self, p, y)
        if fault == "iteration":
            self._model.n_iter_[0] = self._model.max_iter
        elif fault == "classes":
            self._model.classes_ = np.array([1])
        elif fault == "coef":
            self._model.coef_[0, 0] = np.inf
        elif fault == "intercept":
            self._model.intercept_[0] = np.nan
        return self

    monkeypatch.setattr(Calibrator, "fit", fail)
    with pytest.raises((ValueError, RuntimeError, ConvergenceWarning)):
        selection.select_forward_calibration(**case)


def test_balanced_history_can_converge_at_initial_parameters(case):
    set_labels(case, [3], 0)  # Positive and negative differences both sum to five.
    result = selection.select_forward_calibration(**case)
    assert [r.sigmoid for r in result.predictions[:2]] == pytest.approx([.5, .5])


@pytest.mark.parametrize("frame", ["base_training", "features"])
def test_contradictory_eligibility_without_expected_plan(case, frame):
    case.pop("expected_plan")
    case[frame]["is_binary"] = False
    with pytest.raises(ValueError, match="binary"):
        selection.select_forward_calibration(**case)


def test_swapping_base_and_development_preserves_union_but_is_invalid(case):
    case.pop("expected_plan")
    base, x = case["base_training"], case["features"]
    keys = list(base.columns)
    base.loc[0], x.loc[0, keys] = x.loc[0, keys].copy(), base.loc[0].copy()
    with pytest.raises(ValueError, match="base training"):
        selection.select_forward_calibration(**case)


def test_reached_iteration_limit_linear_solver_vs_fixed_tree_count(case):
    estimator = case["model"].estimator
    estimator.n_iter_, estimator.max_iter = 5, 5
    estimator.n_jobs = -1
    assert selection.select_forward_calibration(**case).plan == case["expected_plan"]
    assert estimator.n_jobs == -1
    estimator.coef_ = np.ones((1, len(MODEL_FEATURES)))
    with pytest.raises(ValueError, match="unconverged"):
        selection.select_forward_calibration(**case)
