"""No historical model fits or real-data replays in the routine test suite."""

from datetime import date
import hashlib
import json
import random
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from conftest import make_appearances, make_fighters
from src import calibration_experiment as exp
from src.chronological_benchmark import plan_benchmark
from src.features import MODEL_FEATURES
from src.modeling import Calibrator, FightModel, swap


class Frozen:
    """Asymmetric raw logits make the order of calibration and averaging observable."""

    def predict_proba(self, x):
        z = .4 + x["height_in_diff"].to_numpy() / 3
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def fit(self, *args):
        pytest.fail("attempted base fit")


@pytest.fixture
def model():
    return FightModel("logistic_regression", {"C": .01}, Frozen())


@pytest.fixture
def history():
    fights, apps = [], []
    for block, (day, count) in enumerate([
        ("1999-05-01", 1), ("2010-01-01", 1), ("2022-01-01", 4), ("2022-07-01", 3),
        ("2023-01-01", 2), ("2023-07-01", 4), ("2024-01-01", 1),
    ]):
        for i in range(count):
            key = f"{block}-{i}"
            winner = 1 if i in (1, 2) else 2
            a, b = "a", f"b{i}"
            fights.append(dict(fight_id=key, event=str(block), event_date=pd.Timestamp(day),
                               fighter_1_id=a, fighter_2_id=b, fighter_1_name=a, fighter_2_name=b,
                               winner_side=winner, weight_class="Lightweight"))
            for side, fid in enumerate((a, b), 1):
                apps.append((key, fid, day, "W" if winner == side else "L", "DEC", 10))
    f = pd.DataFrame(fights)
    app = make_appearances(apps)
    app["event"] = app.fight_id.str[0]
    fighters = make_fighters(["a", "b0", "b1", "b2", "b3"])
    fighters["height_in"] = [72., 70., 68., 71., 71.]
    return plan_benchmark(f.assign(is_binary=True)), f, app, fighters


@pytest.mark.parametrize("name", ["evaluated_model.joblib", "model.joblib"])
def test_wrong_digest_and_production_rejected_before_loading(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.write_bytes(b"untrusted")
    monkeypatch.setattr(exp.joblib, "load", lambda *_: pytest.fail("unverified deserialization"))
    with pytest.raises(ValueError, match="SHA-256|evaluated_model"):
        exp._load_reference(path)


def test_expanding_fit_preserves_estimator_and_predicts_once_per_fight(history, model, monkeypatch):
    plan, *frames = history
    table = exp._prepare(plan, *frames)
    fits = []
    original = Calibrator.fit

    def record(self, p, y):
        fits.append((self, p.copy(), y.copy()))
        return original(self, p, y)

    monkeypatch.setattr(Calibrator, "fit", record)
    base = model.estimator
    report = exp._replay(plan, table, model)
    assert model.estimator is base and model.calibrator.method == "none"
    assert model.calibrator._model is None and not vars(base)
    assert len(fits) == len({id(c) for c, _, _ in fits}) == 3
    assert tuple(o.fight for o in report.observations) == plan.pooled.fights
    assert len(report.observations) == 9
    for i, (fold, (cal, p, y)) in enumerate(zip(plan.folds, fits, strict=True), 1):
        tr = table.loc[list(fold.calibration.fight_ids)]
        te = table.loc[list(fold.scoring.fight_ids)]
        assert len(tr) == [4, 7, 9][i - 1] and tr.event_date.max() < te.event_date.min()
        assert cal.method == "sigmoid"
        np.testing.assert_equal(p, np.r_[model.raw_proba(tr), model.raw_proba(swap(tr))])
        np.testing.assert_equal(y, np.r_[tr.label, 1 - tr.label])
        rows = [o for o in report.observations if o.fold == i]
        assert tuple(o.fight for o in rows) == fold.scoring.fights
        ref = model.predict_proba_symmetric(te)
        np.testing.assert_equal([r.reference for r in rows], ref)
        expected = (cal.transform(model.raw_proba(te)) + 1 - cal.transform(model.raw_proba(swap(te)))) / 2
        np.testing.assert_allclose([r.candidate for r in rows], expected, atol=1e-15, rtol=0)
        assert not np.allclose(expected, cal.transform(ref))
    assert report.pooled.reference.max_reversal_error < 1e-15
    assert report.pooled.candidate.max_reversal_error < 1e-15
    assert report.pooled.log_loss.improvement == pytest.approx(
        sum(r.log_loss.improvement * n for r, n in zip(report.folds, (3, 2, 4))) / 9)


def test_repeated_shuffled_execution_and_canonical_digest(history, model):
    plan, *frames = history
    originals = [df.copy() for df in frames]
    state = random.getstate()
    np_state = np.random.get_state()
    report = exp._replay(plan, exp._prepare(*history), model)
    shuffled = [df.sample(frac=1, random_state=17) for df in frames]
    assert report == exp._replay(plan, exp._prepare(plan, *shuffled), model)
    assert state == random.getstate()
    np.testing.assert_equal(np.random.get_state(), np_state)
    for frame, original in zip(frames, originals):
        pd.testing.assert_frame_equal(frame, original)
    manifest = [[r.fight.fight_id, r.fight.event, r.fight.event_date.isoformat(),
                 r.fold, r.label, r.reference.hex(), r.candidate.hex()] for r in report.observations]
    expected = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    assert report.digest == exp.prediction_digest(report.observations[::-1]) == expected


def test_later_labels_and_inputs_cannot_change_earlier_predictions(history, model):
    plan, fights, apps, _ = history
    first = exp._replay(plan, exp._prepare(*history), model)
    mask = fights.event == "5"
    fights.loc[mask, "winner_side"] = 3 - fights.loc[mask, "winner_side"]
    later = apps.event == "5"
    apps.loc[later, "result"] = apps.loc[later, "result"].map({"W": "L", "L": "W"})
    apps.loc[later, "sig_landed"] = 1000.
    second = exp._replay(plan, exp._prepare(*history), model)
    assert first.folds[:2] == second.folds[:2]
    assert first.fits == second.fits
    assert first.digest != second.digest
    for a, b in zip(first.observations, second.observations):
        assert (a.reference, a.candidate) == (b.reference, b.candidate)


def test_protected_exclusion_before_features_retains_early_history(history, monkeypatch):
    build = exp.build_training_table

    def inspect(fights, appearances, fighters):
        for data in (fights, appearances):
            assert data.event_date.max().date() < date(2024, 1, 1)
            assert "0-0" in data.fight_id.values
        return build(fights, appearances, fighters)

    monkeypatch.setattr(exp, "build_training_table", inspect)
    exp._prepare(*history)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "extra", "event", "event_date",
                                    "fighter_a_id", "fighter_b_id", "label", "nonfinite"])
def test_conflicting_feature_join_rejected(history, monkeypatch, fault):
    build = exp.build_training_table

    def corrupt(*args):
        df = build(*args)
        if fault == "missing":
            return df.iloc[:-1]
        if fault in ("duplicate", "extra"):
            extra = df.iloc[:1].copy()
            if fault == "extra":
                extra["fight_id"] = "extra"
            return pd.concat([df, extra])
        if fault == "nonfinite":
            df.loc[4, MODEL_FEATURES[0]] = np.nan
        else:
            df.loc[4, fault] = {"label": 1 - df.loc[4, "label"],
                                "event_date": pd.Timestamp("2020-01-01")}.get(fault, "wrong")
        return df

    monkeypatch.setattr(exp, "build_training_table", corrupt)
    with pytest.raises(ValueError):
        exp._prepare(*history)


def test_contradictory_appearance_dates(history):
    history[2].loc[1, "event_date"] = pd.Timestamp("2009-05-01")
    with pytest.raises(ValueError):
        exp._prepare(*history)


@pytest.mark.parametrize("failure", ["convergence", "nan", "classes", "fallback"])
def test_failed_candidate_fails_closed(history, model, monkeypatch, failure):
    original = Calibrator.fit

    def fail(self, p, y):
        if failure == "convergence":
            warnings.warn("iteration limit", ConvergenceWarning)
        if failure == "fallback":
            return Calibrator()
        original(self, p, y)
        if failure == "nan":
            self._model.coef_[0, 0] = np.nan
        if failure == "classes":
            self._model.classes_ = np.array([1])
        return self

    monkeypatch.setattr(Calibrator, "fit", fail)
    with pytest.raises((ValueError, ConvergenceWarning)):
        exp._replay(history[0], exp._prepare(*history), model)


@pytest.mark.parametrize("fault", ["wrong C", "calibrated", "refit", "schema", "unconverged"])
def test_frozen_structure_checks(tmp_path, monkeypatch, fault):
    from src.modeling import make_model

    path = tmp_path / "evaluated_model.joblib"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(exp, "MODEL_SHA", hashlib.sha256(b"fixture").hexdigest())
    pipe = make_model("logistic_regression", {"C": .01})
    reference = FightModel("logistic_regression", {"C": .01}, pipe)
    scale, clf = pipe["scale"], pipe["clf"]
    scale.n_samples_seen_ = 12092
    scale.feature_names_in_ = np.array(MODEL_FEATURES)
    scale.mean_ = np.zeros(len(MODEL_FEATURES))
    scale.scale_ = np.ones(len(MODEL_FEATURES))
    clf.classes_ = np.array([0, 1])
    clf.coef_ = np.zeros((1, len(MODEL_FEATURES)))
    clf.intercept_ = np.zeros(1)
    clf.n_iter_ = np.array([22])
    monkeypatch.setattr(exp.joblib, "load", lambda _: reference)
    assert exp._load_reference(path) is reference
    if fault == "wrong C":
        clf.C = 1.
    elif fault == "calibrated":
        reference.calibrator = Calibrator("sigmoid")
    elif fault == "refit":
        scale.n_samples_seen_ = 2 * 8621
    elif fault == "schema":
        scale.feature_names_in_ = scale.feature_names_in_[::-1]
    else:
        clf.n_iter_ = np.array([clf.max_iter])
    with pytest.raises(ValueError):
        exp._load_reference(path)


def test_pinned_audit_rejects_unapproved_memberships(history):
    with pytest.raises(ValueError, match="membership"):
        exp._audit(history[0])
