"""Winner training integration on synthetic histories and disposable outputs only."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_appearances, make_fighters
from src import modeling, train
from src.calibration_selection import select_forward_calibration
from src.features import MODEL_FEATURES
from src.modeling import Calibrator, FightModel


@pytest.fixture
def history():
    fights, apps = [], []
    for block, (day, count) in enumerate([
        ("1999-01-01", 1), ("2016-01-01", 4), ("2021-12-31", 4),
        ("2022-01-01", 4), ("2022-07-01", 2), ("2023-01-01", 3),
        ("2023-07-01", 5), ("2024-01-01", 6),
    ]):
        for i in range(count):
            key = f"{block}-{i}"
            side = 1 if block != 7 or i % 2 else 2
            a, b = f"a{i}", f"b{i}"
            fights.append(dict(fight_id=key, event=str(block), event_date=pd.Timestamp(day),
                               fighter_1_id=a, fighter_2_id=b, fighter_1_name=a, fighter_2_name=b,
                               winner_side=side, result_type="win", weight_class="Lightweight"))
            for j, fid in enumerate((a, b), 1):
                apps.append((key, fid, day, "W" if j == side else "L", "DEC", 10))
    fighters = make_fighters(sorted({row[1] for row in apps}))
    fighters.loc[fighters.fighter_id.str.startswith("a"), "height_in"] = 73.
    return dict(fights=pd.DataFrame(fights), appearances=make_appearances(apps), fighters=fighters)


class Frozen:
    classes_ = np.array([0, 1])

    def __init__(self, strength):
        self.strength = strength

    def predict_proba(self, x):
        assert list(x) == MODEL_FEATURES
        p = (.5 + self.strength * np.sign(x.height_in_diff.to_numpy())).astype(np.float32)
        return np.column_stack([1 - p, p])


@pytest.fixture
def candidates(monkeypatch):
    def tune(kind, params, base):
        assert tuple(base.fight_id) == tuple(f"{block}-{i}" for block in (1, 2) for i in range(4))
        return .61

    def fit(kind, params, base):
        assert len(base) == 8
        return FightModel(kind, params, Frozen(.25 if kind == "logistic_regression" else 0.))

    monkeypatch.setattr(train, "walk_forward_cv", tune)
    monkeypatch.setattr(train, "fit_fight_model", fit)


def test_all_families_use_one_forward_plan_and_fresh_full_fit(history, candidates, monkeypatch):
    calls, fits = [], []
    original = Calibrator.fit

    def record_fit(self, p, y):
        assert p.dtype == np.float32
        fits.append((self, p.copy(), y.copy()))
        return original(self, p, y)

    def select(model, features, *, metadata, base_training, config, expected_plan):
        assert model.calibrator.method == "none" and model.calibrator._model is None
        assert len(base_training) == 8 and len(features) == 14
        source = metadata.set_index("fight_id")[["fighter_1_id", "fighter_2_id", "winner_side"]]
        assert source.loc[features.fight_id].notna().all().all()
        assert source.drop(features.fight_id).isna().all().all()
        result = select_forward_calibration(model, features, metadata=metadata, base_training=base_training,
                                            config=config, expected_plan=expected_plan)
        calls.append((config, expected_plan, result))
        return result

    monkeypatch.setattr(Calibrator, "fit", record_fit)
    monkeypatch.setattr(train, "select_forward_calibration", select)
    base, val, metadata, plan = train.development_split(history)
    models, report, protocol, selected = train.select_winner(base, val, metadata, plan)
    assert selected == "logistic_regression"
    assert [r.family for _, _, r in calls] == list(train.MODEL_GRIDS)
    assert len(fits) == 4 * len(calls)
    for i, (config, expected, result) in enumerate(calls):
        assert config is plan.config and expected is plan
        assert tuple(p.fight for p in result.predictions) == plan.pooled.fights
        model, entry = models[result.family], report[result.family]
        assert entry["walk_forward_cv_log_loss"] == .61
        assert entry["calibration_method"] == result.method == model.calibrator.method
        assert entry["calibration_crossfit_log_loss"] == {"none": result.pooled.none, "sigmoid": result.pooled.sigmoid}
        assert entry["validation_log_loss_crossfit"] == entry["calibration_crossfit_log_loss"][result.method]
        assert entry["pooled_fight_ids_sha256"] == plan.pooled.digest
        assert entry["calibration_fold_log_loss"] == [
            {"none": pair.none, "sigmoid": pair.sigmoid} for pair in result.fold_losses]
        if result.family == selected:
            assert result.method == "sigmoid"
        else:
            assert result.pooled.none == result.pooled.sigmoid and result.method == "none"
        group = fits[3 * i:3 * i + 3] + [fits[3 * len(calls) + i]]
        assert len({id(cal) for cal, _, _ in group}) == 4
        assert model.calibrator is group[-1][0]
        for (cal, p, y), count in zip(group, (4, 6, 9, 14), strict=True):
            assert cal.method == ("sigmoid" if count < 14 else result.method)
            raw, labels = train.mirrored_raw(model, val.iloc[:count])
            np.testing.assert_array_equal(p, raw)
            np.testing.assert_array_equal(y, labels)
    assert protocol["version"] == "forward_pooled_v1"
    assert protocol["pooled"]["n_fights"] == 10
    assert protocol["pooled"]["n_events"] == 3
    assert protocol["pooled"]["fight_ids_sha256"] == plan.pooled.digest
    assert protocol["folds"][0]["calibration"]["n_fights"] == 4
    for fold in protocol["folds"]:
        assert fold["calibration"]["end"] < fold["scoring_start"] <= fold["scoring"]["start"]
        assert fold["scoring"]["end"] < fold["scoring_end_exclusive"]
    json.dumps([report, protocol], allow_nan=False)


@pytest.mark.parametrize("split", ["base", "validation"])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "unexpected", "event", "date"])
def test_actual_rows_must_reconcile(history, candidates, monkeypatch, split, fault):
    original = train.build_training_table

    def corrupt(*args):
        rows = original(*args)
        i = 0 if split == "base" else 8
        if fault == "missing":
            return rows.drop(i)
        if fault == "duplicate":
            return pd.concat([rows, rows.iloc[[i]]])
        if fault == "unexpected":
            rows.loc[i, "fight_id"] = "extra"
        if fault == "event":
            rows.loc[i, "event"] = "different"
        if fault == "date":
            rows.loc[i, "event_date"] += pd.Timedelta(days=1)
        return rows

    monkeypatch.setattr(train, "build_training_table", corrupt)
    with pytest.raises(ValueError, match="membership|event|dates|duplicate fight_id"):
        train.select_winner(*train.development_split(history))


@pytest.mark.parametrize("column", ["fighter_1_id", "fighter_2_id", "winner_side", "result_type"])
def test_missing_source_column(history, column):
    history["fights"] = history["fights"].drop(columns=column)
    with pytest.raises(ValueError, match="source fight columns"):
        train.development_split(history)


@pytest.mark.parametrize("column,value", [
    ("fighter_1_id", None), ("fighter_2_id", "other"), ("winner_side", None),
    ("winner_side", 2), ("winner_side", 3), ("result_type", "draw"),
])
def test_invalid_source_fails_closed(history, candidates, monkeypatch, column, value):
    original = train.build_training_table
    rows = original(**history)
    # Preserve the original inputs to the estimator while corrupting the independent manifest.
    monkeypatch.setattr(train, "build_training_table", lambda *_: rows.iloc[1:-6])
    history["fights"].loc[history["fights"].fight_id == "3-0", column] = value
    with pytest.raises(ValueError, match="fighter|binary|winner_side"):
        train.select_winner(*train.development_split(history))


@pytest.mark.parametrize("change", ["shuffle", "outcomes", "features"])
def test_selection_invariant_to_order_and_protected_data(history, candidates, change, monkeypatch):
    original = train.build_training_table

    def build(fights, appearances, fighters):
        assert fights.event_date.max() < pd.Timestamp(train.TEST_START)
        assert appearances.event_date.max() < pd.Timestamp(train.TEST_START)
        return original(fights, appearances, fighters)

    monkeypatch.setattr(train, "build_training_table", build)
    base, val, metadata, plan = train.development_split(history)
    first = train.select_winner(base, val, metadata, plan)
    f, a = history["fights"], history["appearances"]
    if change == "shuffle":
        history = {k: v.sample(frac=1, random_state=11) for k, v in history.items()}
    elif change == "outcomes":
        mask = f.event_date >= train.TEST_START
        f.loc[mask, "winner_side"] = 3 - f.loc[mask, "winner_side"]
        a.loc[a.event_date >= train.TEST_START, "result"] = "L"
    else:
        a.loc[a.event_date >= train.TEST_START, "sig_landed"] = np.inf
        f.loc[f.event_date >= train.TEST_START, "fighter_1_id"] = "unseen"
    other = train.development_split(history)
    for before, after in zip((base, val), other[:2], strict=True):
        pd.testing.assert_frame_equal(before, after)
    assert train.select_winner(*other)[1:] == first[1:]


@pytest.mark.parametrize("delta,expected", [
    (np.nextafter(.002, 0), "logistic_regression"),
    (.002, "random_forest"),
    (np.nextafter(.002, 1), "random_forest"),
])
def test_strict_margin_and_grid_order_on_tree_tie(delta, expected):
    # A zero minimum makes the boundary representable without subtraction error.
    assert train.SIMPLICITY_MARGIN == .002
    assert train.select_family({"logistic_regression": delta, "random_forest": 0., "xgboost": 0.}) == expected


def test_selector_failure_prevents_evaluation_and_writes(history, candidates, monkeypatch, tmp_path):
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(train, "build_all", lambda save: history)

    def fail(model, *args, **kwargs):
        if model.kind == "random_forest":
            raise RuntimeError("selector failure")
        return select_forward_calibration(model, *args, **kwargs)

    monkeypatch.setattr(train, "select_forward_calibration", fail)
    monkeypatch.setattr(train, "mirrored_raw", lambda *_: pytest.fail("premature evaluated fit"))
    with pytest.raises(RuntimeError, match="selector failure"):
        train.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fallback", [False, True])
def test_real_backends_on_tiny_synthetic_grid(history, monkeypatch, fallback):
    if not fallback and not modeling.HAS_XGB:
        pytest.skip("XGBoost unavailable")
    monkeypatch.setattr(modeling, "HAS_XGB", not fallback)
    monkeypatch.setattr(train, "MODEL_GRIDS", {
        "logistic_regression": [{"C": .01}],
        "random_forest": [{"n_estimators": 2, "max_depth": 2}],
        "xgboost": [{"n_estimators": 2, "max_depth": 2, "learning_rate": .03, "reg_lambda": 5.}],
    })
    monkeypatch.setattr(train, "WALK_FORWARD_YEARS", [2021])

    def make(kind, params):
        estimator = modeling.make_model(kind, params)
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        return estimator

    monkeypatch.setattr(train, "make_model", make)
    _, report, _, _ = train.select_winner(*train.development_split(history))
    assert {k: v["estimator_backend"] for k, v in report.items()} == {
        "logistic_regression": "LogisticRegression", "random_forest": "RandomForestClassifier",
        "xgboost": "HistGradientBoostingClassifier" if fallback else "XGBClassifier",
    }


@pytest.mark.parametrize("method", ["none", "sigmoid"])
def test_synthetic_main_dispatch_and_json(history, candidates, monkeypatch, tmp_path, method):
    output = tmp_path / "models"
    monkeypatch.setattr(train, "MODELS_DIR", output)
    monkeypatch.setattr(train, "PRODUCTION_REFIT", True)
    monkeypatch.setattr(train, "build_all", lambda save: history)
    monkeypatch.setattr(train, "source_commit", lambda: "a" * 40)
    monkeypatch.setattr(train.joblib, "dump", lambda obj, path: None)
    monkeypatch.setattr(train, "feature_importance", lambda _: {"values": {}})
    monkeypatch.setattr(train, "group_permutation_importance", lambda *_: {})
    monkeypatch.setattr(train, "train_method_model", lambda *a, **kw: (None, {"C": 1.}))
    monkeypatch.setattr(train, "joint_outcome_scores", lambda *_: {})
    monkeypatch.setattr(train, "round_split", lambda *_: {})
    monkeypatch.setattr(train, "round_of_finish_scores", lambda *_: {"n": 1, "model_log_loss": 1., "naive_log_loss": 1.})
    monkeypatch.setattr(train, "refit_method_model_all", lambda *_: (None, {"n_fights": 28}))
    expected = "logistic_regression" if method == "none" else "xgboost"

    def fit(kind, params, base):
        strength = .25 if method == "sigmoid" and kind == "xgboost" else 0.
        return FightModel(kind, params, Frozen(strength))

    monkeypatch.setattr(train, "fit_fight_model", fit)
    phases = []
    choose, build = train.select_family, train.build_training_table

    def select(losses):
        phases.append("chosen")
        return choose(losses)

    def table(fights, *args):
        if (fights.event_date >= train.TEST_START).any():
            phases.append("test")
        return build(fights, *args)

    def refit(kind, params, calibration, rows):
        phases.append("refit")
        assert kind == expected and params == train.MODEL_GRIDS[kind][0]
        assert calibration == method and len(rows) == 28 and rows.fight_id.is_unique
        return FightModel(kind, params, Frozen(0.)), dict(
            n_fights=len(rows), calibration=calibration, start="2016-01-01", end="2024-01-01")

    monkeypatch.setattr(train, "select_family", select)
    monkeypatch.setattr(train, "build_training_table", table)
    monkeypatch.setattr(train, "refit_for_production", refit)
    train.main()
    assert phases == ["chosen", "test", "refit"]
    assert {p.name for p in output.iterdir()} == {"model_metadata.json", "evaluation.json", "round_split.json"}
    meta = json.loads((output / "model_metadata.json").read_text())
    ev = json.loads((output / "evaluation.json").read_text())
    json.dumps([ev, meta], allow_nan=False)
    assert ev["periods"] == meta["periods"]
    assert ev["periods"]["validation"]["n_fights"] == 14
    assert ev["calibration_protocol"]["pooled"]["n_fights"] == 10
    assert "forward" in ev["selection_rule"] and "strictly below 0.002" in ev["selection_rule"]
    assert ev["selected_model"] == meta["model_type"] == expected
    assert ev["validation"][ev["selected_model"]]["calibration_method"] == method
    assert meta["calibration_method"] == meta["production_fit"]["calibration"] == method


def test_nonbinary_rows_supply_history_only(history):
    fights = history["fights"]
    fights["winner_side"] = fights.winner_side.astype(float)
    fights.loc[fights.fight_id == "3-0", ["result_type", "winner_side"]] = ["draw", np.nan]
    apps = history["appearances"]
    apps.loc[apps.fight_id == "3-0", "result"] = "D"
    _, val, metadata, plan = train.development_split(history)
    assert plan.non_binary.fight_ids == ("3-0",)
    assert "3-0" not in set(val.fight_id)
    assert val.set_index("fight_id").loc["4-0", "min_prior_fights"] == 4
    assert pd.isna(metadata.set_index("fight_id").loc["3-0", "fighter_1_id"])


def test_nonfinite_tuning_loss_aborts(history, monkeypatch):
    monkeypatch.setattr(train, "walk_forward_cv", lambda *_: np.nan)
    with pytest.raises(ValueError, match="nonfinite walk-forward"):
        train.select_winner(*train.development_split(history))


@pytest.mark.parametrize("winner", [1, 2])
def test_backdated_protected_fight_stops_training_before_features(history, monkeypatch, tmp_path, winner):
    fights, apps = history["fights"], history["appearances"]
    protected = fights.fight_id == "7-0"
    assert fights.loc[protected, "event_date"].item() == pd.Timestamp("2024-01-01")
    fights.loc[protected, "winner_side"] = winner
    pair = apps.fight_id == "7-0"
    apps.loc[pair, "event_date"] = pd.Timestamp("2022-05-01")
    apps.loc[pair, "result"] = ["W", "L"] if winner == 1 else ["L", "W"]

    def forbidden(*args, **kwargs):
        pytest.fail("invalid appearance history reached feature construction, training or model output")

    monkeypatch.setattr(train, "build_all", lambda save: history)
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path)
    for name in ("build_training_table", "walk_forward_cv", "fit_fight_model", "select_forward_calibration"):
        monkeypatch.setattr(train, name, forbidden)
    monkeypatch.setattr(train.joblib, "dump", forbidden)
    with pytest.raises(ValueError, match="appearance.*date"):
        train.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fight_id,day", [
    ("4-0", "2024-01-01"),  # development moved beyond cutoff
    ("4-0", "2022-05-01"),  # still within development
    ("7-0", "2025-01-01"),  # still protected
    ("0-0", "1999-01-02"),  # before the base period
    ("3-0", "2022-01-01 12:00"),
    ("3-0", None),
    ("7-0", None),
])
def test_appearance_date_must_match_source(history, fight_id, day):
    apps = history["appearances"]
    i = apps.index[apps.fight_id == fight_id][0]
    apps.loc[i, "event_date"] = pd.Timestamp(day) if day else pd.NaT
    with pytest.raises(ValueError, match="appearance.*date"):
        train.development_split(history)


def test_malformed_appearance_date(history):
    apps = history["appearances"]
    apps["event_date"] = apps.event_date.astype(object)
    apps.loc[0, "event_date"] = "not-a-date"
    with pytest.raises(ValueError, match="appearance.*date"):
        train.development_split(history)


@pytest.mark.parametrize("column", ["fight_id", "fighter_id", "event_date"])
@pytest.mark.parametrize("duplicate", [True, False])
def test_required_appearance_columns(history, column, duplicate):
    apps = history["appearances"]
    history["appearances"] = pd.concat([apps, apps[[column]]], axis=1) if duplicate else apps.drop(columns=column)
    with pytest.raises(ValueError, match="appearance.*columns"):
        train.development_split(history)


@pytest.mark.parametrize("bad_id", [None, " ", "3-1"])
def test_source_fight_identity_must_be_valid_and_unique(history, bad_id):
    fights = history["fights"]
    fights.loc[fights.fight_id == "3-0", "fight_id"] = bad_id
    with pytest.raises(ValueError, match="fight_id"):
        train.development_split(history)


def test_explicit_opponents_checked_only_for_development(history):
    apps = history["appearances"]
    apps["opponent_id"] = apps.groupby("fight_id").fighter_id.transform(lambda ids: ids.iloc[::-1].to_numpy())
    apps.loc[apps.event_date >= train.TEST_START, "opponent_id"] = None
    train.development_split(history)
    apps.loc[0, "opponent_id"] = "unrelated"
    with pytest.raises(ValueError, match="opponent"):
        train.development_split(history)


@pytest.mark.parametrize("fault", ["orphan", "duplicate", "missing", "missing_pair", "participant", "same_fighter"])
def test_appearance_participants_and_completeness(history, fault):
    apps = history["appearances"]
    pair = apps.fight_id == "3-0"
    if fault == "orphan":
        apps.loc[pair, "fight_id"] = "unknown"
    elif fault == "duplicate":
        history["appearances"] = pd.concat([apps, apps.loc[pair].iloc[:1]])
    elif fault == "missing":
        history["appearances"] = apps.iloc[1:]  # pre-2001 history
    elif fault == "missing_pair":
        history["appearances"] = apps.loc[~pair]
    elif fault == "participant":
        apps.loc[pair & (apps.fighter_id == "b0"), "fighter_id"] = "b1"
    else:
        apps.loc[pair, "fighter_id"] = "a0"
    with pytest.raises(ValueError, match="appearance"):
        train.development_split(history)


def test_same_day_fights_share_prior_history_after_shuffle(history):
    fights, apps = history["fights"], history["appearances"]
    # Fighter a0 fights twice on 2022-07-01. Both rows must retain the
    # pre-2001 appearance and exclude the other bout that day.
    fights.loc[fights.fight_id == "4-1", ["fighter_1_id", "fighter_1_name"]] = "a0"
    apps.loc[(apps.fight_id == "4-1") & (apps.fighter_id == "a1"), "fighter_id"] = "a0"
    _, val, _, _ = train.development_split(history)
    for row in val.loc[val.fight_id.isin(["4-0", "4-1"])].itertuples():
        assert (row.a_prior_fights if row.fighter_a_id == "a0" else row.b_prior_fights) == 4
    shuffled = {k: v.sample(frac=1, random_state=17) for k, v in history.items()}
    pd.testing.assert_frame_equal(train.development_split(shuffled)[1], val, check_exact=True)


def test_valid_protected_results_and_stats_do_not_enter_selection(history, candidates):
    first = train.select_winner(*train.development_split(history))
    fights, apps = history["fights"], history["appearances"]
    fights.loc[fights.fight_id == "7-0", "winner_side"] = 1
    apps.loc[apps.fight_id == "7-0", "result"] = ["W", "L"]
    apps.loc[apps.fight_id == "7-0", "sig_landed"] = [19., 15.]
    assert train.select_winner(*train.development_split(history))[1:] == first[1:]
