"""Train, compare and save the UFC fight prediction model.

Run:  python -m src.train

Winner selection uses only pre-test history. Each training-only walk-forward
search yields a base model for the shared forward calibration plan. Compare
families on their selected pooled losses, fit evaluated calibration on all
validation fights, then evaluate on the protected test and refit for deployment.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src import evaluate as ev
from src.build_dataset import build_all
from src.calibration_selection import CalibrationSelection, select_forward_calibration
from src.chronological_benchmark import BenchmarkConfig, BenchmarkPlan, Population, plan_benchmark
from src.config import (MIN_TRAIN_DATE, MODELS_DIR, PRODUCTION_REFIT, RANDOM_SEED, RECALIBRATE_AFTER_DAYS,
                        RETRAIN_AFTER_DAYS, TEST_START, VALIDATION_START, WALK_FORWARD_YEARS)
from src.fetch_data import raw_source_commit
from src.features import (CONTEXT_FEATURES, DIFF_FEATURES, FEATURE_GROUPS, MODEL_FEATURES,
                          build_training_table, compute_prefight_features, matchup_features, mirror)
from src.method_model import (METHOD_MIN_TRAIN_DATE, METHODS, build_method_table, method_given_winner,
                               predict_method_proba, refit_method_model_all, round_split, train_method_model)
from src.modeling import HAS_XGB, MODEL_GRIDS, Calibrator, FightModel, make_model

FIGHT_KEYS = ["fight_id", "event", "event_date"]
SIMPLICITY_MARGIN = 0.002


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def _development_appearances(fights: pd.DataFrame, apps: pd.DataFrame) -> pd.DataFrame:
    """Use the planner-validated source IDs and dates to bound all fighter history."""
    required = {"fight_id", "fighter_id", "event_date"}
    if not isinstance(apps, pd.DataFrame) or not apps.columns.is_unique or not required.issubset(apps.columns):
        raise ValueError("missing or duplicate appearance columns")
    source_dates = fights[["fight_id", "event_date"]].set_index("fight_id").event_date
    dates = apps.fight_id.map(source_dates)
    if dates.isna().any():
        raise ValueError("appearance has no matching source fight")
    if (not pd.api.types.is_datetime64_any_dtype(apps.event_date)
            or apps.event_date.isna().any() or not apps.event_date.eq(dates).all()):
        raise ValueError("invalid appearance date or disagreement with source fight date")
    if apps.duplicated(["fight_id", "fighter_id"]).any():
        raise ValueError("duplicate fighter appearance for a fight")

    # Include pre-base and nonbinary history. Protected outcomes, participants
    # and stats are unnecessary for matching the development participants.
    history = apps.loc[dates < TEST_START]
    source = fights.loc[fights.event_date < TEST_START, ["fight_id", "fighter_1_id", "fighter_2_id"]]
    opponents = {}
    for key, first, second in source.itertuples(index=False, name=None):
        if not all(isinstance(fid, str) and fid and fid.strip() == fid and fid.isprintable()
                   for fid in (first, second)) or first == second:
            raise ValueError(f"invalid source fighter identities for {key}")
        opponents[key, first] = second
        opponents[key, second] = first
    pairs = list(zip(history.fight_id, history.fighter_id))
    if len(pairs) != 2 * len(source) or set(pairs) != opponents.keys():
        raise ValueError("missing or inconsistent fighter appearances for development history")
    # Glicko uses explicit opponents where present, otherwise it infers the pair.
    if "opponent_id" in history and (history.opponent_id.isna().any()
                                     or not np.array_equal(history.opponent_id, [opponents[p] for p in pairs])):
        raise ValueError("inconsistent opponent in development appearance")
    return history


def development_split(data: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BenchmarkPlan]:
    """Plan from source eligibility independently of the unmirrored feature rows."""
    config = BenchmarkConfig()
    boundaries = (config.base_start, config.calibration_start, config.scoring_edges[-1])
    if tuple(map(str, boundaries)) != (MIN_TRAIN_DATE, VALIDATION_START, TEST_START):
        raise ValueError("training split disagrees with calibration benchmark")

    fights = data["fights"]
    required = [*FIGHT_KEYS, "result_type", "fighter_1_id", "fighter_2_id", "winner_side"]
    if not fights.columns.is_unique or not set(required).issubset(fights.columns):
        raise ValueError("missing or duplicate source fight columns")
    eligibility = fights[FIGHT_KEYS].assign(is_binary=fights["result_type"].eq("win"))
    plan = plan_benchmark(eligibility, config)
    # Keep pre-base and nonbinary appearances for fighter histories. Only
    # eligibility keys from the protected period enter the benchmark.
    history = fights.loc[(fights.event_date >= MIN_TRAIN_DATE) & (fights.event_date < TEST_START)]
    apps = _development_appearances(fights, data["appearances"])
    binary = history.result_type.eq("win")
    if (binary != history.winner_side.notna()).any() or not history.loc[binary, "winner_side"].isin([1, 2]).all():
        raise ValueError("inconsistent binary eligibility and winner_side")
    development = history.loc[(history.event_date >= VALIDATION_START) & binary]
    metadata = eligibility.merge(
        development[["fight_id", "fighter_1_id", "fighter_2_id", "winner_side"]],
        on="fight_id", how="left", validate="one_to_one",
    )
    table = build_training_table(history, apps, data["fighters"])
    table = table.sort_values(["event_date", "fight_id"]).reset_index(drop=True)
    # Fail before tuning, even for a fight with the right ID but the wrong
    # event or date. The selector independently checks each actual split.
    actual = plan_benchmark(table[FIGHT_KEYS].assign(is_binary=True), config)
    if (actual.base != plan.base or actual.folds != plan.folds
            or actual.before_base.fights or actual.protected.fights):
        raise ValueError("training or validation membership disagrees with benchmark")
    train = table.loc[table.event_date < VALIDATION_START]
    val = table.loc[table.event_date >= VALIDATION_START]
    return train, val, metadata, plan


def fit_fight_model(kind: str, params: dict, train: pd.DataFrame) -> FightModel:
    # Mirroring happens inside one split only, so no fight crosses a split boundary.
    X, y = mirror(train[MODEL_FEATURES], train["label"].to_numpy())
    est = make_model(kind, params).fit(X, y)
    return FightModel(kind, params, est)


def walk_forward_cv(kind: str, params: dict, train: pd.DataFrame) -> float:
    losses = []
    for year in WALK_FORWARD_YEARS:
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        tr = train[train["event_date"] < start]
        te = train[(train["event_date"] >= start) & (train["event_date"] < end)]
        m = fit_fight_model(kind, params, tr)
        losses.append(ev.metrics(te["label"].to_numpy(), m.predict_proba_symmetric(te))["log_loss"])
    return float(np.mean(losses))


def mirrored_raw(model: FightModel, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X, y = mirror(df[MODEL_FEATURES], df["label"].to_numpy())
    return model.raw_proba(X), y


def _population(pop: Population) -> dict:
    return {"start": str(pop.min_date), "end": str(pop.max_date),
            "n_fights": pop.fight_count, "n_events": pop.event_count,
            "fight_ids_sha256": pop.digest}


def _protocol(result: CalibrationSelection) -> dict:
    """Shared evidence. The first calibration population is the initial history."""
    plan = result.plan
    config = plan.config
    return {
        "version": "forward_pooled_v1",
        "metric": result.metric,
        "pooling": "one equal weight per scored fight across all folds",
        "direction": result.direction,
        "tie_break": result.tie_break,
        "probability_clip": [1e-6, 1 - 1e-6],
        "family_order": list(MODEL_GRIDS),
        "simplicity_margin": SIMPLICITY_MARGIN,
        "base_start": str(config.base_start),
        "base": _population(plan.base),
        "calibration_start": str(config.calibration_start),
        "min_calibration_fights": config.min_calibration_fights,
        "initial_history": "folds[0].calibration",
        "folds": [
            {"scoring_start": str(config.scoring_edges[i]),
             "scoring_end_exclusive": str(config.scoring_edges[i + 1]),
             "calibration": _population(fold.calibration), "scoring": _population(fold.scoring)}
            for i, fold in enumerate(plan.folds)
        ],
        "pooled": _population(plan.pooled),
    }


def select_family(losses: dict[str, float]) -> str:
    """Preserve grid order on ties, then apply the strict simplicity preference."""
    best = min(losses, key=losses.get)
    if losses["logistic_regression"] - losses[best] < SIMPLICITY_MARGIN:
        return "logistic_regression"
    return best


def group_permutation_importance(model: FightModel, df: pd.DataFrame, n_repeats: int = 5) -> dict:
    """Increase in log loss when one feature group is shuffled (jointly) on validation data."""
    rng = np.random.default_rng(RANDOM_SEED)
    y = df["label"].to_numpy()
    base = ev.metrics(y, model.predict_proba_symmetric(df))["log_loss"]
    out = {}
    for group, feats in FEATURE_GROUPS.items():
        cols = [f"{f}_diff" for f in feats]
        incs = []
        for _ in range(n_repeats):
            shuffled = df.copy()
            idx = rng.permutation(len(df))
            shuffled[cols] = df[cols].to_numpy()[idx]
            incs.append(ev.metrics(y, model.predict_proba_symmetric(shuffled))["log_loss"] - base)
        out[group] = float(np.mean(incs))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def feature_importance(model: FightModel) -> dict:
    est = model.estimator
    if model.kind == "logistic_regression":
        coef = est.named_steps["clf"].coef_[0]
        return {"type": "standardized_coefficient", "values": dict(zip(MODEL_FEATURES, map(float, coef)))}
    if hasattr(est, "feature_importances_"):
        return {"type": "impurity_or_gain_importance",
                "values": dict(zip(MODEL_FEATURES, map(float, est.feature_importances_)))}
    return {"type": "none", "values": {}}


def baselines(train: pd.DataFrame) -> dict[str, callable]:
    """Naive baselines, fit on the training period only."""
    def lr_on(cols):
        X, y = mirror(train[MODEL_FEATURES], train["label"].to_numpy())
        m = LogisticRegression(fit_intercept=False).fit(X[cols], y)
        return lambda df: m.predict_proba(df[cols])[:, 1]
    return {
        "baseline_always_50": lambda df: np.full(len(df), 0.5),
        "baseline_win_pct_diff": lr_on(["win_pct_diff"]),
        "baseline_experience_record": lr_on(["n_fights_diff", "win_pct_diff"]),
    }


def joint_outcome_scores(win_model: FightModel, method_model, test: pd.DataFrame, data: dict) -> dict:
    """Log loss of the actual (winner, method) cell under P(winner) * P(method | winner).

    Baselines: uniform over the six outcomes, and the winner model x overall method rates.
    """
    mt = build_method_table(data["fights"], data["appearances"], data["fighters"]).set_index("fight_id")
    t = test[test["fight_id"].isin(mt.index)]
    p_a = win_model.predict_proba_symmetric(t)
    p_actual_winner = np.where(t["label"] == 1, p_a, 1 - p_a)
    rows = mt.loc[t["fight_id"]]
    pm = predict_method_proba(method_model, rows)
    idx = rows["method"].map({m: i for i, m in enumerate(METHODS)}).to_numpy()
    p_method = pm[np.arange(len(idx)), idx]
    rates = mt[(mt["event_date"] >= "2010-01-01") & (mt["event_date"] < VALIDATION_START)]["method"] \
        .value_counts(normalize=True)
    p_rate = rows["method"].map(rates).to_numpy()
    out = {
        "n": int(len(t)),
        "model_log_loss": float(-np.log(p_actual_winner * p_method).mean()),
        "baseline_uniform_log_loss": float(np.log(6)),
        "baseline_winner_model_x_method_rates_log_loss": float(-np.log(p_actual_winner * p_rate).mean()),
    }
    log(f"joint six-way test log loss: model={out['model_log_loss']:.4f} "
        f"(winner model x method rates={out['baseline_winner_model_x_method_rates_log_loss']:.4f}, "
        f"uniform={out['baseline_uniform_log_loss']:.4f})")
    return out


def round_of_finish_scores(win_model: FightModel, method_model, split: dict, data: dict, start, end) -> dict:
    """Log loss of the round outcome {R1..Rk, decision} for 3/5-round bouts in [start, end).

    Model: P(decision) from P(A wins) x P(method | winner) for both fighters; the rest is
    spread over rounds by `split`. Naive baseline: training-period rates of each round /
    decision by scheduled rounds.
    """
    f = data["fights"]
    pool = f[f["winner_side"].notna() & f["method"].isin(METHODS) & f["scheduled_rounds"].isin([3, 5])]
    sel = pool[(pool["event_date"] >= pd.Timestamp(start)) & (pool["event_date"] < pd.Timestamp(end))].reset_index(drop=True)
    naive_pool = pool[(pool["event_date"] >= METHOD_MIN_TRAIN_DATE) & (pool["event_date"] < VALIDATION_START)]
    prof = compute_prefight_features(data["appearances"], data["fighters"]).set_index(["fight_id", "fighter_id"])
    p1 = prof.loc[list(zip(sel["fight_id"], sel["fighter_1_id"]))].reset_index()
    p2 = prof.loc[list(zip(sel["fight_id"], sel["fighter_2_id"]))].reset_index()
    pa = win_model.predict_proba_symmetric(matchup_features(p1, p2))
    ctx = sel[["weight_lbs", "is_female", "scheduled_rounds", "is_title"]]
    dec = METHODS.index("DEC")
    p_dec = pa * method_given_winner(method_model, p1, p2, ctx)[:, dec] \
        + (1 - pa) * method_given_winner(method_model, p2, p1, ctx)[:, dec]

    def outcome(row) -> int:  # index into [R1..Rk, DEC]
        k = int(row.scheduled_rounds)
        return k if row.method == "DEC" else min(int(row.end_round), k) - 1

    model_ll, naive_ll = [], []
    for k in (3, 5):
        idx = np.flatnonzero(sel["scheduled_rounds"].to_numpy() == k)
        if not len(idx):
            continue
        y = np.array([outcome(r) for r in sel.iloc[idx].itertuples()])
        probs = np.column_stack([np.outer(1 - p_dec[idx], split[str(k)]), p_dec[idx]])
        model_ll.append(-np.log(np.clip(probs[np.arange(len(idx)), y], 1e-12, 1)))
        nk = naive_pool[naive_pool["scheduled_rounds"] == k]
        ny = np.array([outcome(r) for r in nk.itertuples()])
        rates = (np.bincount(ny, minlength=k + 1) + 1.0) / (len(ny) + k + 1)
        naive_ll.append(-np.log(rates[y]))
    m, n_ = np.concatenate(model_ll), np.concatenate(naive_ll)
    return {"n": int(len(m)), "model_log_loss": float(m.mean()), "naive_log_loss": float(n_.mean()),
            "naive": "training-period rates of R1..Rk / decision by scheduled rounds"}


def refit_for_production(kind: str, params: dict, calibration: str, table: pd.DataFrame) -> tuple[FightModel, dict]:
    """The selected configuration refit on every fight from MIN_TRAIN_DATE to the latest.

    No hyperparameter, feature or model choice is revisited here -- those were made on
    held-out data. If a calibrator was selected, it is fit on out-of-time predictions:
    each year from VALIDATION_START on is predicted by a model trained only on earlier
    fights, so the calibrator never sees in-sample probabilities.
    """
    rows = table[table["event_date"] >= MIN_TRAIN_DATE]
    model = fit_fight_model(kind, params, rows)
    if calibration != "none":
        ps, ys = [], []
        for year in range(pd.Timestamp(VALIDATION_START).year, rows["event_date"].max().year + 1):
            start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
            held = rows[(rows["event_date"] >= start) & (rows["event_date"] < end)]
            if len(held):
                p, y = mirrored_raw(fit_fight_model(kind, params, rows[rows["event_date"] < start]), held)
                ps.append(p)
                ys.append(y)
        model.calibrator = Calibrator(calibration).fit(np.concatenate(ps), np.concatenate(ys))
    fit = {"start": str(rows["event_date"].min().date()), "end": str(rows["event_date"].max().date()),
           "n_fights": int(len(rows)), "calibration": calibration}
    return model, fit


def source_commit() -> str | None:
    return raw_source_commit()


def select_winner(train: pd.DataFrame, val: pd.DataFrame, metadata: pd.DataFrame,
                  plan: BenchmarkPlan) -> tuple[dict[str, FightModel], dict, dict, str]:
    """Tune, select and fit evaluated winner models without access to test rows."""
    # ---- 1. hyperparameters by walk-forward CV (training period only)
    families = list(MODEL_GRIDS)
    log(f"xgboost available: {HAS_XGB} (fallback: HistGradientBoostingClassifier)")
    best_params, cv_scores = {}, {}
    for kind in families:
        scores = []
        for params in MODEL_GRIDS[kind]:
            s = walk_forward_cv(kind, params, train)
            if not np.isfinite(s):
                raise ValueError(f"nonfinite walk-forward loss for {kind}")
            scores.append((s, params))
            log(f"walk-forward CV {kind:20s} {params} -> log loss {s:.4f}")
        s, p = min(scores, key=lambda t: t[0])
        best_params[kind], cv_scores[kind] = p, s

    # ---- 2. Compare uncalibrated bases on one common forward schedule.
    base = train[FIGHT_KEYS]
    models, val_report = {}, {}
    for kind in families:
        model = fit_fight_model(kind, best_params[kind], train)
        result = select_forward_calibration(
            model, val, metadata=metadata, base_training=base, config=plan.config, expected_plan=plan,
        )
        if result.family != kind or result.plan != plan or len(result.fold_losses) != len(plan.folds):
            raise ValueError(f"inconsistent calibration evidence for {kind}")
        if not val_report:
            protocol = _protocol(result)
        scores = asdict(result.pooled)
        estimator = model.estimator
        backend = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
        val_report[kind] = {
            "walk_forward_cv_log_loss": cv_scores[kind],
            "estimator_backend": type(backend).__name__,
            "calibration_method": result.method,
            "calibration_crossfit_log_loss": scores,
            "validation_log_loss_crossfit": scores[result.method],
            "calibration_fold_log_loss": [asdict(pair) for pair in result.fold_losses],
            "pooled_fight_ids_sha256": result.plan.pooled.digest,
        }
        models[kind] = model
        log(f"{kind:20s} calibration={result.method:8s} pooled forward log loss={scores}")

    # ---- 3. Freeze all choices before fitting any evaluated calibrator.
    selected = select_family({k: v["validation_log_loss_crossfit"] for k, v in val_report.items()})
    for kind, model in models.items():
        p, y = mirrored_raw(model, val)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.calibrator = Calibrator(val_report[kind]["calibration_method"]).fit(p, y)
    log(f"selected production model: {selected}")
    return models, val_report, protocol, selected


def main() -> None:
    np.random.seed(RANDOM_SEED)
    data = build_all(save=True)
    train, val, metadata, plan = development_split(data)
    models, val_report, protocol, selected = select_winner(train, val, metadata, plan)

    # ---- 4. final, one-time test evaluation
    fights = data["fights"]
    test = build_training_table(fights.loc[fights.event_date >= TEST_START], data["appearances"], data["fighters"])
    if test.empty or not (test.event_date >= TEST_START).all():
        raise ValueError("expected a nonempty protected test split")
    y_test = test["label"].to_numpy()
    rows, diag = [], {}
    for name, fn in baselines(train).items():
        rows.append({"model": name, **ev.metrics(y_test, fn(test))})
    for kind, m in models.items():
        p = m.predict_proba_symmetric(test)
        rows.append({"model": kind, **ev.metrics(y_test, p)})
        diag[kind] = ev.diagnostics(y_test, p)
        raw_ab = m.oriented_proba(test)
        from src.modeling import swap
        raw_ba = m.oriented_proba(swap(test))
        diag[kind]["mean_abs_reversal_gap_before_symmetrisation"] = float(np.mean(np.abs(raw_ab - (1 - raw_ba))))
    table_df = ev.results_table(rows)
    log("test-set results (selected model chosen before this table was computed):\n" + table_df.to_string())

    prod = models[selected]
    importance = {
        "model_specific": feature_importance(prod),
        "group_permutation_log_loss_increase_validation": group_permutation_importance(prod, val),
        "logistic_regression_standardized_coefficients": feature_importance(models["logistic_regression"])["values"],
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(prod, MODELS_DIR / "evaluated_model.joblib")  # the exact artifact the test metrics describe

    # ---- 5. method of victory (conditional on the winner), then the joint six-way outcome
    method_model, method_report = train_method_model(data["fights"], data["appearances"], data["fighters"], log=log)
    method_report["test_joint_six_way"] = joint_outcome_scores(prod, method_model, test, data)
    joblib.dump(method_model, MODELS_DIR / "evaluated_method_model.joblib")
    split_eval = round_split(data["fights"], METHOD_MIN_TRAIN_DATE, VALIDATION_START)
    method_report["round_of_finish"] = {
        "validation": round_of_finish_scores(prod, method_model, split_eval, data, VALIDATION_START, TEST_START),
        "test": round_of_finish_scores(prod, method_model, split_eval, data, TEST_START, "2100-01-01"),
        "split_evaluated": split_eval,
    }
    for period, r in method_report["round_of_finish"].items():
        if period in ("validation", "test"):
            log(f"round of finish ({period}, n={r['n']}): model {r['model_log_loss']:.4f} vs naive {r['naive_log_loss']:.4f}")

    # ---- 6. production refit: same configurations, every fight through the latest event
    if PRODUCTION_REFIT:
        table = pd.concat([train, val, test], ignore_index=True)
        deployed, production_fit = refit_for_production(selected, prod.params, prod.calibrator.method, table)
        deployed_method, method_fit = refit_method_model_all(
            data["fights"], data["appearances"], data["fighters"], method_report["C"])
        log(f"production refit: {selected} on {production_fit['n_fights']} fights "
            f"{production_fit['start']} .. {production_fit['end']}; method model on {method_fit['n_fights']} fights")
    else:
        deployed, deployed_method = prod, method_model
        production_fit = {"start": str(train["event_date"].min().date()), "end": str(val["event_date"].max().date()),
                          "n_fights": int(len(train)), "calibration": prod.calibrator.method}
        method_fit = None
    production_fit["refit_on_all_data"] = PRODUCTION_REFIT
    # The quality gate reads held-out metrics, which describe the *evaluated* model. Record
    # how closely the *deployed* refit agrees with it on the test period, so the gate also
    # catches a refit that went wrong (e.g. bad data confined to the newest fights).
    p_eval, p_dep = prod.predict_proba_symmetric(test), deployed.predict_proba_symmetric(test)
    production_fit["agreement_with_evaluated_on_test"] = {
        "mean_abs_diff": float(np.mean(np.abs(p_eval - p_dep))),
        "same_favourite_rate": float(np.mean((p_eval >= 0.5) == (p_dep >= 0.5))),
    }
    log(f"deployed vs evaluated on test: {production_fit['agreement_with_evaluated_on_test']}")
    method_report["production_fit"] = method_fit
    joblib.dump(deployed, MODELS_DIR / "model.joblib")
    joblib.dump(deployed_method, MODELS_DIR / "method_model.joblib")
    split_deployed = (round_split(data["fights"], METHOD_MIN_TRAIN_DATE, "2100-01-01") if PRODUCTION_REFIT
                      else split_eval)
    (MODELS_DIR / "round_split.json").write_text(json.dumps(split_deployed, indent=2))
    for kind, m in models.items():
        joblib.dump(m, MODELS_DIR / f"candidate_{kind}.joblib")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    test_metrics = next(r for r in rows if r["model"] == selected)
    metadata = {
        "trained_at_utc": now,
        "model_type": selected,
        "estimator_class": type(prod.estimator).__name__,
        "hyperparameters": prod.params,
        "calibration_method": prod.calibrator.method,
        "prediction_rule": "symmetrised: P(A) = 0.5 * (p(A,B) + 1 - p(B,A)), after calibration",
        "feature_names": MODEL_FEATURES,
        "diff_features": DIFF_FEATURES,
        "context_features": CONTEXT_FEATURES,
        "feature_groups": FEATURE_GROUPS,
        "periods": {"train": ev.date_range(train), "validation": ev.date_range(val), "test": ev.date_range(test),
                    "min_train_date": MIN_TRAIN_DATE},
        "n_training_examples": int(len(train)),
        "n_training_rows_mirrored": int(2 * len(train)),
        "random_seed": RANDOM_SEED,
        "data_source": {"repo": "https://github.com/Greco1899/scrape_ufc_stats", "commit": source_commit(),
                        "latest_fight_date": str(data["fights"]["event_date"].max().date()),
                        "n_fights": int(len(data["fights"])),
                        "n_binary_outcome_fights": int(data["fights"]["winner_side"].notna().sum())},
        "test_metrics": test_metrics,
        "production_fit": production_fit,
        "staleness_policy": {
            "recalibrate_after_days": RECALIBRATE_AFTER_DAYS,
            "retrain_after_days": RETRAIN_AFTER_DAYS,
            "measured_from": "production_fit.end (last fight the deployed weights were fit on)",
            "note": "Cheap proxies for an ongoing retain/recalibrate/refit decision (model weights "
                    "age even though fighter profiles keep advancing with every rebuild). Not a "
                    "formal utility-optimal schedule -- see README 'Model staleness'.",
        },
    }
    evaluation = {
        "selected_model": selected,
        "selection_rule": (
            "minimize pooled forward-only validation log loss per fight for each family "
            "(exact calibration ties prefer none), then choose the lowest loss in grid order "
            f"and prefer logistic regression if its excess loss is strictly below {SIMPLICITY_MARGIN}"
        ),
        "calibration_protocol": protocol,
        "validation": val_report,
        "test_results": table_df.reset_index().to_dict(orient="records"),
        "test_diagnostics": diag,
        "importance": importance,
        "periods": metadata["periods"],
        "method_model": method_report,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str, allow_nan=False))
    (MODELS_DIR / "evaluation.json").write_text(json.dumps(evaluation, indent=2, default=str, allow_nan=False))
    log(f"saved model + metadata to {MODELS_DIR}")


if __name__ == "__main__":
    main()
