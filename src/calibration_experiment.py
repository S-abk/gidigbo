"""M6.1b historical replay. Run explicitly with python -m src.calibration_experiment."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration_diagnostics import BOOTSTRAP, Observation, Summary, summarize
from src.chronological_benchmark import BenchmarkConfig, BenchmarkPlan, Population, plan_benchmark
from src.config import MODELS_DIR, PROCESSED_DIR
from src.features import MODEL_FEATURES, build_training_table, orientation_flip
from src.modeling import Calibrator, FightModel, swap
from src.train import mirrored_raw


SOURCE = "32a944381ee622963a979cc40fa6a9c12d401f4e"
MODEL_SHA = "618f38913e81a275fce50aabdc43d4bf1b94798c4d61283c170f2bd7d63708c1"
FIGHTS_SHA = "dcb8918ae2b9a2dc06847f514ec72522310392780033a183cf32cc2a77d45bc0"
APPEARANCES_SHA = "077190a35252f9a5e9c8fc0e01cdc07788e78743ffb508589bbb10cf9665769f"
FIGHTERS_SHA = "152200ec1c7c1d6738fb3fa160c49949f627e0d9f7fc9fdffb5a8934a1cbe67b"

# Independent M6.1a audit, in planner order (each calibration followed by its score).
MEMBERSHIPS = (
    (269, 33, "e3d2c9e5c849831478a89706e65a42dc43ffcdcad1e311740b51eddba018525b"),
    (6046, 556, "308c6ac200eb1ac594f26a9424b93efe2b5adf09dd5becf2f75656c91a5db49c"),
    (256, 21, "b9d4296c2d355f87947dab8badcce91087fda4c464867c50184ba6405991b92d"),
    (250, 21, "222ccad8efde9e52f01e9ded8d7cfe32bec0dba5efa3f1ecf74fe409c31a489d"),
    (506, 42, "36d8b83f564f9336295197baa9088a165dbc7684201e581b624e8dc212a4c12c"),
    (248, 21, "49ac249bf241b2b4215af15ab90210646429f5bf34fecbcde2e2ea213787e2bc"),
    (754, 63, "8c38a6b84c4bf88ffcc9ee545072067541ecb4572c315b3ed3b41e091cb85d48"),
    (256, 22, "f5ad2afed91168d028cbf2bbec32a8434bf258aa6f9b415687dc58c334fe12f1"),
    (754, 64, "7a545acf5c3b3e97ddf1843190b1bc8b55f3d2a7ccc77f33e4add3a9fa185638"),
    (1565, 127, "781214ca4da59e6e44b9c10390e9954d0717cc9f6113e8e8c7055f04297140f1"),
    (158, 145, "d4b6b44da43f3074d082b97fb89f5e8cab4655b7ad00fd31c372deb367566df9"),
)


def _verified(path: Path, digest: str) -> BytesIO:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return BytesIO(data)


def _check_logistic(estimator: LogisticRegression, features: int, c: float) -> None:
    if not (isinstance(estimator, LogisticRegression) and estimator.C == c
            and np.array_equal(estimator.classes_, [0, 1])
            and estimator.coef_.shape == (1, features) and estimator.intercept_.shape == (1,)
            and np.isfinite(estimator.coef_).all() and np.isfinite(estimator.intercept_).all()
            and 0 < estimator.n_iter_[0] < estimator.max_iter):
        raise ValueError("invalid or unconverged fitted logistic regression")


def _load_reference(path: Path) -> FightModel:
    if path.name != "evaluated_model.joblib":
        raise ValueError("only evaluated_model.joblib is eligible")
    model = joblib.load(_verified(path, MODEL_SHA))
    if not (isinstance(model, FightModel) and model.kind == "logistic_regression"
            and model.params == {"C": .01} and isinstance(model.calibrator, Calibrator)
            and model.calibrator.method == "none" and model.calibrator._model is None
            and isinstance(model.estimator, Pipeline)
            and list(model.estimator.named_steps) == ["scale", "clf"]):
        raise ValueError("unexpected evaluated model structure")
    scale = model.estimator["scale"]
    if not (isinstance(scale, StandardScaler) and scale.n_samples_seen_ == 12092
            and list(scale.feature_names_in_) == MODEL_FEATURES
            and np.isfinite(scale.mean_).all() and np.isfinite(scale.scale_).all()
            and (scale.scale_ > 0).all()):
        raise ValueError("unexpected evaluated feature schema or training size")
    _check_logistic(model.estimator["clf"], len(MODEL_FEATURES), .01)
    return model


def _audit(plan: BenchmarkPlan) -> None:
    folds = [p for f in plan.folds for p in (f.calibration, f.scoring)]
    populations = [plan.before_base, plan.base, *folds, plan.pooled, plan.protected, plan.non_binary]
    for pop, expected in zip(populations, MEMBERSHIPS, strict=True):
        if (pop.fight_count, pop.event_count, pop.digest) != expected:
            raise ValueError(f"unexpected membership for population starting {pop.min_date}")

    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    production = meta["production_fit"]
    base = plan.base
    if not (meta["data_source"]["commit"] == SOURCE and meta["feature_names"] == MODEL_FEATURES
            and meta["model_type"] == "logistic_regression" and meta["estimator_class"] == "Pipeline"
            and meta["hyperparameters"] == {"C": .01} and meta["calibration_method"] == "none"
            and meta["n_training_examples"] == base.fight_count
            and meta["n_training_rows_mirrored"] == 2 * base.fight_count
            and meta["periods"]["train"] == {"start": str(base.min_date), "end": str(base.max_date),
                                             "n_fights": base.fight_count}
            and production["refit_on_all_data"] is True and production["n_fights"] == 8621
            and production["end"] == str(plan.protected.max_date)):
        raise ValueError("training or production refit metadata mismatch")


def _join(table: pd.DataFrame, population: Population) -> pd.DataFrame:
    selected = table.loc[list(population.fight_ids)]
    if (tuple(selected.index) != population.fight_ids
            or tuple(selected.event) != tuple(f.event for f in population.fights)
            or tuple(selected.event_date) != tuple(pd.Timestamp(f.event_date) for f in population.fights)):
        raise ValueError("feature join contradicts planned fight or event")
    return selected


def _prepare(plan: BenchmarkPlan, fights: pd.DataFrame, appearances: pd.DataFrame,
             fighters: pd.DataFrame) -> pd.DataFrame:
    """Restrict both histories before feature construction, then reconcile every binary row."""
    stop = pd.Timestamp(plan.config.scoring_edges[-1])
    fights = fights.loc[fights.event_date < stop].sort_values(["event_date", "fight_id"])
    apps = appearances.loc[appearances.event_date < stop].sort_values(["event_date", "fight_id", "fighter_id"])
    if fights.fight_id.duplicated().any() or apps.duplicated(["fight_id", "fighter_id"]).any():
        raise ValueError("duplicate historical input")
    source = fights.set_index("fight_id")
    if set(apps.fight_id) != set(source.index) or len(apps) != 2 * len(fights):
        raise ValueError("missing or unexpected appearance")
    matched = source.loc[apps.fight_id]
    first = apps.fighter_id.to_numpy() == matched.fighter_1_id.to_numpy()
    second = apps.fighter_id.to_numpy() == matched.fighter_2_id.to_numpy()
    binary = matched.winner_side.notna().to_numpy()
    won = matched.winner_side.to_numpy() == np.where(first, 1, 2)
    if not ((first ^ second).all() and np.array_equal(matched.event, apps.event)
            and np.array_equal(matched.event_date, apps.event_date)
            and np.array_equal(apps.result.to_numpy()[binary], np.where(won[binary], "W", "L"))):
        raise ValueError("conflicting appearance identity, event or outcome")

    table = build_training_table(fights, apps, fighters).set_index("fight_id")
    history = Population(plan.before_base.fights + plan.base.fights +
                         plan.folds[0].calibration.fights + plan.pooled.fights)
    if not table.index.is_unique or set(table.index) != set(history.fight_ids):
        raise ValueError("missing, duplicate or unexpected binary feature row")
    table = _join(table, history)
    aligned = source.loc[table.index]
    flip = orientation_flip(table.index)
    a, b = aligned.fighter_1_id, aligned.fighter_2_id
    if not (aligned.winner_side.isin([1, 2]).all()
            and np.array_equal(table.fighter_a_id, np.where(flip, b, a))
            and np.array_equal(table.fighter_b_id, np.where(flip, a, b))
            and np.array_equal(table.label, aligned.winner_side == np.where(flip, 2, 1))
            and np.isfinite(table[MODEL_FEATURES].to_numpy()).all()):
        raise ValueError("invalid orientation, label or features")
    return table


@dataclass(frozen=True)
class SigmoidFit:
    coefficient: float
    intercept: float


@dataclass(frozen=True)
class Experiment:
    plan: BenchmarkPlan
    observations: tuple[Observation, ...]
    digest: str
    fits: tuple[SigmoidFit, ...]
    folds: tuple[Summary, ...]
    pooled: Summary


def prediction_digest(rows: tuple[Observation, ...]) -> str:
    ordered = sorted(rows, key=lambda r: (r.fight.event_date, r.fight.fight_id))
    manifest = [[r.fight.fight_id, r.fight.event, r.fight.event_date.isoformat(),
                 r.fold, r.label, r.reference.hex(), r.candidate.hex()] for r in ordered]
    return sha256(json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _validate_probabilities(p: np.ndarray, n: int) -> None:
    if p.shape != (n,) or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("expected one finite probability per orientation")


def _fit(reference: FightModel, history: pd.DataFrame) -> tuple[FightModel, SigmoidFit]:
    p, y = mirrored_raw(reference, history)
    _validate_probabilities(p, 2 * len(history))
    if len(y) != len(p) or set(y) != {0, 1}:
        raise ValueError("expected both classes in mirrored history")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        cal = Calibrator("sigmoid").fit(p, y)
    if cal.method != "sigmoid":
        raise ValueError("expected sigmoid calibration")
    fitted = cal._model
    _check_logistic(fitted, 1, 1e6)
    candidate = FightModel(reference.kind, reference.params.copy(), reference.estimator, cal)
    return candidate, SigmoidFit(float(fitted.coef_[0, 0]), float(fitted.intercept_[0]))


def _predict(model: FightModel, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = model.predict_proba_symmetric(features)
    reverse = model.predict_proba_symmetric(swap(features))
    _validate_probabilities(p, len(features))
    _validate_probabilities(reverse, len(features))
    return p, np.abs(p + reverse - 1)


def _replay(plan: BenchmarkPlan, table: pd.DataFrame, reference: FightModel) -> Experiment:
    fits, folds, observations = [], [], []
    for i, fold in enumerate(plan.folds, 1):
        candidate, fit = _fit(reference, _join(table, fold.calibration))
        fits.append(fit)
        scoring = _join(table, fold.scoring)
        x = scoring[MODEL_FEATURES]
        p, e = _predict(reference, x)
        q, f = _predict(candidate, x)
        rows = tuple(Observation(fight, i, int(y), float(a), float(b), float(u), float(v))
                     for fight, y, a, b, u, v in zip(fold.scoring.fights, scoring.label, p, q, e, f,
                                                     strict=True))
        observations.extend(rows)
        folds.append(summarize(rows))
    if tuple(r.fight for r in observations) != plan.pooled.fights:
        raise ValueError("paired scoring membership mismatch")
    rows = tuple(observations)
    return Experiment(plan, rows, prediction_digest(rows), tuple(fits), tuple(folds), summarize(rows))


def run_experiment() -> Experiment:
    """Run the fixed protocol in memory from verified artifacts, with no output files."""
    if (PROCESSED_DIR / "SOURCE_COMMIT").read_text().strip() != SOURCE:
        raise ValueError("unexpected processed dataset source")
    config = BenchmarkConfig()
    data = _verified(PROCESSED_DIR / "fights.parquet", FIGHTS_SHA)
    # Only eligibility metadata crosses the protection boundary. Never read a
    # protected winner direction or appearance into the feature builder.
    meta = pd.read_parquet(data, columns=["fight_id", "event", "event_date", "result_type"],
                           use_threads=False)
    plan = plan_benchmark(meta.assign(is_binary=meta.result_type.eq("win")), config)
    _audit(plan)
    reference = _load_reference(MODELS_DIR / "evaluated_model.joblib")
    data.seek(0)
    filters = [("event_date", "<", pd.Timestamp(config.scoring_edges[-1]))]
    fights = pd.read_parquet(data, filters=filters, use_threads=False)
    appearances = pd.read_parquet(_verified(PROCESSED_DIR / "appearances.parquet", APPEARANCES_SHA),
                                  filters=filters, use_threads=False)
    fighters = pd.read_parquet(_verified(PROCESSED_DIR / "fighters.parquet", FIGHTERS_SHA),
                               use_threads=False)
    return _replay(plan, _prepare(plan, fights, appearances, fighters), reference)


if __name__ == "__main__":
    result = run_experiment()
    print(json.dumps({"membership": result.plan.pooled.digest, "predictions": result.digest,
                      "bootstrap": asdict(BOOTSTRAP), "fits": [asdict(f) for f in result.fits],
                      "folds": [asdict(f) for f in result.folds], "pooled": asdict(result.pooled)},
                     allow_nan=False, indent=2))
