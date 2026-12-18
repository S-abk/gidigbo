"""In-memory, forward-only calibration selection for an already fitted winner model."""

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Literal
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss

from src.chronological_benchmark import BenchmarkConfig, BenchmarkPlan, Fight, plan_benchmark
from src.features import MODEL_FEATURES, mirror, orientation_flip
from src.modeling import Calibrator, FightModel, swap


@dataclass(frozen=True, slots=True)
class Prediction:
    fight: Fight
    fold: int
    label: int
    none: float
    sigmoid: float


@dataclass(frozen=True, slots=True)
class LogLosses:
    none: float
    sigmoid: float

    @property
    def improvement(self) -> float:
        """Nats per fight saved by sigmoid. Positive favors sigmoid."""
        return self.none - self.sigmoid


@dataclass(frozen=True, slots=True)
class CalibrationSelection:
    family: str
    plan: BenchmarkPlan
    fold_losses: tuple[LogLosses, ...]
    pooled: LogLosses
    predictions: tuple[Prediction, ...]
    metric: str = "pooled natural log loss per fight"
    direction: str = "minimize"
    tie_break: str = "prefer none on exact equality"

    @property
    def method(self) -> Literal["none", "sigmoid"]:
        return "sigmoid" if self.pooled.sigmoid < self.pooled.none else "none"


_KEYS = ["fight_id", "event", "event_date"]


def _require(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError(f"{name} must be a DataFrame with unique columns")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")


def _numeric(frame: pd.DataFrame) -> np.ndarray:
    if any(dtype.kind not in "iuf" for dtype in frame.dtypes):
        raise ValueError("expected real numeric values")
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("expected finite values")
    return values


def _development_table(features: pd.DataFrame, metadata: pd.DataFrame,
                       base_training: pd.DataFrame, plan: BenchmarkPlan) -> pd.DataFrame:
    _require(base_training, _KEYS, "base training")
    _require(features, [*_KEYS, "fighter_a_id", "fighter_b_id", "label", *MODEL_FEATURES], "features")
    ids = plan.folds[0].calibration.fight_ids + plan.pooled.fight_ids
    for name, frame, expected in (("base training", base_training, plan.base.fight_ids),
                                  ("development", features, ids)):
        if "is_binary" in frame and not all(pd.api.types.is_bool(v) and v for v in frame.is_binary):
            raise ValueError(f"expected only binary {name} fights")
        if len(frame) != len(expected) or set(frame.fight_id) != set(expected):
            raise ValueError(f"missing, duplicate or unexpected {name} fight IDs")

    # Re-plan the two actual inputs, independently of the eligibility manifest.
    # This also applies the planner's strict date, ID, duplicate and event checks.
    joined = pd.concat([base_training[_KEYS], features[_KEYS]], ignore_index=True)
    actual = plan_benchmark(joined.assign(is_binary=True), plan.config)
    if actual.base != plan.base or actual.folds != plan.folds:
        raise ValueError("base training or development events and dates disagree with metadata")

    table = features.set_index("fight_id").loc[list(ids)]
    source = metadata.set_index("fight_id").loc[list(ids)]
    for column in ("fighter_1_id", "fighter_2_id"):
        if not all(isinstance(v, str) and v and v.strip() == v and v.isprintable()
                   for v in source[column]):
            raise ValueError("invalid source fighter identity")
    a, b = source.fighter_1_id, source.fighter_2_id
    flip = orientation_flip(table.index)
    side = _numeric(source[["winner_side"]]).ravel()
    labels = _numeric(table[["label"]]).ravel()
    if ((a == b).any() or not np.isin(side, [1, 2]).all()
            or not np.array_equal(table.fighter_a_id, np.where(flip, b, a))
            or not np.array_equal(table.fighter_b_id, np.where(flip, a, b))
            or not np.array_equal(labels, side == np.where(flip, 2, 1))):
        raise ValueError("invalid fighter orientation or binary label")
    # Float conversion before negation also prevents unsigned differences wrapping.
    x = pd.DataFrame(_numeric(table[MODEL_FEATURES]), index=table.index, columns=MODEL_FEATURES)
    return x.assign(label=labels.astype(int))


def _probabilities(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    p = np.asarray(values)
    if p.shape != shape or p.dtype.kind not in "iuf" or not ((0 <= p) & (p <= 1)).all():
        raise ValueError(f"expected finite probabilities in [0, 1] with shape {shape}")
    # Calibrator's logit and FightModel's symmetric mean depend on the input dtype.
    return p


def _complementary(a: np.ndarray, b: np.ndarray) -> bool:
    # Each float32 symmetric prediction rounds twice before halving, so the
    # two directions can differ from unity by up to one epsilon in total.
    # Widen only the check so addition cannot hide a discrepancy.
    atol = np.finfo(np.float32).eps if a.dtype == b.dtype == np.float32 else 1e-12
    return bool(np.all(np.abs(np.add(a, b, dtype=np.float64) - 1) <= atol))


class _CheckedModel(FightModel):
    """Keep FightModel's symmetric rule while checking both sides before averaging."""

    def raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = _probabilities(self.estimator.predict_proba(X[MODEL_FEATURES]), (len(X), 2))
        if not _complementary(p[:, 0], p[:, 1]):
            raise ValueError("binary probabilities must sum to one")
        return p[:, 1]

    def oriented_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _probabilities(super().oriented_proba(X), (len(X),))


def _reference(model: FightModel) -> _CheckedModel:
    if not (isinstance(model, FightModel) and isinstance(model.kind, str) and model.kind.strip()
            and isinstance(model.calibrator, Calibrator) and model.calibrator.method == "none"
            and model.calibrator._model is None):
        raise ValueError("expected an uncalibrated FightModel with a family name")
    estimator = deepcopy(model.estimator)
    if (not np.array_equal(getattr(estimator, "classes_", None), [0, 1])
            or not np.array_equal(getattr(estimator, "feature_names_in_", MODEL_FEATURES), MODEL_FEATURES)
            or getattr(estimator, "n_features_in_", len(MODEL_FEATURES)) != len(MODEL_FEATURES)):
        raise ValueError("expected fitted binary estimator with classes [0, 1] and MODEL_FEATURES")
    # Iteration limits indicate failed convergence for iterative linear solvers.
    # For boosting they can simply be the requested number of trees.
    classifier = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if hasattr(classifier, "coef_") and hasattr(classifier, "n_iter_") and hasattr(classifier, "max_iter"):
        iterations = np.asarray(classifier.n_iter_)
        if not iterations.size or not np.all((iterations >= 0) & (iterations < classifier.max_iter)):
            raise ValueError("invalid or unconverged base classifier")
    # Keep tree reductions deterministic and prediction caches private.
    if hasattr(estimator, "n_jobs"):
        estimator.n_jobs = 1
    return _CheckedModel(model.kind, {}, estimator)


def _fit_sigmoid(reference: _CheckedModel, history: pd.DataFrame) -> _CheckedModel:
    x = history[MODEL_FEATURES].reset_index(drop=True)
    y = history.label.to_numpy()
    both, labels = mirror(x, y)
    if (not both.equals(pd.concat([x, swap(x)], ignore_index=True))
            or not np.array_equal(labels, np.concatenate([y, 1 - y]))
            or set(labels) != {0, 1}):
        raise ValueError("invalid mirrored features or labels")

    raw = reference.raw_proba(both)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        cal = Calibrator("sigmoid").fit(raw, labels)
    if not isinstance(cal, Calibrator) or cal.method != "sigmoid" or cal._model is None:
        raise ValueError("missing fitted sigmoid")
    fit = cal._model
    if not (np.array_equal(fit.classes_, [0, 1]) and fit.coef_.shape == (1, 1)
            and fit.intercept_.shape == (1,) and np.isfinite(fit.coef_).all()
            and np.isfinite(fit.intercept_).all() and fit.n_iter_.shape == (1,)
            and 0 <= fit.n_iter_[0] < fit.max_iter):
        raise ValueError("invalid or unconverged sigmoid")
    return _CheckedModel(reference.kind, {}, reference.estimator, cal)


def _predict(model: _CheckedModel, x: pd.DataFrame) -> np.ndarray:
    p = _probabilities(model.predict_proba_symmetric(x), (len(x),))
    reverse = _probabilities(model.predict_proba_symmetric(swap(x)), (len(x),))
    if not _complementary(p, reverse):
        raise ValueError("reversal symmetry violation")
    return p


def _losses(rows: tuple[Prediction, ...]) -> LogLosses:
    labels = [r.label for r in rows]

    def score(values: list[float]) -> float:
        # Score the finished, unclipped predictions in binary64 for both arms.
        p = np.asarray(values, dtype=np.float64)
        return float(log_loss(labels, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))

    return LogLosses(score([r.none for r in rows]), score([r.sigmoid for r in rows]))


def select_forward_calibration(
    model: FightModel,
    features: pd.DataFrame,
    *,
    metadata: pd.DataFrame,
    base_training: pd.DataFrame,
    config: BenchmarkConfig = BenchmarkConfig(),
    expected_plan: BenchmarkPlan | None = None,
) -> CalibrationSelection:
    """Choose a method without fitting a final calibrator or changing the reference.

    Supply the planner manifest with source fighter IDs and winner_side for
    development fights only, the exact unmirrored base membership, and one
    training-table row per development fight. An optional plan is an assertion,
    never the source of membership. See docs/calibration-selection.md.
    """
    if type(config) is not BenchmarkConfig:
        raise ValueError("expected a BenchmarkConfig")
    _require(metadata, [*_KEYS, "is_binary", "fighter_1_id", "fighter_2_id", "winner_side"], "metadata")
    plan = plan_benchmark(metadata, replace(config))  # Revalidate even a forged frozen config.
    if expected_plan is not None and (type(expected_plan) is not BenchmarkPlan or expected_plan != plan):
        raise ValueError("expected plan disagrees with canonical benchmark")
    table = _development_table(features, metadata, base_training, plan)
    reference = _reference(model)
    losses, predictions = [], []
    for number, fold in enumerate(plan.folds, 1):
        candidate = _fit_sigmoid(reference, table.loc[list(fold.calibration.fight_ids)])
        score = table.loc[list(fold.scoring.fight_ids)]
        x = score[MODEL_FEATURES].reset_index(drop=True)
        p, q = _predict(reference, x), _predict(candidate, x)
        rows = tuple(Prediction(fight, number, int(y), float(a), float(b))
                     for fight, y, a, b in zip(fold.scoring.fights, score.label, p, q, strict=True))
        losses.append(_losses(rows))
        predictions.extend(rows)

    pooled = tuple(predictions)
    if tuple(r.fight for r in pooled) != plan.pooled.fights:
        raise ValueError("scoring membership disagrees with pooled benchmark")
    return CalibrationSelection(reference.kind, plan, tuple(losses), _losses(pooled), pooled)
