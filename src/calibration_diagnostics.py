"""Paired historical scoring and diagnostics, independent of model fitting and storage."""

from collections import defaultdict
from dataclasses import dataclass
import math
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src import evaluate
from src.chronological_benchmark import Fight
from src.prospective_comparison_metrics import PairedMetric, _skill
from src.prospective_uncertainty import Evidence, UncertaintyConfig, _metric


CLIP = 1e-6
BOOTSTRAP = UncertaintyConfig(confidence=.95, repetitions=2000, seed=42, minimum_events=20)


@dataclass(frozen=True)
class Contribution:
    log_loss: float
    brier: float
    accuracy: int


def _score(p: float, label: int) -> Contribution:
    p = min(max(p, CLIP), 1 - CLIP)
    loss = -math.log(p) if label else -math.log1p(-p)
    return Contribution(loss, (p - label)**2, int((p >= .5) == label))


@dataclass(frozen=True)
class Observation:
    fight: Fight
    fold: int
    label: int
    reference: float
    candidate: float
    reference_error: float
    candidate_error: float

    def __post_init__(self):
        if self.label not in (0, 1) or not (0 <= self.reference <= 1 and 0 <= self.candidate <= 1):
            raise ValueError("expected binary label and finite probabilities")
        if not (0 <= self.reference_error <= 1e-12 and 0 <= self.candidate_error <= 1e-12):
            raise ValueError("invalid reversal error")

    @property
    def contributions(self) -> tuple[Contribution, Contribution]:
        return _score(self.reference, self.label), _score(self.candidate, self.label)


@dataclass(frozen=True)
class Recalibration:
    intercept: float | None = None
    slope: float | None = None
    reason: str | None = None


def recalibration(y: np.ndarray, p: np.ndarray) -> Recalibration:
    """Joint unpenalized logistic regression on the clipped fighter-A logit."""
    p = np.clip(p, CLIP, 1 - CLIP)
    if len(np.unique(y)) < 2:
        return Recalibration(reason="one class")
    if np.ptp(p) == 0:
        return Recalibration(reason="constant")
    # With one predictor, disjoint or just-touching class ranges imply
    # complete or quasi-complete separation (in either direction).
    a, b = p[y == 0], p[y == 1]
    if a.max() <= b.min() or b.max() <= a.min():
        return Recalibration(reason="separation")
    z = np.log(p / (1 - p)).reshape(-1, 1)
    estimator = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(z, y)
        intercept, slope = float(estimator.intercept_[0]), float(estimator.coef_[0, 0])
        if (np.isfinite([intercept, slope]).all()
                and estimator.n_iter_[0] < estimator.max_iter):
            return Recalibration(intercept, slope)
    except (ConvergenceWarning, ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        pass
    return Recalibration(reason="fit failed")


@dataclass(frozen=True)
class Bin:
    lower: float
    upper: float
    count: int
    mean: float | None
    frequency: float | None
    gap: float | None


def _reliability(y: np.ndarray, p: np.ndarray) -> tuple[Bin, ...]:
    edges = np.arange(11) / 10
    indices = np.searchsorted(edges[1:-1], p, side="right")
    bins = []
    for i in range(10):
        mask = indices == i
        n = int(mask.sum())
        mean = float(p[mask].mean()) if n else None
        frequency = float(y[mask].mean()) if n else None
        bins.append(Bin(i / 10, (i + 1) / 10, n, mean, frequency,
                        abs(mean - frequency) if n else None))
    if sum(b.count for b in bins) != len(y):
        raise ValueError("unreconciled reliability bins")
    return tuple(bins)


@dataclass(frozen=True)
class Arm:
    n: int
    log_loss: float
    brier: float
    accuracy: float
    roc_auc: float | None
    skill: float
    mean_probability: float
    favorite_confidence: float
    max_reversal_error: float
    ties: int
    diagnostic: Recalibration
    bins: tuple[Bin, ...]
    ece: float


def _arm(y: np.ndarray, probabilities: list[float], error: float) -> Arm:
    p = np.clip(probabilities, CLIP, 1 - CLIP)
    scores = evaluate.metrics(y, p)
    if math.isnan(scores["roc_auc"]):
        scores["roc_auc"] = None
    bins = _reliability(y, p)
    return Arm(**scores, skill=1 - scores["brier"] / .25,
               mean_probability=float(p.mean()), favorite_confidence=float(np.maximum(p, 1 - p).mean()),
               max_reversal_error=error, ties=int((p == .5).sum()),
               diagnostic=recalibration(y, p), bins=bins,
               ece=math.fsum(b.count * b.gap for b in bins if b.count) / len(y))


@dataclass(frozen=True)
class Summary:
    reference: Arm
    candidate: Arm
    disagreements: int
    log_loss: PairedMetric
    brier: PairedMetric
    skill: PairedMetric
    accuracy: PairedMetric


def summarize(rows: tuple[Observation, ...], config: UncertaintyConfig = BOOTSTRAP) -> Summary:
    """Score the unique fight union. M5 primitives operate on signed contributions only."""
    if not rows or len({r.fight.fight_id for r in rows}) != len(rows):
        raise ValueError("expected nonempty unique scored fights")
    ordered = sorted(rows, key=lambda r: (r.fight.event_date, r.fight.fight_id))
    y = np.array([r.label for r in ordered])
    reference = _arm(y, [r.reference for r in ordered], max(r.reference_error for r in ordered))
    candidate = _arm(y, [r.candidate for r in ordered], max(r.candidate_error for r in ordered))
    disagreements = sum((r.reference < .5 < r.candidate or r.candidate < .5 < r.reference)
                        for r in ordered)
    pairs = [r.contributions for r in ordered]

    def paired(name: str, sign: int) -> PairedMetric:
        groups = defaultdict(list)
        for row, (a, b) in zip(ordered, pairs, strict=True):
            groups[row.fight.event].append(sign * (getattr(a, name) - getattr(b, name)))
        improvement = math.fsum(v for g in groups.values() for v in g) / len(rows)
        ref, cand = getattr(reference, name), getattr(candidate, name)
        if not math.isclose(improvement, sign * (ref - cand), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{name} contributions disagree with historical scoring")
        result = _metric(groups, improvement, config, Evidence.NO_EVALUATED)
        return PairedMetric(ref, cand, improvement, len(rows), result.events,
                            result.bootstrap, result.warnings)

    brier = paired("brier", 1)
    return Summary(reference, candidate, disagreements, paired("log_loss", 1), brier,
                   _skill(brier), paired("accuracy", -1))
