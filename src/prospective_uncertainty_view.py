"""Format one winner uncertainty result without selecting or scoring forecasts."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from .prospective_evaluation_view import (
    UNAVAILABLE_DISPLAY, format_metric_float, format_metric_pct, format_signed_float,
)
from .prospective_uncertainty import Evidence, Interval, UncertaintyReport


_REASONS = {
    Evidence.NO_EVALUATED: "No evaluated fights",
    Evidence.NO_DIRECTIONAL: "No directional picks",
    Evidence.SINGLE_EVENT: "One event",
    Evidence.INSUFFICIENT_EVENTS: "Too few events",
    Evidence.DEGENERATE: "No bootstrap spread",
    Evidence.INSUFFICIENT_VALID: "Too few valid replicates",
}
_WARNINGS = {
    Evidence.VERY_LIMITED: "Very limited event coverage",
    Evidence.LIMITED: "Limited event coverage",
    Evidence.MIXED: "Intervals cover multiple model releases.",
    Evidence.POOLED: "Intervals pool all cohorts.",
    Evidence.INDEPENDENCE: "Wilson assumes independent matchups.",
}


@dataclass(frozen=True)
class UncertaintyView:
    rows: tuple[dict[str, str | int], ...]
    notes: tuple[str, ...]
    wilson: str
    replicates: tuple[dict[str, str], ...]
    method: str


def _interval(interval: Interval, fmt: Callable[[float | None], str]) -> str:
    if interval.reason is not None:
        return _REASONS[interval.reason]
    low, high = fmt(interval.lower), fmt(interval.upper)
    if UNAVAILABLE_DISPLAY in (low, high):
        return UNAVAILABLE_DISPLAY
    return f"{low} to {high}"


def build_uncertainty_view(report: UncertaintyReport) -> UncertaintyView:
    cfg = report.config
    confidence = f"{cfg.confidence * 100:.12g}%"
    accuracy = report.directional_accuracy
    metrics = (
        ("Directional accuracy", accuracy, format_metric_pct),
        ("Binary Brier score", report.brier_score, format_metric_float),
        ("Natural log loss", report.log_loss, format_metric_float),
        ("Brier skill score", report.brier_skill_score, format_signed_float),
    )
    rows = []
    replicates = []
    coverage = defaultdict(list)
    for label, metric, fmt in metrics:
        ci = metric.bootstrap
        rows.append({
            "Metric": label,
            "Estimate": fmt(metric.estimate),
            "Observations": metric.observations,
            "Events": metric.events,
            f"{confidence} event bootstrap CI": _interval(ci, fmt),
        })
        for warning in metric.warnings:
            coverage[warning].append(label)
        replicates.append({
            "Metric": label,
            "Bootstrap": (f"{ci.valid:,} valid · {ci.invalid:,} invalid"
                          if ci.valid or ci.invalid else "Skipped"),
        })

    notes = [_WARNINGS[w] for w in report.warnings]
    for warning, labels in coverage.items():
        scope = "" if len(labels) == len(metrics) else " for " + ", ".join(labels).lower()
        notes.append(f"{_WARNINGS[warning]}{scope}.")

    interval = report.accuracy_wilson
    limits = (_interval(interval, format_metric_pct) if interval.reason is None
              else UNAVAILABLE_DISPLAY)
    wilson = (
        f"**{confidence} Wilson interval for directional accuracy** · {limits} "
        f"({accuracy.observations:,} directional picks). "
        + " ".join(_WARNINGS[w] for w in interval.warnings)
        + " Fights on the same card may be related, so Wilson cannot replace the event bootstrap."
    )
    method = (
        f"The {confidence} confidence intervals (CIs) use an event-clustered percentile bootstrap "
        f"with {cfg.repetitions:,} requested repetitions and deterministic seed {cfg.seed}. "
        f"Each metric needs at least {cfg.minimum_events} contributing events. "
        "We resample whole events and give each contributing matchup equal weight. "
        "Events are treated as independent, though recurring fighters can link different events."
    )
    return UncertaintyView(tuple(rows), tuple(notes), wilson, tuple(replicates), method)
