"""Presentation helpers for paired snapshots. No ledger reads or scoring."""
from dataclasses import asdict
import math

from .prospective_comparison import ComparisonReport, Disposition, MatchupAudit, SelectionAudit
from .prospective_comparison_catalog import Catalog
from .prospective_comparison_metrics import (
    ComparisonEvidence, Interpretation, PairedComparisonReport, PairedObservation, WinnerContribution,
)
from .prospective_evaluation_view import (
    UNAVAILABLE_DISPLAY as DASH, format_metric_float, format_metric_pct, format_signed_float,
    format_signed_pp,
)
from .prospective_uncertainty import Evidence

INTERPRETATIONS = {
    Interpretation.CANDIDATE: "Favors candidate",
    Interpretation.REFERENCE: "Favors reference",
    Interpretation.ZERO: "Includes zero",
    Interpretation.UNAVAILABLE: "Unavailable",
}
NOTES = {
    ComparisonEvidence.INCOMPLETE: "Competitive overlap covers only part of the ledger.",
    ComparisonEvidence.DATASET: "Dataset provenance differs.",
    ComparisonEvidence.AS_OF: "Predictor as-of dates differ.",
    ComparisonEvidence.TIMING: "Recording times differ. Later forecasts may have more information.",
    ComparisonEvidence.GAP: "The recording gap limit restricts which pairs can enter.",
    ComparisonEvidence.COHORT: "This is a non-primary cohort.",
    ComparisonEvidence.TIES: "Directional ties reduce the shared accuracy sample.",
    ComparisonEvidence.DEPENDENCE: "Recurring fighters may link events.",
    ComparisonEvidence.REPRESENTATIVENESS: "Overlap may poorly represent future matchups.",
}
DISPOSITIONS = {
    Disposition.EVENT_FILTER: "Outside selected event",
    Disposition.COHORT_FILTER: "Outside selected cohort",
    Disposition.COHORT_MISMATCH: "Different cohorts",
    Disposition.GAP_EXCEEDED: "Recording gap exceeded",
    Disposition.NEITHER: "Neither qualifies",
    Disposition.CANDIDATE_ONLY: "Only candidate qualifies",
    Disposition.REFERENCE_ONLY: "Only reference qualifies",
    Disposition.WIN: "Competitive win",
}


def human(code: str) -> str:
    # Invalid-record diagnostics can include raw field contents after the code.
    code = code.partition(":")[0]
    return DISPOSITIONS.get(code, code.replace("_", " ").capitalize())


def release_labels(catalog: Catalog) -> dict[str, str]:
    """Use the shortest common display width that distinguishes all releases."""
    ids = [r.fingerprint for r in catalog.releases]
    width = next(n for n in range(12, 65) if len({fp[:n] for fp in ids}) == len(ids))
    return {r.fingerprint: f"{', '.join(r.versions)} · {r.fingerprint[:width]}"
            for r in catalog.releases}


def metrics_view(result: PairedComparisonReport):
    rows, details = [], []
    for label, metric, estimate, delta in (
        ("Directional accuracy", result.directional_accuracy, format_metric_pct, format_signed_pp),
        ("Binary Brier score", result.brier_score, format_metric_float, format_signed_float),
        ("Natural log loss", result.log_loss, format_metric_float, format_signed_float),
        ("Brier skill score", result.brier_skill_score, format_signed_float, format_signed_float),
    ):
        ci = metric.bootstrap
        available = ci.reason is None and all(
            v is not None and math.isfinite(v) for v in (ci.lower, ci.upper))
        interpretation = metric.interpretation if available else Interpretation.UNAVAILABLE
        rows.append({
            "Metric": label, "Reference": estimate(metric.reference),
            "Candidate": estimate(metric.candidate), "Improvement": delta(metric.improvement),
            "Observations": metric.observations, "Events": metric.events,
            f"{result.config.confidence:.0%} improvement CI":
                f"{delta(ci.lower)} to {delta(ci.upper)}" if available else DASH,
            "Interval": INTERPRETATIONS[interpretation],
        })
        details.append({
            "Metric": label, "Events": metric.events, "Valid": ci.valid, "Invalid": ci.invalid,
            "Evidence": " · ".join(human(w) for w in metric.warnings if isinstance(w, Evidence)) or DASH,
        })
    return rows, details


def agreement_rows(result: PairedComparisonReport):
    return [{"Prediction outcomes": human(key), "Pairs": value}
            for key, value in asdict(result.agreement).items()]


def population_note(report: ComparisonReport) -> str:
    c = report.coverage
    if not c.both:
        if not c.reference_only or not c.candidate_only:
            return "At least one release has no qualifying revisions."
        if not any(m.reference.revisions and m.candidate.revisions for m in report.matchups):
            return "These releases have no common recorded matchups."
        return "No matchup has qualifying revisions from both releases."
    if not c.compatible_pairs:
        if c.count(Disposition.INCOMPATIBLE_CONTEXT) == c.both:
            return "All jointly qualifying forecasts have incompatible bout contexts."
        return "No compatible pairs in this scope. Inspect final dispositions below."
    if c.compatible_pairs == c.count(Disposition.PENDING):
        return "All compatible pairs are pending settlement."
    if not c.count(Disposition.WIN):
        return "No competitive wins. Compatible pairs are pending or have noncompetitive outcomes."
    return ""


def matchup_name(row: MatchupAudit) -> str:
    ref = row.reference.forecast or row.candidate.forecast
    return f"{ref.fighter_a_name} vs {ref.fighter_b_name}" if ref else row.matchup_id


def audit_matches(row: MatchupAudit, status: str, query: str) -> bool:
    group = {Disposition.WIN: "Competitive", Disposition.PENDING: "Pending"}.get(
        row.disposition, "Excluded")
    if status not in ("All", group):
        return False
    fields = [row.event_id, row.matchup_id, human(row.disposition), *map(human, row.reasons)]
    for side in (row.reference, row.candidate):
        fields.extend(map(human, side.reasons))
        f = side.forecast
        if f:
            fields.extend((f.fighter_a_id, f.fighter_b_id, f.fighter_a_name, f.fighter_b_name))
    return query.strip().casefold() in " ".join(fields).casefold()


def _side_details(side: SelectionAudit, score: WinnerContribution | None) -> dict:
    fields = {
        "Selected revision": side.selected_revision, "Forecast ID": side.selected_id,
        "Qualifying / recorded": f"{side.qualifying} / {side.revisions}",
        "Selection issues": ", ".join(map(human, side.reasons)),
        "Invalid timestamps": side.invalid_timestamps, "Stored exclusions": side.stored_excluded,
        "Historical replays": side.historical_replays, "Cutoff exclusions": side.cutoff_excluded,
        "Post-outcome exclusions": side.post_outcome_excluded,
    }
    f = side.forecast
    if f:
        fields.update({
            "Recorded UTC": f.recorded_at_utc, "Version": f.model_version,
            "Original A": f"{f.fighter_a_name} · {f.fighter_a_id}",
            "Original B": f"{f.fighter_b_name} · {f.fighter_b_id}",
            "Weight as recorded": f.weight_class, "Canonical weight": f.canonical_weight_class,
            "Rounds": f.scheduled_rounds, "Title": f.is_title, "Cutoff UTC": f.eligibility_cutoff_utc,
            "Cohort": human(f.matchup_cohort), "Dataset commit": f.data_source_commit,
            "History through": f.latest_historical_fight_date, "Predictor as of": f.predictor_as_of_date,
        })
    if score:
        fields.update({
            "Predicted winner": score.predicted_winner_id or "Tie",
            "Correct": score.correct, "Binary Brier": format_metric_float(score.brier),
            "Natural log loss": format_metric_float(score.log_loss),
        })
    elif f:
        # No outcome contribution is available. Display only the recorded favorite.
        fields["Predicted winner"] = (
            "Tie" if f.prob_a == f.prob_b else max((f.fighter_a_id, f.fighter_b_id), key=f.probability_for)
        )
    return fields


def audit_details(row: MatchupAudit, observation: PairedObservation | None):
    """Align stored values by ID, retaining both original corners and raw terms."""
    sides = row.reference, row.candidate
    left = _side_details(sides[0], observation.reference if observation else None)
    right = _side_details(sides[1], observation.candidate if observation else None)
    fighters = sorted({fighter for side in sides if (f := side.forecast)
                       for fighter in (f.fighter_a_id, f.fighter_b_id)})
    for fighter in fighters:
        for fields, side in zip((left, right), sides):
            f = side.forecast
            if f and fighter in (f.fighter_a_id, f.fighter_b_id):
                fields[f"P({fighter})"] = str(f.probability_for(fighter))

    def display(value):
        return DASH if value is None or value == "" else str(value)

    return [{"Field": k, "Reference": display(left.get(k)), "Candidate": display(right.get(k))}
            for k in left | right]
