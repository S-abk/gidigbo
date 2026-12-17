"""M5B.2: Fast deterministic unit tests for Forecast Performance presentation & chart helpers.

Exercises pure view models, formatting, zero-vs-unavailable semantics, calibration Plotly
figure geometry, event/cohort/method breakdowns, audit filtering/pagination/details,
mixed-model provenance, and typed error classification using synthetic temporary SQLite
databases exclusively. Never accesses data/local/, production backups, or remote networks.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import pytest

from src.forecast_ledger import (
    ArtifactDigest,
    BoutContext,
    EventRef,
    FighterEntry,
    ForecastLedger,
    ForecastSubmission,
    LedgerNotInitializedError,
    MatchupCohort,
    ModelProvenance,
    OutcomeStatus,
    OutcomeSubmission,
    SchemaVersionError,
    UnsupportedSchemaVersionError,
)
from src.identity import ResolutionStatus
from src.prospective_evaluation import (
    CorruptLedgerError,
    EvaluationConfig,
    EvaluationError,
    EvaluationValidationError,
    ForecastSelectionPolicy,
    compute_favorite_calibration,
    compute_winner_metrics,
    evaluate_prospective_ledger,
)
from src.prospective_evaluation_ui import FORECAST_PERF_SESSION_KEYS
from src.prospective_evaluation_view import (
    ALL_OPTION,
    COHORT_MODE_COMBINED,
    UNAVAILABLE_DISPLAY,
    build_calibration_figure,
    build_calibration_table_rows,
    build_calibration_warnings,
    build_cohort_comparison_rows,
    build_combined_cohort_row,
    build_coverage_overview,
    build_event_breakdown_rows,
    build_exclusion_summary_rows,
    build_matchup_detail_view,
    build_method_class_breakdown,
    build_method_confusion_rows,
    build_method_exclusion_rows,
    build_provenance_view,
    build_scope_overview,
    classify_empty_state,
    classify_evaluation_error,
    extract_filter_options,
    filter_audit_matchups,
    format_accuracy_with_denom,
    format_audit_table_row,
    format_metric_float,
    format_metric_pct,
    format_short_hash,
    format_signed_float,
    format_signed_pp,
    paginate_sequence,
    resolve_active_summary,
    sanitize_filter_selections,
    sanitize_path_from_message,
)


class SteppableClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


def _prov(
    *,
    fp_char: str = "a",
    version: str = "1.0",
    model_type: str = "logistic_regression",
    data_commit_char: str = "c",
    hist_date: str = "2026-12-10",
    as_of_date: str = "2026-12-11",
    app_rev_char: str = "d",
    include_method: bool = True,
) -> ModelProvenance:
    return ModelProvenance(
        model_artifact_fingerprint=fp_char * 64,
        artifacts=(
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", include_method, 4161 if include_method else None, "2" * 64 if include_method else None),
            ArtifactDigest("round_split.json", include_method, 224 if include_method else None, "3" * 64 if include_method else None),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),
        model_type=model_type,
        model_version=version,
        data_source_commit=data_commit_char * 40,
        latest_historical_fight_date=hist_date,
        predictor_as_of_date=as_of_date,
        model_trained_at_utc="2026-12-12T06:00:00+00:00",
        app_git_revision=app_rev_char * 40,
    )


def _sub(
    *,
    event: EventRef,
    fa_id: str,
    fa_name: str,
    fb_id: str,
    fb_name: str,
    prob_a: float = 0.65,
    fa_prior: int = 8,
    fb_prior: int = 7,
    fa_status: ResolutionStatus = ResolutionStatus.EXACT,
    fb_status: ResolutionStatus = ResolutionStatus.EXACT,
    method_overall: dict[str, float] | None = None,
    include_method: bool = True,
    prov: ModelProvenance | None = None,
    rounds: int = 3,
    is_title: bool = False,
) -> ForecastSubmission:
    pb = 1.0 - prob_a
    if prov is None:
        prov = _prov(include_method=include_method)
    if include_method:
        if method_overall is None:
            ga = {"KO/TKO": 0.45, "SUB": 0.20, "DEC": 0.35}
            gb = {"KO/TKO": 0.35, "SUB": 0.25, "DEC": 0.40}
        else:
            ga = dict(method_overall)
            gb = dict(method_overall)
        ja = {m: prob_a * ga[m] for m in ("KO/TKO", "SUB", "DEC")}
        jb = {m: pb * gb[m] for m in ("KO/TKO", "SUB", "DEC")}
        ov = {m: ja[m] + jb[m] for m in ("KO/TKO", "SUB", "DEC")}
        dist = ov["DEC"]
        weights = (0.36, 0.27, 0.17, 0.11, 0.09) if rounds == 5 else (0.52, 0.32, 0.16)
        rprobs = tuple((1.0 - dist) * w for w in weights)
    else:
        ov = ja = jb = ga = gb = None
        dist = None
        rprobs = None

    return ForecastSubmission(
        event=event,
        fighter_a=FighterEntry(fa_id, fa_name, fa_status, fa_prior),
        fighter_b=FighterEntry(fb_id, fb_name, fb_status, fb_prior),
        context=BoutContext("Lightweight", rounds, is_title),
        prob_a=prob_a,
        prob_b=pb,
        provenance=prov,
        method_overall=ov,
        joint_a=ja,
        joint_b=jb,
        given_a_wins=ga,
        given_b_wins=gb,
        round_distance_prob=dist,
        round_probs=rprobs,
    )


# ------------------------------------------------------------------ 1. Formatting & zero vs None
def test_formatters_distinguish_genuine_zero_from_none():
    assert format_metric_float(None, 4) == UNAVAILABLE_DISPLAY
    assert format_metric_float(float("nan"), 4) == UNAVAILABLE_DISPLAY
    assert format_metric_float(0.0, 4) == "0.0000"
    assert format_metric_float(-0.0, 4) == "0.0000"

    assert format_signed_float(None, 3) == UNAVAILABLE_DISPLAY
    assert format_signed_float(0.0, 3) == "0.000"
    assert format_signed_float(0.125, 3) == "+0.125"
    assert format_signed_float(-0.25, 3) == "-0.250"

    assert format_metric_pct(None, 1) == UNAVAILABLE_DISPLAY
    assert format_metric_pct(0.0, 1) == "0.0%"
    assert format_metric_pct(1.0, 1) == "100.0%"

    assert format_signed_pp(None, 1) == UNAVAILABLE_DISPLAY
    assert format_signed_pp(0.0, 1) == "0.0 pp"
    assert format_signed_pp(0.042, 1) == "+4.2 pp"
    assert format_signed_pp(-0.035, 1) == "-3.5 pp"

    assert format_accuracy_with_denom(None, 0, 0) == UNAVAILABLE_DISPLAY
    assert format_accuracy_with_denom(0.0, 0, 5) == "0.0% (0/5)"
    assert format_accuracy_with_denom(1.0, 3, 3) == "100.0% (3/3)"

    assert format_short_hash(None) == UNAVAILABLE_DISPLAY
    assert format_short_hash("abcdef1234567890", 12) == "abcdef123456…"
    assert format_short_hash("short", 12) == "short"


# ------------------------------------------------------------------ 2. Empty & 13 pending matchups
def test_empty_ledger_and_thirteen_pending_matchups_view_models(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc))
    empty_db = tmp_path / "empty.sqlite3"
    ForecastLedger(empty_db, clock=clock).initialize()

    rep_empty = evaluate_prospective_ledger(empty_db, EvaluationConfig(), clock=clock)
    active_empty = resolve_active_summary(rep_empty, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner_empty = classify_empty_state(rep_empty, active_empty, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert banner_empty is not None and banner_empty.kind == "empty_ledger"
    assert build_calibration_figure(active_empty.calibration) is None
    scope_empty = build_scope_overview(rep_empty, active_empty, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert scope_empty["directional_accuracy_display"] == UNAVAILABLE_DISPLAY
    assert scope_empty["brier_score_display"] == UNAVAILABLE_DISPLAY
    assert scope_empty["log_loss_display"] == UNAVAILABLE_DISPLAY
    assert scope_empty["brier_skill_display"] == UNAVAILABLE_DISPLAY

    # Production-shape synthetic ledger: 13 genuine prospective forecasts, 0 outcomes.
    pending_db = tmp_path / "thirteen_pending.sqlite3"
    ledger = ForecastLedger(pending_db, clock=clock)
    ledger.initialize()
    ev = EventRef("UFC Pending Card", "2026-12-20", event_source_ref="wikipedia:UFC_Pending_Card")
    for idx in range(13):
        ledger.record_forecast(
            _sub(
                event=ev,
                fa_id=f"fa_{idx:02d}",
                fa_name=f"Fighter Alpha {idx:02d}",
                fb_id=f"fb_{idx:02d}",
                fb_name=f"Fighter Beta {idx:02d}",
                prob_a=0.55 + (idx % 4) * 0.08,
            )
        )
        clock.advance(minutes=1)

    rep_pend = evaluate_prospective_ledger(pending_db, EvaluationConfig(), clock=clock)
    active_pend = resolve_active_summary(rep_pend, MatchupCohort.KNOWN_WITH_HISTORY.value)
    cov = build_coverage_overview(rep_pend)
    scope = build_scope_overview(rep_pend, active_pend, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner = classify_empty_state(rep_pend, active_pend, MatchupCohort.KNOWN_WITH_HISTORY.value)

    assert cov["total_unique_matchups"] == 13
    assert cov["total_forecast_revisions"] == 13
    assert cov["all_pending_outcomes"] == 13
    assert cov["all_completed_competitive_outcomes"] == 0
    assert cov["cancelled_and_replaced"] == 0
    assert scope["qualifying_in_scope"] == 13
    assert scope["evaluated_count"] == 0
    assert scope["directional_accuracy_display"] == UNAVAILABLE_DISPLAY
    assert scope["brier_score_display"] == UNAVAILABLE_DISPLAY
    assert scope["log_loss_display"] == UNAVAILABLE_DISPLAY
    assert scope["brier_skill_display"] == UNAVAILABLE_DISPLAY
    assert banner is not None and banner.kind == "awaiting_outcomes"
    assert build_calibration_figure(active_pend.calibration) is None

    # Pending event remains visible in event breakdown!
    ev_rows = build_event_breakdown_rows(rep_pend, active_pend)
    assert len(ev_rows) == 1
    assert ev_rows[0].pending_count == 13
    assert ev_rows[0].evaluated_count == 0
    assert ev_rows[0].winner_metrics.brier_score is None


# ------------------------------------------------------------------ 3. Genuine zero metrics vs None
def test_genuine_zero_metrics_rendered_as_zero_not_unavailable(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "perfect_zero.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    ev = EventRef("UFC Perfect Zero", "2026-12-20", event_source_ref="wikipedia:UFC_Zero")
    fr = ledger.record_forecast(
        _sub(
            event=ev,
            fa_id="f_perf_a",
            fa_name="Certain Winner",
            fb_id="f_perf_b",
            fb_name="Certain Loser",
            prob_a=1.0,
            method_overall={"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0},
        )
    )
    clock.current = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_perf_a",
            outcome_method="KO/TKO",
            end_round=1,
            source_ref="ufcstats:zero_test",
        )
    )

    rep = evaluate_prospective_ledger(db_path, EvaluationConfig(), clock=clock)
    active = resolve_active_summary(rep, MatchupCohort.KNOWN_WITH_HISTORY.value)
    scope = build_scope_overview(rep, active, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert active.winner_metrics.brier_score == 0.0
    assert active.winner_metrics.log_loss == 0.0
    assert scope["brier_score_display"] == "0.0000"
    assert scope["log_loss_display"] == "0.0000"
    assert scope["brier_skill_display"] == "+1.000"
    assert scope["directional_accuracy_display"] == "100.0% (1/1)"

    detail = build_matchup_detail_view(
        rep.matchups[0],
        policy=rep.policy,
        active_cohort_mode=MatchupCohort.KNOWN_WITH_HISTORY.value,
    )
    assert detail.winner_brier_display == "0.0000"
    assert detail.winner_log_loss_display == "0.0000"
    assert detail.method_brier_display == "0.0000"
    assert detail.method_log_loss_display == "0.0000"


# ------------------------------------------------------------------ 4. Calibration figure geometry & empty bins
def test_calibration_figure_uses_actual_means_and_never_bridges_empty_bins():
    # Populate ONLY [0.50, 0.55) at 0.52 and [0.80, 0.85) at 0.83, plus an exact 50/50 tie.
    # Intermediate bins [0.55..0.80) are empty!
    obs = [
        (0.52, 0.48, 1),
        (0.52, 0.48, 0),
        (0.83, 0.17, 1),
        (0.83, 0.17, 1),
        (0.50, 0.50, 1),  # exact tie -> excluded from calibration bins
    ]
    cal = compute_favorite_calibration(obs)
    assert cal.evaluated_directional_count == 4
    assert cal.excluded_directional_tie_count == 1

    fig = build_calibration_figure(cal)
    assert fig is not None

    # No adjacent populated bins exist, so ONLY reference trace + observed marker trace should be present!
    assert len(fig.data) == 2
    ref_trace, obs_trace = fig.data[0], fig.data[1]
    assert ref_trace.line.dash == "dash"
    assert list(ref_trace.x) == [0.50, 1.00]
    assert list(ref_trace.y) == [0.50, 1.00]

    # Exact actual bin means (0.52 and 0.83), NOT bin midpoints (0.525 and 0.825)!
    assert len(obs_trace.x) == 2
    assert list(obs_trace.x) == pytest.approx([0.52, 0.83])
    assert list(obs_trace.y) == pytest.approx([0.50, 1.00])
    assert list(obs_trace.text) == ["n=2", "n=2"]
    assert fig.layout.xaxis.tickformat == ".0%"
    assert fig.layout.yaxis.tickformat == ".0%"

    # Now add an adjacent populated bin [0.55, 0.60) at 0.58 while leaving [0.60..0.80) empty:
    cal_adj = compute_favorite_calibration(obs + [(0.58, 0.42, 1)])
    fig_adj = build_calibration_figure(cal_adj)
    assert fig_adj is not None
    assert len(fig_adj.data) == 3
    connector_trace = fig_adj.data[1]
    assert connector_trace.connectgaps is False
    # Empty bins appear as None in connector trace so [0.55,0.60) is NEVER connected to [0.80,0.85)!
    assert connector_trace.x[0] == pytest.approx(0.52)
    assert connector_trace.x[1] == pytest.approx(0.58)
    assert connector_trace.x[2] is None
    assert connector_trace.x[6] == pytest.approx(0.83)

    # Table rows preserve all 10 bands with em dashes for empty bins and exact sign convention.
    rows = build_calibration_table_rows(cal)
    assert len(rows) == 10
    assert rows[0]["Observations"] == 2
    assert rows[0]["Avg predicted confidence"] == "52.0%"
    assert rows[0]["Calibration gap"] == "-2.0 pp"  # 50.0% - 52.0% = -2.0 pp (overconfident)
    assert rows[1]["Observations"] == 0
    assert rows[1]["Avg predicted confidence"] == UNAVAILABLE_DISPLAY
    assert rows[1]["Actual favorite win rate"] == UNAVAILABLE_DISPLAY
    assert rows[1]["Calibration gap"] == UNAVAILABLE_DISPLAY
    assert rows[6]["Calibration gap"] == "+17.0 pp"  # 100.0% - 83.0% = +17.0 pp (underconfident)

    warnings = build_calibration_warnings(cal)
    assert any("limited sample" in w.lower() for w in warnings)
    assert any("sparse" in w.lower() for w in warnings)
    assert any("50/50 tie" in w.lower() for w in warnings)

    # Ties-only calibration produces None figure (empty state instead of misleading chart).
    cal_ties_only = compute_favorite_calibration([(0.50, 0.50, 1), (0.50, 0.50, 0)])
    assert build_calibration_figure(cal_ties_only) is None


# ------------------------------------------------------------------ 5. Multi-cohort, multi-model, policy, reversal, corrections, audit & exclusions
def test_rich_populated_report_breakdowns_audit_provenance_and_filters(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "rich.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    prov_v1 = _prov(fp_char="a", version="1.0", data_commit_char="1")
    prov_v2 = _prov(fp_char="b", version="2.0", data_commit_char="2")
    prov_nomethod = _prov(fp_char="c", version="1.0", include_method=False)

    ev1 = EventRef("UFC Alpha", "2026-12-20", event_source_ref="wikipedia:UFC_Alpha")
    ev2 = EventRef("UFC Beta", "2026-12-27", event_source_ref="wikipedia:UFC_Beta")

    # 1. Event 1, KWH, 2 qualifying revisions (rev 1 canon v1 favors A, rev 2 reversed v2 favors B!) + corrected outcome!
    fr1_r1 = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_01",
            fa_name="Alpha One",
            fb_id="f_02",
            fb_name="Beta One",
            prob_a=0.70,
            prov=prov_v1,
            method_overall={"KO/TKO": 0.60, "SUB": 0.20, "DEC": 0.20},
        )
    )
    clock.advance(minutes=10)
    ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_02",
            fa_name="Beta One",
            fb_id="f_01",
            fb_name="Alpha One",
            prob_a=0.62,  # Reversed: favors Beta One!
            prov=prov_v2,
            method_overall={"KO/TKO": 0.20, "SUB": 0.20, "DEC": 0.60},
        )
    )

    # 2. Event 1, KWH, exact 50/50 tie + method tie (KO/TKO & DEC both 0.40) + DQ actual method!
    fr2 = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_03",
            fa_name="Tie Fighter A",
            fb_id="f_04",
            fb_name="Tie Fighter B",
            prob_a=0.50,
            prov=prov_v2,
            method_overall={"KO/TKO": 0.40, "SUB": 0.20, "DEC": 0.40},
        )
    )

    # 3. Event 1, KWH, missing method forecast!
    fr3 = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_05",
            fa_name="NoMethod A",
            fb_id="f_06",
            fb_name="NoMethod B",
            prob_a=0.65,
            include_method=False,
            prov=prov_nomethod,
        )
    )

    # 4. Event 1, UNKNOWN_EXTERNAL cohort
    fr_unk = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="new_debutant_x",
            fa_name="Debutant X",
            fb_id="f_07",
            fb_name="Vet Y",
            fa_prior=0,
            fa_status=ResolutionStatus.UNKNOWN,
            prob_a=0.40,
            prov=prov_v1,
        )
    )

    # 5. Event 2, KWH pending (awaiting outcome)
    fr_ev2_pend = ledger.record_forecast(
        _sub(
            event=ev2,
            fa_id="f_01",
            fa_name="Alpha One",
            fb_id="f_02",
            fb_name="Beta One",  # Intentional rematch with same display names on different event!
            prob_a=0.58,
            prov=prov_v2,
        )
    )

    # 6. Event 1, late excluded forecast ONLY (no qualifying forecast!)
    clock.current = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    fr_late = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_08",
            fa_name="Late Fighter A",
            fb_id="f_09",
            fb_name="Late Fighter B",
            prob_a=0.60,
            prov=prov_v1,
        )
    )

    # Settle Event 1 outcomes (including a correction on fr1_r1!)
    clock.current = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr1_r1.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_02",
            outcome_method="DEC",
            end_round=3,
            source_ref="ufcstats:initial",
        )
    )
    clock.advance(hours=1)
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr1_r1.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_01",
            outcome_method="KO/TKO",
            end_round=2,
            source_ref="ufcstats:corrected",
            correction_reason="Official athletic commission correction",
        )
    )
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr2.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_03",
            outcome_method="DQ",
            end_round=1,
            source_ref="ufcstats:dq",
        )
    )
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr3.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_05",
            outcome_method="SUB",
            end_round=1,
            source_ref="ufcstats:sub",
        )
    )
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr_unk.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_07",
            outcome_method="DEC",
            end_round=3,
            source_ref="ufcstats:unk",
        )
    )

    # A. FIRST_ELIGIBLE vs LATEST_ELIGIBLE policy behavior
    rep_first = evaluate_prospective_ledger(
        db_path,
        EvaluationConfig(policy=ForecastSelectionPolicy.FIRST_ELIGIBLE, include_combined_summary=True),
        clock=clock,
    )
    rep_latest = evaluate_prospective_ledger(
        db_path,
        EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE, include_combined_summary=True),
        clock=clock,
    )

    active_first = resolve_active_summary(rep_first, MatchupCohort.KNOWN_WITH_HISTORY.value)
    active_latest = resolve_active_summary(rep_latest, MatchupCohort.KNOWN_WITH_HISTORY.value)

    # Under FIRST_ELIGIBLE: fr1 selected rev 1 (Alpha One 70% -> won -> correct); fr3 Alpha won -> 2/2 directional, 1 tie!
    assert active_first.winner_metrics.observation_count == 3
    assert active_first.winner_metrics.accuracy_denominator == 2
    assert active_first.winner_metrics.directional_tie_count == 1
    assert active_first.winner_metrics.correct_directional_count == 2

    # Under LATEST_ELIGIBLE: fr1 selected rev 2 (reversed, Beta One 62% -> Alpha won -> incorrect!) -> 1/2 directional!
    assert active_latest.winner_metrics.correct_directional_count == 1
    assert active_latest.winner_metrics.accuracy_denominator == 2

    # Reversed orientation & corrected outcome detail inspection on LATEST_ELIGIBLE:
    mu1_latest = next(m for m in rep_latest.matchups if m.matchup_id == fr1_r1.record.matchup_id)
    detail_rev = build_matchup_detail_view(
        mu1_latest,
        policy=rep_latest.policy,
        active_cohort_mode=MatchupCohort.KNOWN_WITH_HISTORY.value,
    )
    assert detail_rev.is_reversed_orientation is True
    assert detail_rev.fighter_a_id == "f_02"
    assert detail_rev.fighter_b_id == "f_01"
    assert detail_rev.prob_a_display == "62.0%"
    assert detail_rev.prob_b_display == "38.0%"
    assert detail_rev.predicted_winner_display == "Beta One"
    assert "Alpha One" in detail_rev.actual_winner_display
    assert "recorded side B" in detail_rev.actual_winner_display
    assert detail_rev.is_outcome_corrected is True
    assert detail_rev.outcome_correction_reason == "Official athletic commission correction"
    assert "Rev 2 of 2" in detail_rev.outcome_revision_display

    # Excluded matchup WITHOUT selected forecast: never invents probabilities or forecast revision!
    mu_late = next(m for m in rep_first.matchups if m.matchup_id == fr_late.record.matchup_id)
    detail_late = build_matchup_detail_view(
        mu_late,
        policy=rep_first.policy,
        active_cohort_mode=MatchupCohort.KNOWN_WITH_HISTORY.value,
    )
    assert detail_late.has_selected_forecast is False
    assert detail_late.prob_a_display == UNAVAILABLE_DISPLAY
    assert detail_late.prob_b_display == UNAVAILABLE_DISPLAY
    assert detail_late.predicted_winner_display == UNAVAILABLE_DISPLAY
    assert detail_late.cohort_display == UNAVAILABLE_DISPLAY
    assert detail_late.selected_forecast_id is None
    assert "None (0 qualifying" in detail_late.selected_forecast_revision_display

    # Method breakdown & exclusions (1 method-eligible, 2 excluded: 1 DQ + 1 missing method forecast)
    assert active_first.method_metrics.observation_count == 1
    assert active_first.method_metrics.excluded_from_winner_count == 2
    m_class_rows = build_method_class_breakdown(rep_first, active_first)
    ko_row = next(r for r in m_class_rows if r.method_code == "KO/TKO")
    assert ko_row.actual_count == 1
    assert ko_row.predicted_top_count == 1
    assert ko_row.precision_when_predicted_top == 1.0
    conf_rows = build_method_confusion_rows(rep_first, active_first)
    assert len(conf_rows) == 3
    m_excl_rows = build_method_exclusion_rows(active_first.method_metrics)
    excl_labels = {r["Exclusion reason"]: r["Excluded fights"] for r in m_excl_rows}
    assert excl_labels["Actual method: DQ (unmodelled)"] == 1
    assert excl_labels["Missing method forecast"] == 1

    # Mixed-model provenance warning
    pv = build_provenance_view(rep_first, active_first, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert pv.evaluated_has_mixed_models is True
    assert pv.evaluated_mixed_model_warning is not None
    assert len(pv.full_model_fingerprints) == 3

    # Cohort comparison keeps primary distinct from combined
    cohort_rows = build_cohort_comparison_rows(rep_first)
    assert [r["Cohort"] for r in cohort_rows] == [
        "Known with history",
        "Known zero history",
        "Unknown external",
    ]
    combined_row = build_combined_cohort_row(rep_first)
    assert combined_row is not None
    assert combined_row["Evaluated"] == 4  # 3 KWH + 1 unknown_external

    # Event breakdown over single snapshot (Event 2 pending stays visible!)
    ev_rows = build_event_breakdown_rows(rep_first, active_first)
    assert len(ev_rows) == 2
    assert ev_rows[0].event_name == "UFC Beta"
    assert ev_rows[0].pending_count == 1
    assert ev_rows[0].evaluated_count == 0
    assert ev_rows[1].event_name == "UFC Alpha"
    assert ev_rows[1].evaluated_count == 3

    # Filter options & invalid selection reset
    opts = extract_filter_options(rep_first)
    assert len(opts.events) == 2
    assert set(opts.model_versions) == {"1.0", "2.0"}
    ev_s, ver_s, fp_s, notices = sanitize_filter_selections(
        event_id="ev_deleted",
        model_version="9.9",
        model_fingerprint="z" * 64,
        options=opts,
    )
    assert (ev_s, ver_s, fp_s) == (ALL_OPTION, ALL_OPTION, ALL_OPTION)
    assert len(notices) == 3

    # Audit search, status filtering, pagination & stable matchup_id disambiguation for rematches
    all_audit = filter_audit_matchups(rep_first, active_first, status_filter="all_ledger")
    assert len(all_audit) == 6
    rematch_hits = filter_audit_matchups(rep_first, active_first, status_filter="active_scope", search_query="Alpha One")
    assert len(rematch_hits) == 2
    assert len({m.matchup_id for m in rematch_hits}) == 2  # Distinct stable matchup IDs!
    assert format_audit_table_row(mu1_latest, active_cohort_mode=MatchupCohort.KNOWN_WITH_HISTORY.value)["Evaluation status"] == "Evaluated · Incorrect"

    excl_audit = filter_audit_matchups(rep_first, active_first, status_filter="excluded")
    assert fr_late.record.matchup_id in {m.matchup_id for m in excl_audit}
    assert fr_unk.record.matchup_id in {m.matchup_id for m in excl_audit}

    page1 = paginate_sequence(all_audit, page=1, page_size=2)
    page2 = paginate_sequence(all_audit, page=2, page_size=2)
    page_overflow = paginate_sequence(all_audit, page=99, page_size=2)
    assert page1.total_pages == 3
    assert len(page1.items) == 2
    assert page1.items != page2.items
    assert page_overflow.page == 3

    # Exclusion summary accounting separates categories cleanly
    excl_summary = build_exclusion_summary_rows(rep_first, active_first, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert any(r["Type"] == "Awaiting settlement" and r["Count"] == 1 for r in excl_summary)
    assert any(r["Type"] == "Cohort scope" and r["Count"] == 1 for r in excl_summary)
    assert any(r["Type"] == "Forecast eligibility" and r["Count"] == 1 for r in excl_summary)


# ------------------------------------------------------------------ 6. Typed error classification & path sanitization
def test_typed_error_classification_and_path_sanitization(tmp_path: Path):
    secret_path = tmp_path / "private_operator_dir" / "secret_ledger.sqlite3"

    # Path sanitization strips parent directories while keeping basename
    sanitized = sanitize_path_from_message(f"Failed to open {secret_path} for reading", secret_path)
    assert "private_operator_dir" not in sanitized
    assert "secret_ledger.sqlite3" in sanitized

    # Missing / uninitialized
    e_missing = classify_evaluation_error(
        LedgerNotInitializedError(f"Forecast ledger database does not exist at {secret_path}"),
        db_path=secret_path,
    )
    assert e_missing.state_code == "uninitialized"
    assert e_missing.level == "info"
    assert "private_operator_dir" not in e_missing.message

    # Unsupported newer schema
    e_future = classify_evaluation_error(
        UnsupportedSchemaVersionError(f"Ledger database at {secret_path} has unsupported newer schema version (3 > 2)"),
        db_path=secret_path,
    )
    assert e_future.state_code == "unsupported_schema"
    assert e_future.level == "error"
    assert "private_operator_dir" not in e_future.message

    # Schema v1 needing migration
    e_v1 = classify_evaluation_error(
        SchemaVersionError(f"Ledger database at {secret_path} is at schema version 1 (prospective evaluation requires schema v2)"),
        db_path=secret_path,
    )
    assert e_v1.state_code == "needs_migration"
    assert e_v1.level == "warning"

    # Foreign-key integrity failure
    e_fk = classify_evaluation_error(
        CorruptLedgerError(f"Forecast ledger at {secret_path} failed relational integrity check (1 foreign-key violation)"),
        db_path=secret_path,
    )
    assert e_fk.state_code == "foreign_key_error"
    assert e_fk.level == "error"
    assert "private_operator_dir" not in e_fk.message

    # Locked DB wrapped in CorruptLedgerError via __cause__
    lock_err = CorruptLedgerError("Failed to read snapshot")
    lock_err.__cause__ = sqlite3.OperationalError("database is locked")
    e_lock = classify_evaluation_error(lock_err, db_path=secret_path)
    assert e_lock.state_code == "database_locked"
    assert e_lock.level == "warning"

    # Direct SQLite OperationalError locked
    e_lock2 = classify_evaluation_error(sqlite3.OperationalError("database is busy"), db_path=secret_path)
    assert e_lock2.state_code == "database_locked"

    # Validation error & OSError
    e_val = classify_evaluation_error(EvaluationValidationError("bad filter"), db_path=secret_path)
    assert e_val.state_code == "validation_error"
    e_os = classify_evaluation_error(OSError(f"Permission denied: {secret_path}"), db_path=secret_path)
    assert e_os.state_code == "storage_error"
    assert "private_operator_dir" not in e_os.message
    e_generic = classify_evaluation_error(EvaluationError(f"Not readable: {secret_path}"), db_path=secret_path)
    assert e_generic.state_code == "evaluation_error"


# ------------------------------------------------------------------ 7. Additional empty-state, method-tie, and selected-vs-evaluated provenance edge cases
def test_empty_state_variants_method_ties_and_selected_vs_evaluated_provenance(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc))
    ev1 = EventRef("UFC Edge 1", "2026-12-20", event_source_ref="wikipedia:UFC_Edge_1")
    ev2 = EventRef("UFC Edge 2", "2026-12-27", event_source_ref="wikipedia:UFC_Edge_2")

    # A. Non-win-only ledger (draw + cancelled)
    db_nonwin = tmp_path / "nonwin.sqlite3"
    led_nw = ForecastLedger(db_nonwin, clock=clock)
    led_nw.initialize()
    fr_d = led_nw.record_forecast(_sub(event=ev1, fa_id="f1", fa_name="One", fb_id="f2", fb_name="Two", prob_a=0.60))
    fr_c = led_nw.record_forecast(_sub(event=ev1, fa_id="f3", fa_name="Three", fb_id="f4", fb_name="Four", prob_a=0.65))
    clock.current = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    led_nw.record_outcome(OutcomeSubmission(fr_d.record.matchup_id, OutcomeStatus.DRAW, source_ref="ufcstats:draw"))
    led_nw.record_outcome(OutcomeSubmission(fr_c.record.matchup_id, OutcomeStatus.CANCELLED, source_ref="ufc:cancel"))
    rep_nw = evaluate_prospective_ledger(db_nonwin, EvaluationConfig(), clock=clock)
    act_nw = resolve_active_summary(rep_nw, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner_nw = classify_empty_state(rep_nw, act_nw, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert banner_nw is not None and banner_nw.kind == "non_win_only"

    # B. Cohort-empty & filtered-empty
    act_kzh = resolve_active_summary(rep_nw, MatchupCohort.KNOWN_ZERO_HISTORY.value)
    banner_ce = classify_empty_state(rep_nw, act_kzh, MatchupCohort.KNOWN_ZERO_HISTORY.value)
    assert banner_ce is not None and banner_ce.kind == "cohort_empty"
    assert "Known with history" in banner_ce.message

    rep_flt = evaluate_prospective_ledger(db_nonwin, EvaluationConfig(model_versions=("9.9",)), clock=clock)
    act_flt = resolve_active_summary(rep_flt, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner_flt = classify_empty_state(rep_flt, act_flt, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert banner_flt is not None and banner_flt.kind == "filtered_empty"

    # C. No-qualifying-forecast-only ledger
    db_noq = tmp_path / "noq.sqlite3"
    led_noq = ForecastLedger(db_noq, clock=clock)
    led_noq.initialize()
    led_noq.record_forecast(_sub(event=ev1, fa_id="f1", fa_name="One", fb_id="f2", fb_name="Two", prob_a=0.60))
    rep_noq = evaluate_prospective_ledger(db_noq, EvaluationConfig(), clock=clock)
    act_noq = resolve_active_summary(rep_noq, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner_noq = classify_empty_state(rep_noq, act_noq, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert banner_noq is not None and banner_noq.kind == "no_qualifying"

    # D. All-ties winner + method tie + selected-vs-evaluated provenance distinction
    clock.current = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    db_tie = tmp_path / "tie.sqlite3"
    led_tie = ForecastLedger(db_tie, clock=clock)
    led_tie.initialize()
    p1 = _prov(fp_char="a", version="1.0")
    p2 = _prov(fp_char="b", version="2.0")
    fr_t = led_tie.record_forecast(
        _sub(
            event=ev1,
            fa_id="f1",
            fa_name="Even A",
            fb_id="f2",
            fb_name="Even B",
            prob_a=0.50,
            prov=p1,
            method_overall={"KO/TKO": 0.40, "SUB": 0.20, "DEC": 0.40},
        )
    )
    # Pending second matchup with DIFFERENT model -> selected has mixed models, evaluated has only p1!
    led_tie.record_forecast(
        _sub(event=ev2, fa_id="f3", fa_name="Pending A", fb_id="f4", fb_name="Pending B", prob_a=0.60, prov=p2)
    )
    clock.current = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    led_tie.record_outcome(
        OutcomeSubmission(
            fr_t.record.matchup_id,
            OutcomeStatus.WIN,
            winner_fighter_id="f1",
            outcome_method="KO/TKO",
            end_round=1,
            source_ref="ufcstats:tie",
        )
    )
    rep_tie = evaluate_prospective_ledger(db_tie, EvaluationConfig(), clock=clock)
    act_tie = resolve_active_summary(rep_tie, MatchupCohort.KNOWN_WITH_HISTORY.value)
    banner_tie = classify_empty_state(rep_tie, act_tie, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert banner_tie is not None and banner_tie.kind == "all_ties"
    assert act_tie.winner_metrics.brier_score == pytest.approx(0.25)
    assert act_tie.winner_metrics.directional_accuracy is None
    assert act_tie.method_metrics.method_tie_count == 1
    assert act_tie.method_metrics.top_method_accuracy is None
    conf_tie = build_method_confusion_rows(rep_tie, act_tie)
    assert "Predicted: Tie" in conf_tie[0]
    assert conf_tie[0]["Predicted: Tie"] == 1

    pv_tie = build_provenance_view(rep_tie, act_tie, MatchupCohort.KNOWN_WITH_HISTORY.value)
    assert pv_tie.evaluated_has_mixed_models is False
    assert pv_tie.evaluated_mixed_model_warning is None
    assert pv_tie.selected_has_mixed_models is True
    assert pv_tie.selected_mixed_model_note is not None


# ------------------------------------------------------------------ 8. app.py disabled cleanup key sync
def test_app_disabled_branch_clears_all_forecast_performance_session_keys():
    app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    for key in FORECAST_PERF_SESSION_KEYS:
        assert f'"{key}"' in app_src, f"app.py must clear session state key {key!r} when local ledger is disabled"


def test_combined_overview_counts_invalid_outcome_in_zero_history_cohort(tmp_path):
    clock = SteppableClock(datetime(2026, 12, 16, tzinfo=timezone.utc))
    path = tmp_path / "combined.sqlite3"
    ledger = ForecastLedger(path, clock=clock)
    ledger.initialize()
    forecast = ledger.record_forecast(_sub(
        event=EventRef("Synthetic", "2026-12-20"), fa_id="alpha", fa_name="Alpha",
        fb_id="beta", fb_name="Beta", fa_prior=0,
    )).record
    clock.advance(days=6)
    ledger.record_outcome(OutcomeSubmission(
        forecast.matchup_id, OutcomeStatus.WIN, "test:result", winner_fighter_id="alpha",
    ))
    # Simulate invalid participant metadata in this temporary fixture only.
    conn = sqlite3.connect(path)
    try:
        with conn:
            sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='trg_outcomes_no_update'").fetchone()[0]
            conn.execute("DROP TRIGGER trg_outcomes_no_update")
            conn.execute("UPDATE outcomes SET winner_fighter_id='outsider'")
            conn.execute(sql)
    finally:
        conn.close()
    report = evaluate_prospective_ledger(path, EvaluationConfig(include_combined_summary=True))
    active = resolve_active_summary(report, COHORT_MODE_COMBINED)
    assert report.coverage.classification_counts.excluded_invalid_record == 0
    assert active.counts.excluded_invalid_record == 1
    rows = build_exclusion_summary_rows(report, active, COHORT_MODE_COMBINED)
    invalid = next(row["Count"] for row in rows if row["Category"] == "Invalid or inconsistent records")
    scope = build_scope_overview(report, active, COHORT_MODE_COMBINED)
    assert scope["invalid_count"] == invalid == 1
