"""M5B.1: Independent mathematical, ledger, concurrency, read-only, and scale tests
for the prospective forecast evaluation engine.

All tests use isolated temporary SQLite databases and synthetic fixtures exclusively,
isolate ledger environment variables, and never inspect or access data/local/,
production backups, committed model artifacts, processed datasets, or external networks.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss as sk_log_loss

import src.forecast_ledger as forecast_ledger_mod
from src.forecast_ledger import (
    SCHEMA_VERSION,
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
import src.local_ledger as local_ledger_mod
from src.local_ledger import LOCAL_LEDGER_ENABLE_ENV, LOCAL_LEDGER_PATH_ENV
import src.prospective_evaluation as pe_mod
from src.prospective_evaluation import (
    CALIBRATION_GAP_CONVENTION,
    LOG_LOSS_CLIP_EPS,
    MULTICLASS_BRIER_CONVENTION,
    NEUTRAL_BRIER_BASELINE,
    NEUTRAL_DIRECTIONAL_ACCURACY_BASELINE,
    NEUTRAL_LOG_LOSS_BASELINE,
    SUPPORTED_METHOD_CLASSES,
    CorruptLedgerError,
    EvaluationClassification,
    EvaluationConfig,
    EvaluationError,
    EvaluationValidationError,
    ForecastSelectionPolicy,
    MethodExclusionReason,
    ProspectiveEvaluationEngine,
    assign_favorite_calibration_bin,
    binary_brier_contribution,
    binary_log_loss_contribution,
    compute_favorite_calibration,
    compute_method_metrics,
    compute_winner_metrics,
    evaluate_prospective_ledger,
    multiclass_brier_contribution,
    multiclass_log_loss_contribution,
)


# ------------------------------------------------------------------ isolation & helpers
class SteppableClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def set(self, dt: datetime) -> datetime:
        self.current = dt
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


@pytest.fixture(autouse=True)
def _isolate_ledger_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Isolate ledger env vars and default path to a temporary sentinel directory."""
    sentinel_path = tmp_path / "isolated_eval_sentinel" / "forecasts.sqlite3"
    monkeypatch.setattr(local_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_path)
    monkeypatch.setattr(forecast_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_path)
    monkeypatch.delenv(LOCAL_LEDGER_ENABLE_ENV, raising=False)
    monkeypatch.delenv(LOCAL_LEDGER_PATH_ENV, raising=False)
    yield sentinel_path
    assert not sentinel_path.exists()
    assert not sentinel_path.parent.exists()


def _prov(
    *,
    fingerprint: str = "a" * 64,
    model_type: str = "logistic_regression",
    model_version: str = "1.0",
    data_source_commit: str = "1111111111111111111111111111111111111111",
    latest_hist: str = "2026-12-10",
    as_of: str = "2026-12-11",
    trained_at: str | None = "2026-12-12T06:00:00+00:00",
    app_git: str | None = "915b5d1094f2a4228d6c9070ff583c1d6355c743",
    include_method_artifact: bool = True,
) -> ModelProvenance:
    artifacts = (
        ArtifactDigest("model.joblib", True, 4096, "1" * 64),
        ArtifactDigest("method_model.joblib", include_method_artifact, 4096 if include_method_artifact else None, "2" * 64 if include_method_artifact else None),
        ArtifactDigest("round_split.json", False, None, None),
        ArtifactDigest("model_metadata.json", True, 5120, "4" * 64),
    )
    return ModelProvenance(
        model_artifact_fingerprint=fingerprint,
        artifacts=artifacts,
        model_type=model_type,
        model_version=model_version,
        data_source_commit=data_source_commit,
        latest_historical_fight_date=latest_hist,
        predictor_as_of_date=as_of,
        model_trained_at_utc=trained_at,
        app_git_revision=app_git,
    )


def _make_sub(
    *,
    event: EventRef | None = None,
    fa_id: str = "f_001",
    fa_name: str = "Fighter Alpha",
    fa_status: ResolutionStatus = ResolutionStatus.EXACT,
    fa_prior: int = 8,
    fb_id: str = "f_002",
    fb_name: str = "Fighter Beta",
    fb_status: ResolutionStatus = ResolutionStatus.EXACT,
    fb_prior: int = 6,
    prob_a: float = 0.8,
    prob_b: float | None = None,
    method_overall: dict[str, float] | None = None,
    omit_method: bool = False,
    provenance: ModelProvenance | None = None,
    wc: str = "Lightweight",
    rounds: int = 3,
    is_title: bool = False,
    is_historical_replay: bool = False,
) -> ForecastSubmission:
    ev = event or EventRef(
        event_name="UFC Synthetic Eval 1",
        scheduled_date="2026-12-20",
        event_start_utc=None,
        event_source_ref="wikipedia:UFC_Synthetic_Eval_1",
    )
    pb = (1.0 - prob_a) if prob_b is None else prob_b
    prov = provenance or _prov(include_method_artifact=not omit_method)
    m_ov = None if omit_method else (method_overall if method_overall is not None else {"KO/TKO": 0.5, "SUB": 0.2, "DEC": 0.3})
    return ForecastSubmission(
        event=ev,
        fighter_a=FighterEntry(fa_id, fa_name, fa_status, fa_prior),
        fighter_b=FighterEntry(fb_id, fb_name, fb_status, fb_prior),
        context=BoutContext(wc, rounds, is_title),
        prob_a=prob_a,
        prob_b=pb,
        provenance=prov,
        method_overall=m_ov,
        is_historical_replay=is_historical_replay,
    )


def _new_ledger(
    tmp_path: Path,
    name: str = "eval.sqlite3",
    start_utc: datetime | None = None,
) -> tuple[ForecastLedger, SteppableClock, Path]:
    clock = SteppableClock(start_utc or datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / name
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    return ledger, clock, db_path


def _assert_reconciled(report) -> None:
    cc = report.coverage.classification_counts
    dc = report.coverage.diagnostic_counts
    assert cc.is_reconciled
    assert cc.total_unique_matchups == dc.total_unique_matchups
    assert dc.matchups_with_qualifying_forecast + dc.matchups_without_qualifying_forecast == dc.total_unique_matchups
    assert (
        dc.all_win_outcomes + dc.all_draw_outcomes + dc.all_no_contest_outcomes
        == dc.all_completed_competitive_outcomes
    )
    assert (
        dc.all_pending_outcomes
        + dc.all_completed_competitive_outcomes
        + dc.all_cancelled_outcomes
        + dc.all_opponent_replaced_outcomes
        + dc.all_invalid_outcome_statuses
        == dc.total_unique_matchups
    )
    assert (
        dc.qualifying_known_with_history
        + dc.qualifying_known_zero_history
        + dc.qualifying_unknown_external
        + dc.qualifying_invalid_cohort
        == dc.matchups_with_qualifying_forecast
    )
    assert (
        report.coverage.method_eligible_observations
        + report.coverage.method_excluded_from_evaluated_winners
        == cc.evaluated_winner_observations
    )
    for _, summary in report.cohort_summaries:
        assert summary.counts.is_reconciled
        wm = summary.winner_metrics
        assert wm.correct_directional_count + wm.incorrect_directional_count == wm.accuracy_denominator
        assert wm.accuracy_denominator + wm.directional_tie_count == wm.observation_count
        assert summary.calibration.evaluated_directional_count == wm.accuracy_denominator
        assert summary.calibration.excluded_directional_tie_count == wm.directional_tie_count
        assert sum(b.observation_count for b in summary.calibration.bins) == wm.accuracy_denominator
        mm = summary.method_metrics
        assert mm.correct_method_count + mm.incorrect_method_count == mm.accuracy_denominator
        assert mm.accuracy_denominator + mm.method_tie_count == mm.observation_count
        assert mm.observation_count + mm.excluded_from_winner_count == wm.observation_count


# ------------------------------------------------------------------ 1. Hand-calculated reference cases
def test_reference_case_a_p08_y1(tmp_path: Path):
    """Case A: p = 0.8, y = 1 -> Brier = 0.04, Log loss = 0.2231435513142097."""
    assert binary_brier_contribution(0.8, 1) == pytest.approx(0.04, rel=1e-15, abs=1e-15)
    assert binary_log_loss_contribution(0.8, 1) == pytest.approx(0.2231435513142097, rel=1e-15, abs=1e-15)

    ledger, clock, db_path = _new_ledger(tmp_path, "case_a.sqlite3")
    res = ledger.record_forecast(_make_sub(prob_a=0.8, prob_b=0.2))
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=res.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=res.record.fighter_a_id,
            outcome_method="KO/TKO",
            source_ref="ufcstats:case_a",
        )
    )
    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    wm = report.primary_benchmark.winner_metrics
    assert wm.observation_count == 1
    assert wm.accuracy_denominator == 1
    assert wm.directional_tie_count == 0
    assert wm.correct_directional_count == 1
    assert wm.incorrect_directional_count == 0
    assert wm.brier_score == pytest.approx(0.04, rel=1e-15, abs=1e-15)
    assert wm.log_loss == pytest.approx(0.2231435513142097, rel=1e-15, abs=1e-15)
    assert wm.brier_skill_score == pytest.approx(1.0 - 0.04 / 0.25, rel=1e-15, abs=1e-15)
    assert wm.directional_accuracy == pytest.approx(1.0, rel=1e-15, abs=1e-15)
    assert wm.mean_predicted_favorite_confidence == pytest.approx(0.8, rel=1e-15, abs=1e-15)
    assert wm.neutral_baselines.brier_score == NEUTRAL_BRIER_BASELINE
    assert wm.neutral_baselines.log_loss == pytest.approx(NEUTRAL_LOG_LOSS_BASELINE, rel=1e-15, abs=1e-15)
    assert wm.neutral_baselines.directional_accuracy == NEUTRAL_DIRECTIONAL_ACCURACY_BASELINE


def test_reference_case_b_p08_y0(tmp_path: Path):
    """Case B: p = 0.8, y = 0 -> Brier = 0.64, Log loss = 1.6094379124341003, negative BSS."""
    assert binary_brier_contribution(0.8, 0) == pytest.approx(0.64, rel=1e-15, abs=1e-15)
    assert binary_log_loss_contribution(0.8, 0) == pytest.approx(1.6094379124341003, rel=1e-14, abs=1e-14)

    ledger, clock, db_path = _new_ledger(tmp_path, "case_b.sqlite3")
    res = ledger.record_forecast(_make_sub(prob_a=0.8, prob_b=0.2))
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=res.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=res.record.fighter_b_id,
            outcome_method="DEC",
            source_ref="ufcstats:case_b",
        )
    )
    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    wm = report.primary_benchmark.winner_metrics
    assert wm.observation_count == 1
    assert wm.accuracy_denominator == 1
    assert wm.correct_directional_count == 0
    assert wm.incorrect_directional_count == 1
    assert wm.brier_score == pytest.approx(0.64, rel=1e-15, abs=1e-15)
    assert wm.log_loss == pytest.approx(1.6094379124341003, rel=1e-14, abs=1e-14)
    assert wm.brier_skill_score == pytest.approx(-1.56, rel=1e-15, abs=1e-15)
    assert wm.directional_accuracy == pytest.approx(0.0, abs=1e-15)


def test_reference_case_c_p05_y1_exact_tie(tmp_path: Path):
    """Case C: p = 0.5, y = 1 -> Brier = 0.25, Log loss = ln(2), directional tie excluded from accuracy & calibration."""
    ledger, clock, db_path = _new_ledger(tmp_path, "case_c.sqlite3")
    res = ledger.record_forecast(_make_sub(prob_a=0.5, prob_b=0.5))
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=res.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=res.record.fighter_a_id,
            outcome_method="SUB",
            source_ref="ufcstats:case_c",
        )
    )
    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    wm = report.primary_benchmark.winner_metrics
    assert wm.observation_count == 1
    assert wm.directional_tie_count == 1
    assert wm.accuracy_denominator == 0
    assert wm.correct_directional_count == 0
    assert wm.incorrect_directional_count == 0
    assert wm.directional_accuracy is None
    assert wm.mean_predicted_favorite_confidence is None
    assert wm.brier_score == pytest.approx(0.25, rel=1e-15, abs=1e-15)
    assert wm.log_loss == pytest.approx(0.6931471805599453, rel=1e-15, abs=1e-15)
    assert wm.brier_skill_score == pytest.approx(0.0, abs=1e-15)

    cal = report.primary_benchmark.calibration
    assert cal.evaluated_directional_count == 0
    assert cal.excluded_directional_tie_count == 1
    assert cal.expected_calibration_error is None
    assert all(b.observation_count == 0 for b in cal.bins)


def test_reference_case_d_four_matchups_and_sklearn_crosscheck(tmp_path: Path):
    """Case D: p = [0.8, 0.6, 0.3, 0.9], y = [1, 0, 0, 1] -> Acc=0.75, Brier=0.125, BSS=0.5 + sklearn cross-check."""
    ps = [0.8, 0.6, 0.3, 0.9]
    ys = [1, 0, 0, 1]
    expected_ll = (-math.log(0.8) - math.log(0.4) - math.log(0.7) - math.log(0.9)) / 4.0

    ledger, clock, db_path = _new_ledger(tmp_path, "case_d.sqlite3")
    ev = EventRef("UFC Case D", "2026-12-20", None, "wikipedia:UFC_Case_D")
    for idx, (p, y) in enumerate(zip(ps, ys), start=1):
        res = ledger.record_forecast(
            _make_sub(
                event=ev,
                fa_id=f"fa_{idx}",
                fa_name=f"Alpha {idx}",
                fb_id=f"fb_{idx}",
                fb_name=f"Beta {idx}",
                prob_a=p,
                prob_b=1.0 - p,
            )
        )
        clock.set(datetime(2026, 12, 21, 6, idx, 0, tzinfo=timezone.utc))
        winner = res.record.fighter_a_id if y == 1 else res.record.fighter_b_id
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=res.record.matchup_id,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id=winner,
                outcome_method="DEC",
                source_ref=f"ufcstats:case_d_{idx}",
            )
        )
        clock.set(datetime(2026, 12, 16, 12, idx, 0, tzinfo=timezone.utc))

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    wm = report.primary_benchmark.winner_metrics
    assert wm.observation_count == 4
    assert wm.accuracy_denominator == 4
    assert wm.correct_directional_count == 3
    assert wm.incorrect_directional_count == 1
    assert wm.directional_accuracy == pytest.approx(0.75, rel=1e-15, abs=1e-15)
    assert wm.brier_score == pytest.approx(0.125, rel=1e-15, abs=1e-15)
    assert wm.brier_skill_score == pytest.approx(0.5, rel=1e-15, abs=1e-15)
    assert wm.log_loss == pytest.approx(expected_ll, rel=1e-14, abs=1e-14)
    assert wm.mean_predicted_favorite_confidence == pytest.approx((0.8 + 0.6 + 0.7 + 0.9) / 4.0, rel=1e-14, abs=1e-14)

    # Cross-check against scikit-learn metrics for interior probabilities.
    y_arr = np.array(ys)
    p_arr = np.array(ps)
    assert wm.brier_score == pytest.approx(float(brier_score_loss(y_arr, p_arr)), rel=1e-14, abs=1e-14)
    assert wm.log_loss == pytest.approx(float(sk_log_loss(y_arr, p_arr, labels=[0, 1])), rel=1e-14, abs=1e-14)
    assert wm.directional_accuracy == pytest.approx(float(accuracy_score(y_arr, (p_arr > 0.5).astype(int))), rel=1e-15)

    # Verify calibration bins for favorites: 0.6 (wrong), 0.7 (correct), 0.8 (correct), 0.9 (correct).
    cal = report.primary_benchmark.calibration
    by_label = {b.label: b for b in cal.bins}
    assert by_label["[0.60, 0.65)"].observation_count == 1
    assert by_label["[0.60, 0.65)"].calibration_gap == pytest.approx(0.0 - 0.6, abs=1e-14)
    assert by_label["[0.70, 0.75)"].observation_count == 1
    assert by_label["[0.70, 0.75)"].calibration_gap == pytest.approx(1.0 - 0.7, abs=1e-14)
    assert by_label["[0.80, 0.85)"].observation_count == 1
    assert by_label["[0.80, 0.85)"].calibration_gap == pytest.approx(1.0 - 0.8, abs=1e-14)
    assert by_label["[0.90, 0.95)"].observation_count == 1
    assert by_label["[0.90, 0.95)"].calibration_gap == pytest.approx(1.0 - 0.9, abs=1e-14)
    expected_ece = (abs(-0.6) + abs(0.3) + abs(0.2) + abs(0.1)) / 4.0
    assert cal.expected_calibration_error == pytest.approx(expected_ece, abs=1e-14)


def test_multiclass_method_metrics_hand_calculated_and_sklearn_crosscheck():
    obs = [
        ({"KO/TKO": 0.6, "SUB": 0.1, "DEC": 0.3}, "KO/TKO"),
        ({"KO/TKO": 0.2, "SUB": 0.5, "DEC": 0.3}, "DEC"),
        ({"KO/TKO": 0.1, "SUB": 0.1, "DEC": 0.8}, "DEC"),
    ]
    mm = compute_method_metrics(obs)
    assert mm.observation_count == 3
    assert mm.accuracy_denominator == 3
    assert mm.correct_method_count == 2
    assert mm.incorrect_method_count == 1
    assert mm.method_tie_count == 0
    assert mm.top_method_accuracy == pytest.approx(2.0 / 3.0, rel=1e-15)

    expected_ll = (-math.log(0.6) - math.log(0.3) - math.log(0.8)) / 3.0
    # Multiclass Brier = mean of sum of squared class errors per observation
    b1 = (0.6 - 1.0) ** 2 + (0.1 - 0.0) ** 2 + (0.3 - 0.0) ** 2  # 0.16 + 0.01 + 0.09 = 0.26
    b2 = (0.2 - 0.0) ** 2 + (0.5 - 0.0) ** 2 + (0.3 - 1.0) ** 2  # 0.04 + 0.25 + 0.49 = 0.78
    b3 = (0.1 - 0.0) ** 2 + (0.1 - 0.0) ** 2 + (0.8 - 1.0) ** 2  # 0.01 + 0.01 + 0.04 = 0.06
    expected_brier = (b1 + b2 + b3) / 3.0  # 1.10 / 3

    assert mm.multiclass_log_loss == pytest.approx(expected_ll, rel=1e-14, abs=1e-14)
    assert mm.multiclass_brier_score == pytest.approx(expected_brier, rel=1e-14, abs=1e-14)
    assert mm.brier_convention == MULTICLASS_BRIER_CONVENTION

    # Cross-check multiclass log loss against sklearn (sorted label order matches columns).
    labels_sorted = sorted(SUPPORTED_METHOD_CLASSES)  # ['DEC', 'KO/TKO', 'SUB']
    prob_mat = np.array([[p[m] for m in labels_sorted] for p, _ in obs])
    y_true = [y for _, y in obs]
    assert mm.multiclass_log_loss == pytest.approx(
        float(sk_log_loss(y_true, prob_mat, labels=labels_sorted)),
        rel=1e-14,
        abs=1e-14,
    )


# ------------------------------------------------------------------ 2. Empty, pending-13, missing & invalid DBs
def test_empty_initialized_ledger_returns_unavailable_metrics(tmp_path: Path):
    _, _, db_path = _new_ledger(tmp_path, "empty.sqlite3")
    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    assert report.schema_version == SCHEMA_VERSION
    assert report.policy is ForecastSelectionPolicy.FIRST_ELIGIBLE
    assert report.primary_cohort is MatchupCohort.KNOWN_WITH_HISTORY
    assert report.combined_summary is None
    assert report.coverage.classification_counts.total_unique_matchups == 0
    assert report.coverage.diagnostic_counts.total_forecast_revisions == 0
    assert report.primary_benchmark.winner_metrics.observation_count == 0
    assert report.primary_benchmark.winner_metrics.metrics_available is False
    assert report.primary_benchmark.winner_metrics.brier_score is None
    assert report.primary_benchmark.winner_metrics.brier_skill_score is None
    assert report.primary_benchmark.winner_metrics.log_loss is None
    assert report.primary_benchmark.winner_metrics.directional_accuracy is None
    assert report.primary_benchmark.winner_metrics.mean_predicted_favorite_confidence is None
    assert report.primary_benchmark.method_metrics.observation_count == 0
    assert report.primary_benchmark.method_metrics.metrics_available is False
    assert report.primary_benchmark.method_metrics.top_method_accuracy is None
    assert report.primary_benchmark.method_metrics.multiclass_log_loss is None
    assert report.primary_benchmark.method_metrics.multiclass_brier_score is None
    assert len(report.primary_benchmark.calibration.bins) == 10
    assert all(b.observation_count == 0 and b.calibration_gap is None for b in report.primary_benchmark.calibration.bins)


def test_pending_only_13_synthetic_matchups_ledger(tmp_path: Path):
    """Production-like synthetic fixture: 13 recorded pre-event matchups, 0 outcomes."""
    ledger, _, db_path = _new_ledger(tmp_path, "pending13.sqlite3")
    ev = EventRef("UFC Synthetic Card 13", "2026-12-20", None, "wikipedia:UFC_Synthetic_Card_13")
    for idx in range(1, 14):
        ledger.record_forecast(
            _make_sub(
                event=ev,
                fa_id=f"f_a_{idx:02d}",
                fa_name=f"Fighter A{idx}",
                fb_id=f"f_b_{idx:02d}",
                fb_name=f"Fighter B{idx}",
                prob_a=0.52 + idx * 0.02,
            )
        )

    report = evaluate_prospective_ledger(ledger)
    _assert_reconciled(report)
    cc = report.coverage.classification_counts
    dc = report.coverage.diagnostic_counts
    assert cc.total_unique_matchups == 13
    assert dc.total_forecast_revisions == 13
    assert dc.total_unique_matchups == 13
    assert dc.matchups_with_qualifying_forecast == 13
    assert dc.matchups_without_qualifying_forecast == 0
    assert cc.pending_outcomes == 13
    assert dc.all_pending_outcomes == 13
    assert cc.evaluated_winner_observations == 0
    assert report.coverage.method_eligible_observations == 0

    wm = report.primary_benchmark.winner_metrics
    assert wm.observation_count == 0
    assert wm.metrics_available is False
    assert wm.brier_score is None
    assert wm.brier_skill_score is None
    assert wm.log_loss is None
    assert wm.directional_accuracy is None
    assert wm.mean_predicted_favorite_confidence is None

    mm = report.primary_benchmark.method_metrics
    assert mm.observation_count == 0
    assert mm.metrics_available is False
    assert mm.top_method_accuracy is None
    assert mm.multiclass_log_loss is None
    assert mm.multiclass_brier_score is None

    # Auditability still exposes selected forecasts and model/dataset provenance.
    assert len(report.selected_forecast_refs) == 13
    assert report.latest_outcome_refs == ()
    assert report.selected_provenance.model_fingerprints == ("a" * 64,)
    assert report.selected_provenance.has_mixed_models is False


def test_missing_empty_corrupt_v1_v3_and_tampered_databases(tmp_path: Path):
    # 1. Missing DB & parent dir: never created.
    missing_path = tmp_path / "nonexistent_dir" / "missing.sqlite3"
    with pytest.raises(LedgerNotInitializedError):
        evaluate_prospective_ledger(missing_path)
    assert not missing_path.exists()
    assert not missing_path.parent.exists()

    # 2. Directory & :memory: rejected.
    with pytest.raises(EvaluationError):
        evaluate_prospective_ledger(tmp_path)
    with pytest.raises(EvaluationError):
        evaluate_prospective_ledger(":memory:")

    # 3. Empty 0-byte file remains untouched.
    empty_file = tmp_path / "zero.sqlite3"
    empty_file.write_bytes(b"")
    with pytest.raises(LedgerNotInitializedError):
        evaluate_prospective_ledger(empty_file)
    assert empty_file.read_bytes() == b""

    # 4. Corrupt garbage file raises CorruptLedgerError without modification.
    corrupt_file = tmp_path / "corrupt.sqlite3"
    garbage = b"not a sqlite database at all 1234567890"
    corrupt_file.write_bytes(garbage)
    with pytest.raises(CorruptLedgerError):
        evaluate_prospective_ledger(corrupt_file)
    assert corrupt_file.read_bytes() == garbage

    # 5. Foreign SQLite DB without schema_meta raises SchemaVersionError.
    foreign_db = tmp_path / "foreign.sqlite3"
    c = sqlite3.connect(foreign_db)
    c.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
    c.commit()
    c.close()
    before_foreign = foreign_db.read_bytes()
    with pytest.raises(SchemaVersionError):
        evaluate_prospective_ledger(foreign_db)
    assert foreign_db.read_bytes() == before_foreign

    # 6. Schema v1 DB raises SchemaVersionError and is NEVER migrated.
    v1_db = tmp_path / "v1.sqlite3"
    ledger_v1 = ForecastLedger(v1_db, clock=SteppableClock(datetime(2026, 12, 16, tzinfo=timezone.utc)))
    ledger_v1.initialize()
    c = sqlite3.connect(v1_db)
    c.execute("PRAGMA journal_mode = DELETE")
    c.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
    c.execute("PRAGMA user_version = 1")
    c.commit()
    c.close()
    before_v1 = v1_db.read_bytes()
    with pytest.raises(SchemaVersionError):
        evaluate_prospective_ledger(v1_db)
    assert v1_db.read_bytes() == before_v1

    # 7. Schema v3 (unsupported newer) DB raises UnsupportedSchemaVersionError without modification.
    v3_db = tmp_path / "v3.sqlite3"
    c = sqlite3.connect(v3_db)
    c.execute("PRAGMA user_version = 3")
    c.commit()
    c.close()
    before_v3 = v3_db.read_bytes()
    with pytest.raises(UnsupportedSchemaVersionError):
        evaluate_prospective_ledger(v3_db)
    assert v3_db.read_bytes() == before_v3

    # 8. Tampered v2 DB missing a trigger raises SchemaVersionError.
    tampered_db = tmp_path / "tampered.sqlite3"
    ledger_t = ForecastLedger(tampered_db, clock=SteppableClock(datetime(2026, 12, 16, tzinfo=timezone.utc)))
    ledger_t.initialize()
    c = sqlite3.connect(tampered_db)
    c.execute("DROP TRIGGER trg_forecasts_no_delete")
    c.commit()
    c.close()
    with pytest.raises(SchemaVersionError):
        evaluate_prospective_ledger(tampered_db)


# ------------------------------------------------------------------ 3. Selection policy & temporal rules
def test_historical_replay_and_no_qualifying_forecast_never_fallback(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "replays.sqlite3")
    ev = EventRef("UFC Replay Test", "2026-12-20", None, "wikipedia:UFC_Replay_Test")

    # M1: explicit historical replay
    r1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", is_historical_replay=True))
    # M2: implicit replay (latest_historical_fight_date >= scheduled_date)
    r2 = ledger.record_forecast(
        _make_sub(
            event=ev,
            fa_id="f_3",
            fb_id="f_4",
            provenance=_prov(latest_hist="2026-12-20", as_of="2026-12-20", trained_at="2026-12-20T12:00:00+00:00"),
        )
    )
    # M3: recorded at or after cutoff (2026-12-19T00:00:00+00:00)
    clock.set(datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc))
    r3 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6"))

    # Settle all three with wins; NONE should evaluate!
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    for rec in (r1.record, r2.record, r3.record):
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=rec.matchup_id,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id=rec.fighter_a_id,
                outcome_method="KO/TKO",
                source_ref="ufcstats:replay_test",
            )
        )

    for policy in (ForecastSelectionPolicy.FIRST_ELIGIBLE, ForecastSelectionPolicy.LATEST_ELIGIBLE):
        report = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=policy))
        _assert_reconciled(report)
        cc = report.coverage.classification_counts
        dc = report.coverage.diagnostic_counts
        assert cc.total_unique_matchups == 3
        assert cc.excluded_no_qualifying_forecast == 3
        assert cc.evaluated_winner_observations == 0
        assert dc.matchups_without_qualifying_forecast == 3
        assert dc.matchups_with_historical_replay_forecasts == 2
        assert dc.matchups_with_cutoff_excluded_forecasts == 1
        assert report.primary_benchmark.winner_metrics.brier_score is None
        by_mu = {m.matchup_id: m for m in report.matchups}
        assert "historical_replay" in by_mu[r1.record.matchup_id].exclusion_reasons
        assert "historical_replay" in by_mu[r2.record.matchup_id].exclusion_reasons
        assert "recorded_at_or_after_cutoff" in by_mu[r3.record.matchup_id].exclusion_reasons


def test_first_vs_latest_eligible_with_mixed_revisions_and_identical_timestamps(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "revisions.sqlite3")
    ev = EventRef("UFC Revisions", "2026-12-20", None, "wikipedia:UFC_Revisions")

    # Rev 1: ineligible replay
    rev1 = ledger.record_forecast(_make_sub(event=ev, prob_a=0.55, is_historical_replay=True)).record
    # Rev 2 & Rev 3: BOTH eligible at IDENTICAL timestamp!
    clock.set(datetime(2026, 12, 17, 10, 0, 0, tzinfo=timezone.utc))
    rev2 = ledger.record_forecast(_make_sub(event=ev, prob_a=0.70)).record
    rev3 = ledger.record_forecast(_make_sub(event=ev, prob_a=0.80)).record
    assert rev2.recorded_at_utc == rev3.recorded_at_utc
    assert rev2.revision_number == 2 and rev3.revision_number == 3
    # Rev 4: late (at cutoff) -> excluded!
    clock.set(datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc))
    rev4 = ledger.record_forecast(_make_sub(event=ev, prob_a=0.95)).record
    assert not rev4.is_prospective_eligible

    # Settle win for Fighter A
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=rev1.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=rev1.fighter_a_id,
            outcome_method="KO/TKO",
            source_ref="ufcstats:rev_win",
        )
    )

    rep_first = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=ForecastSelectionPolicy.FIRST_ELIGIBLE))
    rep_latest = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE))
    _assert_reconciled(rep_first)
    _assert_reconciled(rep_latest)

    # Exactly 1 observation per matchup regardless of 4 revisions!
    assert rep_first.coverage.diagnostic_counts.total_forecast_revisions == 4
    assert rep_first.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_first.matchups[0].selected_forecast is not None
    assert rep_first.matchups[0].selected_forecast.forecast_id == rev2.forecast_id
    assert rep_first.matchups[0].selected_forecast.revision_number == 2
    assert rep_first.primary_benchmark.winner_metrics.brier_score == pytest.approx((0.70 - 1.0) ** 2, abs=1e-15)

    assert rep_latest.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_latest.matchups[0].selected_forecast is not None
    assert rep_latest.matchups[0].selected_forecast.forecast_id == rev3.forecast_id
    assert rep_latest.matchups[0].selected_forecast.revision_number == 3
    assert rep_latest.primary_benchmark.winner_metrics.brier_score == pytest.approx((0.80 - 1.0) ** 2, abs=1e-15)


def test_forecast_recorded_at_or_after_earlier_outcome_and_corrections(tmp_path: Path):
    """Forecasts recorded at or after the FIRST outcome (even before event cutoff and before a later outcome correction) are excluded."""
    ev = EventRef(
        event_name="UFC Early Outcome",
        scheduled_date="2026-12-20",
        event_start_utc="2026-12-20T22:00:00+00:00",
        event_source_ref="wikipedia:UFC_Early_Outcome",
    )
    ledger, clock, db_path = _new_ledger(
        tmp_path,
        "post_outcome.sqlite3",
        start_utc=datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc),
    )

    # Matchup 1: Forecast rev 1 BEFORE outcome rev 1; Forecast rev 2 AT outcome rev 1 (still before cutoff!);
    # Forecast rev 3 AFTER outcome rev 1 (still before cutoff!); Outcome rev 2 correction AFTER rev 3.
    m1_r1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.75)).record

    # Outcome rev 1 recorded at 2026-12-20T20:00:00+00:00 (before event_start_utc 22:00)
    clock.set(datetime(2026, 12, 20, 20, 0, 0, tzinfo=timezone.utc))
    oc1 = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=m1_r1.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_1",
            outcome_method="KO/TKO",
            source_ref="ufcstats:oc_rev1",
        )
    ).record
    # Forecast rev 2 at EXACT same timestamp as outcome rev 1 (stored prospective_eligible by ledger because 20:00 < 22:00!)
    m1_r2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.88)).record
    assert m1_r2.is_prospective_eligible
    # Forecast rev 3 after outcome rev 1 (still < 22:00)
    clock.set(datetime(2026, 12, 20, 21, 0, 0, tzinfo=timezone.utc))
    m1_r3 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.92)).record
    assert m1_r3.is_prospective_eligible

    # Outcome rev 2 correction recorded at 2026-12-21T10:00:00+00:00 (changes winner to f_2!)
    clock.set(datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc))
    oc2 = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=m1_r1.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_2",
            outcome_method="SUB",
            source_ref="ufcstats:oc_rev2",
            correction_reason="Official scorecard corrected to Fighter B submission",
        )
    ).record

    # Matchup 2: ONLY forecast recorded after Outcome rev 1 (simulated via pre-cutoff outcome + later pre-cutoff forecast?
    # Since matchup must exist first, record excluded rev 1, then outcome rev 1, then prospective_eligible rev 2 after outcome rev 1).
    clock.set(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    m2_r1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.6, is_historical_replay=True)).record
    clock.set(datetime(2026, 12, 20, 19, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=m2_r1.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_3",
            source_ref="ufcstats:m2_oc1",
        )
    )
    clock.set(datetime(2026, 12, 20, 19, 30, 0, tzinfo=timezone.utc))
    m2_r2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.99)).record
    assert m2_r2.is_prospective_eligible

    for policy in (ForecastSelectionPolicy.FIRST_ELIGIBLE, ForecastSelectionPolicy.LATEST_ELIGIBLE):
        report = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=policy))
        _assert_reconciled(report)
        by_mu = {m.matchup_id: m for m in report.matchups}

        # Matchup 1: BOTH policies must select m1_r1 (0.75) and join latest outcome oc2 (f_2 wins -> y=0)!
        ev1 = by_mu[m1_r1.matchup_id]
        assert ev1.classification is EvaluationClassification.EVALUATED
        assert ev1.selected_forecast is not None
        assert ev1.selected_forecast.forecast_id == m1_r1.forecast_id
        assert ev1.latest_outcome is not None
        assert ev1.latest_outcome.outcome_id == oc2.outcome_id
        assert ev1.latest_outcome.revision_number == 2
        assert ev1.latest_outcome.first_outcome_recorded_at_utc == oc1.recorded_at_utc
        assert ev1.winner_side == "B"
        assert ev1.winner_label_a == 0
        assert ev1.brier_contribution == pytest.approx(0.75 ** 2, abs=1e-15)

        # Matchup 2: m2_r2 was recorded after m2_oc1 -> NO qualifying forecast!
        ev2 = by_mu[m2_r1.matchup_id]
        assert ev2.classification is EvaluationClassification.EXCLUDED_NO_QUALIFYING_FORECAST
        assert "recorded_at_or_after_first_outcome" in ev2.exclusion_reasons

        assert report.coverage.diagnostic_counts.matchups_with_post_outcome_forecasts == 2
        assert report.coverage.diagnostic_counts.matchups_with_outcome_corrections == 1
        assert report.coverage.diagnostic_counts.total_outcome_revisions == 3


# ------------------------------------------------------------------ 4. Reversed orientation, corrections, replacements
def test_reversed_orientation_invariance_and_mixed_orientation_revisions(tmp_path: Path):
    ev = EventRef("UFC Reversal", "2026-12-20", None, "wikipedia:UFC_Reversal")

    # DB 1: Canonical orientation (f_a vs f_b), prob_a = 0.78, f_a wins
    l1, c1, p1 = _new_ledger(tmp_path, "canon.sqlite3")
    r1 = l1.record_forecast(_make_sub(event=ev, fa_id="f_a", fa_name="Alpha", fb_id="f_b", fb_name="Beta", prob_a=0.78, prob_b=0.22)).record
    c1.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    l1.record_outcome(OutcomeSubmission(r1.matchup_id, OutcomeStatus.WIN, "ufcstats:1", winner_fighter_id="f_a", outcome_method="SUB"))

    # DB 2: Reversed orientation (f_b vs f_a), prob_a = 0.22, prob_b = 0.78, f_a wins (side B!)
    l2, c2, p2 = _new_ledger(tmp_path, "rev.sqlite3")
    r2 = l2.record_forecast(_make_sub(event=ev, fa_id="f_b", fa_name="Beta", fb_id="f_a", fb_name="Alpha", prob_a=0.22, prob_b=0.78)).record
    assert r2.matchup_id == r1.matchup_id
    c2.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    l2.record_outcome(OutcomeSubmission(r2.matchup_id, OutcomeStatus.WIN, "ufcstats:1", winner_fighter_id="f_a", outcome_method="SUB"))

    rep1 = evaluate_prospective_ledger(p1)
    rep2 = evaluate_prospective_ledger(p2)
    _assert_reconciled(rep1)
    _assert_reconciled(rep2)

    wm1 = rep1.primary_benchmark.winner_metrics
    wm2 = rep2.primary_benchmark.winner_metrics
    assert wm1.brier_score == pytest.approx(wm2.brier_score, rel=1e-14, abs=1e-14)
    assert wm1.log_loss == pytest.approx(wm2.log_loss, rel=1e-14, abs=1e-14)
    assert wm1.directional_accuracy == wm2.directional_accuracy == 1.0
    assert wm1.mean_predicted_favorite_confidence == pytest.approx(wm2.mean_predicted_favorite_confidence, rel=1e-15)
    assert rep1.matchups[0].winner_side == "A"
    assert rep2.matchups[0].winner_side == "B"
    assert rep2.coverage.diagnostic_counts.matchups_with_reversed_selected_orientation == 1

    # Now add a reversed revision 2 to DB 1 before outcome and verify LATEST_ELIGIBLE resolves winner on reversed rev 2.
    c1.set(datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc))
    r1_rev2 = l1.record_forecast(_make_sub(event=ev, fa_id="f_b", fa_name="Beta", fb_id="f_a", fb_name="Alpha", prob_a=0.35, prob_b=0.65)).record
    rep1_latest = evaluate_prospective_ledger(p1, EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE))
    assert rep1_latest.matchups[0].selected_forecast.forecast_id == r1_rev2.forecast_id
    assert rep1_latest.matchups[0].winner_side == "B"
    assert rep1_latest.matchups[0].is_directional_correct is True
    assert rep1_latest.primary_benchmark.winner_metrics.brier_score == pytest.approx(0.35 ** 2, abs=1e-15)


def test_outcome_correction_to_no_contest_and_opponent_replacements_independent(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "outcomes_repl.sqlite3")
    ev = EventRef("UFC Outcomes", "2026-12-20", None, "wikipedia:UFC_Outcomes")

    # M1: Win initially, later overturned to NO_CONTEST
    m1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.8)).record
    # M2: Original matchup whose opponent f_4 pulls out -> OPPONENT_REPLACED linked to M3
    m2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    # M3: Replacement matchup (f_3 vs f_5) with its own qualifying forecast & WIN outcome
    m3 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_5", prob_a=0.6)).record
    # M4: Draw, M5: Cancelled
    m4 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_6", fb_id="f_7", prob_a=0.65)).record
    m5 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_8", fb_id="f_9", prob_a=0.55)).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m1.matchup_id, OutcomeStatus.WIN, "ufcstats:m1_v1", winner_fighter_id="f_1", outcome_method="KO/TKO"))
    clock.advance(days=2)
    ledger.record_outcome(
        OutcomeSubmission(
            m1.matchup_id,
            OutcomeStatus.NO_CONTEST,
            "ufcstats:m1_v2",
            outcome_method="OTHER",
            correction_reason="Commission overturned result to no contest",
        )
    )
    ledger.record_outcome(
        OutcomeSubmission(
            m2.matchup_id,
            OutcomeStatus.OPPONENT_REPLACED,
            "ufcstats:m2",
            replacement_matchup_id=m3.matchup_id,
        )
    )
    ledger.record_outcome(OutcomeSubmission(m3.matchup_id, OutcomeStatus.WIN, "ufcstats:m3", winner_fighter_id="f_3", outcome_method="DEC"))
    ledger.record_outcome(OutcomeSubmission(m4.matchup_id, OutcomeStatus.DRAW, "ufcstats:m4", outcome_method="DEC"))
    ledger.record_outcome(OutcomeSubmission(m5.matchup_id, OutcomeStatus.CANCELLED, "ufcstats:m5"))

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    cc = report.coverage.classification_counts
    dc = report.coverage.diagnostic_counts
    assert cc.total_unique_matchups == 5
    assert cc.evaluated_winner_observations == 1
    assert cc.excluded_no_contest == 1
    assert cc.excluded_opponent_replaced == 1
    assert cc.excluded_draw == 1
    assert cc.excluded_cancelled == 1
    assert dc.all_completed_competitive_outcomes == 3  # 1 win + 1 draw + 1 NC
    assert report.evaluated_matchup_ids == (m3.matchup_id,)
    # Only M3 (prob_a = 0.6, y = 1) contributes! M2's 0.7 is never transferred.
    assert report.primary_benchmark.winner_metrics.brier_score == pytest.approx((0.6 - 1.0) ** 2, abs=1e-15)


# ------------------------------------------------------------------ 5. Cohorts, filters, mixed models, datasets
def test_cohort_segregation_and_opt_in_combined_summary(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "cohorts.sqlite3")
    ev = EventRef("UFC Cohorts", "2026-12-20", None, "wikipedia:UFC_Cohorts")

    # 1. known_with_history (prob_a = 0.8, y = 1 -> Brier 0.04)
    m_kwh = ledger.record_forecast(
        _make_sub(event=ev, fa_id="f_1", fb_id="f_2", fa_prior=5, fb_prior=7, prob_a=0.8)
    ).record
    # 2. known_zero_history (prob_a = 0.6, y = 0 -> Brier 0.36)
    m_kzh = ledger.record_forecast(
        _make_sub(event=ev, fa_id="f_3", fb_id="f_4", fa_prior=0, fb_prior=4, prob_a=0.6)
    ).record
    # 3. unknown_external (prob_a = 0.9, y = 1 -> Brier 0.01)
    m_unk = ledger.record_forecast(
        _make_sub(
            event=ev,
            fa_id="new_debutant_one",
            fa_name="Debutant One",
            fa_status=ResolutionStatus.UNKNOWN,
            fa_prior=0,
            fb_id="f_5",
            fb_prior=3,
            prob_a=0.9,
        )
    ).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m_kwh.matchup_id, OutcomeStatus.WIN, "ufcstats:1", winner_fighter_id="f_1", outcome_method="KO/TKO"))
    ledger.record_outcome(OutcomeSubmission(m_kzh.matchup_id, OutcomeStatus.WIN, "ufcstats:2", winner_fighter_id="f_4", outcome_method="SUB"))
    ledger.record_outcome(OutcomeSubmission(m_unk.matchup_id, OutcomeStatus.WIN, "ufcstats:3", winner_fighter_id="new_debutant_one", outcome_method="DEC"))

    # Default report: primary benchmark is strictly known_with_history; combined_summary is None.
    rep_default = evaluate_prospective_ledger(db_path)
    _assert_reconciled(rep_default)
    assert rep_default.combined_summary is None
    assert rep_default.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_default.coverage.classification_counts.excluded_cohort == 2
    assert dict(rep_default.coverage.cohort_exclusion_breakdown) == {
        MatchupCohort.KNOWN_ZERO_HISTORY: 1,
        MatchupCohort.UNKNOWN_EXTERNAL: 1,
    }
    assert rep_default.primary_benchmark.winner_metrics.observation_count == 1
    assert rep_default.primary_benchmark.winner_metrics.brier_score == pytest.approx(0.04, abs=1e-15)

    # Non-primary cohorts have separately identifiable metrics!
    s_kzh = rep_default.cohort_summary(MatchupCohort.KNOWN_ZERO_HISTORY)
    assert s_kzh.winner_metrics.observation_count == 1
    assert s_kzh.winner_metrics.brier_score == pytest.approx(0.36, abs=1e-15)
    s_unk = rep_default.cohort_summary(MatchupCohort.UNKNOWN_EXTERNAL)
    assert s_unk.winner_metrics.observation_count == 1
    assert s_unk.winner_metrics.brier_score == pytest.approx(0.01, abs=1e-15)

    # Explicitly requested combined summary pools all 3 clearly without altering primary_benchmark.
    rep_comb = evaluate_prospective_ledger(db_path, EvaluationConfig(include_combined_summary=True))
    _assert_reconciled(rep_comb)
    assert rep_comb.primary_benchmark.winner_metrics.observation_count == 1
    assert rep_comb.combined_summary is not None
    assert rep_comb.combined_summary.is_combined_all_cohorts is True
    assert "pools" in rep_comb.combined_summary.warning.lower()
    assert rep_comb.combined_summary.winner_metrics.observation_count == 3
    assert rep_comb.combined_summary.winner_metrics.brier_score == pytest.approx((0.04 + 0.36 + 0.01) / 3.0, abs=1e-15)


def test_post_selection_filters_never_switch_revisions_and_mixed_models_and_datasets(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "mixed_models.sqlite3")
    ev1 = EventRef("UFC Mix 1", "2026-12-20", None, "wikipedia:UFC_Mix_1")
    ev2 = EventRef("UFC Mix 2", "2026-12-27", None, "wikipedia:UFC_Mix_2")

    fp_a = "a" * 64
    fp_b = "b" * 64
    commit_1 = "1" * 40
    commit_2 = "2" * 40
    prov_a = _prov(fingerprint=fp_a, model_version="1.0", data_source_commit=commit_1, latest_hist="2026-12-10", as_of="2026-12-11", trained_at="2026-12-12T06:00:00+00:00")
    prov_b = _prov(fingerprint=fp_b, model_version="1.1", data_source_commit=commit_2, latest_hist="2026-12-14", as_of="2026-12-15", trained_at="2026-12-15T06:00:00+00:00")

    # M1: Rev 1 uses Model A, Rev 2 uses Model B!
    m1_r1 = ledger.record_forecast(_make_sub(event=ev1, fa_id="f_1", fb_id="f_2", prob_a=0.8, provenance=prov_a)).record
    clock.advance(hours=1)
    m1_r2 = ledger.record_forecast(_make_sub(event=ev1, fa_id="f_1", fb_id="f_2", prob_a=0.7, provenance=prov_b)).record

    # M2: Rev 1 uses Model B on ev2 with dataset commit_2
    m2_r1 = ledger.record_forecast(_make_sub(event=ev2, fa_id="f_3", fb_id="f_4", prob_a=0.6, provenance=prov_b)).record

    clock.set(datetime(2026, 12, 28, 6, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m1_r1.matchup_id, OutcomeStatus.WIN, "ufcstats:m1", winner_fighter_id="f_1", outcome_method="KO/TKO"))
    ledger.record_outcome(OutcomeSubmission(m2_r1.matchup_id, OutcomeStatus.WIN, "ufcstats:m2", winner_fighter_id="f_3", outcome_method="DEC"))

    # Unfiltered FIRST_ELIGIBLE mixes Model A (M1 rev 1) + Model B (M2 rev 1) and both datasets!
    rep_all = evaluate_prospective_ledger(db_path)
    _assert_reconciled(rep_all)
    ep = rep_all.evaluated_provenance
    assert ep.has_mixed_models is True
    assert ep.has_mixed_model_fingerprints is True
    assert ep.has_mixed_model_versions is True
    assert ep.has_mixed_datasets is True
    assert ep.mixed_model_warning is not None
    assert "single model release" in ep.mixed_model_warning.lower()
    assert ep.model_fingerprints == (fp_a, fp_b)
    assert ep.model_versions == ("1.0", "1.1")
    assert ep.data_source_commits == (commit_1, commit_2)
    assert len(ep.model_breakdown) == 2
    assert len(ep.dataset_breakdown) == 2

    # Post-selection filter to Model B under FIRST_ELIGIBLE MUST NOT switch M1 from rev 1 (Model A) to rev 2 (Model B)!
    rep_filt_b_first = evaluate_prospective_ledger(
        db_path,
        EvaluationConfig(
            policy=ForecastSelectionPolicy.FIRST_ELIGIBLE,
            model_artifact_fingerprints=(fp_b,),
        ),
    )
    _assert_reconciled(rep_filt_b_first)
    assert rep_filt_b_first.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_filt_b_first.coverage.classification_counts.excluded_reporting_filter == 1
    assert rep_filt_b_first.evaluated_matchup_ids == (m2_r1.matchup_id,)
    assert rep_filt_b_first.evaluated_provenance.has_mixed_models is False
    assert rep_filt_b_first.evaluated_provenance.mixed_model_warning is None
    by_mu = {m.matchup_id: m for m in rep_filt_b_first.matchups}
    assert by_mu[m1_r1.matchup_id].selected_forecast.forecast_id == m1_r1.forecast_id
    assert by_mu[m1_r1.matchup_id].classification is EvaluationClassification.EXCLUDED_REPORTING_FILTER

    # Under LATEST_ELIGIBLE, M1 selects rev 2 (Model B), so filtering to Model B includes both M1 and M2.
    rep_filt_b_latest = evaluate_prospective_ledger(
        db_path,
        EvaluationConfig(
            policy=ForecastSelectionPolicy.LATEST_ELIGIBLE,
            model_artifact_fingerprints=(fp_b,),
        ),
    )
    _assert_reconciled(rep_filt_b_latest)
    assert rep_filt_b_latest.coverage.classification_counts.evaluated_winner_observations == 2
    assert rep_filt_b_latest.evaluated_provenance.has_mixed_models is False
    by_mu_latest = {m.matchup_id: m for m in rep_filt_b_latest.matchups}
    assert by_mu_latest[m1_r1.matchup_id].selected_forecast.forecast_id == m1_r2.forecast_id

    # Verify event_ids, model_versions, and data_source_commits post-selection filters as well.
    rep_ev1 = evaluate_prospective_ledger(db_path, EvaluationConfig(event_ids=(m1_r1.event_id,)))
    _assert_reconciled(rep_ev1)
    assert rep_ev1.evaluated_matchup_ids == (m1_r1.matchup_id,)
    assert rep_ev1.coverage.classification_counts.excluded_reporting_filter == 1

    rep_ver = evaluate_prospective_ledger(db_path, EvaluationConfig(model_versions=("1.0",)))
    _assert_reconciled(rep_ver)
    assert rep_ver.evaluated_matchup_ids == (m1_r1.matchup_id,)

    rep_commit = evaluate_prospective_ledger(db_path, EvaluationConfig(data_source_commits=(commit_2,)))
    _assert_reconciled(rep_commit)
    assert rep_commit.evaluated_matchup_ids == (m2_r1.matchup_id,)


# ------------------------------------------------------------------ 6. Boundaries, ties, methods, precision, invalid inputs
def test_exact_probability_boundaries_0_and_1_and_clipping_policy():
    # Binary Brier is unclipped; log loss clips p_true at LOG_LOSS_CLIP_EPS = 1e-15.
    assert binary_brier_contribution(1.0, 1) == 0.0
    assert binary_brier_contribution(0.0, 0) == 0.0
    assert binary_brier_contribution(0.0, 1) == 1.0
    assert binary_brier_contribution(1.0, 0) == 1.0

    assert binary_log_loss_contribution(1.0, 1) == 0.0
    assert binary_log_loss_contribution(0.0, 0) == 0.0
    assert binary_log_loss_contribution(0.0, 1) == pytest.approx(-math.log(LOG_LOSS_CLIP_EPS), rel=1e-15)
    # Exact reversal symmetry at 0/1!
    assert binary_log_loss_contribution(1.0, 0) == binary_log_loss_contribution(0.0, 1)

    wm = compute_winner_metrics([(1.0, 0.0, 1), (0.0, 1.0, 1)])
    assert wm.brier_score == pytest.approx(0.5, abs=1e-15)
    assert wm.log_loss == pytest.approx(-math.log(LOG_LOSS_CLIP_EPS) / 2.0, rel=1e-15)
    assert wm.directional_accuracy == pytest.approx(0.5, abs=1e-15)

    # Exact 1.0 belongs to final bin [0.95, 1.00].
    cal = compute_favorite_calibration([(1.0, 0.0, 1), (0.0, 1.0, 0)])
    assert cal.bins[-1].label == "[0.95, 1.00]"
    assert cal.bins[-1].observation_count == 2
    assert cal.bins[-1].mean_favorite_probability == 1.0
    assert cal.bins[-1].observed_favorite_win_rate == 1.0
    assert cal.bins[-1].calibration_gap == 0.0

    # Multiclass exact 0/1.
    assert multiclass_brier_contribution({"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0}, "KO/TKO") == 0.0
    assert multiclass_log_loss_contribution({"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0}, "KO/TKO") == 0.0
    assert multiclass_brier_contribution({"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0}, "SUB") == 2.0
    assert multiclass_log_loss_contribution({"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0}, "SUB") == pytest.approx(
        -math.log(LOG_LOSS_CLIP_EPS), rel=1e-15
    )


def test_calibration_bin_boundaries_no_float_drift():
    edge_expectations = [
        (0.5000001, 0),
        (0.5499999999999999, 0),
        (0.55, 1),
        (0.5999999999999999, 1),
        (0.60, 2),
        (0.65, 3),
        (0.6999999999999999, 3),
        (0.70, 4),
        (0.75, 5),
        (0.80, 6),
        (0.85, 7),
        (0.90, 8),
        (0.9499999999999999, 8),
        (0.95, 9),
        (0.9999, 9),
        (1.00, 9),
    ]
    for p, expected_idx in edge_expectations:
        assert assign_favorite_calibration_bin(p) == expected_idx, f"Failed for p={p!r}"

    # Verify calibration gap sign convention: observed - predicted.
    cal = compute_favorite_calibration([(0.60, 0.40, 1), (0.80, 0.20, 0)])
    assert cal.calibration_gap_convention == CALIBRATION_GAP_CONVENTION
    assert cal.bins[2].calibration_gap == pytest.approx(1.0 - 0.60, abs=1e-15)  # +0.40 (underconfident)
    assert cal.bins[6].calibration_gap == pytest.approx(0.0 - 0.80, abs=1e-15)  # -0.80 (overconfident)


def test_method_exclusions_ties_dq_other_and_missing_method_preserve_winner_observations(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "method_cases.sqlite3")
    ev = EventRef("UFC Methods", "2026-12-20", None, "wikipedia:UFC_Methods")

    # M1: Missing method forecast, valid winner -> winner evaluated, method excluded (MISSING_METHOD_FORECAST)
    m1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7, omit_method=True)).record
    # M2: Valid method forecast, missing actual method -> winner evaluated, method excluded (MISSING_ACTUAL_METHOD)
    m2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    # M3: Valid method forecast, actual method = DQ -> winner evaluated, method excluded (UNSUPPORTED_ACTUAL_METHOD_DQ)
    m3 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6", prob_a=0.7)).record
    # M4: Valid method forecast, actual method = OTHER -> winner evaluated, method excluded (UNSUPPORTED_ACTUAL_METHOD_OTHER)
    m4 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_7", fb_id="f_8", prob_a=0.7)).record
    # M5: Exact method two-way tie (0.4, 0.4, 0.2), actual KO/TKO -> method tie excluded from top-method accuracy, kept in LL & Brier!
    m5 = ledger.record_forecast(
        _make_sub(event=ev, fa_id="f_9", fb_id="f_10", prob_a=0.7, method_overall={"KO/TKO": 0.4, "SUB": 0.4, "DEC": 0.2})
    ).record
    # M6: Non-tie method (0.1, 0.2, 0.7), actual DEC -> correct!
    m6 = ledger.record_forecast(
        _make_sub(event=ev, fa_id="f_11", fb_id="f_12", prob_a=0.7, method_overall={"KO/TKO": 0.1, "SUB": 0.2, "DEC": 0.7})
    ).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m1.matchup_id, OutcomeStatus.WIN, "ufcstats:1", winner_fighter_id="f_1", outcome_method="KO/TKO"))
    ledger.record_outcome(OutcomeSubmission(m2.matchup_id, OutcomeStatus.WIN, "ufcstats:2", winner_fighter_id="f_3", outcome_method=None))
    ledger.record_outcome(OutcomeSubmission(m3.matchup_id, OutcomeStatus.WIN, "ufcstats:3", winner_fighter_id="f_5", outcome_method="DQ"))
    ledger.record_outcome(OutcomeSubmission(m4.matchup_id, OutcomeStatus.WIN, "ufcstats:4", winner_fighter_id="f_7", outcome_method="OTHER"))
    ledger.record_outcome(OutcomeSubmission(m5.matchup_id, OutcomeStatus.WIN, "ufcstats:5", winner_fighter_id="f_9", outcome_method="KO/TKO"))
    ledger.record_outcome(OutcomeSubmission(m6.matchup_id, OutcomeStatus.WIN, "ufcstats:6", winner_fighter_id="f_11", outcome_method="DEC"))

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    assert report.primary_benchmark.winner_metrics.observation_count == 6
    mm = report.primary_benchmark.method_metrics
    assert mm.observation_count == 2
    assert mm.method_tie_count == 1
    assert mm.accuracy_denominator == 1
    assert mm.correct_method_count == 1
    assert mm.incorrect_method_count == 0
    assert mm.top_method_accuracy == 1.0
    assert mm.excluded_from_winner_count == 4
    assert mm.excluded_missing_method_forecast == 1
    assert mm.excluded_missing_actual_method == 1
    assert mm.excluded_actual_method_dq == 1
    assert mm.excluded_actual_method_other == 1
    assert mm.multiclass_log_loss == pytest.approx((-math.log(0.4) - math.log(0.7)) / 2.0, rel=1e-14)
    b5 = (0.4 - 1.0) ** 2 + 0.4 ** 2 + 0.2 ** 2  # 0.36 + 0.16 + 0.04 = 0.56
    b6 = 0.1 ** 2 + 0.2 ** 2 + (0.7 - 1.0) ** 2  # 0.01 + 0.04 + 0.09 = 0.14
    assert mm.multiclass_brier_score == pytest.approx((b5 + b6) / 2.0, rel=1e-14)

    by_mu = {m.matchup_id: m for m in report.matchups}
    assert by_mu[m5.matchup_id].is_method_tie is True
    assert by_mu[m5.matchup_id].tied_top_methods == ("KO/TKO", "SUB")
    assert by_mu[m1.matchup_id].method_exclusion_reason is MethodExclusionReason.MISSING_METHOD_FORECAST
    assert by_mu[m2.matchup_id].method_exclusion_reason is MethodExclusionReason.MISSING_ACTUAL_METHOD
    assert by_mu[m3.matchup_id].method_exclusion_reason is MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_DQ
    assert by_mu[m4.matchup_id].method_exclusion_reason is MethodExclusionReason.UNSUPPORTED_ACTUAL_METHOD_OTHER


def test_no_accidental_rounding_full_precision_preserved(tmp_path: Path):
    p = 0.7312345678912345
    q = 1.0 - p
    ledger, clock, db_path = _new_ledger(tmp_path, "precision.sqlite3")
    res = ledger.record_forecast(_make_sub(prob_a=p, prob_b=q)).record
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(res.matchup_id, OutcomeStatus.WIN, "ufcstats:prec", winner_fighter_id=res.fighter_a_id))

    report = evaluate_prospective_ledger(db_path)
    wm = report.primary_benchmark.winner_metrics
    expected_brier = (p - 1.0) ** 2
    rounded_brier = (round(p, 4) - 1.0) ** 2
    assert wm.brier_score == pytest.approx(expected_brier, rel=1e-15, abs=1e-15)
    assert abs(wm.brier_score - rounded_brier) > 1e-5
    assert wm.log_loss == pytest.approx(-math.log(p), rel=1e-15, abs=1e-15)


def test_invalid_probability_inputs_and_corrupted_row_handling(tmp_path: Path):
    # Pure functions reject invalid values loudly.
    for bad_p in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01, True, "0.5", None):
        with pytest.raises(EvaluationValidationError):
            binary_brier_contribution(bad_p, 1)  # type: ignore[arg-type]
    with pytest.raises(EvaluationValidationError):
        compute_winner_metrics([(0.7, 0.7, 1)])
    with pytest.raises(EvaluationValidationError):
        compute_method_metrics([({"KO/TKO": 0.5, "SUB": 0.5, "DEC": 0.5}, "KO/TKO")])
    with pytest.raises(EvaluationValidationError):
        EvaluationConfig(policy="not_a_policy")  # type: ignore[arg-type]
    with pytest.raises(EvaluationValidationError):
        EvaluationConfig(primary_cohort="not_a_cohort")  # type: ignore[arg-type]

    # Tampered v2 DB rows (non-complementary prob_a+prob_b, corrupt method sum, naive timestamp):
    # Engine must NEVER silently omit or crash; must classify as EXCLUDED_INVALID_RECORD / INVALID_METHOD_PROBABILITIES.
    ledger, clock, db_path = _new_ledger(tmp_path, "invalid_rows.sqlite3")
    ev = EventRef("UFC Invalid Rows", "2026-12-20", None, "wikipedia:UFC_Invalid_Rows")
    valid_rec = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    bad_prob_rec = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    bad_method_rec = ledger.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6", prob_a=0.8)).record
    bad_ts_rec = ledger.record_forecast(_make_sub(event=ev, fa_id="f_7", fb_id="f_8", prob_a=0.6)).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    for rec in (valid_rec, bad_prob_rec, bad_method_rec, bad_ts_rec):
        ledger.record_outcome(
            OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:inv", winner_fighter_id=rec.fighter_a_id, outcome_method="KO/TKO")
        )

    # Temporarily drop update trigger, inject inconsistent values, then restore triggers so schema v2 check passes.
    conn = sqlite3.connect(db_path)
    orig_trig_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_forecasts_no_update'"
    ).fetchone()[0]
    conn.execute("DROP TRIGGER trg_forecasts_no_update")
    conn.execute("UPDATE forecasts SET prob_a = 0.7, prob_b = 0.7 WHERE forecast_id = ?", (bad_prob_rec.forecast_id,))
    conn.execute(
        "UPDATE forecasts SET method_overall_ko_tko = 0.8, method_overall_sub = 0.8, method_overall_dec = 0.8 WHERE forecast_id = ?",
        (bad_method_rec.forecast_id,),
    )
    conn.execute("UPDATE forecasts SET recorded_at_utc = '2026-12-16T12:00:00' WHERE forecast_id = ?", (bad_ts_rec.forecast_id,))
    conn.execute(orig_trig_sql)
    conn.commit()
    conn.close()

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    cc = report.coverage.classification_counts
    dc = report.coverage.diagnostic_counts
    assert cc.total_unique_matchups == 4
    assert cc.evaluated_winner_observations == 2  # valid_rec + bad_method_rec (winner valid!)
    assert cc.excluded_invalid_record == 2        # bad_prob_rec + bad_ts_rec
    assert dc.invalid_or_inconsistent_records_total == 3  # bad_prob + bad_ts + bad_method

    by_mu = {m.matchup_id: m for m in report.matchups}
    assert by_mu[bad_prob_rec.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
    assert "invalid_winner_probabilities" in by_mu[bad_prob_rec.matchup_id].exclusion_reasons
    assert by_mu[bad_ts_rec.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
    assert "invalid_forecast_timestamp" in by_mu[bad_ts_rec.matchup_id].exclusion_reasons
    assert by_mu[bad_method_rec.matchup_id].classification is EvaluationClassification.EVALUATED
    assert by_mu[bad_method_rec.matchup_id].method_eligible is False
    assert by_mu[bad_method_rec.matchup_id].method_exclusion_reason is MethodExclusionReason.INVALID_METHOD_PROBABILITIES
    assert report.primary_benchmark.method_metrics.observation_count == 1
    assert report.primary_benchmark.method_metrics.excluded_invalid_method_probabilities == 1


# ------------------------------------------------------------------ 7. Determinism, concurrency, read-only, isolation
def test_deterministic_repeated_evaluation_and_reordered_db_reads(tmp_path: Path):
    ev1 = EventRef("UFC Order 1", "2026-12-20", None, "wikipedia:UFC_Order_1")
    ev2 = EventRef("UFC Order 2", "2026-12-27", None, "wikipedia:UFC_Order_2")
    bouts = [
        (ev1, "f_1", "f_2", 0.75, "f_1", "KO/TKO"),
        (ev1, "f_3", "f_4", 0.60, "f_4", "SUB"),
        (ev2, "f_5", "f_6", 0.50, "f_5", "DEC"),
    ]

    l_fwd, c_fwd, p_fwd = _new_ledger(tmp_path, "fwd.sqlite3")
    for ev, fa, fb, prob, win, meth in bouts:
        rec = l_fwd.record_forecast(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=prob)).record
        c_fwd.set(datetime(2026, 12, 28, 6, 0, 0, tzinfo=timezone.utc))
        l_fwd.record_outcome(OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:o", winner_fighter_id=win, outcome_method=meth))
        c_fwd.set(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))

    l_rev, c_rev, p_rev = _new_ledger(tmp_path, "rev_order.sqlite3")
    for ev, fa, fb, prob, win, meth in reversed(bouts):
        rec = l_rev.record_forecast(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=prob)).record
        c_rev.set(datetime(2026, 12, 28, 6, 0, 0, tzinfo=timezone.utc))
        l_rev.record_outcome(OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:o", winner_fighter_id=win, outcome_method=meth))
        c_rev.set(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))

    t1 = SteppableClock(datetime(2026, 12, 29, 0, 0, 0, tzinfo=timezone.utc))
    t2 = SteppableClock(datetime(2026, 12, 29, 5, 0, 0, tzinfo=timezone.utc))
    engine = ProspectiveEvaluationEngine(p_fwd, clock=t1)
    r1 = engine.evaluate()
    r2 = evaluate_prospective_ledger(p_fwd, clock=t2)
    assert r1.generated_at_utc != r2.generated_at_utc
    assert r1.content_equals(r2)

    r_rev = evaluate_prospective_ledger(p_rev, clock=t1)
    assert r1.included_event_ids == r_rev.included_event_ids
    assert r1.included_matchup_ids == r_rev.included_matchup_ids
    assert r1.evaluated_matchup_ids == r_rev.evaluated_matchup_ids
    assert r1.primary_benchmark.winner_metrics == r_rev.primary_benchmark.winner_metrics
    assert r1.primary_benchmark.calibration == r_rev.primary_benchmark.calibration
    assert r1.primary_benchmark.method_metrics == r_rev.primary_benchmark.method_metrics


def test_consistent_snapshot_under_concurrent_writes_mid_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Writing new forecasts & outcomes mid-transaction must never produce a mixed-state report."""
    ledger, clock, db_path = _new_ledger(tmp_path, "concurrent_snap.sqlite3")
    ev = EventRef("UFC Concurrent", "2026-12-20", None, "wikipedia:UFC_Concurrent")
    m1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.8)).record
    m2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m1.matchup_id, OutcomeStatus.WIN, "ufcstats:c1", winner_fighter_id="f_1", outcome_method="KO/TKO"))

    # Intercept right after schema validation (inside BEGIN snapshot) to commit a concurrent forecast + outcome!
    orig_validate = pe_mod._validate_schema_v2_readonly
    triggered = {"done": False}

    def _validate_then_concurrent_write(conn: sqlite3.Connection, path: Path) -> int:
        ver = orig_validate(conn, path)
        if not triggered["done"]:
            triggered["done"] = True
            writer_clock = SteppableClock(datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc))
            writer = ForecastLedger(path, clock=writer_clock)
            writer.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6", prob_a=0.65))
            writer_clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
            writer.record_outcome(OutcomeSubmission(m2.matchup_id, OutcomeStatus.WIN, "ufcstats:c2", winner_fighter_id="f_3", outcome_method="SUB"))
        return ver

    monkeypatch.setattr(pe_mod, "_validate_schema_v2_readonly", _validate_then_concurrent_write)

    # First report MUST reflect atomic pre-write snapshot (2 matchups, 1 win, 1 pending), NEVER mixed state!
    snap_before = evaluate_prospective_ledger(db_path)
    _assert_reconciled(snap_before)
    assert triggered["done"] is True
    assert snap_before.coverage.classification_counts.total_unique_matchups == 2
    assert snap_before.coverage.classification_counts.evaluated_winner_observations == 1
    assert snap_before.coverage.classification_counts.pending_outcomes == 1

    # Next report reflects atomic post-write snapshot (3 matchups, 2 wins, 1 pending).
    snap_after = evaluate_prospective_ledger(db_path)
    _assert_reconciled(snap_after)
    assert snap_after.coverage.classification_counts.total_unique_matchups == 3
    assert snap_after.coverage.classification_counts.evaluated_winner_observations == 2
    assert snap_after.coverage.classification_counts.pending_outcomes == 1


def test_multithreaded_concurrent_writes_and_reads_stay_reconciled(tmp_path: Path):
    ledger, _, db_path = _new_ledger(tmp_path, "mt_conc.sqlite3")
    ev = EventRef("UFC MT", "2026-12-20", None, "wikipedia:UFC_MT")
    base_records = []
    for i in range(10):
        base_records.append(ledger.record_forecast(_make_sub(event=ev, fa_id=f"fa_{i}", fb_id=f"fb_{i}", prob_a=0.6)).record)

    stop_event = threading.Event()
    errors: list[Exception] = []

    def _writer() -> None:
        w_clock = SteppableClock(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
        w_ledger = ForecastLedger(db_path, clock=w_clock)
        try:
            for i, rec in enumerate(base_records):
                w_ledger.record_outcome(
                    OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, f"ufcstats:mt_{i}", winner_fighter_id=rec.fighter_a_id, outcome_method="DEC")
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop_event.set()

    def _reader() -> int:
        reads = 0
        try:
            while not stop_event.is_set() or reads < 5:
                rep = evaluate_prospective_ledger(db_path)
                _assert_reconciled(rep)
                assert rep.coverage.classification_counts.total_unique_matchups == 10
                assert (
                    rep.coverage.classification_counts.evaluated_winner_observations
                    + rep.coverage.classification_counts.pending_outcomes
                    == 10
                )
                reads += 1
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
        return reads

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_w = pool.submit(_writer)
        f_r = pool.submit(_reader)
        f_w.result()
        reads = f_r.result()
    assert not errors
    assert reads >= 5


def test_strict_readonly_no_writes_and_chmod_0444(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "ro.sqlite3")
    rec = ledger.record_forecast(_make_sub(prob_a=0.75)).record
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:ro", winner_fighter_id=rec.fighter_a_id, outcome_method="KO/TKO"))

    # Checkpoint and switch to DELETE mode so standalone file hash/mtime is completely stable.
    c = sqlite3.connect(db_path)
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.execute("PRAGMA journal_mode = DELETE")
    c.commit()
    c.close()

    # Verify engine connection refuses writes.
    ro_conn = pe_mod._open_readonly_connection(db_path)
    try:
        assert ro_conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("DELETE FROM events")
    finally:
        ro_conn.close()

    before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    before_mtime = db_path.stat().st_mtime_ns
    before_files = sorted(p.name for p in tmp_path.iterdir())

    os.chmod(db_path, 0o444)
    try:
        report = evaluate_prospective_ledger(db_path)
        _assert_reconciled(report)
        assert report.primary_benchmark.winner_metrics.observation_count == 1
    finally:
        os.chmod(db_path, 0o644)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_sha
    assert db_path.stat().st_mtime_ns == before_mtime
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files


def test_no_streamlit_predictor_model_or_network_dependency(tmp_path: Path):
    ledger, clock, db_path = _new_ledger(tmp_path, "isolated_import.sqlite3")
    rec = ledger.record_forecast(_make_sub(prob_a=0.8)).record
    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:iso", winner_fighter_id=rec.fighter_a_id, outcome_method="DEC"))

    code = (
        "import sys; "
        "from src.prospective_evaluation import evaluate_prospective_ledger; "
        f"rep = evaluate_prospective_ledger({str(db_path)!r}); "
        "assert rep.primary_benchmark.winner_metrics.observation_count == 1; "
        "forbidden = ['streamlit', 'src.predict', 'src.train', 'src.upcoming', 'urllib.request']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpected modules imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ------------------------------------------------------------------ 8. Synthetic scale & O(1) query verification
def test_synthetic_scale_constant_query_count_and_no_manifest_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify O(1) SQL statement count (no N+1) and avoidance of manifest/superseded loading."""
    def _populate(db_name: str, n_events: int, matchups_per_event: int) -> Path:
        ledger, clock, path = _new_ledger(tmp_path, db_name)
        for ev_idx in range(n_events):
            sched = (datetime(2026, 12, 20, tzinfo=timezone.utc) + timedelta(days=ev_idx * 7)).date().isoformat()
            ev = EventRef(f"UFC Scale {ev_idx}", sched, None, f"wikipedia:UFC_Scale_{ev_idx}")
            clock.set(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc))
            batch1 = []
            batch2 = []
            batch3 = []
            for m_idx in range(matchups_per_event):
                fa = f"fa_{ev_idx}_{m_idx}"
                fb = f"fb_{ev_idx}_{m_idx}"
                p1 = 0.55 + ((m_idx % 8) * 0.05)
                batch1.append(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=p1))
                batch2.append(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=min(0.95, p1 + 0.02)))
                batch3.append(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=max(0.51, p1 - 0.02)))
            res1 = ledger.record_forecasts_batch(batch1)
            clock.advance(minutes=1)
            ledger.record_forecasts_batch(batch2)
            clock.advance(minutes=1)
            ledger.record_forecasts_batch(batch3)

            clock.set(datetime.fromisoformat(f"{sched}T00:00:00+00:00") + timedelta(days=1, hours=6))
            for m_idx, item in enumerate(res1.results):
                if m_idx % 5 == 0:
                    continue  # pending
                rec = item.record
                winner = rec.fighter_a_id if m_idx % 2 == 0 else rec.fighter_b_id
                meth = ("KO/TKO", "SUB", "DEC")[m_idx % 3]
                ledger.record_outcome(
                    OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, f"ufcstats:sc_{rec.matchup_id}", winner_fighter_id=winner, outcome_method=meth)
                )
        return path

    small_db = _populate("scale_small.sqlite3", n_events=2, matchups_per_event=5)   # 10 matchups, 30 forecasts
    large_db = _populate("scale_large.sqlite3", n_events=20, matchups_per_event=12) # 240 matchups, 720 forecasts

    orig_open = pe_mod._open_readonly_connection

    def _run_with_sql_trace(db_path: Path):
        traced: list[str] = []

        def _traced_open(p: Path) -> sqlite3.Connection:
            conn = orig_open(p)
            conn.set_trace_callback(traced.append)
            return conn

        monkeypatch.setattr(pe_mod, "_open_readonly_connection", _traced_open)
        rep = evaluate_prospective_ledger(db_path)
        return rep, traced

    rep_small, sql_small = _run_with_sql_trace(small_db)
    rep_large, sql_large = _run_with_sql_trace(large_db)

    _assert_reconciled(rep_small)
    _assert_reconciled(rep_large)

    # Query count MUST be O(1) — identical for 10 matchups vs 240 matchups (720 forecast revisions)!
    assert len(sql_small) == len(sql_large)
    assert len(sql_large) <= 12
    joined_sql = "\n".join(sql_large)
    assert "PRAGMA foreign_key_check" in joined_sql
    assert "model_artifact_manifest_json" not in joined_sql
    assert "round_probs_json" not in joined_sql
    assert "joint_a_ko_tko" not in joined_sql

    assert rep_large.coverage.diagnostic_counts.total_unique_matchups == 240
    assert rep_large.coverage.diagnostic_counts.total_forecast_revisions == 720
    assert rep_large.coverage.classification_counts.evaluated_winner_observations == 180
    assert rep_large.coverage.classification_counts.pending_outcomes == 60
    assert rep_large.primary_benchmark.method_metrics.observation_count == 180


def test_method_three_way_tie_all_ties_returns_none_accuracy():
    p_uniform = {"KO/TKO": 1.0 / 3.0, "SUB": 1.0 / 3.0, "DEC": 1.0 / 3.0}
    mm = compute_method_metrics([(p_uniform, "SUB")])
    assert mm.observation_count == 1
    assert mm.method_tie_count == 1
    assert mm.accuracy_denominator == 0
    assert mm.top_method_accuracy is None
    assert mm.multiclass_log_loss == pytest.approx(math.log(3.0), rel=1e-15)
    assert mm.multiclass_brier_score == pytest.approx(2.0 / 3.0, rel=1e-15)


def test_iso_timezone_and_microsecond_boundaries_plus_tampered_cutoff_and_outcome_guard(tmp_path: Path):
    """Defense-in-depth temporal checks handle Z, offsets, microseconds, tampered cutoff, and corrupt outcomes."""
    ledger, clock, db_path = _new_ledger(tmp_path, "iso_bounds.sqlite3")
    ev = EventRef("UFC ISO", "2026-12-20", "2026-12-20T22:00:00+00:00", "wikipedia:UFC_ISO")

    # M1: Recorded 1 microsecond BEFORE cutoff -> qualifies!
    clock.set(datetime(2026, 12, 20, 21, 59, 59, 999999, tzinfo=timezone.utc))
    m1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    # M2: Stored prospective_eligible, then tampered so recorded_at_utc == cutoff expressed in -05:00 offset!
    clock.set(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    m2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    # M3: Outcome has tampered winner_fighter_id (non-participant) -> OutcomeRecord.winner_side_for rejects it!
    m3 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6", prob_a=0.7)).record
    # M4: Outcome has tampered naive timestamp -> EXCLUDED_INVALID_RECORD!
    m4 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_7", fb_id="f_8", prob_a=0.7)).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    for rec in (m1, m2, m3, m4):
        ledger.record_outcome(
            OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:iso", winner_fighter_id=rec.fighter_a_id, outcome_method="DEC")
        )

    conn = sqlite3.connect(db_path)
    fc_trig = conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_forecasts_no_update'").fetchone()[0]
    oc_trig = conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_outcomes_no_update'").fetchone()[0]
    conn.execute("DROP TRIGGER trg_forecasts_no_update")
    conn.execute("DROP TRIGGER trg_outcomes_no_update")
    # 2026-12-20T17:00:00-05:00 == 2026-12-20T22:00:00+00:00 (exact cutoff equality!)
    conn.execute("UPDATE forecasts SET recorded_at_utc = '2026-12-20T17:00:00-05:00' WHERE forecast_id = ?", (m2.forecast_id,))
    conn.execute("UPDATE outcomes SET winner_fighter_id = 'f_outsider' WHERE matchup_id = ?", (m3.matchup_id,))
    conn.execute("UPDATE outcomes SET recorded_at_utc = '2026-12-21T05:00:00' WHERE matchup_id = ?", (m4.matchup_id,))
    conn.execute(fc_trig)
    conn.execute(oc_trig)
    conn.commit()
    conn.close()

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    by_mu = {m.matchup_id: m for m in report.matchups}
    assert by_mu[m1.matchup_id].classification is EvaluationClassification.EVALUATED
    assert by_mu[m2.matchup_id].classification is EvaluationClassification.EXCLUDED_NO_QUALIFYING_FORECAST
    assert "recorded_at_or_after_cutoff" in by_mu[m2.matchup_id].exclusion_reasons
    assert by_mu[m3.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
    assert "invalid_winner_fighter_id" in by_mu[m3.matchup_id].exclusion_reasons
    assert by_mu[m4.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
    assert "invalid_outcome_timestamp" in by_mu[m4.matchup_id].exclusion_reasons


def test_cohort_preserved_from_selected_revision_never_switches_revisions(tmp_path: Path):
    """If Rev 1 is known_zero_history and Rev 2 is known_with_history, FIRST_ELIGIBLE keeps known_zero_history."""
    ledger, clock, db_path = _new_ledger(tmp_path, "cohort_rev.sqlite3")
    ev = EventRef("UFC Cohort Rev", "2026-12-20", None, "wikipedia:UFC_Cohort_Rev")

    # Rev 1: Fighter A has 0 prior fights -> known_zero_history
    r1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", fa_prior=0, fb_prior=5, prob_a=0.65)).record
    clock.advance(hours=2)
    # Rev 2: Updated dataset gives Fighter A 1 prior fight -> known_with_history
    r2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", fa_prior=1, fb_prior=5, prob_a=0.72)).record
    assert r1.matchup_id == r2.matchup_id
    assert r1.matchup_cohort is MatchupCohort.KNOWN_ZERO_HISTORY
    assert r2.matchup_cohort is MatchupCohort.KNOWN_WITH_HISTORY

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(r1.matchup_id, OutcomeStatus.WIN, "ufcstats:cr", winner_fighter_id="f_1", outcome_method="DEC"))

    rep_first = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=ForecastSelectionPolicy.FIRST_ELIGIBLE))
    _assert_reconciled(rep_first)
    assert rep_first.coverage.classification_counts.evaluated_winner_observations == 0
    assert rep_first.coverage.classification_counts.excluded_cohort == 1
    assert rep_first.cohort_summary(MatchupCohort.KNOWN_ZERO_HISTORY).winner_metrics.observation_count == 1
    assert rep_first.matchups[0].selected_forecast.forecast_id == r1.forecast_id

    rep_latest = evaluate_prospective_ledger(db_path, EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE))
    _assert_reconciled(rep_latest)
    assert rep_latest.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_latest.matchups[0].selected_forecast.forecast_id == r2.forecast_id


def test_full_spectrum_reconciliation_across_all_ten_classification_buckets(tmp_path: Path):
    """Exercise all 10 mutually exclusive EvaluationClassification categories simultaneously in one ledger."""
    ledger, clock, db_path = _new_ledger(tmp_path, "all_buckets.sqlite3")
    ev = EventRef("UFC All Buckets", "2026-12-20", None, "wikipedia:UFC_All_Buckets")
    prov_keep = _prov(fingerprint="a" * 64, model_version="1.0")
    prov_other = _prov(fingerprint="b" * 64, model_version="2.0")

    m_eval = ledger.record_forecast(_make_sub(event=ev, fa_id="f_01", fb_id="f_02", prob_a=0.8, provenance=prov_keep)).record
    m_pend = ledger.record_forecast(_make_sub(event=ev, fa_id="f_03", fb_id="f_04", prob_a=0.7, provenance=prov_keep)).record
    m_noq = ledger.record_forecast(_make_sub(event=ev, fa_id="f_05", fb_id="f_06", prob_a=0.6, provenance=prov_keep, is_historical_replay=True)).record
    m_coh = ledger.record_forecast(_make_sub(event=ev, fa_id="f_07", fb_id="f_08", fa_prior=0, prob_a=0.6, provenance=prov_keep)).record
    m_filt = ledger.record_forecast(_make_sub(event=ev, fa_id="f_09", fb_id="f_10", prob_a=0.6, provenance=prov_other)).record
    m_draw = ledger.record_forecast(_make_sub(event=ev, fa_id="f_11", fb_id="f_12", prob_a=0.6, provenance=prov_keep)).record
    m_nc = ledger.record_forecast(_make_sub(event=ev, fa_id="f_13", fb_id="f_14", prob_a=0.6, provenance=prov_keep)).record
    m_canc = ledger.record_forecast(_make_sub(event=ev, fa_id="f_15", fb_id="f_16", prob_a=0.6, provenance=prov_keep)).record
    m_repl = ledger.record_forecast(_make_sub(event=ev, fa_id="f_17", fb_id="f_18", prob_a=0.6, provenance=prov_keep)).record
    m_inv = ledger.record_forecast(_make_sub(event=ev, fa_id="f_19", fb_id="f_20", prob_a=0.6, provenance=prov_keep)).record

    clock.set(datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(OutcomeSubmission(m_eval.matchup_id, OutcomeStatus.WIN, "ufcstats:1", winner_fighter_id="f_01", outcome_method="KO/TKO"))
    ledger.record_outcome(OutcomeSubmission(m_noq.matchup_id, OutcomeStatus.WIN, "ufcstats:2", winner_fighter_id="f_05", outcome_method="DEC"))
    ledger.record_outcome(OutcomeSubmission(m_coh.matchup_id, OutcomeStatus.WIN, "ufcstats:3", winner_fighter_id="f_07", outcome_method="SUB"))
    ledger.record_outcome(OutcomeSubmission(m_filt.matchup_id, OutcomeStatus.WIN, "ufcstats:4", winner_fighter_id="f_09", outcome_method="DEC"))
    ledger.record_outcome(OutcomeSubmission(m_draw.matchup_id, OutcomeStatus.DRAW, "ufcstats:5", outcome_method="DEC"))
    ledger.record_outcome(OutcomeSubmission(m_nc.matchup_id, OutcomeStatus.NO_CONTEST, "ufcstats:6"))
    ledger.record_outcome(OutcomeSubmission(m_canc.matchup_id, OutcomeStatus.CANCELLED, "ufcstats:7"))
    ledger.record_outcome(OutcomeSubmission(m_repl.matchup_id, OutcomeStatus.OPPONENT_REPLACED, "ufcstats:8"))
    ledger.record_outcome(OutcomeSubmission(m_inv.matchup_id, OutcomeStatus.WIN, "ufcstats:9", winner_fighter_id="f_19", outcome_method="DEC"))

    conn = sqlite3.connect(db_path)
    trig = conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='trg_forecasts_no_update'").fetchone()[0]
    conn.execute("DROP TRIGGER trg_forecasts_no_update")
    conn.execute("UPDATE forecasts SET prob_a = 0.9, prob_b = 0.9 WHERE forecast_id = ?", (m_inv.forecast_id,))
    conn.execute(trig)
    conn.commit()
    conn.close()

    report = evaluate_prospective_ledger(db_path, EvaluationConfig(model_artifact_fingerprints=("a" * 64,)))
    _assert_reconciled(report)
    cc = report.coverage.classification_counts
    assert cc.total_unique_matchups == 10
    assert cc.evaluated_winner_observations == 1
    assert cc.pending_outcomes == 1
    assert cc.excluded_no_qualifying_forecast == 1
    assert cc.excluded_cohort == 1
    assert cc.excluded_reporting_filter == 1
    assert cc.excluded_draw == 1
    assert cc.excluded_no_contest == 1
    assert cc.excluded_cancelled == 1
    assert cc.excluded_opponent_replaced == 1
    assert cc.excluded_invalid_record == 1
    assert cc.reconciled_total() == 10
    assert len({m.classification for m in report.matchups}) == 10


# ------------------------------------------------------------------ 9. M5B.1 Corrective Regression Tests (FIX 1, FIX 2, FIX 3)
def _build_two_rev_two_outcome_ledger(tmp_path: Path, name: str):
    """Build an isolated schema v2 ledger with 1 event, 1 matchup, 2 forecasts, and 2 outcomes."""
    ledger, clock, db_path = _new_ledger(tmp_path, name)
    ev = EventRef("UFC Integrity Repro", "2026-12-20", None, "wikipedia:UFC_Integrity_Repro")
    f1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.70, prob_b=0.30)).record
    clock.advance(hours=1)
    f2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.80, prob_b=0.20)).record
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    o1 = ledger.record_outcome(
        OutcomeSubmission(f1.matchup_id, OutcomeStatus.WIN, "ufcstats:o1", winner_fighter_id="f_1", outcome_method="KO/TKO")
    ).record
    clock.advance(hours=1)
    o2 = ledger.record_outcome(
        OutcomeSubmission(
            f1.matchup_id,
            OutcomeStatus.WIN,
            "ufcstats:o2",
            winner_fighter_id="f_2",
            outcome_method="SUB",
            correction_reason="Scorecard correction",
        )
    ).record
    return ledger, clock, db_path, f1, f2, o1, o2


def _mutate_with_triggers_restored(
    db_path: Path,
    trigger_names: tuple[str, ...],
    statements: list[tuple[str, tuple]],
) -> None:
    """Deliberately inject synthetic corruption into a temporary SQLite fixture while restoring triggers."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        saved_triggers: list[str] = []
        for trig_name in trigger_names:
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?",
                (trig_name,),
            ).fetchone()
            assert row is not None, f"Expected trigger {trig_name!r} to exist"
            saved_triggers.append(row[0])
            conn.execute(f"DROP TRIGGER {trig_name}")
        for sql, params in statements:
            conn.execute(sql, params)
        for trig_sql in saved_triggers:
            conn.execute(trig_sql)
        conn.commit()
    finally:
        conn.close()


def test_fix1_case_a_deleted_matchup_with_retained_forecasts_and_outcomes_raises(tmp_path: Path):
    """FIX 1 Case A: Deleting parent matchup while retaining forecasts & outcomes fails closed with CorruptLedgerError."""
    _, _, db_path, f1, _, _, _ = _build_two_rev_two_outcome_ledger(tmp_path, "fix1_case_a.sqlite3")
    _mutate_with_triggers_restored(
        db_path,
        ("trg_matchups_no_delete",),
        [("DELETE FROM matchups WHERE matchup_id = ?", (f1.matchup_id,))],
    )
    # Switch to DELETE mode so file bytes can be checked strictly unchanged during read-only failure.
    c = sqlite3.connect(db_path)
    c.execute("PRAGMA journal_mode = DELETE")
    c.commit()
    fk_count = len(c.execute("PRAGMA foreign_key_check").fetchall())
    c.close()
    assert fk_count == 4

    before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    before_mtime = db_path.stat().st_mtime_ns
    os.chmod(db_path, 0o444)
    try:
        with pytest.raises(CorruptLedgerError, match="foreign-key"):
            evaluate_prospective_ledger(db_path)
    finally:
        os.chmod(db_path, 0o644)
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_sha
    assert db_path.stat().st_mtime_ns == before_mtime


def test_fix1_case_b_deleted_event_with_retained_matchup_forecasts_outcomes_raises(tmp_path: Path):
    """FIX 1 Case B: Deleting parent event while retaining matchup, forecasts & outcomes fails closed with CorruptLedgerError."""
    _, _, db_path, f1, _, _, _ = _build_two_rev_two_outcome_ledger(tmp_path, "fix1_case_b.sqlite3")
    _mutate_with_triggers_restored(
        db_path,
        ("trg_events_no_delete",),
        [("DELETE FROM events WHERE event_id = ?", (f1.event_id,))],
    )
    c = sqlite3.connect(db_path)
    fk_count = len(c.execute("PRAGMA foreign_key_check").fetchall())
    c.close()
    assert fk_count == 3

    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(db_path)


def test_fix1_isolated_foreign_key_corruption_variants_all_fail_closed(tmp_path: Path):
    """Cover forecasts->matchup, outcomes->matchup, revision chain FKs, and replacement_matchup_id FK."""
    # 1. Forecast referencing missing matchup (only forecast row corrupted; no outcomes).
    l1, _, p1 = _new_ledger(tmp_path, "fk_forecast_matchup.sqlite3")
    r1 = l1.record_forecast(_make_sub(fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    _mutate_with_triggers_restored(
        p1,
        ("trg_forecasts_no_update",),
        [("UPDATE forecasts SET matchup_id = 'missing_matchup_id' WHERE forecast_id = ?", (r1.forecast_id,))],
    )
    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(p1)

    # 2. Outcome referencing missing matchup (forecast remains valid; outcome points to missing matchup).
    l2, c2, p2 = _new_ledger(tmp_path, "fk_outcome_matchup.sqlite3")
    r2 = l2.record_forecast(_make_sub(fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    c2.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    o2 = l2.record_outcome(
        OutcomeSubmission(r2.matchup_id, OutcomeStatus.WIN, "ufcstats:o2", winner_fighter_id="f_1", outcome_method="DEC")
    ).record
    _mutate_with_triggers_restored(
        p2,
        ("trg_outcomes_no_update",),
        [("UPDATE outcomes SET matchup_id = 'missing_outcome_matchup' WHERE outcome_id = ?", (o2.outcome_id,))],
    )
    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(p2)

    # 3. Missing foreign-key target in forecast revision chain (supersedes_forecast_id).
    _, _, p3, _, f3_rev2, _, _ = _build_two_rev_two_outcome_ledger(tmp_path, "fk_forecast_chain.sqlite3")
    _mutate_with_triggers_restored(
        p3,
        ("trg_forecasts_no_update",),
        [("UPDATE forecasts SET supersedes_forecast_id = 'missing_parent_fc' WHERE forecast_id = ?", (f3_rev2.forecast_id,))],
    )
    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(p3)

    # 4. Missing foreign-key target in outcome revision chain (supersedes_outcome_id).
    _, _, p4, _, _, _, o4_rev2 = _build_two_rev_two_outcome_ledger(tmp_path, "fk_outcome_chain.sqlite3")
    _mutate_with_triggers_restored(
        p4,
        ("trg_outcomes_no_update",),
        [("UPDATE outcomes SET supersedes_outcome_id = 'missing_parent_oc' WHERE outcome_id = ?", (o4_rev2.outcome_id,))],
    )
    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(p4)

    # 5. Invalid replacement_matchup_id foreign-key link.
    l5, c5, p5 = _new_ledger(tmp_path, "fk_replacement.sqlite3")
    ev = EventRef("UFC Repl FK", "2026-12-20", None, "wikipedia:UFC_Repl_FK")
    m_orig = l5.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    m_repl = l5.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_3", prob_a=0.6)).record
    c5.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    o_repl = l5.record_outcome(
        OutcomeSubmission(
            m_orig.matchup_id,
            OutcomeStatus.OPPONENT_REPLACED,
            "ufcstats:repl",
            replacement_matchup_id=m_repl.matchup_id,
        )
    ).record
    # Verify valid populated replacement link succeeds first.
    valid_rep = evaluate_prospective_ledger(p5)
    _assert_reconciled(valid_rep)
    assert valid_rep.coverage.classification_counts.excluded_opponent_replaced == 1

    _mutate_with_triggers_restored(
        p5,
        ("trg_outcomes_no_update",),
        [("UPDATE outcomes SET replacement_matchup_id = 'missing_repl_matchup' WHERE outcome_id = ?", (o_repl.outcome_id,))],
    )
    with pytest.raises(CorruptLedgerError, match="foreign-key"):
        evaluate_prospective_ledger(p5)


def test_fix1_bounded_fk_violation_sampling_does_not_load_unbounded_rows(tmp_path: Path):
    """Many FK violations fail closed with bounded details rather than materializing all violations."""
    ledger, clock, db_path = _new_ledger(tmp_path, "fk_many.sqlite3")
    ev = EventRef("UFC Many FK", "2026-12-20", None, "wikipedia:UFC_Many_FK")
    matchup_ids: list[str] = []
    for idx in range(25):
        rec = ledger.record_forecast(
            _make_sub(event=ev, fa_id=f"fa_{idx:02d}", fb_id=f"fb_{idx:02d}", prob_a=0.65)
        ).record
        matchup_ids.append(rec.matchup_id)
    _mutate_with_triggers_restored(
        db_path,
        ("trg_matchups_no_delete",),
        [("DELETE FROM matchups", ())],
    )
    with pytest.raises(CorruptLedgerError) as exc_info:
        evaluate_prospective_ledger(db_path)
    msg = str(exc_info.value)
    assert "foreign-key" in msg.lower()
    # Error message must stay bounded (shows only a small sample, indicating truncation).
    assert "additional" in msg.lower() or "truncated" in msg.lower() or "more" in msg.lower()
    assert len(msg) < 2000


def test_fix1_snapshot_reconciliation_fails_closed_even_without_fk_pragma_and_under_minus_O(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Independent runtime reconciliation rejects snapshot population mismatches without relying on assert or FK pragma."""
    ledger, clock, db_path = _new_ledger(tmp_path, "reconcile_fail.sqlite3")
    ev = EventRef("UFC Reconcile", "2026-12-20", None, "wikipedia:UFC_Reconcile")
    r1 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.75)).record
    r2 = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.65)).record
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(r1.matchup_id, OutcomeStatus.WIN, "ufcstats:r1", winner_fighter_id="f_1", outcome_method="DEC")
    )

    orig_fetch = pe_mod._fetch_ledger_snapshot

    # Case 1: total_matchups disagrees with snapshot matchup rows.
    def _bad_matchup_total(conn, path, policy):
        ver, totals, rows = orig_fetch(conn, path, policy)
        tampered = dict(totals)
        tampered["total_matchups"] = len(rows) + 1
        return ver, tampered, rows

    monkeypatch.setattr(pe_mod, "_fetch_ledger_snapshot", _bad_matchup_total)
    with pytest.raises(CorruptLedgerError, match="reconcil|matchup"):
        evaluate_prospective_ledger(db_path)

    # Case 2: total_forecasts disagrees with sum of snapshot forecast revision counts.
    def _bad_forecast_total(conn, path, policy):
        ver, totals, rows = orig_fetch(conn, path, policy)
        tampered = dict(totals)
        tampered["total_forecasts"] = totals["total_forecasts"] + 1
        return ver, tampered, rows

    monkeypatch.setattr(pe_mod, "_fetch_ledger_snapshot", _bad_forecast_total)
    with pytest.raises(CorruptLedgerError, match="forecast"):
        evaluate_prospective_ledger(db_path)

    # Case 3: total_outcomes disagrees with sum of snapshot outcome revision counts.
    def _bad_outcome_total(conn, path, policy):
        ver, totals, rows = orig_fetch(conn, path, policy)
        tampered = dict(totals)
        tampered["total_outcomes"] = totals["total_outcomes"] + 1
        return ver, tampered, rows

    monkeypatch.setattr(pe_mod, "_fetch_ledger_snapshot", _bad_outcome_total)
    with pytest.raises(CorruptLedgerError, match="outcome"):
        evaluate_prospective_ledger(db_path)

    # Case 4: Duplicate matchup row (join fan-out).
    def _duplicate_matchup_row(conn, path, policy):
        ver, totals, rows = orig_fetch(conn, path, policy)
        tampered = dict(totals)
        tampered["total_matchups"] = len(rows) + 1
        return ver, tampered, [rows[0], rows[0], rows[1]]

    monkeypatch.setattr(pe_mod, "_fetch_ledger_snapshot", _duplicate_matchup_row)
    with pytest.raises(CorruptLedgerError, match="duplicate|matchup"):
        evaluate_prospective_ledger(db_path)

    monkeypatch.undo()

    # Case 5: Real SQLite DB with missing FK constraint in DDL (so PRAGMA foreign_key_check returns 0 rows)
    # and a deleted parent event -> LEFT JOIN + reconciliation still fails closed even under python -O!
    no_fk_db = tmp_path / "no_fk_ddl.sqlite3"
    l_nofk, _, _ = _new_ledger(tmp_path, "no_fk_ddl.sqlite3")
    rf = l_nofk.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    conn = sqlite3.connect(no_fk_db)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("PRAGMA legacy_alter_table = ON")
    trigs = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
    for tname, _ in trigs:
        conn.execute(f"DROP TRIGGER {tname}")
    # Recreate matchups & forecasts without REFERENCES events so PRAGMA foreign_key_check reports 0 violations.
    conn.execute("ALTER TABLE matchups RENAME TO matchups_old")
    conn.execute(
        """
        CREATE TABLE matchups (
            matchup_id TEXT PRIMARY KEY NOT NULL,
            event_id TEXT NOT NULL,
            canonical_fighter_1_id TEXT NOT NULL,
            canonical_fighter_2_id TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        )
        """
    )
    conn.execute("INSERT INTO matchups SELECT * FROM matchups_old")
    conn.execute("DROP TABLE matchups_old")
    conn.execute("ALTER TABLE forecasts RENAME TO forecasts_old")
    old_fc_sql = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='forecasts_old'"
    ).fetchone()[0]
    new_fc_sql = old_fc_sql.replace("forecasts_old", "forecasts").replace(
        "REFERENCES events(event_id) ON DELETE RESTRICT ON UPDATE RESTRICT", ""
    )
    conn.execute(new_fc_sql)
    conn.execute("INSERT INTO forecasts SELECT * FROM forecasts_old")
    conn.execute("DROP TABLE forecasts_old")
    conn.execute("DELETE FROM events WHERE event_id = ?", (rf.event_id,))
    for _, tsql in trigs:
        conn.execute(tsql)
    conn.commit()
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()

    # Verify fails closed with CorruptLedgerError under BOTH normal execution and python -O (asserts disabled)!
    with pytest.raises(CorruptLedgerError, match="parent event|relational"):
        evaluate_prospective_ledger(no_fk_db)

    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "from src.prospective_evaluation import CorruptLedgerError, evaluate_prospective_ledger; "
                "raised = False\n"
                "try:\n"
                f"    evaluate_prospective_ledger({str(no_fk_db)!r})\n"
                "except CorruptLedgerError:\n"
                "    raised = True\n"
                "assert raised, 'CorruptLedgerError not raised under python -O'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_fix1_valid_empty_populated_concurrent_and_no_writes_during_fk_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Valid empty & populated ledgers pass FK validation cleanly without writes and keep snapshot atomicity."""
    # 1. Valid empty ledger in chmod 0444 mode: zero writes, FK check runs cleanly.
    _, _, empty_db = _new_ledger(tmp_path, "valid_empty_fk.sqlite3")
    c = sqlite3.connect(empty_db)
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.execute("PRAGMA journal_mode = DELETE")
    c.commit()
    c.close()
    before_empty_sha = hashlib.sha256(empty_db.read_bytes()).hexdigest()
    before_empty_mtime = empty_db.stat().st_mtime_ns
    os.chmod(empty_db, 0o444)
    try:
        rep_empty = evaluate_prospective_ledger(empty_db)
        _assert_reconciled(rep_empty)
        assert rep_empty.coverage.classification_counts.total_unique_matchups == 0
    finally:
        os.chmod(empty_db, 0o644)
    assert hashlib.sha256(empty_db.read_bytes()).hexdigest() == before_empty_sha
    assert empty_db.stat().st_mtime_ns == before_empty_mtime

    # 2. Valid populated ledger with revision chains + replacement links in chmod 0444 mode.
    ledger, clock, pop_db, f1, _, _, _ = _build_two_rev_two_outcome_ledger(tmp_path, "valid_pop_fk.sqlite3")
    ev = EventRef("UFC Integrity Repro", "2026-12-20", None, "wikipedia:UFC_Integrity_Repro")
    clock.set(datetime(2026, 12, 16, 14, 0, 0, tzinfo=timezone.utc))
    m_orig = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.6)).record
    m_repl = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_5", prob_a=0.65)).record
    clock.set(datetime(2026, 12, 21, 8, 0, 0, tzinfo=timezone.utc))
    ledger.record_outcome(
        OutcomeSubmission(
            m_orig.matchup_id,
            OutcomeStatus.OPPONENT_REPLACED,
            "ufcstats:pop_repl",
            replacement_matchup_id=m_repl.matchup_id,
        )
    )
    c = sqlite3.connect(pop_db)
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.execute("PRAGMA journal_mode = DELETE")
    c.commit()
    c.close()
    before_pop_sha = hashlib.sha256(pop_db.read_bytes()).hexdigest()
    before_pop_mtime = pop_db.stat().st_mtime_ns
    os.chmod(pop_db, 0o444)
    try:
        rep_pop = evaluate_prospective_ledger(pop_db)
        _assert_reconciled(rep_pop)
        assert rep_pop.coverage.classification_counts.total_unique_matchups == 3
        assert rep_pop.coverage.classification_counts.evaluated_winner_observations == 1
        assert rep_pop.coverage.classification_counts.excluded_opponent_replaced == 1
        assert rep_pop.coverage.classification_counts.pending_outcomes == 1
    finally:
        os.chmod(pop_db, 0o644)
    assert hashlib.sha256(pop_db.read_bytes()).hexdigest() == before_pop_sha
    assert pop_db.stat().st_mtime_ns == before_pop_mtime

    # 3. Concurrent write immediately after FK validation inside the snapshot still yields atomic pre-write report.
    conc_ledger, conc_clock, conc_db = _new_ledger(tmp_path, "conc_after_fk.sqlite3")
    m_conc = conc_ledger.record_forecast(_make_sub(event=ev, fa_id="f_10", fb_id="f_11", prob_a=0.7)).record
    orig_fk = pe_mod._validate_foreign_keys_readonly
    fired = {"done": False}

    def _fk_then_concurrent_write(conn: sqlite3.Connection, path: Path) -> None:
        orig_fk(conn, path)
        if not fired["done"]:
            fired["done"] = True
            w_clock = SteppableClock(datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc))
            w_ledger = ForecastLedger(path, clock=w_clock)
            w_ledger.record_forecast(_make_sub(event=ev, fa_id="f_12", fb_id="f_13", prob_a=0.8))
            w_clock.set(datetime(2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc))
            w_ledger.record_outcome(
                OutcomeSubmission(m_conc.matchup_id, OutcomeStatus.WIN, "ufcstats:conc_fk", winner_fighter_id="f_10")
            )

    monkeypatch.setattr(pe_mod, "_validate_foreign_keys_readonly", _fk_then_concurrent_write)
    rep_before = evaluate_prospective_ledger(conc_db)
    _assert_reconciled(rep_before)
    assert fired["done"] is True
    assert rep_before.coverage.classification_counts.total_unique_matchups == 1
    assert rep_before.coverage.classification_counts.pending_outcomes == 1

    rep_after = evaluate_prospective_ledger(conc_db)
    _assert_reconciled(rep_after)
    assert rep_after.coverage.classification_counts.total_unique_matchups == 2
    assert rep_after.coverage.classification_counts.evaluated_winner_observations == 1
    assert rep_after.coverage.classification_counts.pending_outcomes == 1


def test_fix1_report_reconciliation_validator_rejects_inconsistent_counts(tmp_path: Path):
    """Direct verification that runtime report reconciliation rejects classification/diagnostic/outcome mismatches."""
    from dataclasses import replace as dc_replace

    _, _, db_path, _, _, _, _ = _build_two_rev_two_outcome_ledger(tmp_path, "rep_reconcile.sqlite3")
    conn = pe_mod._open_readonly_connection(db_path)
    try:
        _, totals, rows = pe_mod._fetch_ledger_snapshot(conn, db_path, ForecastSelectionPolicy.FIRST_ELIGIBLE)
    finally:
        conn.close()
    report = evaluate_prospective_ledger(db_path)

    base_kwargs = dict(
        totals=totals,
        rows=rows,
        evaluations=report.matchups,
        classification_counts=report.coverage.classification_counts,
        diagnostic_counts=report.coverage.diagnostic_counts,
        coverage=report.coverage,
        primary_summary=report.primary_benchmark,
        cohort_summary_pairs=report.cohort_summaries,
        combined_summary=report.combined_summary,
        db_path=db_path,
    )
    # Valid report passes cleanly.
    pe_mod._validate_report_reconciliation(**base_kwargs)

    # 1. Classification total mismatch.
    bad_cls = dc_replace(report.coverage.classification_counts, pending_outcomes=1)
    with pytest.raises(CorruptLedgerError, match="Primary classification reconciliation"):
        pe_mod._validate_report_reconciliation(**{**base_kwargs, "classification_counts": bad_cls})

    # 2. Qualifying + non-qualifying population mismatch.
    bad_qual = dc_replace(report.coverage.diagnostic_counts, matchups_without_qualifying_forecast=1)
    with pytest.raises(CorruptLedgerError, match="Qualifying population reconciliation"):
        pe_mod._validate_report_reconciliation(**{**base_kwargs, "diagnostic_counts": bad_qual})

    # 3. Outcome distribution mismatch.
    bad_outcome = dc_replace(report.coverage.diagnostic_counts, all_cancelled_outcomes=1)
    with pytest.raises(CorruptLedgerError, match="Outcome distribution reconciliation"):
        pe_mod._validate_report_reconciliation(**{**base_kwargs, "diagnostic_counts": bad_outcome})

    # 4. Diagnostic vs classification matchup total mismatch.
    bad_diag_total = dc_replace(report.coverage.diagnostic_counts, total_unique_matchups=0)
    with pytest.raises(CorruptLedgerError, match="Report matchup reconciliation"):
        pe_mod._validate_report_reconciliation(**{**base_kwargs, "diagnostic_counts": bad_diag_total})


def test_fix2_reproduced_orientation_invariance_tolerated_residual_and_catastrophic_cancellation(tmp_path: Path):
    """FIX 2: Both independently reproduced orientation cases produce bit-for-bit identical scores."""
    ev = EventRef("UFC Fix2 Repro", "2026-12-20", None, "wikipedia:UFC_Fix2_Repro")

    # Reproduction 1: prob_a = 1.0, prob_b = 5e-10 (tolerated residual <= 1e-9), fighter_2 wins.
    l1, c1, p1 = _new_ledger(tmp_path, "fix2_case1.sqlite3")
    rev1 = l1.record_forecast(_make_sub(event=ev, fa_id="fighter_1", fb_id="fighter_2", prob_a=1.0, prob_b=5e-10)).record
    c1.advance(hours=1)
    rev2 = l1.record_forecast(_make_sub(event=ev, fa_id="fighter_2", fb_id="fighter_1", prob_a=5e-10, prob_b=1.0)).record
    assert rev1.matchup_id == rev2.matchup_id
    c1.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    l1.record_outcome(
        OutcomeSubmission(rev1.matchup_id, OutcomeStatus.WIN, "ufcstats:f2_c1", winner_fighter_id="fighter_2", outcome_method="SUB")
    )

    rep_first = evaluate_prospective_ledger(p1, EvaluationConfig(policy=ForecastSelectionPolicy.FIRST_ELIGIBLE))
    rep_latest = evaluate_prospective_ledger(p1, EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE))
    _assert_reconciled(rep_first)
    _assert_reconciled(rep_latest)

    expected_ll_1 = -math.log(5e-10)
    expected_brier_1 = (1.0 - 5e-10) ** 2
    wm_f1 = rep_first.primary_benchmark.winner_metrics
    wm_l1 = rep_latest.primary_benchmark.winner_metrics
    assert wm_f1.log_loss == expected_ll_1
    assert wm_l1.log_loss == expected_ll_1
    assert wm_f1.log_loss == wm_l1.log_loss
    assert wm_f1.brier_score == expected_brier_1
    assert wm_l1.brier_score == expected_brier_1
    assert wm_f1.brier_score == wm_l1.brier_score
    assert wm_f1.brier_skill_score == wm_l1.brier_skill_score
    assert wm_f1.directional_accuracy == wm_l1.directional_accuracy == 0.0
    assert wm_f1.mean_predicted_favorite_confidence == wm_l1.mean_predicted_favorite_confidence == 1.0
    assert rep_first.matchups[0].log_loss_contribution == wm_f1.log_loss
    assert rep_latest.matchups[0].log_loss_contribution == wm_l1.log_loss
    assert rep_first.matchups[0].brier_contribution == wm_f1.brier_score
    assert rep_latest.matchups[0].brier_contribution == wm_l1.brier_score
    # Stored probabilities must NOT be rounded, renormalized, or altered.
    assert rep_first.matchups[0].selected_forecast.prob_a == 1.0
    assert rep_first.matchups[0].selected_forecast.prob_b == 5e-10
    assert rep_latest.matchups[0].selected_forecast.prob_a == 5e-10
    assert rep_latest.matchups[0].selected_forecast.prob_b == 1.0
    assert rep_first.matchups[0].selected_forecast.probability_for("fighter_2") == 5e-10
    assert rep_latest.matchups[0].selected_forecast.probability_for("fighter_2") == 5e-10
    assert rep_first.matchups[0].selected_forecast.probability_for_side("B") == 5e-10
    assert rep_latest.matchups[0].selected_forecast.probability_for_side("A") == 5e-10

    # Reproduction 2: p_high = 1.0 - 1.5e-15, p_low = 1.5e-15 (catastrophic cancellation in 1.0 - p_high).
    p_high = 1.0 - 1.5e-15
    p_low = 1.5e-15
    l2, c2, p2 = _new_ledger(tmp_path, "fix2_case2.sqlite3")
    g1 = l2.record_forecast(_make_sub(event=ev, fa_id="fighter_1", fb_id="fighter_2", prob_a=p_high, prob_b=p_low)).record
    c2.advance(hours=1)
    g2 = l2.record_forecast(_make_sub(event=ev, fa_id="fighter_2", fb_id="fighter_1", prob_a=p_low, prob_b=p_high)).record
    assert g1.matchup_id == g2.matchup_id
    c2.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    l2.record_outcome(
        OutcomeSubmission(g1.matchup_id, OutcomeStatus.WIN, "ufcstats:f2_c2", winner_fighter_id="fighter_2", outcome_method="KO/TKO")
    )

    rep_b1 = evaluate_prospective_ledger(p2, EvaluationConfig(policy=ForecastSelectionPolicy.FIRST_ELIGIBLE))
    rep_b2 = evaluate_prospective_ledger(p2, EvaluationConfig(policy=ForecastSelectionPolicy.LATEST_ELIGIBLE))
    _assert_reconciled(rep_b1)
    _assert_reconciled(rep_b2)

    expected_ll_2 = -math.log(p_low)
    expected_brier_2 = (1.0 - p_low) ** 2
    wm_b1 = rep_b1.primary_benchmark.winner_metrics
    wm_b2 = rep_b2.primary_benchmark.winner_metrics
    assert wm_b1.log_loss == expected_ll_2
    assert wm_b2.log_loss == expected_ll_2
    assert wm_b1.log_loss == wm_b2.log_loss
    assert wm_b1.brier_score == expected_brier_2
    assert wm_b2.brier_score == expected_brier_2
    assert wm_b1.brier_score == wm_b2.brier_score
    assert rep_b1.matchups[0].log_loss_contribution == rep_b2.matchups[0].log_loss_contribution == expected_ll_2
    assert rep_b1.matchups[0].brier_contribution == rep_b2.matchups[0].brier_contribution == expected_brier_2


def test_fix2_bit_exact_orientation_invariance_across_full_probability_spectrum(tmp_path: Path):
    """Ordinary, exact 0/1, tiny nonzero, and tolerated residual pairs are bit-for-bit identical under reversal."""
    # Direct aggregate & per-observation orientation invariance checks.
    pairs_and_winners = [
        # (p_fighter_1, p_fighter_2, fighter_1_won)
        (0.78, 0.22, True),
        (0.78, 0.22, False),
        (0.7312345678912345, 0.2687654321087655, False),
        (1.0, 0.0, True),
        (1.0, 0.0, False),
        (0.0, 1.0, True),
        (0.0, 1.0, False),
        (1.0, 5e-10, False),
        (1.0, 5e-10, True),
        (1.0 - 1.5e-15, 1.5e-15, False),
        (1.0 - 1.5e-15, 1.5e-15, True),
        (1.0, 1e-18, False),       # tiny nonzero below LOG_LOSS_CLIP_EPS -> clipped in log loss, unclipped in Brier
        (1.0 - 1e-12, 1e-12, False),  # tiny nonzero above LOG_LOSS_CLIP_EPS
        (0.6 + 4e-10, 0.4 + 4e-10, False),  # positive tolerated residual (+8e-10 <= 1e-9)
        (0.6 - 4e-10, 0.4 - 4e-10, True),   # negative tolerated residual (-8e-10 <= 1e-9)
        (0.5, 0.5, True),          # exact 50/50 tie
    ]

    forward_obs = [(p1, p2, 1 if f1_won else 0) for p1, p2, f1_won in pairs_and_winners]
    reversed_obs = [(p2, p1, 0 if f1_won else 1) for p1, p2, f1_won in pairs_and_winners]

    wm_fwd = compute_winner_metrics(forward_obs)
    wm_rev = compute_winner_metrics(reversed_obs)
    assert wm_fwd == wm_rev

    cal_fwd = compute_favorite_calibration(forward_obs)
    cal_rev = compute_favorite_calibration(reversed_obs)
    assert cal_fwd == cal_rev

    # Verify tiny nonzero below clip eps: Brier is NEVER clipped, log loss clips at LOG_LOSS_CLIP_EPS.
    wm_tiny_fwd = compute_winner_metrics([(1.0, 1e-18, 0)])
    wm_tiny_rev = compute_winner_metrics([(1e-18, 1.0, 1)])
    assert wm_tiny_fwd == wm_tiny_rev
    assert wm_tiny_fwd.log_loss == -math.log(LOG_LOSS_CLIP_EPS)
    assert wm_tiny_fwd.brier_score == (1.0 - 1e-18) ** 2

    # Verify probabilities outside PROBABILITY_TOLERANCE are still rejected!
    for bad_pair in ((0.6, 0.4 + 2e-9, 1), (0.6, 0.4 - 2e-9, 0), (1.0, 2e-9, 0)):
        with pytest.raises(EvaluationValidationError):
            compute_winner_metrics([bad_pair])

    # End-to-end ledger comparison: full multi-matchup card in forward vs reversed fighter orientations.
    ev = EventRef("UFC Full Reversal", "2026-12-20", None, "wikipedia:UFC_Full_Reversal")
    l_fwd, c_fwd, p_fwd = _new_ledger(tmp_path, "full_rev_fwd.sqlite3")
    l_rev, c_rev, p_rev = _new_ledger(tmp_path, "full_rev_rev.sqlite3")
    for idx, (p1, p2, f1_won) in enumerate(pairs_and_winners, start=1):
        fa = f"fa_{idx:02d}"
        fb = f"fb_{idx:02d}"
        winner_id = fa if f1_won else fb
        r_f = l_fwd.record_forecast(_make_sub(event=ev, fa_id=fa, fb_id=fb, prob_a=p1, prob_b=p2)).record
        r_r = l_rev.record_forecast(_make_sub(event=ev, fa_id=fb, fb_id=fa, prob_a=p2, prob_b=p1)).record
        assert r_f.matchup_id == r_r.matchup_id
        c_fwd.set(datetime(2026, 12, 21, 6, idx, 0, tzinfo=timezone.utc))
        c_rev.set(datetime(2026, 12, 21, 6, idx, 0, tzinfo=timezone.utc))
        l_fwd.record_outcome(OutcomeSubmission(r_f.matchup_id, OutcomeStatus.WIN, f"ufcstats:f{idx}", winner_fighter_id=winner_id, outcome_method="DEC"))
        l_rev.record_outcome(OutcomeSubmission(r_r.matchup_id, OutcomeStatus.WIN, f"ufcstats:f{idx}", winner_fighter_id=winner_id, outcome_method="DEC"))
        c_fwd.set(datetime(2026, 12, 16, 12, idx, 0, tzinfo=timezone.utc))
        c_rev.set(datetime(2026, 12, 16, 12, idx, 0, tzinfo=timezone.utc))

    rep_fwd = evaluate_prospective_ledger(p_fwd)
    rep_rev = evaluate_prospective_ledger(p_rev)
    _assert_reconciled(rep_fwd)
    _assert_reconciled(rep_rev)

    assert rep_fwd.primary_benchmark.winner_metrics == rep_rev.primary_benchmark.winner_metrics
    assert rep_fwd.primary_benchmark.calibration == rep_rev.primary_benchmark.calibration
    for mf, mr in zip(rep_fwd.matchups, rep_rev.matchups):
        assert mf.matchup_id == mr.matchup_id
        assert mf.brier_contribution == mr.brier_contribution
        assert mf.log_loss_contribution == mr.log_loss_contribution
        assert mf.favorite_probability == mr.favorite_probability
        assert mf.is_directional_tie == mr.is_directional_tie
        assert mf.is_directional_correct == mr.is_directional_correct


def test_fix3_malformed_schema_meta_raises_typed_schema_version_error_without_mutation(tmp_path: Path):
    """FIX 3: Non-numeric, fractional, missing, or malformed schema_meta raises SchemaVersionError (never ValueError/truncation)."""
    from src.forecast_ledger import LedgerError

    def _make_v2_delete_mode(name: str) -> Path:
        _, _, p = _new_ledger(tmp_path, name)
        c = sqlite3.connect(p)
        c.execute("PRAGMA journal_mode = DELETE")
        c.commit()
        c.close()
        return p

    # 1. Independently reproduced case: schema_version = 'bad' (TEXT).
    p_bad = _make_v2_delete_mode("schema_bad_text.sqlite3")
    c = sqlite3.connect(p_bad)
    c.execute("UPDATE schema_meta SET schema_version = 'bad' WHERE id = 1")
    c.commit()
    c.close()
    before_bad = p_bad.read_bytes()
    with pytest.raises(SchemaVersionError, match="schema_version|malformed|integer") as exc_bad:
        evaluate_prospective_ledger(p_bad)
    assert isinstance(exc_bad.value, LedgerError)
    assert not isinstance(exc_bad.value, UnsupportedSchemaVersionError)
    assert p_bad.read_bytes() == before_bad

    # 2. Fractional schema version: 2.5 (REAL) must NOT silently truncate to 2!
    p_frac = _make_v2_delete_mode("schema_frac_real.sqlite3")
    c = sqlite3.connect(p_frac)
    c.execute("UPDATE schema_meta SET schema_version = 2.5 WHERE id = 1")
    c.commit()
    c.close()
    before_frac = p_frac.read_bytes()
    with pytest.raises(SchemaVersionError, match="schema_version|malformed|integer"):
        evaluate_prospective_ledger(p_frac)
    assert p_frac.read_bytes() == before_frac

    # 3. Fractional string schema version ('2.5') and numeric string ('2') in TEXT column, and REAL 2.0 in REAL column.
    for case_name, col_type, val in (
        ("schema_frac_str.sqlite3", "TEXT", "2.5"),
        ("schema_int_str.sqlite3", "TEXT", "2"),
        ("schema_real_2_0.sqlite3", "REAL", 2.0),
        ("schema_null.sqlite3", "INTEGER", None),
        ("schema_blob.sqlite3", "BLOB", b"2"),
    ):
        p_case = tmp_path / case_name
        c = sqlite3.connect(p_case)
        c.execute(f"CREATE TABLE schema_meta (id INTEGER PRIMARY KEY, schema_version {col_type})")
        c.execute("INSERT INTO schema_meta (id, schema_version) VALUES (1, ?)", (val,))
        c.commit()
        c.close()
        before = p_case.read_bytes()
        with pytest.raises(SchemaVersionError, match="schema_version|malformed|integer"):
            evaluate_prospective_ledger(p_case)
        assert p_case.read_bytes() == before

    # 4. Missing metadata rows (0 rows) and duplicate metadata rows (2 rows).
    p_zero = _make_v2_delete_mode("schema_zero_rows.sqlite3")
    c = sqlite3.connect(p_zero)
    c.execute("DELETE FROM schema_meta")
    c.commit()
    c.close()
    before_zero = p_zero.read_bytes()
    with pytest.raises(SchemaVersionError, match="row count"):
        evaluate_prospective_ledger(p_zero)
    assert p_zero.read_bytes() == before_zero

    p_two = tmp_path / "schema_two_rows.sqlite3"
    c = sqlite3.connect(p_two)
    c.execute("CREATE TABLE schema_meta (id INTEGER PRIMARY KEY, schema_version INTEGER)")
    c.execute("INSERT INTO schema_meta VALUES (1, 2), (2, 2)")
    c.commit()
    c.close()
    with pytest.raises(SchemaVersionError, match="row count"):
        evaluate_prospective_ledger(p_two)

    # 5. Malformed schema_meta table missing schema_version column.
    p_nocol = tmp_path / "schema_no_col.sqlite3"
    c = sqlite3.connect(p_nocol)
    c.execute("CREATE TABLE schema_meta (id INTEGER PRIMARY KEY)")
    c.execute("INSERT INTO schema_meta VALUES (1)")
    c.commit()
    c.close()
    before_nocol = p_nocol.read_bytes()
    with pytest.raises(SchemaVersionError, match="schema_version"):
        evaluate_prospective_ledger(p_nocol)
    assert p_nocol.read_bytes() == before_nocol

    # 6. Unsupported newer schema via schema_meta (with user_version=0) still raises UnsupportedSchemaVersionError.
    p_v3_meta = _make_v2_delete_mode("schema_v3_meta.sqlite3")
    c = sqlite3.connect(p_v3_meta)
    c.execute("PRAGMA user_version = 0")
    c.execute("UPDATE schema_meta SET schema_version = 3 WHERE id = 1")
    c.commit()
    c.close()
    before_v3 = p_v3_meta.read_bytes()
    with pytest.raises(UnsupportedSchemaVersionError):
        evaluate_prospective_ledger(p_v3_meta)
    assert p_v3_meta.read_bytes() == before_v3

    # 7. Existing valid schema v2 continues to succeed.
    p_valid = _make_v2_delete_mode("schema_valid_v2.sqlite3")
    rep_valid = evaluate_prospective_ledger(p_valid)
    assert rep_valid.schema_version == SCHEMA_VERSION
    _assert_reconciled(rep_valid)


def test_fix3_nearby_malformed_row_integer_fields_excluded_without_unhandled_value_error(tmp_path: Path):
    """Nearby row integer/boolean parsing rejects malformed values cleanly as EXCLUDED_INVALID_RECORD."""
    # Construct a synthetic v2 ledger whose forecasts/outcomes contain non-integral values
    # in scheduled_rounds, is_title, or end_round (simulating bypassed CHECK constraints).
    ledger, clock, db_path = _new_ledger(tmp_path, "nearby_parse.sqlite3")
    ev = EventRef("UFC Nearby Parse", "2026-12-20", None, "wikipedia:UFC_Nearby_Parse")
    r_ok = ledger.record_forecast(_make_sub(event=ev, fa_id="f_1", fb_id="f_2", prob_a=0.7)).record
    r_bad_fc = ledger.record_forecast(_make_sub(event=ev, fa_id="f_3", fb_id="f_4", prob_a=0.7)).record
    r_bad_oc = ledger.record_forecast(_make_sub(event=ev, fa_id="f_5", fb_id="f_6", prob_a=0.7)).record
    clock.set(datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc))
    for rec in (r_ok, r_bad_fc, r_bad_oc):
        ledger.record_outcome(
            OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "ufcstats:np", winner_fighter_id=rec.fighter_a_id, outcome_method="KO/TKO", end_round=1)
        )

    # Rebuild tables without CHECK constraints (keeping all FKs and triggers intact) to inject non-integer strings/floats.
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    trigs = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
    for tname, _ in trigs:
        conn.execute(f"DROP TRIGGER {tname}")

    conn.execute("ALTER TABLE forecasts RENAME TO forecasts_old")
    fc_cols = [row[1] for row in conn.execute("PRAGMA table_info(forecasts_old)").fetchall()]
    fc_col_defs = []
    for col in fc_cols:
        if col == "forecast_id":
            fc_col_defs.append("forecast_id TEXT PRIMARY KEY")
        elif col == "event_id":
            fc_col_defs.append("event_id TEXT REFERENCES events(event_id)")
        elif col == "matchup_id":
            fc_col_defs.append("matchup_id TEXT REFERENCES matchups(matchup_id)")
        elif col == "supersedes_forecast_id":
            fc_col_defs.append("supersedes_forecast_id TEXT REFERENCES forecasts(forecast_id)")
        else:
            fc_col_defs.append(col)
    conn.execute(f"CREATE TABLE forecasts ({', '.join(fc_col_defs)})")
    conn.execute("INSERT INTO forecasts SELECT * FROM forecasts_old")
    conn.execute("DROP TABLE forecasts_old")

    conn.execute("ALTER TABLE outcomes RENAME TO outcomes_old")
    oc_cols = [row[1] for row in conn.execute("PRAGMA table_info(outcomes_old)").fetchall()]
    oc_col_defs = []
    for col in oc_cols:
        if col == "outcome_id":
            oc_col_defs.append("outcome_id TEXT PRIMARY KEY")
        elif col == "matchup_id":
            oc_col_defs.append("matchup_id TEXT REFERENCES matchups(matchup_id)")
        elif col == "replacement_matchup_id":
            oc_col_defs.append("replacement_matchup_id TEXT REFERENCES matchups(matchup_id)")
        elif col == "supersedes_outcome_id":
            oc_col_defs.append("supersedes_outcome_id TEXT REFERENCES outcomes(outcome_id)")
        else:
            oc_col_defs.append(col)
    conn.execute(f"CREATE TABLE outcomes ({', '.join(oc_col_defs)})")
    conn.execute("INSERT INTO outcomes SELECT * FROM outcomes_old")
    conn.execute("DROP TABLE outcomes_old")

    conn.execute("UPDATE forecasts SET scheduled_rounds = 'bad', is_title = 'nope' WHERE forecast_id = ?", (r_bad_fc.forecast_id,))
    conn.execute("UPDATE outcomes SET end_round = 'bad_round' WHERE matchup_id = ?", (r_bad_oc.matchup_id,))
    for _, tsql in trigs:
        conn.execute(tsql)
    conn.commit()
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()

    report = evaluate_prospective_ledger(db_path)
    _assert_reconciled(report)
    by_mu = {m.matchup_id: m for m in report.matchups}
    assert by_mu[r_ok.matchup_id].classification is EvaluationClassification.EVALUATED
    assert by_mu[r_bad_fc.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
    assert by_mu[r_bad_oc.matchup_id].classification is EvaluationClassification.EXCLUDED_INVALID_RECORD
