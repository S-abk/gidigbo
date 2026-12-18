"""M5B.2: Offline Streamlit AppTest integration tests for Forecast Performance dashboard.

Exercises real Streamlit controls in app.py against synthetic temporary SQLite databases
exclusively. Explicitly isolates ledger environment variables and default ledger paths,
blocks outbound network requests, and never accesses data/local/, production backups,
or committed model retraining.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import http.client
from pathlib import Path
import sqlite3
import urllib.request

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

import src.forecast_ledger as forecast_ledger_mod  # noqa: E402
from src.forecast_ledger import (  # noqa: E402
    ArtifactDigest,
    BoutContext,
    EventRef,
    FighterEntry,
    ForecastLedger,
    ForecastSubmission,
    MatchupCohort,
    ModelProvenance,
    OutcomeStatus,
    OutcomeSubmission,
)
from src.identity import ResolutionStatus  # noqa: E402
import src.local_ledger as local_ledger_mod  # noqa: E402
from src.local_ledger import LOCAL_LEDGER_ENABLE_ENV, LOCAL_LEDGER_PATH_ENV  # noqa: E402
import src.prospective_evaluation as prospective_eval_mod  # noqa: E402
import src.prospective_evaluation_ui as prospective_ui_mod  # noqa: E402
from src.prospective_evaluation import ForecastSelectionPolicy  # noqa: E402
from src.prospective_evaluation_view import ALL_OPTION, COHORT_MODE_COMBINED, UNAVAILABLE_DISPLAY  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 240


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
    data_commit_char: str = "c",
    include_method: bool = True,
) -> ModelProvenance:
    return ModelProvenance(
        model_artifact_fingerprint=fp_char * 64,
        artifacts=(
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest(
                "method_model.joblib",
                include_method,
                4161 if include_method else None,
                "2" * 64 if include_method else None,
            ),
            ArtifactDigest(
                "round_split.json",
                include_method,
                224 if include_method else None,
                "3" * 64 if include_method else None,
            ),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),
        model_type="logistic_regression",
        model_version=version,
        data_source_commit=data_commit_char * 40,
        latest_historical_fight_date="2026-12-10",
        predictor_as_of_date="2026-12-11",
        model_trained_at_utc="2026-12-12T06:00:00+00:00",
        app_git_revision="e" * 40,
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


def _perf_tab(at: AppTest):
    return next(t for t in at.tabs if t.label == "Forecast Performance")


def _all_text(at: AppTest) -> str:
    tab = _perf_tab(at)
    parts = [
        *(e.value for e in tab.error),
        *(w.value for w in tab.warning),
        *(i.value for i in tab.info),
        *(s.value for s in tab.success),
        *(m.value for m in tab.markdown),
        *(c.value for c in tab.caption),
    ]
    return "\n".join(str(p) for p in parts)


def _intervals(at):
    tables = [df.value for df in at.dataframe if "95% event bootstrap CI" in df.value.columns]
    assert len(tables) == 1
    return tables[0]


def _metric_map(at: AppTest) -> dict[str, str]:
    tab = _perf_tab(at)
    return {m.label: str(m.value) for m in tab.metric}


def _open_perf_tab(at: AppTest) -> AppTest:
    at.session_state["main_tabs"] = "Forecast Performance"
    at.run()
    assert not at.exception, at.exception
    return at


def _select(at: AppTest, key: str, value) -> AppTest:
    at.selectbox(key=key).select(value)
    return _open_perf_tab(at)


def _click_key(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click()
    return _open_perf_tab(at)


@pytest.fixture
def launch_perf_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Launch AppTest with strictly isolated ledger env vars, sentinel default path, and blocked network."""
    sentinel_default = tmp_path / "isolated_default_sentinel" / "forecasts.sqlite3"
    monkeypatch.setattr(local_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_default)
    monkeypatch.setattr(forecast_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_default)

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Forecast Performance tests must never make outbound network requests")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", _forbid_network)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", _forbid_network)

    def _launch(
        *,
        enable_ledger: str | None = "1",
        db_path: Path | str | None = None,
        clock: SteppableClock | None = None,
        open_tab: bool = True,
    ) -> AppTest:
        if enable_ledger is None:
            monkeypatch.delenv(LOCAL_LEDGER_ENABLE_ENV, raising=False)
        else:
            monkeypatch.setenv(LOCAL_LEDGER_ENABLE_ENV, enable_ledger)
        if db_path is None:
            monkeypatch.delenv(LOCAL_LEDGER_PATH_ENV, raising=False)
        else:
            monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(db_path))

        clk = clock or SteppableClock(datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc))
        monkeypatch.setattr(local_ledger_mod, "current_utc_clock", clk)
        monkeypatch.setattr(prospective_ui_mod, "current_utc_clock", clk)

        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        if open_tab and enable_ledger in ("1", "true", "yes", "on"):
            _open_perf_tab(at)
        return at

    yield _launch
    assert not sentinel_default.exists()
    assert not sentinel_default.parent.exists()


# ------------------------------------------------------------------ 1. Disabled feature: unchanged 5 tabs, zero DB access
@pytest.mark.parametrize("flag_val", [None, "0", "false"])
def test_ui_forecast_performance_disabled_preserves_five_tabs_and_zero_db_access(
    launch_perf_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_val: str | None
):
    db_path = tmp_path / "never_opened.sqlite3"

    def _forbid_sqlite(*args, **kwargs):
        raise AssertionError("sqlite3.connect must never be called when local ledger is disabled")

    monkeypatch.setattr(sqlite3, "connect", _forbid_sqlite)
    at = launch_perf_app(enable_ledger=flag_val, db_path=db_path, open_tab=False)

    assert [t.label for t in at.tabs] == [
        "Predict",
        "Upcoming Card",
        "Fighter Comparison",
        "Model Performance",
        "Model Insights",
    ]
    assert "forecast_perf_state" not in at.session_state
    assert not db_path.exists()


# ------------------------------------------------------------------ 2. Enabled tab + lazy rendering (zero eval while closed)
def test_ui_forecast_performance_enabled_tab_and_lazy_rendering(
    launch_perf_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "lazy_check.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    calls = {"count": 0}
    real_eval = prospective_eval_mod.evaluate_prospective_ledger

    def _counting_eval(*args, **kwargs):
        calls["count"] += 1
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", _counting_eval)

    # Launch on default Predict tab -> Forecast Performance is CLOSED -> zero evaluation calls!
    at = launch_perf_app(enable_ledger="1", db_path=db_path, clock=clock, open_tab=False)
    assert [t.label for t in at.tabs] == [
        "Predict",
        "Upcoming Card",
        "Forecast History",
        "Outcome Settlement",
        "Forecast Performance",
        "Fighter Comparison",
        "Model Performance",
        "Model Insights",
    ]
    assert calls["count"] == 0
    assert "forecast_perf_state" not in at.session_state

    # Switching to historical Model Performance still does NOT evaluate the ledger!
    at.session_state["main_tabs"] = "Model Performance"
    at.run()
    assert not at.exception, at.exception
    assert calls["count"] == 0

    # Opening Forecast Performance evaluates the ledger exactly once!
    _open_perf_tab(at)
    assert calls["count"] == 1
    assert at.session_state["forecast_perf_state"]["is_ready"] is True
    assert at.session_state["forecast_perf_state"]["empty_state_kind"] == "empty_ledger"
    assert _intervals(at)["Estimate"].tolist() == ["—"] * 4


# ------------------------------------------------------------------ 3. Error states, read-only integrity, no sensitive paths
def test_ui_forecast_performance_error_states_and_readonly_integrity(
    launch_perf_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))

    # A. Invalid config (:memory:)
    at = launch_perf_app(enable_ledger="1", db_path=":memory:", clock=clock)
    assert at.session_state["forecast_perf_state"]["state"] == "config_error"
    assert at.session_state["forecast_perf_state"]["has_report"] is False
    assert any(":memory:" in e.value for e in _perf_tab(at).error)

    # B. Missing ledger: never creates file or parent directory, never exposes sensitive parent dir
    missing_dir = tmp_path / "secret_missing_parent"
    missing_path = missing_dir / "forecasts.sqlite3"
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(missing_path))
    _open_perf_tab(at)
    assert not missing_path.exists()
    assert not missing_dir.exists()
    assert at.session_state["forecast_perf_state"]["state"] == "uninitialized"
    assert "secret_missing_parent" not in _all_text(at)
    assert "Statistical uncertainty" not in _all_text(at)

    # C. Schema v1 database: never migrates
    v1_path = tmp_path / "v1_perf.sqlite3"
    ForecastLedger(v1_path, clock=clock).initialize()
    conn = sqlite3.connect(v1_path)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(v1_path))
    _open_perf_tab(at)
    assert at.session_state["forecast_perf_state"]["state"] == "needs_migration"
    assert ForecastLedger(v1_path, clock=clock).inspect_status().can_migrate is True

    # D. Unsupported schema v3 database: fails closed without modifying
    v3_path = tmp_path / "v3_perf.sqlite3"
    ForecastLedger(v3_path, clock=clock).initialize()
    conn = sqlite3.connect(v3_path)
    try:
        conn.execute("UPDATE schema_meta SET schema_version = 3 WHERE id = 1")
        conn.execute("PRAGMA user_version = 3")
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(v3_path))
    _open_perf_tab(at)
    assert at.session_state["forecast_perf_state"]["state"] == "unsupported_schema"

    # E. Corrupt non-SQLite file: bytes completely untouched, parent dir not leaked
    corrupt_path = tmp_path / "secret_corrupt_parent" / "corrupt.sqlite3"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_bytes(b"definitely not sqlite bytes")
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(corrupt_path))
    _open_perf_tab(at)
    assert at.session_state["forecast_perf_state"]["state"] == "corrupt_ledger"
    assert corrupt_path.read_bytes() == b"definitely not sqlite bytes"
    assert "secret_corrupt_parent" not in _all_text(at)

    # F. Foreign-key integrity violation: fails closed cleanly
    fk_path = tmp_path / "fk_broken.sqlite3"
    ForecastLedger(fk_path, clock=clock).initialize()
    conn = sqlite3.connect(fk_path)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            "INSERT INTO matchups (matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc) "
            "VALUES ('mu_orphan', 'ev_missing', 'fa', 'fb', '2026-12-16T00:00:00+00:00')"
        )
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(fk_path))
    _open_perf_tab(at)
    assert at.session_state["forecast_perf_state"]["state"] == "foreign_key_error"

    # G. Database lock / busy operational error: actionable warning
    ok_path = tmp_path / "locked_sim.sqlite3"
    ForecastLedger(ok_path, clock=clock).initialize()

    def _raise_locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", _raise_locked)
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(ok_path))
    _open_perf_tab(at)
    assert at.session_state["forecast_perf_state"]["state"] == "database_locked"
    assert any("locked" in w.value.lower() for w in _perf_tab(at).warning)


# ------------------------------------------------------------------ 4. Thirteen pending matchups, 0 outcomes
def test_ui_forecast_performance_thirteen_pending_matchups(launch_perf_app, tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "thirteen_pending_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC Thirteen Pending", "2026-12-20", event_source_ref="wikipedia:UFC_Thirteen_Pending")
    for idx in range(13):
        ledger.record_forecast(
            _sub(
                event=ev,
                fa_id=f"fa_{idx:02d}",
                fa_name=f"Alpha Fighter {idx:02d}",
                fb_id=f"fb_{idx:02d}",
                fb_name=f"Beta Fighter {idx:02d}",
                prob_a=0.55 + (idx % 4) * 0.07,
            )
        )
        clock.advance(minutes=1)

    at = launch_perf_app(enable_ledger="1", db_path=db_path, clock=clock)
    state = at.session_state["forecast_perf_state"]
    metrics = _metric_map(at)

    assert state["is_ready"] is True
    assert state["empty_state_kind"] == "awaiting_outcomes"
    assert state["evaluated_count"] == 0
    assert state["qualifying_in_scope"] == 13
    assert state["has_calibration_figure"] is False
    assert metrics["Unique matchups"] == "13"
    assert metrics["Forecast revisions"] == "13"
    assert metrics["Pending outcomes"] == "13"
    assert metrics["Completed competitive"] == "0"
    assert metrics["Cancelled / Replaced"] == "0"
    assert metrics["Directional accuracy"] == UNAVAILABLE_DISPLAY
    assert metrics["Brier score"] == UNAVAILABLE_DISPLAY
    assert metrics["Log loss"] == UNAVAILABLE_DISPLAY
    assert metrics["Brier skill score"] == UNAVAILABLE_DISPLAY
    assert any("awaiting settled competitive outcomes" in i.value.lower() for i in _perf_tab(at).info)

    # Audit table paginates 13 matchups cleanly (10 on page 1, 3 on page 2)
    assert state["audit_total_matching"] == 13
    assert state["audit_total_pages"] == 2
    assert len(state["visible_audit_matchup_ids"]) == 10
    _select(at, "perf_audit_page", 2)
    assert len(at.session_state["forecast_perf_state"]["visible_audit_matchup_ids"]) == 3


# ------------------------------------------------------------------ 5. Populated controls, policies, cohorts, filters, audit & genuine zero
def test_ui_forecast_performance_populated_controls_filters_audit_and_zero_metrics(
    launch_perf_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "populated_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    prov_v1 = _prov(fp_char="a", version="1.0", data_commit_char="1")
    prov_v1_rev1_only = _prov(fp_char="d", version="1.1", data_commit_char="1")
    prov_v2 = _prov(fp_char="b", version="2.0", data_commit_char="2")
    prov_nometh = _prov(fp_char="c", version="1.0", include_method=False)

    ev1 = EventRef("UFC Populated 1", "2026-12-20", event_source_ref="wikipedia:UFC_Pop_1")
    ev2 = EventRef("UFC Perfect Zero 2", "2026-12-22", event_source_ref="wikipedia:UFC_Pop_2")

    # Event 1, KWH: rev 1 (canonical, v1.1 unique fp, favors Alpha 0.72), rev 2 (reversed, v2, favors Beta 0.64)
    fr1 = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_01",
            fa_name="Alpha Prime",
            fb_id="f_02",
            fb_name="Beta Prime",
            prob_a=0.72,
            prov=prov_v1_rev1_only,
            method_overall={"KO/TKO": 0.60, "SUB": 0.20, "DEC": 0.20},
        )
    )
    clock.advance(minutes=10)
    ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="f_02",
            fa_name="Beta Prime",
            fb_id="f_01",
            fb_name="Alpha Prime",
            prob_a=0.64,
            prov=prov_v2,
            method_overall={"KO/TKO": 0.20, "SUB": 0.20, "DEC": 0.60},
        )
    )
    # Event 1, KWH: exact 50/50 tie + DQ method exclusion
    fr_tie = ledger.record_forecast(
        _sub(event=ev1, fa_id="f_03", fa_name="Tie One", fb_id="f_04", fb_name="Tie Two", prob_a=0.50, prov=prov_v2)
    )
    # Event 1, KWH: missing method forecast
    fr_nm = ledger.record_forecast(
        _sub(event=ev1, fa_id="f_05", fa_name="NoMeth A", fb_id="f_06", fb_name="NoMeth B", prob_a=0.68, include_method=False, prov=prov_nometh)
    )
    # Event 1, unknown_external cohort
    fr_unk = ledger.record_forecast(
        _sub(
            event=ev1,
            fa_id="new_prospect",
            fa_name="New Prospect",
            fb_id="f_07",
            fb_name="Veteran Seven",
            fa_prior=0,
            fa_status=ResolutionStatus.UNKNOWN,
            prob_a=0.35,
            prov=prov_v1,
        )
    )
    # Event 2, KWH: genuine 0.0000 Brier and 0.0000 log loss!
    fr_zero = ledger.record_forecast(
        _sub(
            event=ev2,
            fa_id="f_10",
            fa_name="Perfect A",
            fb_id="f_11",
            fb_name="Perfect B",
            prob_a=1.0,
            prov=prov_v2,
            method_overall={"KO/TKO": 1.0, "SUB": 0.0, "DEC": 0.0},
        )
    )
    # Event 1, late excluded forecast ONLY (no qualifying forecast!)
    clock.current = datetime(2026, 12, 20, 14, 0, 0, tzinfo=timezone.utc)
    fr_late = ledger.record_forecast(
        _sub(event=ev1, fa_id="f_12", fa_name="Late Alpha", fb_id="f_13", fb_name="Late Beta", prob_a=0.60, prov=prov_v1)
    )

    # Settle outcomes (with correction on fr1!)
    clock.current = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
    ledger.record_outcome(OutcomeSubmission(fr1.record.matchup_id, OutcomeStatus.WIN, winner_fighter_id="f_02", outcome_method="DEC", end_round=3, source_ref="ufcstats:init"))
    clock.advance(minutes=30)
    ledger.record_outcome(
        OutcomeSubmission(
            fr1.record.matchup_id,
            OutcomeStatus.WIN,
            winner_fighter_id="f_01",
            outcome_method="KO/TKO",
            end_round=2,
            source_ref="ufcstats:corr",
            correction_reason="Official review overturned initial clerical entry",
        )
    )
    ledger.record_outcome(OutcomeSubmission(fr_tie.record.matchup_id, OutcomeStatus.WIN, winner_fighter_id="f_03", outcome_method="DQ", end_round=1, source_ref="ufcstats:dq"))
    ledger.record_outcome(OutcomeSubmission(fr_nm.record.matchup_id, OutcomeStatus.WIN, winner_fighter_id="f_05", outcome_method="SUB", end_round=1, source_ref="ufcstats:sub"))
    ledger.record_outcome(OutcomeSubmission(fr_unk.record.matchup_id, OutcomeStatus.WIN, winner_fighter_id="f_07", outcome_method="DEC", end_round=3, source_ref="ufcstats:unk"))
    ledger.record_outcome(OutcomeSubmission(fr_zero.record.matchup_id, OutcomeStatus.WIN, winner_fighter_id="f_10", outcome_method="KO/TKO", end_round=1, source_ref="ufcstats:zero"))

    # Checkpoint WAL and capture exact DB bytes to prove strictly read-only dashboard access.
    conn_chk = sqlite3.connect(db_path)
    try:
        conn_chk.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn_chk.close()
    db_bytes_before = db_path.read_bytes()

    # Verify single-snapshot evaluation (no per-event/per-chart DB re-evaluations!)
    reports = []
    results = []
    real_uncertainty = prospective_ui_mod.evaluate_uncertainty

    def _counting_eval(*args, **kwargs):
        report = prospective_eval_mod.evaluate_prospective_ledger(*args, **kwargs)
        reports.append(report)
        return report

    def _uncertainty(report, *, cohort, combined):
        assert reports[-1] is report
        assert combined == report.config.include_combined_summary
        assert cohort is (None if combined else report.primary_cohort)
        result = real_uncertainty(report, cohort=cohort, combined=combined)
        results.append(result)
        return result

    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", _counting_eval)
    monkeypatch.setattr(prospective_ui_mod, "evaluate_uncertainty", _uncertainty)

    at = launch_perf_app(enable_ledger="1", db_path=db_path, clock=clock)
    assert len(reports) == len(results) == 1
    assert _intervals(at)["Observations"].tolist() == [3, 4, 4, 4]
    assert "Intervals cover multiple model releases" in _all_text(at)
    st0 = at.session_state["forecast_perf_state"]
    assert st0["policy"] == ForecastSelectionPolicy.FIRST_ELIGIBLE.value
    assert st0["cohort_mode"] == MatchupCohort.KNOWN_WITH_HISTORY.value
    assert st0["evaluated_count"] == 4
    assert st0["accuracy_denominator"] == 3
    assert st0["directional_tie_count"] == 1
    assert st0["directional_accuracy"] == pytest.approx(1.0)
    assert st0["method_evaluated_count"] == 2
    assert st0["has_calibration_figure"] is True
    assert st0["evaluated_has_mixed_models"] is True
    assert any("mixed-model" in w.value.lower() for w in _perf_tab(at).warning)

    # Switch policy to LATEST_ELIGIBLE: fr1 now picks reversed rev 2 (Beta Prime favored -> Alpha won -> 2/3 directional)
    _select(at, "perf_policy", ForecastSelectionPolicy.LATEST_ELIGIBLE.value)
    assert len(reports) == len(results) == 2
    assert _intervals(at)["Estimate"][0] == "66.7%"
    assert at.session_state["forecast_perf_state"]["directional_accuracy"] == pytest.approx(2.0 / 3.0)
    _select(at, "perf_audit_matchup", fr1.record.matchup_id)
    assert "reversed corner orientation" in _all_text(at).lower()
    assert "official review overturned initial clerical entry" in _all_text(at).lower()

    # Switch cohort to combined_all_cohorts: includes fr_unk (5 evaluated) + prominent combined warning!
    _select(at, "perf_cohort", COHORT_MODE_COMBINED)
    assert at.session_state["forecast_perf_state"]["evaluated_count"] == 5
    assert any("combined cohorts active" in w.value.lower() for w in _perf_tab(at).warning)

    assert "Intervals pool all cohorts" in _all_text(at)
    assert _intervals(at)["Observations"].tolist() == [4, 5, 5, 5]
    _select(at, "perf_cohort", MatchupCohort.UNKNOWN_EXTERNAL.value)
    assert _intervals(at)["Observations"].tolist() == [1] * 4

    # Switch cohort to known_zero_history (empty cohort -> unavailable metrics, distinct from 0.0!)
    _select(at, "perf_cohort", MatchupCohort.KNOWN_ZERO_HISTORY.value)
    assert at.session_state["forecast_perf_state"]["empty_state_kind"] == "cohort_empty"
    assert _metric_map(at)["Brier score"] == UNAVAILABLE_DISPLAY

    assert _intervals(at)["Estimate"].tolist() == ["—"] * 4

    # Switch back to known_with_history, select Event 1 matchup in audit, then filter to Event 2:
    # Verifies: (1) no stale Event 1 detail panel, (2) genuine zero Brier/log loss = "0.0000", (3) single-model no mixed warning!
    _select(at, "perf_cohort", MatchupCohort.KNOWN_WITH_HISTORY.value)
    _select(at, "perf_audit_matchup", fr1.record.matchup_id)
    assert at.session_state["forecast_perf_state"]["selected_audit_matchup_id"] == fr1.record.matchup_id

    _select(at, "perf_event", fr_zero.record.event_id)
    st_ev2 = at.session_state["forecast_perf_state"]
    assert st_ev2["evaluated_count"] == 1
    assert st_ev2["brier_score"] == 0.0
    assert st_ev2["log_loss"] == 0.0
    assert st_ev2["evaluated_has_mixed_models"] is False
    assert _metric_map(at)["Brier score"] == "0.0000"
    assert _metric_map(at)["Log loss"] == "0.0000"
    assert _intervals(at)["Estimate"].tolist() == ["100.0%", "0.0000", "0.0000", "+1.000"]
    # Stale Event 1 matchup MUST be replaced by Event 2 matchup!
    assert st_ev2["selected_audit_matchup_id"] == fr_zero.record.matchup_id
    assert fr1.record.matchup_id not in st_ev2["visible_audit_matchup_ids"]

    # Reset event filter, filter by model fingerprint prov_v2 -> no mixed-model warning
    _select(at, "perf_event", ALL_OPTION)
    _select(at, "perf_model_fp", prov_v2.model_artifact_fingerprint)
    assert at.session_state["forecast_perf_state"]["evaluated_has_mixed_models"] is False

    assert _intervals(at)["Observations"].tolist() == [2, 3, 3, 3]
    _select(at, "perf_model_version", "1.0")
    assert _intervals(at)["Observations"].tolist() == [0] * 4

    # Inspect excluded matchup without selected forecast via audit status filter
    _click_key(at, "perf_reset_filters_btn")
    reset = _intervals(at)
    assert reset["Observations"].tolist() == [3, 4, 4, 4]
    _select(at, "perf_audit_status", "excluded")
    assert fr_late.record.matchup_id in at.session_state["forecast_perf_state"]["visible_audit_matchup_ids"]
    _select(at, "perf_audit_matchup", fr_late.record.matchup_id)
    assert "no qualifying forecast" in _all_text(at).lower()

    assert reset.equals(_intervals(at))

    # Real stale-option reset: select prov_v1_rev1_only under FIRST_ELIGIBLE (filters are already at defaults),
    # then switch to LATEST_ELIGIBLE (where that fingerprint no longer exists in selected forecasts) -> resets cleanly!
    _select(at, "perf_model_fp", prov_v1_rev1_only.model_artifact_fingerprint)
    assert at.session_state["forecast_perf_state"]["evaluated_count"] == 1
    _select(at, "perf_policy", ForecastSelectionPolicy.LATEST_ELIGIBLE.value)
    assert at.session_state["forecast_perf_state"]["model_fingerprint_filter"] == ALL_OPTION
    assert len(at.session_state["forecast_perf_state"]["reset_notices"]) == 1
    assert at.session_state["forecast_perf_state"]["evaluated_count"] == 4

    assert len(reports) == len(results) + 1  # stale fingerprint required a second ledger report
    assert _intervals(at)["Estimate"][0] == "66.7%"

    # Strict read-only verification: DB file bytes completely untouched across all interactions
    assert db_path.read_bytes() == db_bytes_before


# ------------------------------------------------------------------ 6. WAL freshness, failed refresh, config switch & disable cleanup
def test_ui_forecast_performance_wal_freshness_failed_refresh_and_config_cleanup(
    launch_perf_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc))
    db1 = tmp_path / "wal_live_1.sqlite3"
    db2 = tmp_path / "wal_live_2.sqlite3"

    led1 = ForecastLedger(db1, clock=clock)
    led1.initialize()
    ev1 = EventRef("UFC WAL Event", "2026-12-20", event_source_ref="wikipedia:UFC_WAL_1")
    fr1 = led1.record_forecast(_sub(event=ev1, fa_id="fw_1", fa_name="Wal Alpha", fb_id="fw_2", fb_name="Wal Beta", prob_a=0.70))

    led2 = ForecastLedger(db2, clock=clock)
    led2.initialize()
    ev2 = EventRef("UFC Other Ledger", "2026-12-21", event_source_ref="wikipedia:UFC_WAL_2")
    led2.record_forecast(_sub(event=ev2, fa_id="fo_1", fa_name="Other One", fb_id="fo_2", fb_name="Other Two", prob_a=0.60))

    at = launch_perf_app(enable_ledger="1", db_path=db1, clock=clock)
    ts_before = at.session_state["forecast_perf_state"]["generated_at_utc"]
    assert at.session_state["forecast_perf_state"]["evaluated_count"] == 0
    assert at.session_state["forecast_perf_state"]["empty_state_kind"] == "awaiting_outcomes"

    # Perform an independent WAL write (without checkpointing!) by holding a separate reader open
    # so SQLite keeps the new outcome strictly inside the -wal file!
    wal_holder = sqlite3.connect(db1)
    try:
        wal_holder.execute("BEGIN")
        wal_holder.execute("SELECT COUNT(*) FROM matchups").fetchone()

        clock.current = datetime(2026, 12, 21, 14, 0, 0, tzinfo=timezone.utc)
        led1.record_outcome(
            OutcomeSubmission(
                fr1.record.matchup_id,
                OutcomeStatus.WIN,
                winner_fighter_id="fw_1",
                outcome_method="KO/TKO",
                end_round=1,
                source_ref="ufcstats:wal_live",
            )
        )
        wal_file = Path(f"{db1}-wal")
        assert wal_file.exists() and wal_file.stat().st_size > 0

        # Click Refresh evaluation -> MUST immediately reflect uncheckpointed WAL write!
        clock.advance(seconds=30)
        _click_key(at, "perf_refresh_btn")
        st_after = at.session_state["forecast_perf_state"]
        assert st_after["generated_at_utc"] != ts_before
        assert st_after["evaluated_count"] == 1
        assert st_after["directional_accuracy"] == pytest.approx(1.0)

        assert _intervals(at)["Estimate"][0] == "100.0%"
        assert "20.7% to 100.0%" in _all_text(at)

        # Append an uncheckpointed WAL outcome correction overturning winner to fw_2 -> Refresh reflects it immediately!
        clock.advance(minutes=5)
        led1.record_outcome(
            OutcomeSubmission(
                fr1.record.matchup_id,
                OutcomeStatus.WIN,
                winner_fighter_id="fw_2",
                outcome_method="DEC",
                end_round=3,
                source_ref="ufcstats:wal_corrected",
                correction_reason="WAL correction overturned winner",
            )
        )
        clock.advance(seconds=10)
        _click_key(at, "perf_refresh_btn")
        st_corr = at.session_state["forecast_perf_state"]
        assert st_corr["evaluated_count"] == 1
        assert st_corr["directional_accuracy"] == 0.0
        assert _metric_map(at)["Directional accuracy"] == "0.0% (0/1)"
        assert _intervals(at)["Estimate"][0] == "0.0%"
        assert "0.0% to 79.3%" in _all_text(at)
        assert "wal correction overturned winner" in _all_text(at).lower()
    finally:
        wal_holder.rollback()
        wal_holder.close()

    # Failed refresh MUST NOT display old report as current!
    real_eval = prospective_eval_mod.evaluate_prospective_ledger

    def _fail_refresh(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", _fail_refresh)
    _click_key(at, "perf_refresh_btn")
    st_failed = at.session_state["forecast_perf_state"]
    assert st_failed["has_report"] is False
    assert st_failed["state"] == "database_locked"
    assert "Directional accuracy" not in _metric_map(at)
    assert "Wilson interval" not in _all_text(at)

    # Restore evaluation and switch ledger path -> stale filter/state cleared cleanly!
    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", real_eval)
    monkeypatch.setenv(LOCAL_LEDGER_PATH_ENV, str(db2))
    _open_perf_tab(at)
    st_db2 = at.session_state["forecast_perf_state"]
    assert st_db2["has_report"] is True
    assert st_db2["evaluated_count"] == 0
    assert st_db2["qualifying_in_scope"] == 1
    assert "Other One" in _all_text(at) or "UFC Other Ledger" in _all_text(at)

    # Disable local ledger -> cleans up all Forecast Performance state & returns to 5 tabs!
    monkeypatch.delenv(LOCAL_LEDGER_ENABLE_ENV, raising=False)
    at.run()
    assert not at.exception, at.exception
    assert "forecast_perf_state" not in at.session_state
    assert "perf_policy" not in at.session_state
    assert [t.label for t in at.tabs] == [
        "Predict",
        "Upcoming Card",
        "Fighter Comparison",
        "Model Performance",
        "Model Insights",
    ]


def _dashboard(path):
    from pathlib import Path
    from src.local_ledger import LocalLedgerConfig
    from src.prospective_evaluation_ui import render_forecast_performance_tab

    render_forecast_performance_tab(LocalLedgerConfig(True, Path(path), True))


def test_uncertainty_pending_card_and_audit_isolation(tmp_path):
    clock = SteppableClock(datetime(2026, 12, 15, tzinfo=timezone.utc))
    path = tmp_path / "pending.sqlite3"
    ledger = ForecastLedger(path, clock=clock)
    ledger.initialize()
    event = EventRef("Synthetic card", "2026-12-20")
    for i in range(13):
        ledger.record_forecast(_sub(
            event=event, fa_id=f"a_{i}", fb_id=f"b_{i}", fa_name=f"A {i}", fb_name=f"B {i}",
            fa_prior=0 if i == 12 else 5,
        ))
    at = AppTest.from_function(_dashboard, args=(str(path),)).run()
    assert not at.exception
    assert at.session_state["forecast_perf_state"]["qualifying_in_scope"] == 12
    table = _intervals(at)
    assert table["Estimate"].tolist() == ["—"] * 4
    assert table["95% event bootstrap CI"].tolist() == ["No evaluated fights"] * 4
    assert table["Observations"].tolist() == table["Events"].tolist() == [0] * 4
    at.selectbox(key="perf_audit_page").select(2).run()
    assert table.equals(_intervals(at))
    at.text_input(key="perf_audit_search").set_value("A 11").run()
    assert table.equals(_intervals(at))
    at.selectbox(key="perf_cohort").select(MatchupCohort.KNOWN_ZERO_HISTORY.value).run()
    assert at.session_state["forecast_perf_state"]["qualifying_in_scope"] == 1
    assert table.equals(_intervals(at))


def test_uncertainty_bootstrap_and_rejected_refresh(tmp_path, monkeypatch):
    from src.predict import Predictor
    from src.prospective_uncertainty import evaluate_uncertainty
    from test_prospective_uncertainty import _report

    report = _report(tmp_path, [[.5]] + [[.7 if i % 2 else .2] for i in range(19)])
    result = evaluate_uncertainty(report)
    path = tmp_path / "eval.sqlite3"
    before = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected model or scoring call")

    monkeypatch.setattr(Predictor, "__init__", forbidden)
    monkeypatch.setattr(Predictor, "predict_fight", forbidden)
    at = AppTest.from_function(_dashboard, args=(str(path),), default_timeout=30).run()
    assert not at.exception
    table = _intervals(at)
    assert table["Events"].tolist() == [19, 20, 20, 20]
    ci = table["95% event bootstrap CI"]
    assert ci[0] == "Too few events"
    brier = result.brier_score.bootstrap
    assert ci[1] == f"{brier.lower:.4f} to {brier.upper:.4f}"
    assert any("Wilson interval" in c.value for c in at.caption)

    # Reject a contradictory snapshot through the real engine without rescoring.
    inconsistent = replace(report, matchups=report.matchups + report.matchups[:1])
    monkeypatch.setattr(prospective_ui_mod, "evaluate_prospective_ledger", lambda *a, **kw: inconsistent)
    monkeypatch.setattr(prospective_eval_mod, "compute_winner_metrics", forbidden)
    monkeypatch.setattr(sqlite3, "connect", forbidden)
    at.button(key="perf_refresh_btn").click().run()
    assert not at.exception
    assert any("Uncertainty is unavailable" in w.value for w in at.warning)
    assert not any("Wilson interval" in c.value for c in at.caption)
    assert not any("95% event bootstrap CI" in df.value.columns for df in at.dataframe)
    assert any("Calibration (favorite" in m.value for m in at.markdown)
    assert path.read_bytes() == before
