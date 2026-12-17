"""M5A.2b: Offline Streamlit AppTest integration tests for Outcome Settlement and Corrections UI.

Exercises real Streamlit controls in app.py against temporary SQLite databases and
synthetic fixtures exclusively. Isolates ledger environment variables and never touches
data/local/, production backups, committed models, or external networks.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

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
    LedgerError,
    ModelProvenance,
    OutcomeStatus,
    OutcomeSubmission,
)
from src.identity import ResolutionStatus  # noqa: E402
import src.local_ledger as local_ledger_mod  # noqa: E402
from src.local_ledger import LOCAL_LEDGER_ENABLE_ENV, LOCAL_LEDGER_PATH_ENV  # noqa: E402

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


def _prov() -> ModelProvenance:
    return ModelProvenance(
        model_artifact_fingerprint="b" * 64,
        artifacts=(
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),
        model_type="logistic_regression",
        model_version="1.0",
        data_source_commit="32a944381ee622963a979cc40fa6a9c12d401f4e",
        latest_historical_fight_date="2026-12-12",
        predictor_as_of_date="2026-12-13",
        model_trained_at_utc="2026-12-15T05:53:28+00:00",
        app_git_revision="8ab7b9258791cab089deea48f06f5d26369b64bc",
    )


def _sub(
    *,
    event: EventRef,
    fa_id: str,
    fa_name: str,
    fb_id: str,
    fb_name: str,
    wc: str = "Lightweight",
    rounds: int = 3,
    is_title: bool = False,
    prob_a: float = 0.60,
) -> ForecastSubmission:
    pb = 1.0 - prob_a
    ga = {"KO/TKO": 0.30, "SUB": 0.30, "DEC": 0.40}
    gb = {"KO/TKO": 0.40, "SUB": 0.20, "DEC": 0.40}
    ja = {m: prob_a * ga[m] for m in ("KO/TKO", "SUB", "DEC")}
    jb = {m: pb * gb[m] for m in ("KO/TKO", "SUB", "DEC")}
    ov = {m: ja[m] + jb[m] for m in ("KO/TKO", "SUB", "DEC")}
    dist = ov["DEC"]
    weights = (0.36, 0.27, 0.17, 0.11, 0.09) if rounds == 5 else (0.52, 0.32, 0.16)
    rprobs = tuple((1.0 - dist) * w for w in weights)
    return ForecastSubmission(
        event=event,
        fighter_a=FighterEntry(fa_id, fa_name, ResolutionStatus.EXACT, 10),
        fighter_b=FighterEntry(fb_id, fb_name, ResolutionStatus.EXACT, 9),
        context=BoutContext(wc, rounds, is_title),
        prob_a=prob_a,
        prob_b=pb,
        provenance=_prov(),
        method_overall=ov,
        joint_a=ja,
        joint_b=jb,
        given_a_wins=ga,
        given_b_wins=gb,
        round_distance_prob=dist,
        round_probs=rprobs,
    )


def _all_text(at: AppTest) -> str:
    parts = [
        *(e.value for e in at.error),
        *(w.value for w in at.warning),
        *(i.value for i in at.info),
        *(s.value for s in at.success),
        *(m.value for m in at.markdown),
        *(c.value for c in at.caption),
    ]
    return "\n".join(str(p) for p in parts)


def _run_on_settlement(at: AppTest) -> AppTest:
    at.session_state["main_tabs"] = "Outcome Settlement"
    at.run()
    assert not at.exception, at.exception
    return at


def _open_settlement_tab(at: AppTest) -> AppTest:
    return _run_on_settlement(at)


def _click_key(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click()
    return _run_on_settlement(at)


def _select(at: AppTest, key: str, value) -> AppTest:
    at.selectbox(key=key).select(value)
    return _run_on_settlement(at)


def _set_text(at: AppTest, key: str, value: str) -> AppTest:
    at.text_input(key=key).set_value(value)
    return _run_on_settlement(at)


def _set_checkbox(at: AppTest, key: str, value: bool) -> AppTest:
    at.checkbox(key=key).set_value(value)
    return _run_on_settlement(at)


@pytest.fixture
def launch_settlement_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    sentinel_default = tmp_path / "isolated_default_sentinel" / "forecasts.sqlite3"
    monkeypatch.setattr(local_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_default)
    monkeypatch.setattr(forecast_ledger_mod, "DEFAULT_LEDGER_PATH", sentinel_default)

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

        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        if open_tab and enable_ledger in ("1", "true", "yes", "on"):
            _open_settlement_tab(at)
        return at

    yield _launch
    assert not sentinel_default.exists()
    assert not sentinel_default.parent.exists()


# ------------------------------------------------------------------ 1. Disabled ledger hides settlement completely
@pytest.mark.parametrize("flag_val", [None, "0", "false"])
def test_ui_settlement_disabled_by_default_zero_db_access(
    launch_settlement_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_val: str | None
):
    db_path = tmp_path / "never_opened.sqlite3"

    def _forbid_sqlite(*args, **kwargs):
        raise AssertionError("sqlite3.connect must never be called when local ledger is disabled")

    monkeypatch.setattr(sqlite3, "connect", _forbid_sqlite)
    at = launch_settlement_app(enable_ledger=flag_val, db_path=db_path, open_tab=False)

    assert [t.label for t in at.tabs] == [
        "Predict", "Upcoming Card", "Fighter Comparison", "Model Performance", "Model Insights"
    ]
    assert "ledger_settlement_state" not in at.session_state
    assert not db_path.exists()

    # Also confirm default-path resolution (isolated to temporary sentinel) never touches SQLite when disabled
    at_default = launch_settlement_app(enable_ledger=flag_val, db_path=None, open_tab=False)
    assert [t.label for t in at_default.tabs] == [
        "Predict", "Upcoming Card", "Fighter Comparison", "Model Performance", "Model Insights"
    ]
    assert "ledger_settlement_state" not in at_default.session_state


# ------------------------------------------------------------------ 2. Missing, v1, invalid, and empty ledgers (zero auto-create/migrate)
def test_ui_settlement_missing_v1_corrupt_and_empty_ledgers_never_create_or_migrate(
    launch_settlement_app, tmp_path: Path
):
    # A. Missing DB: navigating to Outcome Settlement creates NOTHING
    missing_path = tmp_path / "nonexistent_dir" / "forecasts.sqlite3"
    at_missing = launch_settlement_app(enable_ledger="1", db_path=missing_path)
    assert "Outcome Settlement" in [t.label for t in at_missing.tabs]
    assert not missing_path.exists() and not missing_path.parent.exists()
    assert at_missing.session_state["ledger_settlement_state"]["is_ready"] is False
    assert at_missing.session_state["ledger_settlement_state"]["state"] == "uninitialized"
    assert "initialize" in _all_text(at_missing).lower()

    # B. v1 DB needing migration: navigating does NOT migrate
    v1_path = tmp_path / "v1_ui.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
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
    at_v1 = launch_settlement_app(enable_ledger="1", db_path=v1_path, clock=clock)
    assert at_v1.session_state["ledger_settlement_state"]["state"] == "needs_migration"
    assert ForecastLedger(v1_path, clock=clock).inspect_status().can_migrate is True

    # C. Corrupt non-SQLite file: actionable error, bytes untouched
    corrupt_path = tmp_path / "corrupt_ui.sqlite3"
    corrupt_path.write_bytes(b"not sqlite")
    at_corrupt = launch_settlement_app(enable_ledger="1", db_path=corrupt_path, clock=clock)
    assert at_corrupt.session_state["ledger_settlement_state"]["is_ready"] is False
    assert corrupt_path.read_bytes() == b"not sqlite"
    assert any("not a valid" in e.value.lower() or "could not open" in e.value.lower() for e in at_corrupt.error)

    # D. Empty initialized DB: clear empty-state message
    empty_path = tmp_path / "empty_ui.sqlite3"
    ForecastLedger(empty_path, clock=clock).initialize()
    at_empty = launch_settlement_app(enable_ledger="1", db_path=empty_path, clock=clock)
    assert at_empty.session_state["ledger_settlement_state"]["event_count"] == 0
    assert any("no forecasts have been recorded" in i.value.lower() for i in at_empty.info)


# ------------------------------------------------------------------ 3. End-to-end initial settlement, temporal guard, cancel, confirm, reruns & pre-event replacement
def test_ui_settlement_initial_flow_temporal_guard_cancel_reruns_and_pre_event_replacement(
    launch_settlement_app, tmp_path: Path
):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "flow_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC UI Settlement Night", "2026-12-20", event_source_ref="wikipedia:UFC_UI_Settle")
    fr_main_r1 = ledger.record_forecast(_sub(event=ev, fa_id="f_a1", fa_name="Alpha One", fb_id="f_b1", fb_name="Beta One", rounds=5, is_title=True, prob_a=0.65))
    clock.advance(minutes=15)
    # Reversed second forecast revision on the SAME matchup!
    fr_main_r2 = ledger.record_forecast(_sub(event=ev, fa_id="f_b1", fa_name="Beta One", fb_id="f_a1", fb_name="Alpha One", rounds=5, is_title=True, prob_a=0.36))
    fr_orig_repl = ledger.record_forecast(_sub(event=ev, fa_id="f_c1", fa_name="Gamma One", fb_id="f_d1", fb_name="Delta One", rounds=3))
    fr_new_repl = ledger.record_forecast(_sub(event=ev, fa_id="f_c1", fa_name="Gamma One", fb_id="f_e1", fb_name="Epsilon One", rounds=3))
    forecasts_before = ledger.list_forecasts()

    # Launch BEFORE event (2026-12-16): competitive result MUST be rejected, while opponent_replaced MUST succeed!
    at = launch_settlement_app(enable_ledger="1", db_path=db_path, clock=clock)
    assert at.selectbox(key="settle_status").value == ""  # never preselected!

    # Select main event matchup (f_a1 vs f_b1)
    _select(at, "settle_matchup", fr_main_r1.record.matchup_id)
    # Select WIN -> winner MUST NOT be preselected!
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    assert at.selectbox(key="settle_winner").value == ""
    assert "f_a1" in _all_text(at) and "f_b1" in _all_text(at)

    # Attempt premature competitive settlement -> blocked!
    _select(at, "settle_winner", "f_a1")
    _select(at, "settle_method", "SUB")
    _select(at, "settle_end_round", 4)
    _set_text(at, "settle_source_ref", "ufcstats:premature_ui")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state.get("settlement_pending_preview") is None
    assert any("elapsed in utc" in e.value.lower() for e in at.error)

    # Switch to fr_orig_repl and record pre-event opponent_replaced linked to fr_new_repl!
    _select(at, "settle_matchup", fr_orig_repl.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.OPPONENT_REPLACED.value)
    _select(at, "settle_replacement_matchup", fr_new_repl.record.matchup_id)
    _set_text(at, "settle_source_ref", "ufc:fight_week_replacement")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _click_key(at, "settle_confirm_btn")
    assert ledger.get_latest_outcome(fr_orig_repl.record.matchup_id).replacement_matchup_id == fr_new_repl.record.matchup_id

    # Advance clock past UTC elapsed boundary (2026-12-21T01:00Z) and settle main event:
    clock.current = datetime(2026, 12, 21, 1, 0, 0, tzinfo=timezone.utc)
    _select(at, "settle_matchup", fr_main_r1.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_a1")
    _select(at, "settle_method", "SUB")
    _select(at, "settle_end_round", 4)
    _set_text(at, "settle_source_ref", "ufcstats:main_event_official")
    _set_text(at, "settle_notes", "Verified official scorecard")
    _set_checkbox(at, "settle_verified", True)

    # Preview -> Cancel writes ZERO rows!
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _click_key(at, "settle_cancel_btn")
    assert "settlement_pending_preview" not in at.session_state
    assert ledger.get_latest_outcome(fr_main_r1.record.matchup_id) is None

    # Preview -> Confirm persists rev 1; subsequent reruns write ZERO duplicates!
    _click_key(at, "settle_preview_btn")
    _click_key(at, "settle_confirm_btn")
    assert "settlement_pending_preview" not in at.session_state
    outcomes_after = ledger.get_matchup_outcomes(fr_main_r1.record.matchup_id)
    assert len(outcomes_after) == 1
    assert outcomes_after[0].winner_fighter_id == "f_a1"
    assert outcomes_after[0].winner_side_for(fr_main_r1.record) == "A"
    assert outcomes_after[0].winner_side_for(fr_main_r2.record) == "B"

    # Extra reruns never duplicate writes!
    _run_on_settlement(at)
    _run_on_settlement(at)
    assert len(ledger.get_matchup_outcomes(fr_main_r1.record.matchup_id)) == 1
    assert ledger.list_forecasts() == forecasts_before


# ------------------------------------------------------------------ 4. Stale preview invalidation, concurrent session conflict, corrections, audit pagination & DB write error
def test_ui_stale_preview_concurrent_write_corrections_and_bounded_history(
    launch_settlement_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "corr_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC Corr UI", "2026-12-20", event_source_ref="wikipedia:UFC_Corr_UI")
    fr1 = ledger.record_forecast(_sub(event=ev, fa_id="f_10", fa_name="Fighter Ten", fb_id="f_20", fb_name="Fighter Twenty", rounds=3))
    fr2 = ledger.record_forecast(_sub(event=ev, fa_id="f_30", fa_name="Fighter Thirty", fb_id="f_40", fb_name="Fighter Forty", rounds=3))

    # Move clock past event date
    clock.current = datetime(2026, 12, 21, 6, 0, 0, tzinfo=timezone.utc)
    at = launch_settlement_app(enable_ledger="1", db_path=db_path, clock=clock)

    # A. Input change invalidates pending preview!
    _select(at, "settle_matchup", fr1.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_10")
    _select(at, "settle_method", "KO/TKO")
    _select(at, "settle_end_round", 1)
    _set_text(at, "settle_source_ref", "ufcstats:src_1")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    _set_text(at, "settle_source_ref", "ufcstats:src_edited")
    assert "settlement_pending_preview" not in at.session_state
    assert at.checkbox(key="settle_verified").value is False
    assert any("invalidated" in w.value.lower() for w in at.warning)

    # Preview remains blocked until the operator freshly re-verifies the edited source!
    _click_key(at, "settle_preview_btn")
    assert "settlement_pending_preview" not in at.session_state
    assert any("confirmation is required" in e.value.lower() for e in at.error)

    # B. External session settles fr1 before operator clicks Confirm -> stale preview rejected, NO overwrite!
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    other_ledger = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 21, 7, 0, 0, tzinfo=timezone.utc)))
    ext_oc = other_ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr1.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_20",
            outcome_method="DEC",
            end_round=3,
            source_ref="ufcstats:external_session",
        ),
        expected_head_outcome_id=None,
        enforce_temporal_safeguards=True,
    )
    _click_key(at, "settle_confirm_btn")
    assert "settlement_pending_preview" not in at.session_state
    assert any("invalidated" in e.value.lower() or "rejected" in e.value.lower() for e in at.error)
    assert len(ledger.get_matchup_outcomes(fr1.record.matchup_id)) == 1
    assert ledger.get_latest_outcome(fr1.record.matchup_id).outcome_id == ext_oc.record.outcome_id

    # C. Explicit correction flow + no-op rejection + successful correction rev 2!
    _click_key(at, "settle_start_correction_btn")
    assert at.session_state["ledger_settlement_state"]["correction_mode"] is True

    # Try no-op correction (same values as ext_oc, only adding correction_reason) -> rejected!
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_20")
    _select(at, "settle_method", "DEC")
    _select(at, "settle_end_round", 3)
    _set_text(at, "settle_source_ref", "ufcstats:external_session")
    _set_text(at, "settle_correction_reason", "Only varying correction reason")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state.get("settlement_pending_preview") is None
    assert any("no-op" in e.value.lower() for e in at.error)

    # Now make a genuine correction to NO_CONTEST -> preview & confirm -> rev 2 appended preserving rev 1!
    _select(at, "settle_status", OutcomeStatus.NO_CONTEST.value)
    _select(at, "settle_method", "OTHER")
    _select(at, "settle_end_round", 3)
    _set_text(at, "settle_source_ref", "nsac:ruling_2027")
    _set_text(at, "settle_correction_reason", "Commission overturned to no contest")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _click_key(at, "settle_confirm_btn")

    history = ledger.get_matchup_outcomes(fr1.record.matchup_id)
    assert len(history) == 2
    assert history[0].outcome_id == ext_oc.record.outcome_id
    assert history[1].supersedes_outcome_id == ext_oc.record.outcome_id
    assert history[1].outcome_status is OutcomeStatus.NO_CONTEST

    # D. Settle fr2 -> test "Pending only" filter shows clear no-pending-matchups state!
    _select(at, "settle_matchup", fr2.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.DRAW.value)
    _select(at, "settle_method", "DEC")
    _select(at, "settle_end_round", 3)
    _set_text(at, "settle_source_ref", "ufcstats:draw_fr2")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    _click_key(at, "settle_confirm_btn")

    _select(at, "settle_filter", "pending")
    assert at.session_state["ledger_settlement_state"]["visible_matchup_ids"] == []
    assert any("no pending matchups" in i.value.lower() for i in at.info)

    # E. Bounded outcome history pagination guard: UI must NOT call unbounded get_matchup_outcomes()
    #    and must NOT acquire write transactions during read-only navigation!
    _select(at, "settle_filter", "settled")
    _select(at, "settle_matchup", fr1.record.matchup_id)
    assert at.session_state["ledger_settlement_state"]["visible_history_outcome_ids"] == [
        history[1].outcome_id,
        history[0].outcome_id,
    ]

    def _forbid_unbounded(self, matchup_id: str):
        raise AssertionError("Outcome Settlement UI must use bounded query_outcome_history, not get_matchup_outcomes")

    orig_tx = ForecastLedger._transaction

    def _forbid_writes(self, conn, *, immediate: bool):
        if immediate:
            raise AssertionError("Read-only settlement navigation must not open a write transaction")
        return orig_tx(self, conn, immediate=immediate)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "get_matchup_outcomes", _forbid_unbounded)
        mp.setattr(ForecastLedger, "_transaction", _forbid_writes)
        _run_on_settlement(at)

    # F. Simulated DB write failure during confirm renders actionable st.error without raw traceback!
    _click_key(at, "settle_start_correction_btn")
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_10")
    _select(at, "settle_method", "DEC")
    _select(at, "settle_end_round", 3)
    _set_text(at, "settle_source_ref", "nsac:appeal_win")
    _set_text(at, "settle_correction_reason", "Appeal reinstated fighter ten win")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")

    def _fail_record(self, *args, **kwargs):
        raise sqlite3.OperationalError("simulated database locked during write")

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "record_outcome", _fail_record)
        _click_key(at, "settle_confirm_btn")
    assert any("failed and rolled back" in e.value.lower() for e in at.error)
    assert len(ledger.get_matchup_outcomes(fr1.record.matchup_id)) == 2


# ------------------------------------------------------------------ 5. Fix 1: Verification bound to substantive inputs
def test_ui_verification_invalidated_on_substantive_input_changes_and_preserved_on_reruns(
    launch_settlement_app, tmp_path: Path
):
    clock = SteppableClock(datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "verify_bind_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC Verify Bind", "2026-12-20", event_source_ref="wikipedia:UFC_Verify_Bind")
    fr_main = ledger.record_forecast(
        _sub(event=ev, fa_id="f_a1", fa_name="Alpha", fb_id="f_b1", fb_name="Beta", rounds=3)
    )
    fr_repl1 = ledger.record_forecast(
        _sub(event=ev, fa_id="f_a1", fa_name="Alpha", fb_id="f_c1", fb_name="Charlie", rounds=3)
    )
    fr_repl2 = ledger.record_forecast(
        _sub(event=ev, fa_id="f_a1", fa_name="Alpha", fb_id="f_d1", fb_name="Delta", rounds=3)
    )
    forecasts_before = ledger.list_forecasts()

    at = launch_settlement_app(enable_ledger="1", db_path=db_path, clock=clock)
    _select(at, "settle_matchup", fr_main.record.matchup_id)

    def _assert_confirm_blocked():
        assert at.checkbox(key="settle_verified").value is False
        assert "settlement_pending_preview" not in at.session_state
        assert at.session_state["ledger_settlement_state"]["has_pending_preview"] is False
        assert not any(b.key == "settle_confirm_btn" for b in at.button)

    # 1. Exact P1 reproduction: Cancelled -> enter source -> verify -> switch to Win -> select winner -> MUST block!
    _select(at, "settle_status", OutcomeStatus.CANCELLED.value)
    _set_text(at, "settle_source_ref", "ufc:cancel_notice")
    _set_checkbox(at, "settle_verified", True)
    assert at.checkbox(key="settle_verified").value is True

    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _assert_confirm_blocked()
    _select(at, "settle_winner", "f_a1")
    _assert_confirm_blocked()

    # Attempt Preview without fresh verification -> rejected, no confirm button, zero outcomes written!
    _click_key(at, "settle_preview_btn")
    _assert_confirm_blocked()
    assert any("confirmation is required" in e.value.lower() for e in at.error)
    assert ledger.get_matchup_outcomes(fr_main.record.matchup_id) == []

    # Switching back to Cancelled MUST NOT silently restore verification!
    _select(at, "settle_status", OutcomeStatus.CANCELLED.value)
    _assert_confirm_blocked()
    _click_key(at, "settle_preview_btn")
    _assert_confirm_blocked()
    assert ledger.get_matchup_outcomes(fr_main.record.matchup_id) == []

    # 2. Win -> Cancelled invalidates verification and pending preview
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_a1")
    _select(at, "settle_method", "KO/TKO")
    _select(at, "settle_end_round", 1)
    _set_text(at, "settle_source_ref", "ufcstats:win_src_1")
    _set_text(at, "settle_notes", "Initial note")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    _select(at, "settle_status", OutcomeStatus.CANCELLED.value)
    _assert_confirm_blocked()
    assert any("invalidated" in w.value.lower() for w in at.warning)

    # 3. Winner, method, end_round, source, and notes changes each invalidate verification AND pending preview
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_a1")
    _select(at, "settle_method", "KO/TKO")
    _select(at, "settle_end_round", 1)
    _set_text(at, "settle_source_ref", "ufcstats:win_src_2")
    _set_text(at, "settle_notes", "Note one")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    # Winner change
    _select(at, "settle_winner", "f_b1")
    _assert_confirm_blocked()
    _click_key(at, "settle_preview_btn")
    _assert_confirm_blocked()

    # Method change
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _select(at, "settle_method", "SUB")
    _assert_confirm_blocked()

    # End round change
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _select(at, "settle_end_round", 2)
    _assert_confirm_blocked()

    # Source change
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _set_text(at, "settle_source_ref", "ufcstats:win_src_3")
    _assert_confirm_blocked()

    # Notes change
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _set_text(at, "settle_notes", "Note two")
    _assert_confirm_blocked()

    # 4. Replacement matchup change invalidates verification and pending preview
    _select(at, "settle_status", OutcomeStatus.OPPONENT_REPLACED.value)
    _select(at, "settle_replacement_matchup", fr_repl1.record.matchup_id)
    _set_text(at, "settle_source_ref", "ufc:repl_src")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    _select(at, "settle_replacement_matchup", fr_repl2.record.matchup_id)
    _assert_confirm_blocked()
    _click_key(at, "settle_preview_btn")
    _assert_confirm_blocked()

    # 5. Ordinary unchanged reruns preserve verification and pending preview, then confirm succeeds!
    _set_checkbox(at, "settle_verified", True)
    assert at.checkbox(key="settle_verified").value is True
    _run_on_settlement(at)
    _run_on_settlement(at)
    assert at.checkbox(key="settle_verified").value is True

    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _run_on_settlement(at)
    assert at.checkbox(key="settle_verified").value is True
    assert at.session_state["settlement_pending_preview"] is not None

    _click_key(at, "settle_confirm_btn")
    outcomes_rev1 = ledger.get_matchup_outcomes(fr_main.record.matchup_id)
    assert len(outcomes_rev1) == 1
    assert outcomes_rev1[0].replacement_matchup_id == fr_repl2.record.matchup_id

    # 6. Correction edits (correction_reason, source, status) invalidate verification & block confirm until fresh verification
    _click_key(at, "settle_start_correction_btn")
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_a1")
    _select(at, "settle_method", "DEC")
    _select(at, "settle_end_round", 3)
    _set_text(at, "settle_source_ref", "ufcstats:corr_src_1")
    _set_text(at, "settle_correction_reason", "Original replacement entry was in error")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    # Edit correction reason -> invalidates verification and preview!
    _set_text(at, "settle_correction_reason", "Bout actually took place as scheduled")
    _assert_confirm_blocked()
    _click_key(at, "settle_preview_btn")
    _assert_confirm_blocked()
    assert len(ledger.get_matchup_outcomes(fr_main.record.matchup_id)) == 1

    # Fresh verification allows preview & confirm -> rev 2 recorded!
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _click_key(at, "settle_confirm_btn")
    outcomes_rev2 = ledger.get_matchup_outcomes(fr_main.record.matchup_id)
    assert len(outcomes_rev2) == 2
    assert outcomes_rev2[1].outcome_status is OutcomeStatus.WIN
    assert outcomes_rev2[1].winner_fighter_id == "f_a1"
    assert ledger.list_forecasts() == forecasts_before


# ------------------------------------------------------------------ 6. Fix 3: Preview revalidation DB/ledger errors fail closed & recover
def test_ui_preview_revalidation_db_lock_and_ledger_read_errors_fail_closed_and_recover(
    launch_settlement_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clock = SteppableClock(datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "reval_err_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC Reval Errors", "2026-12-20", event_source_ref="wikipedia:UFC_Reval_Errors")
    fr = ledger.record_forecast(
        _sub(event=ev, fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", rounds=3)
    )
    forecasts_before = ledger.list_forecasts()

    at = launch_settlement_app(enable_ledger="1", db_path=db_path, clock=clock)
    _select(at, "settle_matchup", fr.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.WIN.value)
    _select(at, "settle_winner", "f_1")
    _select(at, "settle_method", "SUB")
    _select(at, "settle_end_round", 2)
    _set_text(at, "settle_source_ref", "ufcstats:reval_test")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    orig_detail = ForecastLedger.get_matchup_settlement_detail

    # A. Transient sqlite3.OperationalError("database is locked") during validate_pending_preview on Confirm click
    lock_calls = {"n": 0}

    def _lock_on_revalidation(self, matchup_id: str):
        lock_calls["n"] += 1
        if lock_calls["n"] == 2:
            raise sqlite3.OperationalError("database is locked")
        return orig_detail(self, matchup_id)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "get_matchup_settlement_detail", _lock_on_revalidation)
        _click_key(at, "settle_confirm_btn")

    assert lock_calls["n"] == 2
    assert not at.exception
    assert "settlement_pending_preview" not in at.session_state
    assert at.session_state["ledger_settlement_state"]["has_pending_preview"] is False
    assert not any(b.key == "settle_confirm_btn" for b in at.button)
    assert any("database is locked" in e.value.lower() and "invalidated" in e.value.lower() for e in at.error)
    assert "traceback" not in _all_text(at).lower()
    assert ledger.get_matchup_outcomes(fr.record.matchup_id) == []

    # Recovery: prepare a fresh preview once the lock clears
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None

    # B. LedgerError during validate_pending_preview on rerun
    ledger_err_calls = {"n": 0}

    def _ledger_err_on_revalidation(self, matchup_id: str):
        ledger_err_calls["n"] += 1
        if ledger_err_calls["n"] == 2:
            raise LedgerError("simulated ledger read failure during revalidation")
        return orig_detail(self, matchup_id)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "get_matchup_settlement_detail", _ledger_err_on_revalidation)
        _run_on_settlement(at)

    assert ledger_err_calls["n"] == 2
    assert not at.exception
    assert "settlement_pending_preview" not in at.session_state
    assert at.session_state["ledger_settlement_state"]["has_pending_preview"] is False
    assert not any(b.key == "settle_confirm_btn" for b in at.button)
    assert any("simulated ledger read failure" in e.value.lower() and "invalidated" in e.value.lower() for e in at.error)
    assert "traceback" not in _all_text(at).lower()
    assert ledger.get_matchup_outcomes(fr.record.matchup_id) == []

    # C. Filesystem OSError during validate_pending_preview also fails closed without raw traceback
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    os_err_calls = {"n": 0}

    def _os_err_on_revalidation(self, matchup_id: str):
        os_err_calls["n"] += 1
        if os_err_calls["n"] == 2:
            raise OSError("simulated filesystem read error")
        return orig_detail(self, matchup_id)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "get_matchup_settlement_detail", _os_err_on_revalidation)
        _run_on_settlement(at)

    assert os_err_calls["n"] == 2
    assert not at.exception
    assert "settlement_pending_preview" not in at.session_state
    assert at.session_state["ledger_settlement_state"]["has_pending_preview"] is False
    assert any("simulated filesystem read error" in e.value.lower() and "invalidated" in e.value.lower() for e in at.error)
    assert "traceback" not in _all_text(at).lower()
    assert ledger.get_matchup_outcomes(fr.record.matchup_id) == []

    # D. Unexpected programming errors MUST NOT be broadly suppressed
    _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    prog_calls = {"n": 0}

    def _unexpected_bug_on_revalidation(self, matchup_id: str):
        prog_calls["n"] += 1
        if prog_calls["n"] == 2:
            raise RuntimeError("unexpected programming bug")
        return orig_detail(self, matchup_id)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "get_matchup_settlement_detail", _unexpected_bug_on_revalidation)
        at.session_state["main_tabs"] = "Outcome Settlement"
        at.run()
        assert at.exception
        assert any("unexpected programming bug" in str(ex.message) for ex in at.exception)

    # E. Final full recovery after transient errors clear: fresh preview + confirm records rev 1 cleanly!
    _run_on_settlement(at)
    if "settlement_pending_preview" not in at.session_state:
        _click_key(at, "settle_preview_btn")
    assert at.session_state["settlement_pending_preview"] is not None
    _click_key(at, "settle_confirm_btn")
    outcomes = ledger.get_matchup_outcomes(fr.record.matchup_id)
    assert len(outcomes) == 1
    assert outcomes[0].winner_fighter_id == "f_1"
    assert ledger.list_forecasts() == forecasts_before


# ------------------------------------------------------------------ 7. Fix 2 (UI): Stale linked replacement preview invalidated & refreshed
def test_ui_stale_linked_replacement_preview_rejected_and_refreshed_preview_commits(
    launch_settlement_app, tmp_path: Path
):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "repl_stale_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    ev = EventRef("UFC Repl UI", "2026-12-20", event_source_ref="wikipedia:UFC_Repl_UI")
    fr_ab = ledger.record_forecast(_sub(event=ev, fa_id="f_a", fa_name="Alpha", fb_id="f_b", fb_name="Beta"))
    fr_ac = ledger.record_forecast(_sub(event=ev, fa_id="f_a", fa_name="Alpha", fb_id="f_c", fb_name="Charlie"))

    at = launch_settlement_app(enable_ledger="1", db_path=db_path, clock=clock)
    _select(at, "settle_matchup", fr_ab.record.matchup_id)
    _select(at, "settle_status", OutcomeStatus.OPPONENT_REPLACED.value)
    _select(at, "settle_replacement_matchup", fr_ac.record.matchup_id)
    _set_text(at, "settle_source_ref", "ufc:replacement_announcement")
    _set_checkbox(at, "settle_verified", True)
    _click_key(at, "settle_preview_btn")

    pending = at.session_state["settlement_pending_preview"]
    assert pending is not None
    assert pending.proposed_replacement_summary is not None
    assert "[Pending]" in pending.proposed_replacement_summary

    # Independent session cancels A vs C before Session 1 clicks Confirm!
    other_ledger = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 13, 0, 0, tzinfo=timezone.utc)))
    other_ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr_ac.record.matchup_id,
            outcome_status=OutcomeStatus.CANCELLED,
            source_ref="ufc:ac_cancelled_elsewhere",
        ),
        expected_head_outcome_id=None,
        enforce_temporal_safeguards=True,
    )

    _click_key(at, "settle_confirm_btn")
    assert "settlement_pending_preview" not in at.session_state
    assert any("linked replacement matchup" in e.value.lower() for e in at.error)
    assert ledger.get_matchup_outcomes(fr_ab.record.matchup_id) == []

    # Refresh preview -> now accurately displays [Cancelled] and commits cleanly with updated summary!
    _click_key(at, "settle_preview_btn")
    refreshed = at.session_state["settlement_pending_preview"]
    assert refreshed is not None
    assert refreshed.proposed_replacement_summary is not None
    assert "[Cancelled]" in refreshed.proposed_replacement_summary
    assert "[Pending]" not in refreshed.proposed_replacement_summary

    _click_key(at, "settle_confirm_btn")
    outcomes = ledger.get_matchup_outcomes(fr_ab.record.matchup_id)
    assert len(outcomes) == 1
    assert outcomes[0].replacement_matchup_id == fr_ac.record.matchup_id
    last_res = at.session_state["settlement_last_result"]
    assert last_res.replacement_summary is not None
    assert "[Cancelled]" in last_res.replacement_summary
    assert "[Pending]" not in last_res.replacement_summary
