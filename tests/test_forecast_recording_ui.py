"""M5A.2a: Offline Streamlit AppTest integration tests for local forecast recording and history UI.

Exercises real Streamlit controls in app.py against temporary SQLite databases and
offline event/card fixtures exclusively. Never accesses live Wikipedia, never modifies
committed model artifacts or data/processed/, and never touches data/local/.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3

import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import MODELS_DIR, PROCESSED_DIR  # noqa: E402
from src.forecast_ledger import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    SCHEMA_VERSION,
    BoutContext,
    EligibilityStatus,
    EventRef,
    FighterEntry,
    ForecastLedger,
    ForecastSubmission,
    MatchupCohort,
    derive_event_id,
    derive_matchup_id,
)
from src.identity import ResolutionStatus  # noqa: E402
import src.local_ledger as local_ledger_mod  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 240
TOL = 1e-12

BRUNO_FLW_ID = "294aa73dbf37d281"
BRUNO_MW_ID = "12ebd7d157e91701"
ZERO_HISTORY_NAME = "Tom Aaron"
ZERO_HISTORY_ID = "93fe7332d16c6ad9"


# ------------------------------------------------------------------ helpers
class SteppableClock:
    def __init__(self, start: datetime):
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


def safe_prospective_dates(predictor) -> tuple[datetime, date]:
    """Return a deterministic (recording_utc, event_date) strictly after model/data cutoffs and before event cutoff."""
    prov = predictor.provenance
    assert prov is not None
    latest_d = date.fromisoformat(prov.latest_historical_fight_date)
    trained_dt = (
        datetime.fromisoformat(prov.model_trained_at_utc)
        if prov.model_trained_at_utc
        else datetime(latest_d.year, latest_d.month, latest_d.day, 12, 0, 0, tzinfo=timezone.utc)
    )
    rec_dt = max(
        trained_dt + timedelta(hours=2),
        datetime(latest_d.year, latest_d.month, latest_d.day, 12, 0, 0, tzinfo=timezone.utc) + timedelta(days=2),
    )
    event_date = (rec_dt + timedelta(days=14)).date()
    return rec_dt, event_date


def make_events(specs: list[tuple[str, str, date]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"event": title, "page": page, "date": ev_date}
        for title, page, ev_date in specs
    ])


def make_card(rows: list[tuple[str, str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"segment": seg, "weight_class": wc, "fighter_1": f1, "fighter_2": f2, "notes": notes}
        for seg, wc, f1, f2, notes in rows
    ])


def click_label(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def click_key(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click().run()
    assert not at.exception, at.exception
    return at


def all_text(at: AppTest) -> str:
    parts = [
        *(e.value for e in at.error),
        *(w.value for w in at.warning),
        *(i.value for i in at.info),
        *(s.value for s in at.success),
        *(m.value for m in at.markdown),
        *(c.value for c in at.caption),
    ]
    return "\n".join(str(p) for p in parts)


def _copy_models(dest: Path, *, include_method: bool = True, include_rounds: bool = True) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODELS_DIR / "model.joblib", dest / "model.joblib")
    shutil.copy2(MODELS_DIR / "model_metadata.json", dest / "model_metadata.json")
    if include_method:
        shutil.copy2(MODELS_DIR / "method_model.joblib", dest / "method_model.joblib")
    if include_rounds:
        shutil.copy2(MODELS_DIR / "round_split.json", dest / "round_split.json")
    return dest


def _copy_processed(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("fights.parquet", "appearances.parquet", "fighters.parquet", "SOURCE_COMMIT"):
        shutil.copy2(PROCESSED_DIR / fname, dest / fname)
    return dest


@pytest.fixture
def launch_app(monkeypatch, predictor):
    """Launch AppTest with offline Wikipedia mocks and controlled local ledger env/clock."""
    import src.upcoming as upcoming

    before_default = DEFAULT_LEDGER_PATH.exists()

    def _launch(
        *,
        events_df: pd.DataFrame | None = None,
        cards_by_page: dict[str, pd.DataFrame] | None = None,
        enable_ledger: str | None = "1",
        db_path: Path | str | None = None,
        clock: SteppableClock | None = None,
        load_upcoming: bool = True,
    ) -> AppTest:
        st.cache_data.clear()
        if enable_ledger is None:
            monkeypatch.delenv("GIDIGBO_ENABLE_LOCAL_LEDGER", raising=False)
        else:
            monkeypatch.setenv("GIDIGBO_ENABLE_LOCAL_LEDGER", enable_ledger)
        if db_path is None:
            monkeypatch.delenv("GIDIGBO_LOCAL_LEDGER_PATH", raising=False)
        else:
            monkeypatch.setenv("GIDIGBO_LOCAL_LEDGER_PATH", str(db_path))

        if clock is not None:
            monkeypatch.setattr(local_ledger_mod, "current_utc_clock", clock)
        else:
            rec_dt, _ = safe_prospective_dates(predictor)
            monkeypatch.setattr(local_ledger_mod, "current_utc_clock", SteppableClock(rec_dt))

        if events_df is not None:
            monkeypatch.setattr(upcoming, "fetch_scheduled_events", lambda today=None: events_df.copy())
        if cards_by_page is not None:
            monkeypatch.setattr(upcoming, "fetch_fight_card", lambda page: cards_by_page[page].copy())

        at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
        assert not at.exception, at.exception
        if load_upcoming and events_df is not None:
            click_label(at, "Load upcoming events")
        return at

    yield _launch
    st.cache_data.clear()
    assert DEFAULT_LEDGER_PATH.exists() == before_default


# ------------------------------------------------------------------ 1 & 2: disabled by default, zero DB access
@pytest.mark.parametrize("flag_value", [None, "0", "false"])
def test_ui_disabled_by_default_and_non_enabled_values_perform_zero_db_access(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag_value: str | None
):
    _, ev_date = safe_prospective_dates(predictor)
    db_path = tmp_path / "should_never_exist.sqlite3"

    def _forbid_sqlite(*args, **kwargs):
        raise AssertionError("sqlite3.connect must never be called when local ledger is disabled")

    monkeypatch.setattr(sqlite3, "connect", _forbid_sqlite)

    events = make_events([("UFC Disabled Test", "UFC_Disabled_Test", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Disabled_Test": card},
        enable_ledger=flag_value,
        db_path=db_path,
    )

    assert not db_path.exists()
    assert "ledger_ui_state" not in at.session_state
    assert "ledger_history_state" not in at.session_state
    assert [t.label for t in at.tabs] == [
        "Predict", "Upcoming Card", "Fighter Comparison", "Model Performance", "Model Insights"
    ]
    assert not any("Initialize local forecast ledger" in b.label for b in at.button)
    assert not any("Preview forecast recording" in b.label for b in at.button)


# ------------------------------------------------------------------ 3, 4, 5: enabled startup, explicit init, empty history
def test_ui_enabled_startup_no_auto_create_explicit_init_and_empty_history(
    launch_app, predictor, tmp_path: Path
):
    _, ev_date = safe_prospective_dates(predictor)
    db_path = tmp_path / "nested_local" / "forecasts.sqlite3"
    events = make_events([("UFC Init Night", "UFC_Init_Night", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])

    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Init_Night": card},
        enable_ledger="1",
        db_path=db_path,
        load_upcoming=False,
    )
    assert "Forecast History" in [t.label for t in at.tabs]
    # Startup + reruns + loading upcoming card MUST NOT create the DB file or parent directory!
    at.run()
    click_label(at, "Load upcoming events")
    at.run()
    assert not db_path.exists()
    assert not db_path.parent.exists()
    assert at.session_state["ledger_ui_state"]["state"] == "uninitialized"

    # Explicit initialization via UI button creates schema v2 DB and shows empty history cleanly.
    click_key(at, "ledger_init_card_btn")
    assert db_path.is_file()
    ledger = ForecastLedger(db_path)
    assert ledger.schema_version() == SCHEMA_VERSION
    assert at.session_state["ledger_ui_state"]["is_ready"] is True
    assert at.session_state["ledger_history_state"]["total_ledger_forecasts"] == 0
    assert any("no forecasts have been recorded" in i.value.lower() for i in at.info)


# ------------------------------------------------------------------ 6, 7, 8, 10, 11, 16, 24, 25: single, multi, full card, retries, reruns, exact probs & context
def test_ui_single_multi_full_card_recording_retries_reruns_and_exact_context(
    launch_app, predictor, tmp_path: Path
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "recording_flow.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Full Card", "UFC_Full_Card", ev_date)])
    card = make_card([
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", "For the UFC Championship."),
        ("Main card", "Featherweight", "Andre Fili", "Kai Kamaka III", ""),
        ("Main card", "Catch Weight", "Max Holloway", "Charles Oliveira", ""),
        ("Preliminary card", "Lightweight", "Bruno Silva", "Andre Fili", ""),  # blocked: ambiguous
        ("Preliminary card", "Welterweight", "Islam Makhachev", "TBD", ""),     # blocked: placeholder
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Full_Card": card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    ui_state = at.session_state["ledger_ui_state"]
    rec_keys = ui_state["recordable_slot_keys"]
    assert len(rec_keys) == 3
    assert ui_state["blocked_count"] == 2

    # 1. Single bout recording (5-round title main event)
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"] is not None
    assert "not authoritative" in all_text(at).lower()
    click_key(at, "ledger_confirm_btn")

    assert "ledger_pending_preview" not in at.session_state
    ledger = ForecastLedger(db_path, clock=clock)
    rows = ledger.list_forecasts()
    assert len(rows) == 1
    r0 = rows[0]

    # Exact stored IEEE-754 probabilities & context vs Predictor.predict_ids!
    exp0 = predictor.predict_ids(
        predictor.resolve("Islam Makhachev"),
        predictor.resolve("Charles Oliveira"),
        weight_class="Lightweight",
        scheduled_rounds=5,
        is_title=True,
    )
    assert r0.prob_a == exp0["prob_a"]
    assert r0.prob_b == exp0["prob_b"]
    assert r0.method_overall == exp0["method"]["overall"]
    assert r0.joint_a == exp0["method"]["A"]
    assert r0.joint_b == exp0["method"]["B"]
    assert r0.given_a_wins == exp0["method"]["given_A_wins"]
    assert r0.given_b_wins == exp0["method"]["given_B_wins"]
    assert r0.round_distance_prob == exp0["method"]["rounds"]["distance"]
    assert r0.round_probs == tuple(exp0["method"]["rounds"]["by_round"])
    assert (r0.weight_class, r0.scheduled_rounds, r0.is_title) == ("Lightweight", 5, True)
    assert r0.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert r0.recorded_at_utc == rec_dt.isoformat()

    # 2. Ordinary reruns and tab navigation MUST NOT write duplicates!
    clock.advance(minutes=15)
    at.run()
    at.run()
    assert len(ledger.list_forecasts()) == 1
    assert not any(b.key == "ledger_confirm_btn" for b in at.button)

    # 3. Identical retry of bout 0 -> deduplicated cleanly, preserves original forecast_id & timestamp!
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].expected_duplicate_count == 1
    click_key(at, "ledger_confirm_btn")
    last = at.session_state["ledger_last_result"]
    assert last.deduplicated_count == 1 and last.new_forecast_count == 0
    assert len(ledger.list_forecasts()) == 1
    assert ledger.list_forecasts()[0].recorded_at_utc == rec_dt.isoformat()

    # 4. Selected multi-bout (bout 0 dedup + bout 1 new 3-rd regular with alias)
    clock.advance(minutes=30)
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    pv = at.session_state["ledger_pending_preview"]
    assert pv.expected_duplicate_count == 1 and pv.expected_new_count == 1
    click_key(at, "ledger_confirm_btn")
    last2 = at.session_state["ledger_last_result"]
    assert last2.deduplicated_count == 1 and last2.new_forecast_count == 1
    assert last2.blocked_count == 2 and last2.unselected_recordable_count == 1
    assert len(ledger.list_forecasts()) == 2

    # 5. Entire recordable card via "Select all recordable" button (bout 0 & 1 dedup + bout 2 Catch Weight new)
    clock.advance(minutes=30)
    click_key(at, "ledger_clear_sel_btn")
    assert all(not at.checkbox(key=f"ledger_sel_{k}").value for k in rec_keys)
    click_key(at, "ledger_select_all_btn")
    assert all(at.checkbox(key=f"ledger_sel_{k}").value for k in rec_keys)
    click_key(at, "ledger_preview_btn")
    click_key(at, "ledger_confirm_btn")
    last3 = at.session_state["ledger_last_result"]
    assert last3.new_forecast_count == 1 and last3.deduplicated_count == 2
    assert last3.blocked_count == 2 and last3.unselected_recordable_count == 0
    all_stored = ledger.list_forecasts()
    assert len(all_stored) == 3
    by_wc = {r.weight_class: r for r in all_stored}
    assert by_wc["Catch Weight"].scheduled_rounds == 3 and by_wc["Catch Weight"].is_title is False
    assert by_wc["Featherweight"].fighter_b_resolution_status is ResolutionStatus.ALIAS


# ------------------------------------------------------------------ 20, 21, 22: cohorts & blocked bouts
def test_ui_cohorts_unknown_external_known_zero_history_and_blocked_bouts(
    launch_app, predictor, tmp_path: Path
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "cohorts.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Cohorts", "UFC_Cohorts", ev_date)])
    card = make_card([
        ("Main card", "Lightweight", "Zzyzx Notarealfighter", "Andre Fili", ""),
        ("Main card", "Lightweight", ZERO_HISTORY_NAME, "Max Holloway", ""),
        ("Preliminary card", "Lightweight", "Bruno Silva", "Charles Oliveira", ""),       # ambiguous
        ("Preliminary card", "Lightweight", "Islam Makhachev", "Islam Makhachev", ""),    # duplicate fighter
        ("Preliminary card", "Lightweight", "", "Andre Fili", ""),                         # invalid empty
        ("Preliminary card", "Welterweight", "Max Holloway", "To be confirmed", ""),       # placeholder
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Cohorts": card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    ui = at.session_state["ledger_ui_state"]
    assert len(ui["recordable_slot_keys"]) == 2
    assert ui["blocked_count"] == 4
    # Blocked bouts remain visible with explanation
    blocked_dfs = [d.value for d in at.dataframe if "Explanation" in d.value.columns]
    assert len(blocked_dfs) == 1 and len(blocked_dfs[0]) == 4

    click_key(at, "ledger_select_all_btn")
    click_key(at, "ledger_preview_btn")
    assert "separate from the primary evaluation cohort" in all_text(at).lower()
    click_key(at, "ledger_confirm_btn")

    last = at.session_state["ledger_last_result"]
    assert last.new_forecast_count == 2
    assert last.unknown_external_count == 1
    assert last.blocked_count == 4

    ledger = ForecastLedger(db_path, clock=clock)
    recs = ledger.list_forecasts()
    assert len(recs) == 2
    cohorts = {r.matchup_cohort: r for r in recs}
    assert MatchupCohort.UNKNOWN_EXTERNAL in cohorts
    assert cohorts[MatchupCohort.UNKNOWN_EXTERNAL].fighter_a_id == "new_zzyzxnotarealfighter"
    assert cohorts[MatchupCohort.UNKNOWN_EXTERNAL].fighter_a_prior_fights == 0
    assert MatchupCohort.KNOWN_ZERO_HISTORY in cohorts
    assert cohorts[MatchupCohort.KNOWN_ZERO_HISTORY].fighter_a_id == ZERO_HISTORY_ID
    assert cohorts[MatchupCohort.KNOWN_ZERO_HISTORY].fighter_a_prior_fights == 0


# ------------------------------------------------------------------ 12: duplicate matchup rows on card
def test_ui_duplicate_matchup_rows_exact_and_conflicting(launch_app, predictor, tmp_path: Path):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "dup_rows.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Dup Rows", "UFC_Dup_Rows", ev_date)])
    # Row 0 (5 rds main event) & Row 1 (3 rds reversed) -> conflicting same matchup!
    # Row 2 & Row 3 -> exact identical repeated card row!
    card = make_card([
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
        ("Main card", "Lightweight", "Charles Oliveira", "Islam Makhachev", ""),
        ("Preliminary card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ("Preliminary card", "Featherweight", "Andre Fili", "Max Holloway", ""),
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Dup_Rows": card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    ui = at.session_state["ledger_ui_state"]
    rec_keys = ui["recordable_slot_keys"]
    # Exact duplicate row #4 is suppressed -> 3 recordable rows (conflict pair #1/#2 + unique #3), 1 blocked!
    assert len(rec_keys) == 3
    assert ui["blocked_count"] == 1

    # "Select all recordable" selects ONLY non-conflicting row #3 (does NOT select conflicting pair)!
    click_key(at, "ledger_select_all_btn")
    assert at.checkbox(key=f"ledger_sel_{rec_keys[0]}").value is False
    assert at.checkbox(key=f"ledger_sel_{rec_keys[1]}").value is False
    assert at.checkbox(key=f"ledger_sel_{rec_keys[2]}").value is True

    # Manually selecting BOTH conflicting rows for the same matchup is rejected cleanly at Preview!
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("conflicting card rows" in e.value.lower() for e in at.error)
    assert ForecastLedger(db_path, clock=clock).list_forecasts() == []


# ------------------------------------------------------------------ 17, 18, 19, 31, 32: cancel, event switch, refresh/replacement, manual change, card failure
def test_ui_invalidation_cancel_event_switch_refresh_replacement_manual_and_load_failure(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import src.upcoming as upcoming

    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "invalidation.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([
        ("UFC Event One", "UFC_Ev_1", ev_date),
        ("UFC Event Two", "UFC_Ev_2", ev_date + timedelta(days=7)),
    ])
    cards: dict[str, pd.DataFrame] = {
        "UFC_Ev_1": make_card([
            ("Main card", "Lightweight", "Bruno Silva", "Charles Oliveira", ""),
            ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ]),
        "UFC_Ev_2": make_card([
            ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ]),
    }
    fail_fetch = {"flag": False}

    def _get_card(page: str) -> pd.DataFrame:
        if fail_fetch["flag"]:
            raise RuntimeError("simulated Wikipedia outage")
        return cards[page].copy()

    at = launch_app(
        events_df=events,
        cards_by_page=cards,
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
        load_upcoming=False,
    )
    monkeypatch.setattr(upcoming, "fetch_fight_card", _get_card)
    click_label(at, "Load upcoming events")

    ledger = ForecastLedger(db_path, clock=clock)

    # 1. Cancel pending confirmation (#31) -> 0 rows written
    rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    click_key(at, "ledger_cancel_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("cancelled" in i.value.lower() for i in at.info)
    assert ledger.list_forecasts() == []

    # 2. Event switching invalidates pending preview (#17)
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    at.selectbox(key="card_event").select(1).run()
    assert "ledger_pending_preview" not in at.session_state
    assert any("invalidated" in w.value.lower() for w in at.warning)
    assert ledger.list_forecasts() == []

    # Switch back to Event 1
    at.selectbox(key="card_event").select(0).run()

    # 3. Manual identity selection change invalidates pending preview (#19)
    sk_bruno = at.session_state["card_state"]["bouts"][0]["slot_key_1"]
    at.selectbox(key=f"id_pick_{sk_bruno}").select(BRUNO_FLW_ID).run()
    rec_keys_resolved = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    assert len(rec_keys_resolved) == 2
    at.checkbox(key=f"ledger_sel_{rec_keys_resolved[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].items[0].preview.fighter_a_id == BRUNO_FLW_ID

    # Change manual selection from FLW Bruno -> MW Bruno -> pending preview MUST invalidate!
    at.selectbox(key=f"id_pick_{sk_bruno}").select(BRUNO_MW_ID).run()
    assert "ledger_pending_preview" not in at.session_state
    assert any("invalidated" in w.value.lower() for w in at.warning)
    assert ledger.list_forecasts() == []

    # Fresh preview & confirm records MW Bruno cleanly!
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].items[0].preview.fighter_a_id == BRUNO_MW_ID
    click_key(at, "ledger_confirm_btn")
    assert len(ledger.list_forecasts()) == 1
    assert ledger.list_forecasts()[0].fighter_a_id == BRUNO_MW_ID

    # 4. Card refresh with opponent replacement invalidates pending preview (#17, #18)
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    cards["UFC_Ev_1"] = make_card([
        ("Main card", "Featherweight", "Andre Fili", "Islam Makhachev", ""),  # Max Holloway replaced!
    ])
    click_label(at, "Refresh")
    assert "ledger_pending_preview" not in at.session_state
    assert len(ledger.list_forecasts()) == 1

    # 5. Direct confirm attempt after silent card change (opponent replaced without clicking Refresh)
    #    MUST abort without writing stale preview arguments!
    new_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{new_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    cards["UFC_Ev_1"] = make_card([
        ("Main card", "Featherweight", "Andre Fili", "Charles Oliveira", "For the UFC Championship."),
    ])
    st.cache_data.clear()
    click_key(at, "ledger_confirm_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("invalidated" in e.value.lower() and "no forecasts were recorded" in e.value.lower() for e in at.error)
    assert len(ledger.list_forecasts()) == 1

    # 6. Direct confirm attempt after ledger DB path config changes MUST abort without writing to either DB!
    other_db = tmp_path / "second_ledger.sqlite3"
    ForecastLedger(other_db, clock=clock).initialize()
    cur_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{cur_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    monkeypatch.setenv("GIDIGBO_LOCAL_LEDGER_PATH", str(other_db))
    click_key(at, "ledger_confirm_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("ledger configuration changed" in e.value.lower() for e in at.error)
    assert len(ledger.list_forecasts()) == 1
    assert ForecastLedger(other_db, clock=clock).list_forecasts() == []
    monkeypatch.setenv("GIDIGBO_LOCAL_LEDGER_PATH", str(db_path))

    # 7. Card becomes empty after preview -> invalidates pending preview with 0 writes!
    at.run()
    cur_keys2 = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{cur_keys2[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state
    cards["UFC_Ev_1"] = pd.DataFrame(columns=["segment", "weight_class", "fighter_1", "fighter_2", "notes"])
    st.cache_data.clear()
    click_key(at, "ledger_confirm_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("invalidated" in e.value.lower() for e in at.error)
    assert len(ledger.list_forecasts()) == 1

    # 8. Card loading failure after preview invalidates pending preview (#32)
    cards["UFC_Ev_1"] = make_card([
        ("Main card", "Featherweight", "Andre Fili", "Islam Makhachev", ""),
    ])
    st.cache_data.clear()
    at.run()
    cur_keys3 = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{cur_keys3[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert "ledger_pending_preview" in at.session_state

    st.cache_data.clear()
    fail_fetch["flag"] = True
    click_key(at, "ledger_confirm_btn")
    assert not at.exception, at.exception
    assert "ledger_pending_preview" not in at.session_state
    assert any("invalidated" in e.value.lower() for e in at.error)
    assert len(ledger.list_forecasts()) == 1


# ------------------------------------------------------------------ 14 & 15: stale revision conflict & intentional A->B->A
def test_ui_stale_revision_conflict_between_sessions_and_intentional_a_to_b_to_a(
    launch_app, predictor, tmp_path: Path
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "revisions.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Rev Night", "UFC_Rev_Night", ev_date)])
    cards = {
        "UFC_Rev_Night": make_card([
            ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
            ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ])
    }
    at = launch_app(
        events_df=events,
        cards_by_page=cards,
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )
    ledger = ForecastLedger(db_path, clock=clock)

    # Record rev 1 (A: non-title 3-rd Fili vs Holloway)
    rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    click_key(at, "ledger_confirm_btn")
    r1 = ledger.list_forecasts()[0]
    assert r1.revision_number == 1 and r1.is_title is False

    # Change bout 1 to title fight (B: 5-rd title) -> refresh & open preview expecting rev 2 (expected_head=r1)
    cards["UFC_Rev_Night"] = make_card([
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
        ("Main card", "Featherweight", "Andre Fili", "Max Holloway", "For the UFC Championship."),
    ])
    click_label(at, "Refresh")
    rec_keys_b = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{rec_keys_b[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].expected_revision_count == 1

    # Another session writes a materially different rev 2 (Catch Weight) BEFORE user clicks Confirm!
    other_clock = SteppableClock(rec_dt + timedelta(minutes=5))
    other_ledger = ForecastLedger(db_path, clock=other_clock)
    fili_id, hol_id = predictor.resolve("Andre Fili"), predictor.resolve("Max Holloway")
    other_pred = predictor.predict_ids(fili_id, hol_id, weight_class="Catch Weight", scheduled_rounds=3, is_title=False)
    other_sub = ForecastSubmission.from_prediction(
        event=EventRef("UFC Rev Night", ev_date, event_source_ref="wikipedia:UFC_Rev_Night"),
        fighter_a=FighterEntry(fili_id, "Andre Fili", ResolutionStatus.EXACT, other_pred["a_prior_fights"]),
        fighter_b=FighterEntry(hol_id, "Max Holloway", ResolutionStatus.EXACT, other_pred["b_prior_fights"]),
        context=BoutContext("Catch Weight", 3, False),
        prediction=other_pred,
        provenance=predictor.provenance,
    )
    r2_other = other_ledger.record_forecast(other_sub)
    assert r2_other.record.revision_number == 2

    # Stale UI confirmation MUST fail loudly with StaleRevisionConflictError, writing 0 rows!
    click_key(at, "ledger_confirm_btn")
    assert "ledger_pending_preview" not in at.session_state
    assert any("rejected" in e.value.lower() and "changed between preview" in e.value.lower() for e in at.error)
    assert len(ledger.get_matchup_forecasts(r1.matchup_id)) == 2

    # Intentional A -> B -> A revert: switch card back to original A, open FRESH preview -> rev 3 succeeds!
    cards["UFC_Rev_Night"] = make_card([
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
        ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
    ])
    click_label(at, "Refresh")
    clock.advance(minutes=10)
    click_key(at, "ledger_preview_btn")
    pv_fresh = at.session_state["ledger_pending_preview"]
    assert pv_fresh.expected_revision_count == 1
    assert pv_fresh.expected_head_map[r1.matchup_id] == r2_other.record.forecast_id
    click_key(at, "ledger_confirm_btn")

    chain = ledger.get_matchup_forecasts(r1.matchup_id)
    assert [c.revision_number for c in chain] == [1, 2, 3]
    assert chain[2].supersedes_forecast_id == r2_other.record.forecast_id
    assert chain[2].dedup_fingerprint == r1.dedup_fingerprint


# ------------------------------------------------------------------ 28: crossing cutoff during confirmation + late confirmation
def test_ui_crossing_cutoff_during_confirmation_and_late_excluded_confirmation(
    launch_app, predictor, tmp_path: Path
):
    _, ev_date = safe_prospective_dates(predictor)
    cutoff_dt = datetime(ev_date.year, ev_date.month, ev_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1)
    clock = SteppableClock(cutoff_dt - timedelta(seconds=30))
    db_path = tmp_path / "cutoff.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Cutoff", "UFC_Cutoff", ev_date)])
    card = make_card([
        ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Cutoff": card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].expected_prospective_eligible_count == 1

    # Advance clock past cutoff AFTER preview, BEFORE confirm!
    clock.advance(seconds=60)
    click_key(at, "ledger_confirm_btn")

    last = at.session_state["ledger_last_result"]
    assert last.excluded_count == 1 and last.prospective_eligible_count == 0
    assert len(last.eligibility_changes) == 1
    assert any("eligibility differed from preview" in w.value.lower() for w in at.warning)

    stored = ForecastLedger(db_path, clock=clock).list_forecasts()
    assert len(stored) == 1
    assert stored[0].eligibility_status is EligibilityStatus.EXCLUDED
    assert "recorded_at_or_after_cutoff" in stored[0].exclusion_reasons

    # Already-late bout: preview warns clearly and allows confirmed storage with excluded status.
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(False).run()
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    assert at.session_state["ledger_pending_preview"].expected_excluded_count == 1
    assert any("excluded from prospective evaluation" in w.value.lower() for w in at.warning)
    click_key(at, "ledger_confirm_btn")
    stored2 = ForecastLedger(db_path, clock=clock).list_forecasts()
    assert len(stored2) == 2
    assert all(r.eligibility_status is EligibilityStatus.EXCLUDED for r in stored2)


# ------------------------------------------------------------------ 26 & 27: changed model artifact & SOURCE_COMMIT after preview
def test_ui_changed_model_artifact_and_source_commit_after_preview_rejected(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import src.predict as sp

    tmp_models = _copy_models(tmp_path / "models_drift")
    tmp_data = _copy_processed(tmp_path / "data_drift")
    orig_init = sp.Predictor.__init__

    def _bound_temp_init(self, model_path=MODELS_DIR / "model.joblib", data_dir=PROCESSED_DIR):
        orig_init(self, model_path=tmp_models / "model.joblib", data_dir=tmp_data)

    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "drift.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Drift", "UFC_Drift", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", _bound_temp_init)
    try:
        at = launch_app(
            events_df=events,
            cards_by_page={"UFC_Drift": card},
            enable_ledger="1",
            db_path=db_path,
            clock=clock,
        )
        rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
        at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()

        # 1. Changed model artifact on disk after preview -> rejected!
        click_key(at, "ledger_preview_btn")
        orig_rs = (tmp_models / "round_split.json").read_bytes()
        (tmp_models / "round_split.json").write_text(
            json.dumps({"3": [0.5, 0.3, 0.2], "5": [0.35, 0.25, 0.2, 0.1, 0.1]}),
            encoding="utf-8",
        )
        click_key(at, "ledger_confirm_btn")
        assert any("rejected" in e.value.lower() and "round_split.json" in e.value for e in at.error)
        assert ForecastLedger(db_path, clock=clock).list_forecasts() == []
        (tmp_models / "round_split.json").write_bytes(orig_rs)

        # 2. Changed SOURCE_COMMIT marker on disk after preview -> rejected!
        click_key(at, "ledger_preview_btn")
        (tmp_data / "SOURCE_COMMIT").write_text("0" * 40 + "\n", encoding="utf-8")
        click_key(at, "ledger_confirm_btn")
        assert any("rejected" in e.value.lower() and "source_commit" in e.value.lower() for e in at.error)
        assert ForecastLedger(db_path, clock=clock).list_forecasts() == []
    finally:
        st.cache_resource.clear()


# ------------------------------------------------------------------ 23: missing method model & missing round_split
@pytest.mark.parametrize("include_method,include_rounds", [(False, False), (True, False)])
def test_ui_missing_method_model_and_optional_rounds_preserved_as_null(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    include_method: bool, include_rounds: bool,
):
    import src.predict as sp

    tmp_models = _copy_models(
        tmp_path / f"models_m{int(include_method)}_r{int(include_rounds)}",
        include_method=include_method,
        include_rounds=include_rounds,
    )
    orig_init = sp.Predictor.__init__

    def _temp_init(self, model_path=MODELS_DIR / "model.joblib", data_dir=PROCESSED_DIR):
        orig_init(self, model_path=tmp_models / "model.joblib", data_dir=data_dir)

    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / f"opt_m{int(include_method)}_r{int(include_rounds)}.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Optional", "UFC_Optional", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", _temp_init)
    try:
        at = launch_app(
            events_df=events,
            cards_by_page={"UFC_Optional": card},
            enable_ledger="1",
            db_path=db_path,
            clock=clock,
        )
        rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
        at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
        click_key(at, "ledger_preview_btn")
        click_key(at, "ledger_confirm_btn")

        recs = ForecastLedger(db_path, clock=clock).list_forecasts()
        assert len(recs) == 1
        rec = recs[0]
        if not include_method:
            assert rec.method_overall is None
            assert rec.joint_a is None and rec.joint_b is None
            assert rec.given_a_wins is None and rec.given_b_wins is None
        else:
            assert rec.method_overall is not None
            assert rec.joint_a is not None and rec.given_a_wins is not None
        assert rec.round_distance_prob is None
        assert rec.round_probs is None
    finally:
        st.cache_resource.clear()


# ------------------------------------------------------------------ 29: database access, schema errors & explicit v1 migration
def test_ui_database_access_schema_errors_and_explicit_v1_migration(
    launch_app, predictor, tmp_path: Path
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    events = make_events([("UFC Errors", "UFC_Errors", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])

    # 1. :memory: rejected cleanly
    at_mem = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=":memory:", clock=clock)
    assert any(":memory:" in e.value for e in at_mem.error)

    # 2. Directory path rejected cleanly
    d = tmp_path / "dir_not_file"
    d.mkdir()
    at_dir = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=d, clock=clock)
    assert any("directory" in e.value.lower() for e in at_dir.error)

    # 3. Corrupt non-SQLite file rejected without resetting/modifying bytes
    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"corrupt non-sqlite bytes")
    before_c = corrupt.read_bytes()
    at_corrupt = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=corrupt, clock=clock)
    assert any("not a valid" in e.value.lower() or "never silently" in e.value.lower() for e in at_corrupt.error)
    assert corrupt.read_bytes() == before_c

    # 4. Newer schema v3 rejected without modifying bytes
    v3_db = tmp_path / "v3.sqlite3"
    ForecastLedger(v3_db, clock=clock).initialize()
    conn = sqlite3.connect(v3_db)
    try:
        conn.execute("UPDATE schema_meta SET schema_version = ?", (SCHEMA_VERSION + 1,))
        conn.commit()
    finally:
        conn.close()
    before_v3 = v3_db.read_bytes()
    at_v3 = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=v3_db, clock=clock)
    assert any("unsupported newer schema" in e.value.lower() for e in at_v3.error)
    assert v3_db.read_bytes() == before_v3

    # 5. Unreadable file (non-root POSIX) rejected cleanly
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        unr = tmp_path / "no_read.sqlite3"
        ForecastLedger(unr, clock=clock).initialize()
        unr.chmod(0o000)
        try:
            at_unr = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=unr, clock=clock)
            assert any("not readable" in e.value.lower() for e in at_unr.error)
        finally:
            unr.chmod(0o644)

    # 6. Older v1 database requires EXPLICIT user migration action (never auto-migrates!)
    v1_db = tmp_path / "v1_upgrade.sqlite3"
    ForecastLedger(v1_db, clock=clock).initialize()
    conn = sqlite3.connect(v1_db)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()

    at_v1 = launch_app(events_df=events, cards_by_page={"UFC_Errors": card}, enable_ledger="1", db_path=v1_db, clock=clock)
    assert at_v1.session_state["ledger_ui_state"]["state"] == "needs_migration"
    # Verify still v1 before clicking Migrate!
    c_chk = sqlite3.connect(v1_db)
    try:
        assert c_chk.execute("SELECT schema_version FROM schema_meta").fetchone()[0] == 1
    finally:
        c_chk.close()

    click_key(at_v1, "ledger_migrate_card_btn")
    assert ForecastLedger(v1_db, clock=clock).schema_version() == SCHEMA_VERSION
    assert at_v1.session_state["ledger_ui_state"]["is_ready"] is True


# ------------------------------------------------------------------ 30: read-only history, revisions, filters & pagination
def test_ui_read_only_forecast_history_filters_revisions_and_bounded_pagination(
    launch_app, predictor, tmp_path: Path
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "history.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    prov = predictor.provenance
    assert prov is not None
    ev1 = EventRef("UFC History Alpha", ev_date, event_source_ref="wikipedia:UFC_Hist_Alpha")
    ev2 = EventRef("UFC History Beta", ev_date + timedelta(days=7), event_source_ref="wikipedia:UFC_Hist_Beta")

    # Seed 28 forecasts across 2 events, including a 2-revision matchup, reversed orientation,
    # unknown_external cohort, and an excluded forecast, so page size 25 exercises pagination!
    fili_id, hol_id = predictor.resolve("Andre Fili"), predictor.resolve("Max Holloway")
    p1 = predictor.predict_ids(fili_id, hol_id, weight_class="Featherweight", scheduled_rounds=3, is_title=False)
    r_rev1 = ledger.record_forecast(
        ForecastSubmission.from_prediction(
            event=ev1,
            fighter_a=FighterEntry(fili_id, "Andre Fili", ResolutionStatus.EXACT, p1["a_prior_fights"]),
            fighter_b=FighterEntry(hol_id, "Max Holloway", ResolutionStatus.EXACT, p1["b_prior_fights"]),
            context=BoutContext("Featherweight", 3, False),
            prediction=p1,
            provenance=prov,
        )
    )
    clock.advance(minutes=10)
    p2 = predictor.predict_ids(hol_id, fili_id, weight_class="Featherweight", scheduled_rounds=5, is_title=True)
    r_rev2 = ledger.record_forecast(
        ForecastSubmission.from_prediction(
            event=ev1,
            fighter_a=FighterEntry(hol_id, "Max Holloway", ResolutionStatus.EXACT, p2["a_prior_fights"]),
            fighter_b=FighterEntry(fili_id, "Andre Fili", ResolutionStatus.EXACT, p2["b_prior_fights"]),
            context=BoutContext("Featherweight", 5, True),
            prediction=p2,
            provenance=prov,
        )
    )
    clock.advance(minutes=10)
    p_unk = predictor.predict_ids(fili_id, "new_zzyzxprospect", weight_class="Featherweight", scheduled_rounds=3, is_title=False)
    r_unk = ledger.record_forecast(
        ForecastSubmission.from_prediction(
            event=ev2,
            fighter_a=FighterEntry(fili_id, "Andre Fili", ResolutionStatus.EXACT, p_unk["a_prior_fights"]),
            fighter_b=FighterEntry("new_zzyzxprospect", "Zzyzx Prospect", ResolutionStatus.UNKNOWN, 0),
            context=BoutContext("Featherweight", 3, False),
            prediction=p_unk,
            provenance=prov,
        )
    )
    # 25 additional bouts on ev2 so total = 28 (> 25 page size)
    clock.advance(minutes=10)
    extra_subs = []
    for i in range(25):
        pa = 0.50 + 0.005 * (i % 10)
        extra_subs.append(
            ForecastSubmission(
                event=ev2,
                fighter_a=FighterEntry(f"f_a_{i:02d}", f"Alpha {i:02d}", ResolutionStatus.EXACT, 5),
                fighter_b=FighterEntry(f"f_b_{i:02d}", f"Beta {i:02d}", ResolutionStatus.EXACT, 5),
                context=BoutContext("Lightweight", 3, False),
                prob_a=pa,
                prob_b=1.0 - pa,
                provenance=prov,
                is_historical_replay=(i == 0),  # 1 excluded record
            )
        )
    ledger.record_forecasts_batch(extra_subs)

    at = launch_app(enable_ledger="1", db_path=db_path, clock=clock, load_upcoming=False)

    # Bounded rendering: page 1 shows 25 of 28 total, page 2 shows remaining 3!
    hs = at.session_state["ledger_history_state"]
    assert hs["total_ledger_forecasts"] == 28
    assert hs["total_matching"] == 28
    assert hs["total_pages"] == 2
    assert len(hs["visible_forecast_ids"]) == 25

    at.selectbox(key="hist_page").select(2).run()
    hs_p2 = at.session_state["ledger_history_state"]
    assert len(hs_p2["visible_forecast_ids"]) == 3
    assert set(hs["visible_forecast_ids"]).isdisjoint(set(hs_p2["visible_forecast_ids"]))

    # Filter by event ev1 -> shows BOTH rev 2 (Current) and rev 1 (Superseded) in deterministic order!
    ev1_id = derive_event_id(ev_date, "UFC History Alpha", "wikipedia:UFC_Hist_Alpha")
    at.selectbox(key="hist_event").select(ev1_id).run()
    hs_ev1 = at.session_state["ledger_history_state"]
    assert hs_ev1["visible_forecast_ids"] == [r_rev2.record.forecast_id, r_rev1.record.forecast_id]
    assert hs_ev1["visible_revisions"][0]["is_current_revision"] is True
    assert hs_ev1["visible_revisions"][1]["is_current_revision"] is False
    # Snapshot inspector renders full matchup revision chain and exact stored probabilities
    assert repr(r_rev2.record.prob_a) in all_text(at)
    assert any("Supersedes" in d.value.columns for d in at.dataframe)

    # Filter by fighter across all events
    at.selectbox(key="hist_event").select("__all__").run()
    at.text_input(key="hist_fighter").set_value("zzyzx").run()
    assert at.session_state["ledger_history_state"]["visible_forecast_ids"] == [r_unk.record.forecast_id]

    # Filter by eligibility = excluded
    at.text_input(key="hist_fighter").set_value("").run()
    at.selectbox(key="hist_eligibility").select(EligibilityStatus.EXCLUDED.value).run()
    assert at.session_state["ledger_history_state"]["total_matching"] == 1

    # No direct SQL, editable DB path, or destructive delete/reset controls exist!
    assert [ti.key for ti in at.text_input] == ["hist_fighter"]
    forbidden_words = ("delete", "reset", "drop", "truncate", "sql")
    for btn in at.button:
        assert not any(w in btn.label.lower() for w in forbidden_words), btn.label


# ------------------------------------------------------------------ 33. P1 AppTest: missing/blank/invalid/unreadable SOURCE_COMMIT
def test_ui_p1_source_commit_marker_verification_and_ledger_preservation(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import src.predict as sp

    tmp_data = _copy_processed(tmp_path / "data_p1_ui")
    marker = tmp_data / "SOURCE_COMMIT"
    valid_bytes = marker.read_bytes()
    orig_init = sp.Predictor.__init__

    def _temp_data_init(self, model_path=MODELS_DIR / "model.joblib", data_dir=PROCESSED_DIR):
        orig_init(self, model_path=model_path, data_dir=tmp_data)

    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "p1_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    # Seed one pre-existing record to verify failed confirmations never touch existing rows.
    seeded_pred = predictor.predict_ids(
        predictor.resolve("Islam Makhachev"),
        predictor.resolve("Charles Oliveira"),
        weight_class="Lightweight",
        scheduled_rounds=5,
        is_title=True,
    )
    seeded = ledger.record_forecast(
        ForecastSubmission.from_prediction(
            event=EventRef("UFC Seeded P1", ev_date, event_source_ref="wikipedia:UFC_Seeded_P1"),
            fighter_a=FighterEntry(predictor.resolve("Islam Makhachev"), "Islam Makhachev", ResolutionStatus.EXACT, seeded_pred["a_prior_fights"]),
            fighter_b=FighterEntry(predictor.resolve("Charles Oliveira"), "Charles Oliveira", ResolutionStatus.EXACT, seeded_pred["b_prior_fights"]),
            context=BoutContext("Lightweight", 5, True),
            prediction=seeded_pred,
            provenance=predictor.provenance,
        )
    )
    assert seeded.created is True

    events = make_events([("UFC P1 UI", "UFC_P1_UI", ev_date)])
    card = make_card([("Main card", "Featherweight", "Andre Fili", "Max Holloway", "")])

    def _assert_seeded_only() -> None:
        assert [r.forecast_id for r in ledger.list_forecasts()] == [seeded.record.forecast_id]
        assert len(ledger.list_events()) == 1
        assert len(ledger.list_matchups()) == 1

    st.cache_resource.clear()
    monkeypatch.setattr(sp.Predictor, "__init__", _temp_data_init)
    try:
        at = launch_app(
            events_df=events,
            cards_by_page={"UFC_P1_UI": card},
            enable_ledger="1",
            db_path=db_path,
            clock=clock,
        )
        sk = at.session_state["ledger_ui_state"]["recordable_slot_keys"][0]
        at.checkbox(key=f"ledger_sel_{sk}").set_value(True).run()

        # 1. Missing marker BEFORE preview -> rejected with actionable error, no preview opened.
        marker.unlink()
        click_key(at, "ledger_preview_btn")
        assert "ledger_pending_preview" not in at.session_state
        assert any("source_commit" in e.value.lower() and "missing" in e.value.lower() for e in at.error)
        _assert_seeded_only()

        # 2-5. Missing / empty / whitespace-only / invalid UTF-8 / mismatched AFTER preview -> rejected cleanly!
        post_preview_cases: list[tuple[bytes | None, str]] = [
            (None, "missing"),
            (b"", "empty or whitespace"),
            (b"   \n\t  ", "empty or whitespace"),
            (b"\xff\xfe\x00badutf8", "invalid utf-8"),
            (b"1111111111111111111111111111111111111111\n", "disagrees"),
        ]
        for bad_bytes, expected_msg in post_preview_cases:
            marker.write_bytes(valid_bytes)
            click_key(at, "ledger_preview_btn")
            assert "ledger_pending_preview" in at.session_state
            if bad_bytes is None:
                marker.unlink()
            else:
                marker.write_bytes(bad_bytes)
            click_key(at, "ledger_confirm_btn")
            assert not at.exception, at.exception
            assert "ledger_pending_preview" not in at.session_state
            assert any(expected_msg in e.value.lower() for e in at.error), [e.value for e in at.error]
            _assert_seeded_only()

        # 6. Unreadable marker via controlled filesystem mock -> controlled domain error, no crash.
        marker.write_bytes(valid_bytes)
        click_key(at, "ledger_preview_btn")
        assert "ledger_pending_preview" in at.session_state
        orig_read_bytes = Path.read_bytes

        def _deny_marker(self: Path) -> bytes:
            if self == marker:
                raise PermissionError("simulated unreadable SOURCE_COMMIT")
            return orig_read_bytes(self)

        monkeypatch.setattr(Path, "read_bytes", _deny_marker)
        try:
            click_key(at, "ledger_confirm_btn")
            assert not at.exception, at.exception
            assert "ledger_pending_preview" not in at.session_state
            assert any("could not read" in e.value.lower() or "simulated unreadable" in e.value.lower() for e in at.error)
            _assert_seeded_only()
        finally:
            monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)

        # 7. Restored valid marker -> fresh preview and confirmation succeed!
        marker.write_bytes(valid_bytes)
        click_key(at, "ledger_preview_btn")
        assert "ledger_pending_preview" in at.session_state
        click_key(at, "ledger_confirm_btn")
        assert len(ledger.list_forecasts()) == 2
    finally:
        st.cache_resource.clear()


# ------------------------------------------------------------------ 34. P2 AppTest: duplicate preview eligibility after cutoff
def test_ui_p2_duplicate_preview_preserves_original_eligibility_after_cutoff(
    launch_app, predictor, tmp_path: Path
):
    _, ev_date = safe_prospective_dates(predictor)
    cutoff_dt = datetime(ev_date.year, ev_date.month, ev_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1)
    clock = SteppableClock(cutoff_dt - timedelta(hours=3))
    db_path = tmp_path / "p2_dup_ui.sqlite3"
    ForecastLedger(db_path, clock=clock).initialize()

    events = make_events([("UFC Dup Preview", "UFC_Dup_Preview", ev_date)])
    card = make_card([
        ("Main card", "Featherweight", "Andre Fili", "Max Holloway", ""),
        ("Main card", "Lightweight", "Islam Makhachev", "Charles Oliveira", ""),
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Dup_Preview": card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    # Before cutoff: checkbox label distinguishes hypothetical new-forecast eligibility from preserved duplicate status.
    cb0_before = at.checkbox(key=f"ledger_sel_{rec_keys[0]}").label.lower()
    assert "if recorded as new: expected eligible" in cb0_before
    assert "existing duplicates keep preserved eligibility" in cb0_before

    # Record bout 0 BEFORE cutoff -> prospectively eligible.
    at.checkbox(key=f"ledger_sel_{rec_keys[0]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    click_key(at, "ledger_confirm_btn")
    ledger = ForecastLedger(db_path, clock=clock)
    orig = ledger.list_forecasts()[0]
    assert orig.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    # Advance clock PAST cutoff and preview the identical bout 0 again!
    clock.current = cutoff_dt + timedelta(hours=4)
    click_key(at, "ledger_preview_btn")
    # After cutoff: checkbox label clearly states hypothetical status if recorded as new vs preserved duplicate status.
    cb0_after = at.checkbox(key=f"ledger_sel_{rec_keys[0]}").label.lower()
    assert "if recorded as new: expected excluded" in cb0_after
    assert "existing duplicates keep preserved eligibility" in cb0_after
    pv = at.session_state["ledger_pending_preview"]
    assert pv.expected_duplicate_count == 1
    assert pv.expected_prospective_eligible_count == 1
    assert pv.expected_excluded_count == 0
    assert pv.expected_new_or_revised_excluded_count == 0
    # Must NOT show a misleading warning claiming it will be stored as excluded!
    assert not any("excluded from prospective evaluation" in w.value.lower() for w in at.warning)
    # Preview table displays original persisted UTC timestamp and preserved eligibility!
    pv_df = next(d.value for d in at.dataframe if "Original recorded (UTC)" in d.value.columns)
    assert pv_df.at[0, "Original recorded (UTC)"] == orig.recorded_at_utc
    assert "prospective_eligible" in pv_df.at[0, "Expected eligibility (preview)"]
    assert "no new revision will be created" in pv_df.at[0, "Expected ledger action"].lower()

    # Confirm duplicate after cutoff -> original eligible forecast preserved with ZERO eligibility-change warnings!
    click_key(at, "ledger_confirm_btn")
    last = at.session_state["ledger_last_result"]
    assert last.deduplicated_count == 1
    assert last.prospective_eligible_count == 1
    assert last.excluded_count == 0
    assert last.eligibility_changes == ()
    assert not any("eligibility differed from preview" in w.value.lower() for w in at.warning)
    assert ledger.list_forecasts() == [orig]

    # Mixed batch after cutoff: bout 0 (eligible duplicate) + bout 1 (new -> excluded)
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")
    pv_mix = at.session_state["ledger_pending_preview"]
    assert pv_mix.expected_duplicate_count == 1
    assert pv_mix.expected_new_count == 1
    assert pv_mix.expected_prospective_eligible_count == 1
    assert pv_mix.expected_excluded_count == 1
    assert pv_mix.expected_new_or_revised_excluded_count == 1
    # Warning mentions ONLY the new excluded bout (Islam Makhachev vs. Charles Oliveira), not the eligible duplicate!
    excl_warnings = [w.value for w in at.warning if "excluded from prospective evaluation" in w.value.lower()]
    assert len(excl_warnings) == 1
    assert "Islam Makhachev" in excl_warnings[0]
    assert "Andre Fili" not in excl_warnings[0]

    click_key(at, "ledger_confirm_btn")
    last_mix = at.session_state["ledger_last_result"]
    assert last_mix.deduplicated_count == 1 and last_mix.new_forecast_count == 1
    assert last_mix.prospective_eligible_count == 1 and last_mix.excluded_count == 1
    assert last_mix.eligibility_changes == ()


# ------------------------------------------------------------------ 35. P2 AppTest: bounded matchup revision history (>100 revisions)
def test_ui_p2_bounded_matchup_revision_history_over_100_and_read_only_navigation(
    launch_app, predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rec_dt, ev_date = safe_prospective_dates(predictor)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "p2_revs105_ui.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    prov = predictor.provenance
    assert prov is not None
    ev = EventRef("UFC Heavy Revisions", ev_date, event_source_ref="wikipedia:UFC_Heavy_Revs")

    # Seed 105 revisions for Matchup A and 3 revisions for Matchup B.
    for i in range(105):
        clock.advance(seconds=1)
        pa = 0.20 + i * 0.005
        ledger.record_forecast(
            ForecastSubmission(
                event=ev,
                fighter_a=FighterEntry("f_heavy_a", "Heavy Alpha", ResolutionStatus.EXACT, 10),
                fighter_b=FighterEntry("f_heavy_b", "Heavy Beta", ResolutionStatus.EXACT, 9),
                context=BoutContext("Lightweight", 5, True),
                prob_a=pa,
                prob_b=1.0 - pa,
                provenance=prov,
            )
        )
    for i in range(3):
        clock.advance(seconds=1)
        pa = 0.45 + i * 0.05
        ledger.record_forecast(
            ForecastSubmission(
                event=ev,
                fighter_a=FighterEntry("f_other_a", "Other Gamma", ResolutionStatus.EXACT, 6),
                fighter_b=FighterEntry("f_other_b", "Other Delta", ResolutionStatus.EXACT, 5),
                context=BoutContext("Featherweight", 3, False),
                prob_a=pa,
                prob_b=1.0 - pa,
                provenance=prov,
            )
        )

    ev_id = derive_event_id(ev_date, "UFC Heavy Revisions", "wikipedia:UFC_Heavy_Revs")
    mu_heavy = derive_matchup_id(ev_id, "f_heavy_a", "f_heavy_b")
    mu_other = derive_matchup_id(ev_id, "f_other_a", "f_other_b")
    heavy_head = ledger.get_latest_forecast(mu_heavy)
    other_head = ledger.get_latest_forecast(mu_other)
    assert heavy_head is not None and other_head is not None
    before_count = len(ledger.list_forecasts())
    assert before_count == 108

    # Guard: app.py MUST NOT call unbounded get_matchup_forecasts() during Forecast History rendering,
    # and MUST NOT perform any write transaction during history navigation!
    def _forbid_unbounded_chain(self, matchup_id: str):
        raise AssertionError("Forecast History UI must use bounded query_forecast_history, not get_matchup_forecasts")

    orig_tx = ForecastLedger._transaction

    def _forbid_writes(self, conn, *, immediate: bool):
        if immediate:
            raise AssertionError("History navigation must never acquire a write transaction")
        return orig_tx(self, conn, immediate=immediate)

    monkeypatch.setattr(ForecastLedger, "get_matchup_forecasts", _forbid_unbounded_chain)
    monkeypatch.setattr(ForecastLedger, "_transaction", _forbid_writes)

    at = launch_app(enable_ledger="1", db_path=db_path, clock=clock, load_upcoming=False)

    # Filter fighter to "Heavy Alpha" -> inspect Heavy Alpha vs Heavy Beta (105 revisions!)
    at.text_input(key="hist_fighter").set_value("Heavy Alpha").run()
    assert not at.exception, at.exception

    # Page 1 of revision chain: bounded to 25 rows (revs 105..81); ONLY rev 105 marked Current!
    rc1 = at.session_state["ledger_history_state"]["revision_chain"]
    assert rc1["matchup_id"] == mu_heavy
    assert rc1["total_revisions"] == 105
    assert rc1["page"] == 1 and rc1["total_pages"] == 5
    assert rc1["visible_revision_numbers"] == list(range(105, 80, -1))
    assert rc1["current_flags"] == [True] + [False] * 24
    chain_df_p1 = next(d.value for d in at.dataframe if "Supersedes" in d.value.columns)
    assert len(chain_df_p1) == 25
    assert "(Current)" in chain_df_p1.at[0, "Revision"]
    assert all("(Superseded" in v for v in chain_df_p1["Revision"].iloc[1:])

    # Middle page (page 3): bounded to 25 rows (revs 55..31); ALL marked Superseded!
    at.selectbox(key="hist_chain_page").select(3).run()
    rc3 = at.session_state["ledger_history_state"]["revision_chain"]
    assert rc3["page"] == 3
    assert rc3["visible_revision_numbers"] == list(range(55, 30, -1))
    assert rc3["current_flags"] == [False] * 25
    chain_df_p3 = next(d.value for d in at.dataframe if "Supersedes" in d.value.columns)
    assert len(chain_df_p3) == 25
    assert all("(Superseded" in v and "105" in v for v in chain_df_p3["Revision"])

    # Final page (page 5): bounded to 5 rows (revs 5..1); ALL marked Superseded, root rev 1 has "— (root)"!
    at.selectbox(key="hist_chain_page").select(5).run()
    rc5 = at.session_state["ledger_history_state"]["revision_chain"]
    assert rc5["page"] == 5
    assert rc5["visible_revision_numbers"] == [5, 4, 3, 2, 1]
    assert rc5["current_flags"] == [False] * 5
    chain_df_p5 = next(d.value for d in at.dataframe if "Supersedes" in d.value.columns)
    assert len(chain_df_p5) == 5
    assert chain_df_p5.at[4, "Supersedes"] == "— (root)"

    # Switch inspected matchup to Other Gamma vs Other Delta -> hist_chain_page MUST reset from 5 to 1!
    at.text_input(key="hist_fighter").set_value("").run()
    assert not at.exception, at.exception
    # Other Gamma's 3 revisions are newest, so other_head is top of page 1!
    at.selectbox(key="hist_inspect_forecast").select(other_head.forecast_id).run()
    rc_other = at.session_state["ledger_history_state"]["revision_chain"]
    assert rc_other["matchup_id"] == mu_other
    assert rc_other["page"] == 1 and rc_other["total_pages"] == 1
    assert rc_other["total_revisions"] == 3
    assert rc_other["visible_revision_numbers"] == [3, 2, 1]
    assert rc_other["current_flags"] == [True, False, False]

    # Confirm zero DB writes occurred throughout all history navigation!
    assert len(ledger.list_forecasts()) == before_count


# ------------------------------------------------------------------ 36. Ferreira alias recording, cohort & ledger preservation
WIKI_RODRIGUEZ_GARCIA_CARD = """==Fight card==
{{MMAevent}}
{{MMAevent card|Main card}}
{{MMAevent bout
|Featherweight
|[[Yair Rodríguez]]
|vs.
|[[Steve Garcia]]
|
|
|
|
}}
{{MMAevent bout
|Lightweight
|[[Carlos Diego Ferreira]]
|vs.
|[[MarQuel Mederos]]
|
|
|
|
}}
{{MMAevent card|Preliminary card|header=no}}
{{MMAevent bout
|Lightweight
|Zzyzx Notarealfighter
|vs.
|[[Andre Fili]]
|
|
|
|
}}
{{MMAevent end|notes=yes}}
"""


def test_ui_carlos_diego_ferreira_alias_preview_cohort_exact_persistence_and_ledger_preservation(
    launch_app, predictor, tmp_path: Path
):
    """End-to-end offline Streamlit recording test for Carlos Diego Ferreira -> Diego Ferreira."""
    from src.forecast_ledger import FighterCohort
    from src.upcoming import parse_fight_card

    diego_id = predictor.resolve("Diego Ferreira")
    mederos_id = predictor.resolve("MarQuel Mederos")
    direct = predictor.predict_ids(
        diego_id, mederos_id, weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    neutral = predictor.predict_ids(
        "new_carlosdiegoferreira", mederos_id, weight_class="Lightweight", scheduled_rounds=3, is_title=False,
    )
    assert direct["a_prior_fights"] > 0 and direct["b_prior_fights"] > 0

    rec_dt, safe_ev_date = safe_prospective_dates(predictor)
    ev_date = max(date(2027, 1, 16), safe_ev_date)
    clock = SteppableClock(rec_dt)
    db_path = tmp_path / "ferreira_alias_ledger.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    # Seed an existing prospective forecast in the temporary ledger to confirm preservation.
    seeded_a = predictor.resolve("Islam Makhachev")
    seeded_b = predictor.resolve("Charles Oliveira")
    seeded_pred = predictor.predict_ids(
        seeded_a, seeded_b, weight_class="Lightweight", scheduled_rounds=5, is_title=True,
    )
    seeded = ledger.record_forecast(
        ForecastSubmission.from_prediction(
            event=EventRef("UFC Existing Seeded", ev_date + timedelta(days=7), event_source_ref="wikipedia:UFC_Seeded"),
            fighter_a=FighterEntry(seeded_a, "Islam Makhachev", ResolutionStatus.EXACT, seeded_pred["a_prior_fights"]),
            fighter_b=FighterEntry(seeded_b, "Charles Oliveira", ResolutionStatus.EXACT, seeded_pred["b_prior_fights"]),
            context=BoutContext("Lightweight", 5, True),
            prediction=seeded_pred,
            provenance=predictor.provenance,
        )
    )
    assert seeded.created is True
    seeded_before = seeded.record

    parsed_card = parse_fight_card(WIKI_RODRIGUEZ_GARCIA_CARD)
    events = make_events([
        ("UFC Fight Night: Rodríguez vs. Garcia", "UFC_Fight_Night:_Rodríguez_vs._Garcia", ev_date),
    ])
    at = launch_app(
        events_df=events,
        cards_by_page={"UFC_Fight_Night:_Rodríguez_vs._Garcia": parsed_card},
        enable_ledger="1",
        db_path=db_path,
        clock=clock,
    )

    rec_keys = at.session_state["ledger_ui_state"]["recordable_slot_keys"]
    assert len(rec_keys) == 3

    # Bout #2 (index 1: Ferreira vs. Mederos) is in primary cohort; bout #3 (index 2) is unknown-external.
    cb_ferreira = at.checkbox(key=f"ledger_sel_{rec_keys[1]}").label
    cb_unknown = at.checkbox(key=f"ledger_sel_{rec_keys[2]}").label
    assert "Diego Ferreira vs. MarQuel Mederos" in cb_ferreira
    assert "Lightweight · 3 rds" in cb_ferreira
    assert "title" not in cb_ferreira.lower()
    assert "unknown-external" not in cb_ferreira.lower()
    assert "if recorded as new: expected eligible" in cb_ferreira.lower()
    assert "existing duplicates keep preserved eligibility" in cb_ferreira.lower()
    assert "unknown-external cohort" in cb_unknown.lower()

    # Select Ferreira vs. Mederos and open recording preview.
    at.checkbox(key=f"ledger_sel_{rec_keys[1]}").set_value(True).run()
    click_key(at, "ledger_preview_btn")

    pv = at.session_state["ledger_pending_preview"]
    assert pv is not None
    assert len(pv.items) == 1
    assert pv.expected_new_count == 1
    assert pv.expected_prospective_eligible_count == 1
    assert pv.unknown_external_count == 0
    item = pv.items[0]
    assert item.preview.fighter_a_id == diego_id
    assert item.preview.fighter_b_id == mederos_id
    assert item.preview.matchup_cohort is MatchupCohort.KNOWN_WITH_HISTORY
    assert item.preview.expected_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    # Preview table visibly explains the alias match and primary cohort classification.
    pv_df = next(d.value for d in at.dataframe if "Fighter matching" in d.value.columns)
    assert "alias" in pv_df.at[0, "Fighter matching"].lower()
    assert "Diego Ferreira" in pv_df.at[0, "Fighter matching"]
    assert pv_df.at[0, "Context"] == "Lightweight · 3 rds"
    assert "primary" in pv_df.at[0, "Cohort"].lower()

    # Confirm & persist to the temporary ledger.
    clock.advance(minutes=5)
    click_key(at, "ledger_confirm_btn")
    assert "ledger_pending_preview" not in at.session_state
    last = at.session_state["ledger_last_result"]
    assert last.new_forecast_count == 1
    assert last.prospective_eligible_count == 1
    assert last.unknown_external_count == 0

    all_recs = ledger.list_forecasts()
    assert len(all_recs) == 2

    # Pre-existing forecast in the temporary ledger is preserved verbatim.
    by_id = {r.forecast_id: r for r in all_recs}
    assert by_id[seeded_before.forecast_id] == seeded_before

    # Newly persisted Ferreira vs. Mederos forecast has exact historical ID, cohort, context, and IEEE-754 probabilities.
    rec = next(r for r in all_recs if r.forecast_id != seeded_before.forecast_id)
    assert rec.fighter_a_id == diego_id
    assert rec.fighter_b_id == mederos_id
    assert rec.fighter_a_name == "Diego Ferreira"
    assert rec.fighter_b_name == "MarQuel Mederos"
    assert rec.fighter_a_resolution_status is ResolutionStatus.ALIAS
    assert rec.fighter_b_resolution_status is ResolutionStatus.EXACT
    assert "alias" in (rec.fighter_a_resolution_reason or "").lower()
    assert rec.fighter_a_prior_fights == direct["a_prior_fights"]
    assert rec.fighter_b_prior_fights == direct["b_prior_fights"]
    assert rec.fighter_a_history_cohort is FighterCohort.KNOWN_WITH_HISTORY
    assert rec.fighter_b_history_cohort is FighterCohort.KNOWN_WITH_HISTORY
    assert rec.matchup_cohort is MatchupCohort.KNOWN_WITH_HISTORY
    assert (rec.weight_class, rec.scheduled_rounds, rec.is_title) == ("Lightweight", 3, False)
    assert rec.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    # Full-precision equality against direct Predictor inference using the roster IDs.
    assert rec.prob_a == direct["prob_a"]
    assert rec.prob_b == direct["prob_b"]
    assert rec.prob_a != neutral["prob_a"]
    assert rec.method_overall == direct["method"]["overall"]
    assert rec.joint_a == direct["method"]["A"]
    assert rec.joint_b == direct["method"]["B"]
    assert rec.given_a_wins == direct["method"]["given_A_wins"]
    assert rec.given_b_wins == direct["method"]["given_B_wins"]
    assert rec.round_distance_prob == direct["method"]["rounds"]["distance"]
    assert rec.round_probs == tuple(direct["method"]["rounds"]["by_round"])
