"""M5A.2b: Service and ledger unit/integration tests for local outcome settlement and corrections.

Uses temporary SQLite databases and synthetic fixtures exclusively; isolates ledger
environment variables and never accesses data/local/, production backups, committed
models, or external networks.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import threading

import pytest

from src.forecast_ledger import (
    DEFAULT_LEDGER_PATH,
    SCHEMA_VERSION,
    ArtifactDigest,
    BoutContext,
    EventRef,
    FighterEntry,
    ForecastLedger,
    ForecastSubmission,
    LedgerError,
    LedgerNotInitializedError,
    LedgerState,
    MatchupNotFoundError,
    ModelProvenance,
    OutcomeStatus,
    OutcomeSubmission,
    OutcomeValidationError,
    SchemaVersionError,
    SettlementTemporalPolicy,
    StaleOutcomeConflictError,
    UnsupportedSchemaVersionError,
    evaluate_outcome_temporal_guard,
)
from src.identity import ResolutionStatus
from src.local_ledger import LOCAL_LEDGER_ENABLE_ENV, LOCAL_LEDGER_PATH_ENV
from src.outcome_settlement import (
    OutcomeSettlementService,
    SettlementAction,
    SettlementDraft,
    StaleSettlementPreviewError,
    compute_draft_digest,
    format_outcome_summary,
    format_settlement_category,
)


# ------------------------------------------------------------------ helpers
class SteppableClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


@pytest.fixture(autouse=True)
def _isolate_ledger_env(monkeypatch: pytest.MonkeyPatch):
    """Ensure local ledger environment variables are always isolated during tests."""
    before_default = DEFAULT_LEDGER_PATH.exists()
    monkeypatch.delenv(LOCAL_LEDGER_ENABLE_ENV, raising=False)
    monkeypatch.delenv(LOCAL_LEDGER_PATH_ENV, raising=False)
    yield
    assert DEFAULT_LEDGER_PATH.exists() == before_default


def _prov() -> ModelProvenance:
    return ModelProvenance(
        model_artifact_fingerprint="a" * 64,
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
    event: EventRef | None = None,
    fa_id: str = "f_001",
    fa_name: str = "Fighter Alpha",
    fb_id: str = "f_002",
    fb_name: str = "Fighter Beta",
    wc: str = "Lightweight",
    rounds: int = 3,
    is_title: bool = False,
    prob_a: float = 0.625,
) -> ForecastSubmission:
    ev = event or EventRef(
        event_name="UFC Synthetic 400",
        scheduled_date="2026-12-20",
        event_start_utc=None,
        event_source_ref="wikipedia:UFC_Synthetic_400",
    )
    pb = 1.0 - prob_a
    ga = {"KO/TKO": 0.25, "SUB": 0.45, "DEC": 0.30}
    gb = {"KO/TKO": 0.50, "SUB": 0.15, "DEC": 0.35}
    ja = {m: prob_a * ga[m] for m in ("KO/TKO", "SUB", "DEC")}
    jb = {m: pb * gb[m] for m in ("KO/TKO", "SUB", "DEC")}
    ov = {m: ja[m] + jb[m] for m in ("KO/TKO", "SUB", "DEC")}
    dist = ov["DEC"]
    weights = (0.36, 0.27, 0.17, 0.11, 0.09) if rounds == 5 else (0.52, 0.32, 0.16)
    rprobs = tuple((1.0 - dist) * w for w in weights)
    return ForecastSubmission(
        event=ev,
        fighter_a=FighterEntry(fa_id, fa_name, ResolutionStatus.EXACT, 10),
        fighter_b=FighterEntry(fb_id, fb_name, ResolutionStatus.EXACT, 8),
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


def _make_ledger(
    tmp_path: Path,
    *,
    name: str = "settlement.sqlite3",
    start_utc: datetime | None = None,
) -> tuple[ForecastLedger, SteppableClock, tuple[bool, str, str | None]]:
    clock = SteppableClock(start_utc or datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / name
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    cfg_key = (True, str(db_path), None)
    return ledger, clock, cfg_key


# ------------------------------------------------------------------ 1. Missing & invalid ledger safety
def test_missing_uninitialized_and_invalid_ledgers_never_created_or_migrated(tmp_path: Path):
    # 1. Missing database
    missing_path = tmp_path / "missing_dir" / "ledger.sqlite3"
    missing_ledger = ForecastLedger(missing_path)
    missing_svc = OutcomeSettlementService(missing_ledger)
    assert missing_ledger.inspect_status().state is LedgerState.UNINITIALIZED
    with pytest.raises(LedgerNotInitializedError):
        missing_svc.list_events()
    assert not missing_path.exists() and not missing_path.parent.exists()

    # 2. v1 database requiring migration is never auto-migrated by settlement reads or writes
    v1_ledger, _, cfg_key = _make_ledger(tmp_path, name="v1_ledger.sqlite3")
    fr = v1_ledger.record_forecast(_sub())
    conn = sqlite3.connect(v1_ledger.db_path)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()
    assert v1_ledger.inspect_status().state is LedgerState.NEEDS_MIGRATION
    with pytest.raises(SchemaVersionError):
        OutcomeSettlementService(v1_ledger).list_events()
    assert v1_ledger.inspect_status().state is LedgerState.NEEDS_MIGRATION

    # 3. Corrupt non-SQLite file stays byte-for-byte untouched
    corrupt_path = tmp_path / "corrupt.sqlite3"
    corrupt_path.write_bytes(b"corrupt non-sqlite bytes")
    corrupt_ledger = ForecastLedger(corrupt_path)
    assert corrupt_ledger.inspect_status().state is LedgerState.INACCESSIBLE
    with pytest.raises(sqlite3.DatabaseError):
        OutcomeSettlementService(corrupt_ledger).list_events()
    assert corrupt_path.read_bytes() == b"corrupt non-sqlite bytes"

    # 4. Newer unsupported schema version (v3) fails loudly without modifying file
    newer_ledger, _, _ = _make_ledger(tmp_path, name="newer_v3.sqlite3")
    conn = sqlite3.connect(newer_ledger.db_path)
    try:
        conn.execute("UPDATE schema_meta SET schema_version = ?", (SCHEMA_VERSION + 1,))
        conn.commit()
    finally:
        conn.close()
    assert newer_ledger.inspect_status().state is LedgerState.UNSUPPORTED_VERSION
    with pytest.raises(UnsupportedSchemaVersionError):
        OutcomeSettlementService(newer_ledger).get_matchup_detail(fr.record.matchup_id)


# ------------------------------------------------------------------ 2. All 5 statuses, orientation independence, multi-revision forecasts
def test_first_settlement_all_five_statuses_and_forecast_preservation(tmp_path: Path):
    ledger, clock, cfg_key = _make_ledger(tmp_path)
    svc = OutcomeSettlementService(ledger)

    ev = EventRef("UFC All Five", "2026-12-20", event_source_ref="wikipedia:UFC_All_Five")
    f_win = ledger.record_forecast(_sub(event=ev, fa_id="f_01", fa_name="Alpha", fb_id="f_02", fb_name="Beta", rounds=5, is_title=True))
    # Reversed orientation second forecast revision on the SAME matchup!
    clock.advance(hours=1)
    f_win_rev2 = ledger.record_forecast(_sub(event=ev, fa_id="f_02", fa_name="Beta", fb_id="f_01", fb_name="Alpha", rounds=5, is_title=True, prob_a=0.41))
    assert f_win.record.matchup_id == f_win_rev2.record.matchup_id

    f_draw = ledger.record_forecast(_sub(event=ev, fa_id="f_03", fa_name="Gamma", fb_id="f_04", fb_name="Delta", rounds=3))
    f_nc = ledger.record_forecast(_sub(event=ev, fa_id="f_05", fa_name="Epsilon", fb_id="f_06", fb_name="Zeta", rounds=3))
    f_cancel = ledger.record_forecast(_sub(event=ev, fa_id="f_07", fa_name="Eta", fb_id="f_08", fb_name="Theta", rounds=3))
    f_repl_orig = ledger.record_forecast(_sub(event=ev, fa_id="f_09", fa_name="Iota", fb_id="f_10", fb_name="Kappa", rounds=3))
    f_repl_new = ledger.record_forecast(_sub(event=ev, fa_id="f_11", fa_name="Lambda", fb_id="f_09", fb_name="Iota", rounds=3))  # reversed shared fighter!

    forecasts_before = ledger.list_forecasts()

    # Early (pre-event) cancellation and opponent_replaced succeed!
    d_cancel = SettlementDraft(
        event_id=f_cancel.record.event_id,
        matchup_id=f_cancel.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.CANCELLED,
        source_ref="ufc:official_cancel_notice",
        notes="Fighter withdrew during fight week",
        verified_occurred=True,
    )
    p_cancel = svc.build_preview(draft=d_cancel, ledger_config_key=cfg_key)
    assert p_cancel.expected_action is SettlementAction.INITIAL_SETTLEMENT
    assert p_cancel.expected_head_outcome_id is None
    assert p_cancel.temporal_guard.policy is SettlementTemporalPolicy.PRE_EVENT_NON_COMPETITIVE
    r_cancel = svc.commit_preview(p_cancel, current_config_key=cfg_key, current_draft=d_cancel)
    assert r_cancel.write_result.created is True
    assert r_cancel.write_result.record.outcome_status is OutcomeStatus.CANCELLED
    assert format_settlement_category(r_cancel.write_result.record) == "Cancelled"

    d_repl = SettlementDraft(
        event_id=f_repl_orig.record.event_id,
        matchup_id=f_repl_orig.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.OPPONENT_REPLACED,
        replacement_matchup_id=f_repl_new.record.matchup_id,
        source_ref="ufc:short_notice_replacement",
        verified_occurred=True,
    )
    p_repl = svc.build_preview(draft=d_repl, ledger_config_key=cfg_key)
    assert p_repl.proposed_replacement_summary is not None
    r_repl = svc.commit_preview(p_repl, current_config_key=cfg_key, current_draft=d_repl)
    assert r_repl.write_result.record.outcome_status is OutcomeStatus.OPPONENT_REPLACED
    assert r_repl.write_result.record.replacement_matchup_id == f_repl_new.record.matchup_id
    assert format_settlement_category(r_repl.write_result.record) == "Opponent replaced"

    # Advance past UTC elapsed boundary (2026-12-21T00:00:00Z) to settle competitive results.
    clock.current = datetime(2026, 12, 21, 1, 0, 0, tzinfo=timezone.utc)

    # 1. WIN on multi-revision reversed-orientation matchup (only ONE outcome row across both revisions!)
    d_win = SettlementDraft(
        event_id=f_win.record.event_id,
        matchup_id=f_win.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_01",
        outcome_method="SUB",
        end_round=4,
        source_ref="ufcstats:fight_400_main",
        notes="Rear-naked choke",
        verified_occurred=True,
    )
    p_win = svc.build_preview(draft=d_win, ledger_config_key=cfg_key)
    assert p_win.forecast_revision_count == 2
    assert p_win.has_mixed_orientation is True
    assert p_win.expected_head_forecast_id == f_win_rev2.record.forecast_id
    r_win = svc.commit_preview(p_win, current_config_key=cfg_key, current_draft=d_win)
    oc_win = r_win.write_result.record
    assert oc_win.revision_number == 1
    assert oc_win.winner_fighter_id == "f_01"
    assert oc_win.winner_side_for(f_win.record) == "A"
    assert oc_win.winner_side_for(f_win_rev2.record) == "B"
    assert len(ledger.get_matchup_outcomes(f_win.record.matchup_id)) == 1

    # 2. DRAW
    d_draw = SettlementDraft(
        event_id=f_draw.record.event_id,
        matchup_id=f_draw.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.DRAW,
        outcome_method="DEC",
        end_round=3,
        source_ref="ufcstats:fight_400_draw",
        verified_occurred=True,
    )
    r_draw = svc.commit_preview(svc.build_preview(draft=d_draw, ledger_config_key=cfg_key), current_config_key=cfg_key, current_draft=d_draw)
    assert r_draw.write_result.record.outcome_status is OutcomeStatus.DRAW
    assert r_draw.write_result.record.winner_fighter_id is None

    # 3. NO_CONTEST (end_round allowed even with outcome_method=None)
    d_nc = SettlementDraft(
        event_id=f_nc.record.event_id,
        matchup_id=f_nc.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.NO_CONTEST,
        outcome_method=None,
        end_round=1,
        source_ref="ufcstats:fight_400_nc",
        notes="Accidental eye poke",
        verified_occurred=True,
    )
    r_nc = svc.commit_preview(svc.build_preview(draft=d_nc, ledger_config_key=cfg_key), current_config_key=cfg_key, current_draft=d_nc)
    assert r_nc.write_result.record.outcome_status is OutcomeStatus.NO_CONTEST
    assert r_nc.write_result.record.end_round == 1

    # Event settlement counts distinguish pending, completed, cancelled, and replaced accurately!
    ev_counts = svc.list_events()
    assert len(ev_counts) == 1
    s = ev_counts[0]
    assert s.total_matchups == 6
    assert s.pending_count == 1  # f_repl_new still pending
    assert s.settled_count == 5
    assert s.completed_count == 3
    assert s.cancelled_count == 1
    assert s.replaced_count == 1

    # Filtered matchup pages work accurately
    pending_page = svc.list_event_matchups(s.event.event_id, status_filter="pending")
    assert pending_page.total_count == 1
    assert [e.matchup.matchup_id for e in pending_page.entries] == [f_repl_new.record.matchup_id]

    settled_page = svc.list_event_matchups(s.event.event_id, status_filter="settled", limit=2, offset=0)
    assert settled_page.total_count == 5
    assert len(settled_page.entries) == 2

    # Every single original forecast field is preserved verbatim!
    assert ledger.list_forecasts() == forecasts_before


# ------------------------------------------------------------------ 3. Validation permutations
def test_validation_winner_source_method_round_replacement_and_verification(tmp_path: Path):
    ledger, clock, cfg_key = _make_ledger(tmp_path)
    svc = OutcomeSettlementService(ledger)

    ev1 = EventRef("UFC Val 1", "2026-12-20", event_source_ref="wikipedia:UFC_Val_1")
    ev2 = EventRef("UFC Val 2", "2026-12-27", event_source_ref="wikipedia:UFC_Val_2")
    fr_3rd = ledger.record_forecast(_sub(event=ev1, fa_id="f_a", fa_name="A", fb_id="f_b", fb_name="B", rounds=3))
    fr_5rd = ledger.record_forecast(_sub(event=ev1, fa_id="f_c", fa_name="C", fb_id="f_d", fb_name="D", rounds=5, is_title=True))
    fr_other_ev = ledger.record_forecast(_sub(event=ev2, fa_id="f_a", fa_name="A", fb_id="f_e", fb_name="E", rounds=3))

    clock.current = datetime(2026, 12, 28, 12, 0, 0, tzinfo=timezone.utc)
    ev1_id = fr_3rd.record.event_id
    mu3 = fr_3rd.record.matchup_id
    mu5 = fr_5rd.record.matchup_id

    def _draft(matchup_id=mu3, **kw) -> SettlementDraft:
        base = dict(
            event_id=ev1_id,
            matchup_id=matchup_id,
            is_correction=False,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_a" if matchup_id == mu3 else "f_c",
            outcome_method="KO/TKO",
            end_round=1,
            replacement_matchup_id=None,
            source_ref="ufcstats:val_ref",
            correction_reason=None,
            notes=None,
            verified_occurred=True,
        )
        base.update(kw)
        return SettlementDraft(**base)

    # Nonexistent matchup
    with pytest.raises(MatchupNotFoundError):
        svc.build_preview(draft=_draft(matchup_id="mu_does_not_exist"), ledger_config_key=cfg_key)

    # Event mismatch
    with pytest.raises(OutcomeValidationError, match="belongs to event"):
        svc.build_preview(draft=_draft(event_id=fr_other_ev.record.event_id), ledger_config_key=cfg_key)

    # Missing status / unverified operator confirmation
    with pytest.raises(OutcomeValidationError, match="Select an outcome status"):
        svc.build_preview(draft=_draft(outcome_status=None), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="Explicit operator confirmation"):
        svc.build_preview(draft=_draft(verified_occurred=False), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="Explicit operator confirmation"):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.CANCELLED, winner_fighter_id=None, outcome_method=None, end_round=None, verified_occurred=False),
            ledger_config_key=cfg_key,
        )

    # Winner validation
    with pytest.raises(OutcomeValidationError, match="required"):
        svc.build_preview(draft=_draft(winner_fighter_id=None), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="not a participant"):
        svc.build_preview(draft=_draft(winner_fighter_id="f_intruder"), ledger_config_key=cfg_key)
    for non_win in (OutcomeStatus.DRAW, OutcomeStatus.NO_CONTEST, OutcomeStatus.CANCELLED, OutcomeStatus.OPPONENT_REPLACED):
        with pytest.raises(OutcomeValidationError, match="must be None"):
            svc.build_preview(
                draft=_draft(outcome_status=non_win, winner_fighter_id="f_a", outcome_method=None, end_round=None),
                ledger_config_key=cfg_key,
            )

    # Source validation
    for bad_src in ("", "   ", "...", "---", "x"):
        with pytest.raises(OutcomeValidationError):
            svc.build_preview(draft=_draft(source_ref=bad_src), ledger_config_key=cfg_key)

    # Method & round combinations + scheduled_rounds limits
    with pytest.raises(OutcomeValidationError, match="exceeds scheduled_rounds"):
        svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method="KO/TKO", end_round=4), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="exceeds scheduled_rounds"):
        svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method="DEC", end_round=5), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="outcome_method is required"):
        svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method=None, end_round=2), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="incompatible with outcome_method 'DEC'"):
        svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method="DEC", end_round=1), ledger_config_key=cfg_key)
    with pytest.raises(OutcomeValidationError, match="incompatible with outcome_method 'DEC'"):
        svc.build_preview(draft=_draft(matchup_id=mu5, outcome_method="DEC", end_round=2), ledger_config_key=cfg_key)
    # Valid technical & full-distance decisions pass
    assert svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method="DEC", end_round=2), ledger_config_key=cfg_key) is not None
    assert svc.build_preview(draft=_draft(matchup_id=mu3, outcome_method="DEC", end_round=3), ledger_config_key=cfg_key) is not None
    assert svc.build_preview(draft=_draft(matchup_id=mu5, outcome_method="DEC", end_round=3), ledger_config_key=cfg_key) is not None
    assert svc.build_preview(draft=_draft(matchup_id=mu5, outcome_method="DEC", end_round=5), ledger_config_key=cfg_key) is not None
    # Bool / out-of-range end_round rejected
    with pytest.raises(OutcomeValidationError):
        svc.build_preview(draft=_draft(end_round=True), ledger_config_key=cfg_key)  # type: ignore[arg-type]
    with pytest.raises(OutcomeValidationError):
        svc.build_preview(draft=_draft(end_round=0), ledger_config_key=cfg_key)

    # Draw & No Contest method rules
    for bad_draw_m in ("KO/TKO", "SUB", "DQ"):
        with pytest.raises(OutcomeValidationError, match="not valid for outcome_status 'draw'"):
            svc.build_preview(
                draft=_draft(outcome_status=OutcomeStatus.DRAW, winner_fighter_id=None, outcome_method=bad_draw_m, end_round=2),
                ledger_config_key=cfg_key,
            )
    for bad_nc_m in ("KO/TKO", "SUB", "DEC", "DQ"):
        with pytest.raises(OutcomeValidationError, match="not valid for outcome_status 'no_contest'"):
            svc.build_preview(
                draft=_draft(outcome_status=OutcomeStatus.NO_CONTEST, winner_fighter_id=None, outcome_method=bad_nc_m, end_round=1),
                ledger_config_key=cfg_key,
            )
    # Cancelled / opponent_replaced reject method and round
    for non_comp in (OutcomeStatus.CANCELLED, OutcomeStatus.OPPONENT_REPLACED):
        with pytest.raises(OutcomeValidationError):
            svc.build_preview(
                draft=_draft(outcome_status=non_comp, winner_fighter_id=None, outcome_method="OTHER", end_round=None),
                ledger_config_key=cfg_key,
            )
        with pytest.raises(OutcomeValidationError):
            svc.build_preview(
                draft=_draft(outcome_status=non_comp, winner_fighter_id=None, outcome_method=None, end_round=1),
                ledger_config_key=cfg_key,
            )

    # Replacement matchup validation
    with pytest.raises(OutcomeValidationError, match="cannot equal matchup_id"):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.OPPONENT_REPLACED, winner_fighter_id=None, outcome_method=None, end_round=None, replacement_matchup_id=mu3),
            ledger_config_key=cfg_key,
        )
    with pytest.raises(MatchupNotFoundError):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.OPPONENT_REPLACED, winner_fighter_id=None, outcome_method=None, end_round=None, replacement_matchup_id="mu_missing"),
            ledger_config_key=cfg_key,
        )
    with pytest.raises(OutcomeValidationError, match="exactly one"):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.OPPONENT_REPLACED, winner_fighter_id=None, outcome_method=None, end_round=None, replacement_matchup_id=mu5),
            ledger_config_key=cfg_key,
        )
    with pytest.raises(OutcomeValidationError, match="same event"):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.OPPONENT_REPLACED, winner_fighter_id=None, outcome_method=None, end_round=None, replacement_matchup_id=fr_other_ev.record.matchup_id),
            ledger_config_key=cfg_key,
        )
    with pytest.raises(OutcomeValidationError, match="only permitted when outcome_status is 'opponent_replaced'"):
        svc.build_preview(
            draft=_draft(outcome_status=OutcomeStatus.CANCELLED, winner_fighter_id=None, outcome_method=None, end_round=None, replacement_matchup_id=mu5),
            ledger_config_key=cfg_key,
        )

    # Ledger layer enforces these rules even if service is bypassed!
    with pytest.raises(OutcomeValidationError, match="exceeds scheduled_rounds"):
        ledger.record_outcome(
            OutcomeSubmission(mu3, OutcomeStatus.WIN, "ufcstats:direct", winner_fighter_id="f_a", outcome_method="KO/TKO", end_round=4),
            enforce_scheduled_rounds=True,
        )


# ------------------------------------------------------------------ 4. Temporal safeguards (date-only, explicit start, ambiguous, lock-time)
def test_temporal_safeguards_date_only_explicit_start_ambiguous_and_in_tx_clock(tmp_path: Path):
    ledger, clock, cfg_key = _make_ledger(tmp_path)
    svc = OutcomeSettlementService(ledger)

    # Event 1: Date-only scheduled 2026-12-20 (eligibility cutoff is 2026-12-19T00:00:00Z;
    # competitive settlement earliest is 2026-12-21T00:00:00Z!)
    ev_date_only = EventRef("UFC Date Only", "2026-12-20", event_start_utc=None, event_source_ref="wikipedia:DateOnly")
    fr_do = ledger.record_forecast(_sub(event=ev_date_only, fa_id="f_1", fa_name="One", fb_id="f_2", fb_name="Two"))

    # Event 2: Explicit start 2026-12-20T22:00:00+00:00
    ev_explicit = EventRef(
        "UFC Explicit",
        "2026-12-20",
        event_start_utc="2026-12-20T22:00:00+00:00",
        event_source_ref="wikipedia:Explicit",
    )
    fr_ex = ledger.record_forecast(_sub(event=ev_explicit, fa_id="f_3", fa_name="Three", fb_id="f_4", fb_name="Four"))

    # Event 3: Explicit start crossing UTC midnight: scheduled 2026-12-20, starts 2026-12-21T02:00:00+00:00
    ev_cross = EventRef(
        "UFC Midnight Cross",
        "2026-12-20",
        event_start_utc="2026-12-21T02:00:00+00:00",
        event_source_ref="wikipedia:MidnightCross",
    )
    fr_cr = ledger.record_forecast(_sub(event=ev_cross, fa_id="f_5", fa_name="Five", fb_id="f_6", fb_name="Six"))

    # 1. Date-only boundaries:
    # After forecast eligibility cutoff (2026-12-19T12:00Z) MUST STILL REJECT competitive outcomes!
    for ts in (
        datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 20, 0, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 20, 23, 59, 59, tzinfo=timezone.utc),
    ):
        clock.current = ts
        for comp_status, winner in (
            (OutcomeStatus.WIN, "f_1"),
            (OutcomeStatus.DRAW, None),
            (OutcomeStatus.NO_CONTEST, None),
        ):
            with pytest.raises(OutcomeValidationError, match="elapsed in UTC"):
                svc.build_preview(
                    draft=SettlementDraft(
                        event_id=fr_do.record.event_id,
                        matchup_id=fr_do.record.matchup_id,
                        is_correction=False,
                        outcome_status=comp_status,
                        winner_fighter_id=winner,
                        source_ref="ufcstats:premature",
                        verified_occurred=True,
                    ),
                    ledger_config_key=cfg_key,
                )

    # Exact UTC date-elapsed boundary 2026-12-21T00:00:00+00:00 -> ALLOWED!
    clock.current = datetime(2026, 12, 21, 0, 0, 0, tzinfo=timezone.utc)
    p_do = svc.build_preview(
        draft=SettlementDraft(
            event_id=fr_do.record.event_id,
            matchup_id=fr_do.record.matchup_id,
            is_correction=False,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_1",
            outcome_method="DEC",
            end_round=3,
            source_ref="ufcstats:date_only_ok",
            verified_occurred=True,
        ),
        ledger_config_key=cfg_key,
    )
    assert p_do.temporal_guard.policy is SettlementTemporalPolicy.DATE_ONLY_UTC_ELAPSED

    # If clock moves backward before commit, in-transaction authoritative UTC guard STILL rejects!
    clock.current = datetime(2026, 12, 20, 23, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(OutcomeValidationError, match="elapsed in UTC"):
        svc.commit_preview(
            p_do,
            current_config_key=cfg_key,
            current_draft=SettlementDraft(
                event_id=fr_do.record.event_id,
                matchup_id=fr_do.record.matchup_id,
                is_correction=False,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_1",
                outcome_method="DEC",
                end_round=3,
                source_ref="ufcstats:date_only_ok",
                verified_occurred=True,
            ),
        )
    assert ledger.get_latest_outcome(fr_do.record.matchup_id) is None

    # 2. Explicit start-time boundaries:
    clock.current = datetime(2026, 12, 20, 21, 59, 59, tzinfo=timezone.utc)
    with pytest.raises(OutcomeValidationError, match="explicit event start"):
        svc.build_preview(
            draft=SettlementDraft(
                event_id=fr_ex.record.event_id,
                matchup_id=fr_ex.record.matchup_id,
                is_correction=False,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_3",
                source_ref="ufcstats:ex_early",
                verified_occurred=True,
            ),
            ledger_config_key=cfg_key,
        )
    clock.current = datetime(2026, 12, 20, 22, 0, 0, tzinfo=timezone.utc)
    p_ex = svc.build_preview(
        draft=SettlementDraft(
            event_id=fr_ex.record.event_id,
            matchup_id=fr_ex.record.matchup_id,
            is_correction=False,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_3",
            outcome_method="KO/TKO",
            end_round=1,
            source_ref="ufcstats:ex_ok",
            verified_occurred=True,
        ),
        ledger_config_key=cfg_key,
    )
    assert p_ex.temporal_guard.policy is SettlementTemporalPolicy.EXPLICIT_EVENT_START_UTC

    # 3. Cross-midnight explicit start: 2026-12-21T00:30Z rejected; 02:00Z allowed!
    clock.current = datetime(2026, 12, 21, 0, 30, 0, tzinfo=timezone.utc)
    with pytest.raises(OutcomeValidationError, match="explicit event start"):
        svc.build_preview(
            draft=SettlementDraft(
                event_id=fr_cr.record.event_id,
                matchup_id=fr_cr.record.matchup_id,
                is_correction=False,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_5",
                source_ref="ufcstats:cr_early",
                verified_occurred=True,
            ),
            ledger_config_key=cfg_key,
        )
    clock.current = datetime(2026, 12, 21, 2, 0, 0, tzinfo=timezone.utc)
    assert svc.build_preview(
        draft=SettlementDraft(
            event_id=fr_cr.record.event_id,
            matchup_id=fr_cr.record.matchup_id,
            is_correction=False,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_5",
            source_ref="ufcstats:cr_ok",
            verified_occurred=True,
        ),
        ledger_config_key=cfg_key,
    ).temporal_guard.allowed is True

    # 4. Ambiguous / untrustworthy / missing temporal metadata falls back conservatively
    g_naive = evaluate_outcome_temporal_guard(
        outcome_status=OutcomeStatus.WIN,
        scheduled_date_raw="2026-12-20",
        event_start_utc_raw="2026-12-20T18:00:00",  # naive -> untrustworthy
        now_utc=datetime(2026, 12, 20, 23, 0, 0, tzinfo=timezone.utc),
    )
    assert g_naive.allowed is False
    assert g_naive.policy is SettlementTemporalPolicy.CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME
    assert g_naive.earliest_allowed_utc == "2026-12-21T00:00:00+00:00"

    g_conflict = evaluate_outcome_temporal_guard(
        outcome_status=OutcomeStatus.WIN,
        scheduled_date_raw="2026-12-20",
        event_start_utc_raw="2026-12-20T18:00:00+00:00",
        forecast_event_starts_raw=("2026-12-20T18:00:00+00:00", "2026-12-21T03:00:00+00:00"),
        now_utc=datetime(2026, 12, 21, 1, 0, 0, tzinfo=timezone.utc),
    )
    assert g_conflict.allowed is False
    assert g_conflict.policy is SettlementTemporalPolicy.CONSERVATIVE_FALLBACK_AMBIGUOUS_TIME
    assert g_conflict.earliest_allowed_utc == "2026-12-21T03:00:00+00:00"

    g_missing_date = evaluate_outcome_temporal_guard(
        outcome_status=OutcomeStatus.WIN,
        scheduled_date_raw=None,
        event_start_utc_raw=None,
        now_utc=datetime(2026, 12, 25, 0, 0, 0, tzinfo=timezone.utc),
    )
    assert g_missing_date.allowed is False


# ------------------------------------------------------------------ 5. Concurrency safety, stale previews, competing connections
def test_concurrency_expected_absent_vs_unset_stale_preview_and_competing_connections(tmp_path: Path):
    ledger_a, clock_a, cfg_key = _make_ledger(tmp_path, name="race.sqlite3")
    clock_b = SteppableClock(datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc))
    ledger_b = ForecastLedger(ledger_a.db_path, clock=clock_b)

    ev = EventRef("UFC Race", "2026-12-20", event_source_ref="wikipedia:UFC_Race")
    fr1 = ledger_a.record_forecast(_sub(event=ev, fa_id="f_1", fa_name="One", fb_id="f_2", fb_name="Two"))
    fr2 = ledger_a.record_forecast(_sub(event=ev, fa_id="f_3", fa_name="Three", fb_id="f_4", fb_name="Four"))
    fr3 = ledger_a.record_forecast(_sub(event=ev, fa_id="f_5", fa_name="Five", fb_id="f_6", fb_name="Six"))

    clock_a.current = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    svc_a = OutcomeSettlementService(ledger_a)
    svc_b = OutcomeSettlementService(ledger_b)

    # A. Distinguish expected absent outcome (None) from unspecified expectation (omitted / _UNSET):
    sub1 = OutcomeSubmission(
        matchup_id=fr1.record.matchup_id,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_1",
        outcome_method="KO/TKO",
        end_round=1,
        source_ref="ufcstats:race_1",
    )
    first = ledger_a.record_outcome(sub1, expected_head_outcome_id=None, enforce_temporal_safeguards=True)
    assert first.created is True

    # Retrying with unspecified expectation preserves existing idempotency!
    idem = ledger_b.record_outcome(sub1)
    assert idem.created is False and idem.deduplicated is True
    assert idem.record.outcome_id == first.record.outcome_id

    # Retrying with EXPLICIT expected_head_outcome_id=None MUST fail with StaleOutcomeConflictError!
    with pytest.raises(StaleOutcomeConflictError) as exc_info:
        ledger_b.record_outcome(sub1, expected_head_outcome_id=None, enforce_temporal_safeguards=True)
    assert exc_info.value.conflict_kind == "outcome_head"
    assert exc_info.value.expected_head_outcome_id is None
    assert exc_info.value.actual_head_outcome_id == first.record.outcome_id

    # B. Stale preview rejection when another session records a new forecast revision!
    d2 = SettlementDraft(
        event_id=fr2.record.event_id,
        matchup_id=fr2.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_3",
        outcome_method="SUB",
        end_round=2,
        source_ref="ufcstats:race_2",
        verified_occurred=True,
    )
    p2 = svc_a.build_preview(draft=d2, ledger_config_key=cfg_key)
    # Session B records forecast revision 2 (changed context / probability)
    ledger_b.record_forecast(_sub(event=ev, fa_id="f_3", fa_name="Three", fb_id="f_4", fb_name="Four", rounds=5, prob_a=0.55))
    with pytest.raises(StaleSettlementPreviewError, match="newer forecast revision"):
        svc_a.commit_preview(p2, current_config_key=cfg_key, current_draft=d2)
    # Even direct ledger write with stale expected_head_forecast_id fails inside SQLite tx!
    with pytest.raises(StaleOutcomeConflictError) as fc_err:
        ledger_a.record_outcome(
            p2.proposed_submission,
            expected_head_outcome_id=p2.expected_head_outcome_id,
            expected_head_forecast_id=p2.expected_head_forecast_id,
            enforce_temporal_safeguards=True,
            enforce_correction_policy=True,
            enforce_scheduled_rounds=True,
        )
    assert fc_err.value.conflict_kind == "forecast_head"
    assert ledger_a.get_latest_outcome(fr2.record.matchup_id) is None

    # C. Preview invalidation when form input or config changes
    d2_changed = SettlementDraft(**{**d2.__dict__, "source_ref": "ufcstats:edited"})
    valid, reasons = svc_a.validate_pending_preview(p2, current_config_key=cfg_key, current_draft=d2_changed, check_ledger_state=False)
    assert valid is False and any("inputs changed" in r.lower() for r in reasons)
    assert compute_draft_digest(d2) != compute_draft_digest(d2_changed)

    # D. Two independent ledger connections competing concurrently to settle the SAME matchup!
    d3_a = SettlementDraft(
        event_id=fr3.record.event_id,
        matchup_id=fr3.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_5",
        outcome_method="KO/TKO",
        end_round=1,
        source_ref="ufcstats:worker_a",
        verified_occurred=True,
    )
    d3_b = SettlementDraft(
        event_id=fr3.record.event_id,
        matchup_id=fr3.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_6",
        outcome_method="SUB",
        end_round=2,
        source_ref="ufcstats:worker_b",
        verified_occurred=True,
    )
    p3_a = svc_a.build_preview(draft=d3_a, ledger_config_key=cfg_key)
    p3_b = svc_b.build_preview(draft=d3_b, ledger_config_key=cfg_key)

    barrier = threading.Barrier(2)

    def _compete(worker_ledger: ForecastLedger, preview):
        barrier.wait()
        try:
            res = worker_ledger.record_outcome(
                preview.proposed_submission,
                expected_head_outcome_id=preview.expected_head_outcome_id,
                expected_head_forecast_id=preview.expected_head_forecast_id,
                enforce_temporal_safeguards=True,
                enforce_correction_policy=True,
                enforce_scheduled_rounds=True,
            )
            return ("ok", res)
        except StaleOutcomeConflictError as exc:
            return ("conflict", exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_res_a = pool.submit(_compete, ForecastLedger(ledger_a.db_path, clock=clock_a), p3_a)
        f_res_b = pool.submit(_compete, ForecastLedger(ledger_a.db_path, clock=clock_b), p3_b)
        outcomes = [f_res_a.result(), f_res_b.result()]

    assert sorted(tag for tag, _ in outcomes) == ["conflict", "ok"]
    assert len(ledger_a.get_matchup_outcomes(fr3.record.matchup_id)) == 1


# ------------------------------------------------------------------ 6. Corrections, no-op prevention, audit history & rollback
def test_corrections_noop_prevention_multiple_revisions_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ledger, clock, cfg_key = _make_ledger(tmp_path, name="corr.sqlite3")
    svc = OutcomeSettlementService(ledger)

    ev = EventRef("UFC Corrections", "2026-12-20", event_source_ref="wikipedia:UFC_Corr")
    fr = ledger.record_forecast(_sub(event=ev, fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", rounds=5, is_title=True))
    orig_forecasts = ledger.list_forecasts()

    clock.current = datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc)

    # Cannot initiate correction before any outcome exists
    with pytest.raises(OutcomeValidationError, match="no prior outcome"):
        svc.build_preview(
            draft=SettlementDraft(
                event_id=fr.record.event_id,
                matchup_id=fr.record.matchup_id,
                is_correction=True,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_1",
                source_ref="ufcstats:c0",
                correction_reason="No prior row",
                verified_occurred=True,
            ),
            ledger_config_key=cfg_key,
        )

    # Cannot supply correction_reason on initial settlement (rev 1)
    with pytest.raises(OutcomeValidationError, match="must not be set"):
        svc.build_preview(
            draft=SettlementDraft(
                event_id=fr.record.event_id,
                matchup_id=fr.record.matchup_id,
                is_correction=False,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_1",
                outcome_method="KO/TKO",
                end_round=2,
                source_ref="ufcstats:c1",
                correction_reason="Should not be allowed",
                verified_occurred=True,
            ),
            ledger_config_key=cfg_key,
        )

    # Rev 1: Initial settlement
    d1 = SettlementDraft(
        event_id=fr.record.event_id,
        matchup_id=fr.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_1",
        outcome_method="KO/TKO",
        end_round=2,
        source_ref="ufcstats:c1",
        notes="Initial entry",
        verified_occurred=True,
    )
    r1 = svc.commit_preview(svc.build_preview(draft=d1, ledger_config_key=cfg_key), current_config_key=cfg_key, current_draft=d1)
    oc1 = r1.write_result.record
    assert oc1.revision_number == 1 and oc1.supersedes_outcome_id is None

    # Cannot submit non-correction once settled
    with pytest.raises(OutcomeValidationError, match="already settled"):
        svc.build_preview(
            draft=SettlementDraft(**{**d1.__dict__, "end_round": 3}),
            ledger_config_key=cfg_key,
        )

    # Correction requires meaningful nonblank correction_reason
    for bad_reason in (None, "", "   ", "...", "a", "12"):
        with pytest.raises(OutcomeValidationError, match="correction_reason"):
            svc.build_preview(
                draft=SettlementDraft(
                    event_id=fr.record.event_id,
                    matchup_id=fr.record.matchup_id,
                    is_correction=True,
                    outcome_status=OutcomeStatus.WIN,
                    winner_fighter_id="f_1",
                    outcome_method="KO/TKO",
                    end_round=3,
                    source_ref="ufcstats:c1",
                    notes="Initial entry",
                    correction_reason=bad_reason,
                    verified_occurred=True,
                ),
                ledger_config_key=cfg_key,
            )

    # No-op correction prevention: changing ONLY correction_reason (or whitespace) MUST be rejected!
    with pytest.raises(OutcomeValidationError, match="no-op correction"):
        svc.build_preview(
            draft=SettlementDraft(
                event_id=fr.record.event_id,
                matchup_id=fr.record.matchup_id,
                is_correction=True,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_1",
                outcome_method="KO/TKO",
                end_round=2,
                source_ref="  ufcstats:c1  ",
                notes="Initial   entry",
                correction_reason="Only changing the reason text",
                verified_occurred=True,
            ),
            ledger_config_key=cfg_key,
        )

    # Direct ledger layer also blocks no-op correction with varying correction_reason!
    with pytest.raises(OutcomeValidationError, match="no-op correction"):
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=fr.record.matchup_id,
                outcome_status=OutcomeStatus.WIN,
                winner_fighter_id="f_1",
                outcome_method="KO/TKO",
                end_round=2,
                source_ref="ufcstats:c1",
                notes="Initial entry",
                correction_reason="Varying only correction reason directly",
            ),
            enforce_correction_policy=True,
        )

    # Rev 2: Correct end round 2 -> 3
    clock.advance(hours=2)
    d2 = SettlementDraft(
        event_id=fr.record.event_id,
        matchup_id=fr.record.matchup_id,
        is_correction=True,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_1",
        outcome_method="KO/TKO",
        end_round=3,
        source_ref="ufcstats:c1_corrected",
        notes="Official round was R3",
        correction_reason="Typo in end round on initial entry",
        verified_occurred=True,
    )
    p2 = svc.build_preview(draft=d2, ledger_config_key=cfg_key)
    assert p2.expected_action is SettlementAction.CORRECTION
    assert p2.current_outcome == oc1
    assert p2.expected_head_outcome_id == oc1.outcome_id
    r2 = svc.commit_preview(p2, current_config_key=cfg_key, current_draft=d2)
    oc2 = r2.write_result.record
    assert oc2.revision_number == 2 and oc2.supersedes_outcome_id == oc1.outcome_id

    # Rev 3: Commission overturns to NO_CONTEST
    clock.advance(days=10)
    d3 = SettlementDraft(
        event_id=fr.record.event_id,
        matchup_id=fr.record.matchup_id,
        is_correction=True,
        outcome_status=OutcomeStatus.NO_CONTEST,
        outcome_method="OTHER",
        end_round=3,
        source_ref="nsac:order_2027_001",
        notes="Overturned following post-fight commission ruling",
        correction_reason="Commission overturned win to no contest",
        verified_occurred=True,
    )
    r3 = svc.commit_preview(svc.build_preview(draft=d3, ledger_config_key=cfg_key), current_config_key=cfg_key, current_draft=d3)
    oc3 = r3.write_result.record
    assert oc3.revision_number == 3 and oc3.supersedes_outcome_id == oc2.outcome_id

    # Paginated outcome history returns newest-first with exact chain & preserves all earlier rows!
    page1 = svc.get_outcome_history(fr.record.matchup_id, limit=2, offset=0)
    assert page1.total_count == 3
    assert [e.record.outcome_id for e in page1.entries] == [oc3.outcome_id, oc2.outcome_id]
    assert [e.is_current_revision for e in page1.entries] == [True, False]
    page2 = svc.get_outcome_history(fr.record.matchup_id, limit=2, offset=2)
    assert [e.record.outcome_id for e in page2.entries] == [oc1.outcome_id]
    assert page2.entries[0].is_current_revision is False

    # Verify prior outcome rows remain completely unchanged
    assert ledger.get_outcome(oc1.outcome_id) == oc1
    assert ledger.get_outcome(oc2.outcome_id) == oc2
    assert ledger.get_outcome(oc3.outcome_id) == oc3
    assert ledger.list_forecasts() == orig_forecasts

    # Failed transaction rollback: simulate write error after INSERT/inside transaction -> DB unchanged!
    d4 = SettlementDraft(
        event_id=fr.record.event_id,
        matchup_id=fr.record.matchup_id,
        is_correction=True,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_2",
        outcome_method="DEC",
        end_round=5,
        source_ref="nsac:appeal_reinstated",
        correction_reason="Simulated failing write",
        verified_occurred=True,
    )
    p4 = svc.build_preview(draft=d4, ledger_config_key=cfg_key)
    orig_row_to_outcome = ForecastLedger._row_to_outcome
    calls = {"n": 0}

    def _boom_after_insert(row):
        calls["n"] += 1
        # Call #1 converts existing_outcome, call #2 converts newly inserted row -> fail to trigger ROLLBACK!
        if calls["n"] >= 2:
            raise sqlite3.OperationalError("simulated disk full after insert")
        return orig_row_to_outcome(row)

    with monkeypatch.context() as mp:
        mp.setattr(ForecastLedger, "_row_to_outcome", staticmethod(_boom_after_insert))
        with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
            svc.commit_preview(p4, current_config_key=cfg_key, current_draft=d4)

    # Rollback preserved rev 1..3 cleanly and wrote zero partial rows!
    all_outcomes = ledger.get_matchup_outcomes(fr.record.matchup_id)
    assert [o.outcome_id for o in all_outcomes] == [oc1.outcome_id, oc2.outcome_id, oc3.outcome_id]
    assert ledger.list_forecasts() == orig_forecasts
    assert "No contest" in format_outcome_summary(oc3, {"f_1": "Alpha", "f_2": "Beta"})


# ------------------------------------------------------------------ 7. In-transaction lock clock, unlinked->linked replacement, DQ/OTHER methods
def test_authoritative_in_tx_clock_unlinked_replacement_and_additional_methods(tmp_path: Path):
    ledger, clock, cfg_key = _make_ledger(tmp_path, name="tx_clock.sqlite3")
    svc = OutcomeSettlementService(ledger)

    ev = EventRef(
        "UFC Lock Boundary",
        "2026-12-20",
        event_start_utc="2026-12-20T22:00:00+00:00",
        event_source_ref="wikipedia:UFC_Lock_Boundary",
    )
    fr_lock = ledger.record_forecast(_sub(event=ev, fa_id="f_1", fa_name="Lock A", fb_id="f_2", fb_name="Lock B", rounds=3))
    fr_dq = ledger.record_forecast(_sub(event=ev, fa_id="f_3", fa_name="DQ A", fb_id="f_4", fb_name="DQ B", rounds=3))
    fr_repl = ledger.record_forecast(_sub(event=ev, fa_id="f_5", fa_name="Repl A", fb_id="f_6", fb_name="Repl B", rounds=3))

    # 1. Pre-event unlinked opponent_replaced -> later linked via correction once replacement forecast exists!
    d_unlinked = SettlementDraft(
        event_id=fr_repl.record.event_id,
        matchup_id=fr_repl.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.OPPONENT_REPLACED,
        replacement_matchup_id=None,
        source_ref="ufc:withdrawal_tbd",
        notes="Replacement not yet announced",
        verified_occurred=True,
    )
    r_unlinked = svc.commit_preview(
        svc.build_preview(draft=d_unlinked, ledger_config_key=cfg_key),
        current_config_key=cfg_key,
        current_draft=d_unlinked,
    )
    assert r_unlinked.write_result.record.replacement_matchup_id is None

    # Record replacement matchup sharing f_5 with new opponent f_7, then link via correction (still pre-event!)
    fr_repl_new = ledger.record_forecast(_sub(event=ev, fa_id="f_5", fa_name="Repl A", fb_id="f_7", fb_name="Repl C", rounds=3))
    d_linked = SettlementDraft(
        event_id=fr_repl.record.event_id,
        matchup_id=fr_repl.record.matchup_id,
        is_correction=True,
        outcome_status=OutcomeStatus.OPPONENT_REPLACED,
        replacement_matchup_id=fr_repl_new.record.matchup_id,
        source_ref="ufc:replacement_confirmed",
        correction_reason="Link newly recorded replacement matchup",
        verified_occurred=True,
    )
    r_linked = svc.commit_preview(
        svc.build_preview(draft=d_linked, ledger_config_key=cfg_key),
        current_config_key=cfg_key,
        current_draft=d_linked,
    )
    assert r_linked.write_result.record.revision_number == 2
    assert r_linked.write_result.record.replacement_matchup_id == fr_repl_new.record.matchup_id
    assert r_linked.write_result.record.supersedes_outcome_id == r_unlinked.write_result.record.outcome_id

    # 2. Authoritative in-transaction UTC clock check while waiting on SQLite write lock:
    # Start call at 21:59:55Z (pre-start), hold lock with external connection, advance clock to 22:00:05Z before releasing!
    clock.current = datetime(2026, 12, 20, 21, 59, 55, tzinfo=timezone.utc)
    locker = sqlite3.connect(ledger.db_path, isolation_level=None)
    locker.execute("BEGIN IMMEDIATE")

    started = threading.Event()
    results: list = []
    errors: list = []

    def _writer():
        started.set()
        try:
            results.append(
                ledger.record_outcome(
                    OutcomeSubmission(
                        matchup_id=fr_lock.record.matchup_id,
                        outcome_status=OutcomeStatus.WIN,
                        winner_fighter_id="f_1",
                        outcome_method="OTHER",
                        end_round=2,
                        source_ref="ufcstats:lock_boundary_ok",
                    ),
                    expected_head_outcome_id=None,
                    expected_head_forecast_id=fr_lock.record.forecast_id,
                    enforce_temporal_safeguards=True,
                    enforce_correction_policy=True,
                    enforce_scheduled_rounds=True,
                )
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=_writer)
    t.start()
    assert started.wait(timeout=5)
    threading.Event().wait(0.2)
    assert t.is_alive()

    post_start = datetime(2026, 12, 20, 22, 0, 5, tzinfo=timezone.utc)
    clock.current = post_start
    locker.execute("ROLLBACK")
    locker.close()

    t.join(timeout=15)
    assert not t.is_alive()
    assert not errors, errors
    assert len(results) == 1
    assert results[0].created is True
    assert results[0].record.recorded_at_utc == post_start.isoformat()

    # 3. DQ method on win
    d_dq = SettlementDraft(
        event_id=fr_dq.record.event_id,
        matchup_id=fr_dq.record.matchup_id,
        is_correction=False,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id="f_4",
        outcome_method="DQ",
        end_round=2,
        source_ref="ufcstats:dq_result",
        notes="Illegal knee",
        verified_occurred=True,
    )
    r_dq = svc.commit_preview(
        svc.build_preview(draft=d_dq, ledger_config_key=cfg_key),
        current_config_key=cfg_key,
        current_draft=d_dq,
    )
    assert r_dq.write_result.record.outcome_method == "DQ"
    assert r_dq.write_result.record.winner_fighter_id == "f_4"
