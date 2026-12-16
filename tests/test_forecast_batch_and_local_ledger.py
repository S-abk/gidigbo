"""Unit, atomicity, concurrency, provenance, and history query tests for M5A.2a.

Uses temporary SQLite databases and disposable copies of artifacts/datasets exclusively;
never touches data/local/, committed models/, or live Wikipedia endpoints.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading

import pandas as pd
import pytest

from src.config import MODELS_DIR, PROCESSED_DIR
from src.forecast_ledger import (
    DEFAULT_LEDGER_PATH,
    SCHEMA_VERSION,
    ArtifactDigest,
    BoutContext,
    EligibilityStatus,
    EventRef,
    FighterEntry,
    ForecastLedger,
    ForecastSubmission,
    ForecastValidationError,
    LedgerError,
    LedgerState,
    MatchupCohort,
    ModelProvenance,
    ModelProvenanceError,
    ModelProvenanceMismatchError,
    StaleRevisionConflictError,
    derive_event_id,
    derive_matchup_id,
    format_exclusion_reasons,
    inspect_forecast_submission,
)
from src.identity import ResolutionStatus, make_event_key, resolve_card
from src.local_ledger import (
    LOCAL_LEDGER_ENABLE_ENV,
    LOCAL_LEDGER_PATH_ENV,
    PreviewAction,
    StalePreviewError,
    build_card_forecast_snapshot,
    build_event_ref,
    build_recording_preview,
    commit_recording_preview,
    is_local_ledger_enabled,
    open_local_ledger,
    resolve_local_ledger_config,
    validate_pending_preview,
)


# ------------------------------------------------------------------ helpers
class SteppableClock:
    def __init__(self, start: datetime):
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


def _prov(
    *,
    fingerprint: str = "a" * 64,
    data_source_commit: str = "32a944381ee622963a979cc40fa6a9c12d401f4e",
    latest_historical_fight_date: str = "2026-12-12",
    predictor_as_of_date: str = "2026-12-13",
    model_trained_at_utc: str | None = "2026-12-15T05:53:28+00:00",
    model_type: str = "logistic_regression",
    model_version: str = "1.0",
) -> ModelProvenance:
    return ModelProvenance(
        model_artifact_fingerprint=fingerprint,
        artifacts=(
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),
        model_type=model_type,
        model_version=model_version,
        data_source_commit=data_source_commit,
        latest_historical_fight_date=latest_historical_fight_date,
        predictor_as_of_date=predictor_as_of_date,
        model_trained_at_utc=model_trained_at_utc,
        app_git_revision="f58f8447e69b723c8aaa6e2233a2d2d91394cf62",
    )


def _sub(
    *,
    event: EventRef | None = None,
    fa_id: str = "f_001",
    fa_name: str = "Fighter Alpha",
    fb_id: str = "f_002",
    fb_name: str = "Fighter Beta",
    fa_status: ResolutionStatus = ResolutionStatus.EXACT,
    fb_status: ResolutionStatus = ResolutionStatus.EXACT,
    fa_prior: int = 10,
    fb_prior: int = 8,
    wc: str = "Lightweight",
    rounds: int = 5,
    is_title: bool = True,
    prob_a: float = 0.625,
    provenance: ModelProvenance | None = None,
    include_method: bool = True,
) -> ForecastSubmission:
    ev = event or EventRef("UFC Batch Night", "2026-12-22", event_source_ref="wikipedia:UFC_Batch_Night")
    pb = 1.0 - prob_a
    if include_method:
        ga = {"KO/TKO": 0.25, "SUB": 0.45, "DEC": 0.30}
        gb = {"KO/TKO": 0.50, "SUB": 0.15, "DEC": 0.35}
        ja = {m: prob_a * ga[m] for m in ("KO/TKO", "SUB", "DEC")}
        jb = {m: pb * gb[m] for m in ("KO/TKO", "SUB", "DEC")}
        ov = {m: ja[m] + jb[m] for m in ("KO/TKO", "SUB", "DEC")}
        dist = ov["DEC"]
        weights = (0.36, 0.27, 0.17, 0.11, 0.09) if rounds == 5 else (0.52, 0.32, 0.16)
        rprobs = tuple((1.0 - dist) * w for w in weights)
    else:
        ga = gb = ja = jb = ov = None
        dist = rprobs = None
    return ForecastSubmission(
        event=ev,
        fighter_a=FighterEntry(fa_id, fa_name, fa_status, fa_prior),
        fighter_b=FighterEntry(fb_id, fb_name, fb_status, fb_prior),
        context=BoutContext(wc, rounds, is_title),
        prob_a=prob_a,
        prob_b=pb,
        provenance=provenance or _prov(),
        method_overall=ov,
        joint_a=ja,
        joint_b=jb,
        given_a_wins=ga,
        given_b_wins=gb,
        round_distance_prob=dist,
        round_probs=rprobs,
    )


def _init_ledger(tmp_path: Path, clock: SteppableClock | None = None, name: str = "batch.sqlite3") -> ForecastLedger:
    clk = clock or SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(tmp_path / name, clock=clk)
    ledger.initialize()
    return ledger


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


# ------------------------------------------------------------------ 1. feature activation & config
@pytest.mark.parametrize(
    "raw_val,expected",
    [
        (None, False),
        ("", False),
        ("   ", False),
        ("0", False),
        ("false", False),
        ("False", False),
        ("no", False),
        ("off", False),
        ("2", False),
        ("enabled", False),
        ("1", True),
        (" 1 ", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
    ],
)
def test_feature_flag_strict_explicit_activation(raw_val: str | None, expected: bool):
    env = {} if raw_val is None else {LOCAL_LEDGER_ENABLE_ENV: raw_val}
    assert is_local_ledger_enabled(env) is expected
    cfg = resolve_local_ledger_config(env)
    assert cfg.enabled is expected
    if not expected:
        assert cfg.db_path is None
        with pytest.raises(LedgerError, match="disabled"):
            open_local_ledger(cfg)


def test_server_side_path_config_and_memory_rejection(tmp_path: Path):
    cfg_default = resolve_local_ledger_config({LOCAL_LEDGER_ENABLE_ENV: "1"})
    assert cfg_default.enabled is True
    assert cfg_default.db_path == DEFAULT_LEDGER_PATH
    assert cfg_default.using_custom_path is False
    assert cfg_default.config_error is None

    custom = tmp_path / "isolated" / "local.sqlite3"
    cfg_custom = resolve_local_ledger_config({
        LOCAL_LEDGER_ENABLE_ENV: "1",
        LOCAL_LEDGER_PATH_ENV: str(custom),
    })
    assert cfg_custom.enabled is True
    assert cfg_custom.db_path == custom
    assert cfg_custom.using_custom_path is True
    assert not custom.exists() and not custom.parent.exists()

    cfg_mem = resolve_local_ledger_config({
        LOCAL_LEDGER_ENABLE_ENV: "1",
        LOCAL_LEDGER_PATH_ENV: ":memory:",
    })
    assert cfg_mem.enabled is True
    assert cfg_mem.db_path is None
    assert cfg_mem.config_error is not None and ":memory:" in cfg_mem.config_error
    with pytest.raises(LedgerError, match=":memory:"):
        open_local_ledger(cfg_mem)


# ------------------------------------------------------------------ 2. inspect_status & error detection
def test_inspect_status_never_creates_and_detects_all_database_states(tmp_path: Path):
    # 1. Missing DB -> UNINITIALIZED, no directory or file created
    missing = tmp_path / "never_created" / "forecasts.sqlite3"
    st_missing = ForecastLedger(missing).inspect_status()
    assert st_missing.state is LedgerState.UNINITIALIZED
    assert st_missing.can_initialize is True
    assert st_missing.is_ready is False
    assert not missing.exists() and not missing.parent.exists()

    # 2. Empty 0-byte file -> UNINITIALIZED without mutating file
    empty_file = tmp_path / "empty.sqlite3"
    empty_file.touch()
    st_empty = ForecastLedger(empty_file).inspect_status()
    assert st_empty.state is LedgerState.UNINITIALIZED
    assert st_empty.can_initialize is True
    assert empty_file.stat().st_size == 0

    # 3. Directory path -> INACCESSIBLE
    dir_path = tmp_path / "a_directory"
    dir_path.mkdir()
    st_dir = ForecastLedger(dir_path).inspect_status()
    assert st_dir.state is LedgerState.INACCESSIBLE
    assert st_dir.writable is False

    # 4. Non-SQLite corrupt bytes -> INACCESSIBLE without modifying bytes
    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"definitely not a sqlite database payload!")
    before_corrupt = corrupt.read_bytes()
    st_corrupt = ForecastLedger(corrupt).inspect_status()
    assert st_corrupt.state is LedgerState.INACCESSIBLE
    assert corrupt.read_bytes() == before_corrupt

    # 5. Foreign SQLite database -> INVALID_SCHEMA
    foreign = tmp_path / "foreign.sqlite3"
    conn = sqlite3.connect(foreign)
    try:
        conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()
    st_foreign = ForecastLedger(foreign).inspect_status()
    assert st_foreign.state is LedgerState.INVALID_SCHEMA

    # 6. Newer schema v3 -> UNSUPPORTED_VERSION, bytes untouched
    newer = tmp_path / "newer.sqlite3"
    _init_ledger(tmp_path, name="newer.sqlite3")
    conn = sqlite3.connect(newer)
    try:
        conn.execute("UPDATE schema_meta SET schema_version = ?", (SCHEMA_VERSION + 1,))
        conn.commit()
    finally:
        conn.close()
    before_newer = newer.read_bytes()
    st_newer = ForecastLedger(newer).inspect_status()
    assert st_newer.state is LedgerState.UNSUPPORTED_VERSION
    assert newer.read_bytes() == before_newer

    # 7. Dropped integrity trigger -> INVALID_SCHEMA
    tampered = tmp_path / "tampered.sqlite3"
    _init_ledger(tmp_path, name="tampered.sqlite3")
    conn = sqlite3.connect(tampered)
    try:
        conn.execute("DROP TRIGGER trg_forecasts_no_delete")
        conn.commit()
    finally:
        conn.close()
    st_tampered = ForecastLedger(tampered).inspect_status()
    assert st_tampered.state is LedgerState.INVALID_SCHEMA

    # 8. Older v1 database -> NEEDS_MIGRATION, never auto-migrated
    v1_db = tmp_path / "v1.sqlite3"
    _init_ledger(tmp_path, name="v1.sqlite3")
    conn = sqlite3.connect(v1_db)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()
    st_v1 = ForecastLedger(v1_db).inspect_status()
    assert st_v1.state is LedgerState.NEEDS_MIGRATION
    assert st_v1.can_migrate is True
    assert st_v1.schema_version == 1

    # 9. Valid v2 database -> READY
    ready_db = tmp_path / "ready.sqlite3"
    _init_ledger(tmp_path, name="ready.sqlite3")
    st_ready = ForecastLedger(ready_db).inspect_status()
    assert st_ready.state is LedgerState.READY
    assert st_ready.is_ready is True
    assert st_ready.schema_version == SCHEMA_VERSION

    # 10. Unreadable / read-only file (non-root POSIX) -> INACCESSIBLE
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        ro_db = tmp_path / "readonly.sqlite3"
        _init_ledger(tmp_path, name="readonly.sqlite3")
        ro_db.chmod(0o444)
        try:
            st_ro = ForecastLedger(ro_db).inspect_status()
            assert st_ro.state is LedgerState.INACCESSIBLE
            assert st_ro.writable is False
        finally:
            ro_db.chmod(0o644)

        unreadable = tmp_path / "unreadable.sqlite3"
        _init_ledger(tmp_path, name="unreadable.sqlite3")
        unreadable.chmod(0o000)
        try:
            st_unr = ForecastLedger(unreadable).inspect_status()
            assert st_unr.state is LedgerState.INACCESSIBLE
        finally:
            unreadable.chmod(0o644)


# ------------------------------------------------------------------ 3. atomic batch, rollback & retries
def test_batch_atomic_commit_retry_mixed_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    with pytest.raises(ForecastValidationError, match="at least one"):
        ledger.record_forecasts_batch([])

    s1 = _sub(fa_id="f_1", fa_name="One A", fb_id="f_2", fb_name="One B", prob_a=0.60)
    s2 = _sub(fa_id="f_3", fa_name="Two A", fb_id="f_4", fb_name="Two B", prob_a=0.55, rounds=3, is_title=False)
    s3 = _sub(fa_id="f_5", fa_name="Three A", fb_id="f_6", fb_name="Three B", prob_a=0.70, rounds=3, is_title=False)

    # Atomic rollback during a later batch insertion: fail on 2nd uuid4() call!
    orig_uuid4 = sys.modules["src.forecast_ledger"].uuid.uuid4
    calls = {"n": 0}

    def _fail_second_uuid():
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected mid-batch failure on row 2")
        return orig_uuid4()

    monkeypatch.setattr(sys.modules["src.forecast_ledger"].uuid, "uuid4", _fail_second_uuid)
    with pytest.raises(RuntimeError, match="injected mid-batch failure"):
        ledger.record_forecasts_batch([s1, s2, s3])
    monkeypatch.setattr(sys.modules["src.forecast_ledger"].uuid, "uuid4", orig_uuid4)

    # Zero partial events, matchups, or forecasts persisted!
    assert ledger.list_forecasts() == []
    assert ledger.list_events() == []
    assert ledger.list_matchups() == []

    # Clean atomic batch commit shares one authoritative UTC timestamp across all new rows.
    batch1 = ledger.record_forecasts_batch([s1, s2])
    assert batch1.total_count == 2
    assert batch1.new_forecast_count == 2
    assert batch1.revision_count == 0
    assert batch1.deduplicated_count == 0
    assert batch1.prospective_eligible_count == 2
    assert batch1.excluded_count == 0
    assert batch1.recorded_at_utc == "2026-12-16T12:00:00+00:00"
    assert batch1.results[0].record.recorded_at_utc == batch1.results[1].record.recorded_at_utc

    # Identical batch retry later -> all deduplicated, original timestamps & IDs preserved.
    clock.advance(hours=3)
    retry = ledger.record_forecasts_batch([s1, s2])
    assert retry.new_forecast_count == 0
    assert retry.revision_count == 0
    assert retry.deduplicated_count == 2
    assert retry.recorded_at_utc is None
    assert [r.record.forecast_id for r in retry.results] == [r.record.forecast_id for r in batch1.results]
    assert all(r.record.recorded_at_utc == "2026-12-16T12:00:00+00:00" for r in retry.results)

    # Mixed batch: s1 (dedup), s2_rev (revision 2), s3 (new rev 1)
    clock.advance(hours=1)
    s2_rev = _sub(fa_id="f_3", fa_name="Two A", fb_id="f_4", fb_name="Two B", prob_a=0.58, rounds=5, is_title=True)
    mixed = ledger.record_forecasts_batch([s1, s2_rev, s3])
    assert mixed.new_forecast_count == 1
    assert mixed.revision_count == 1
    assert mixed.deduplicated_count == 1
    assert mixed.results[0].deduplicated is True
    assert mixed.results[1].created is True and mixed.results[1].record.revision_number == 2
    assert mixed.results[1].record.supersedes_forecast_id == batch1.results[1].record.forecast_id
    assert mixed.results[2].created is True and mixed.results[2].record.revision_number == 1

    # Rollback on failure with existing history preserves all previously committed rows intact!
    before_all = ledger.list_forecasts()
    s4 = _sub(fa_id="f_7", fa_name="Four A", fb_id="f_8", fb_name="Four B", prob_a=0.51, rounds=3, is_title=False)
    s2_stale = _sub(fa_id="f_3", fa_name="Two A", fb_id="f_4", fb_name="Two B", prob_a=0.61, rounds=3, is_title=False)
    mu2 = mixed.results[1].record.matchup_id
    with pytest.raises(StaleRevisionConflictError) as exc_info:
        ledger.record_forecasts_batch(
            [s4, s2_stale],
            expected_head_forecast_ids={
                derive_matchup_id(mixed.results[0].record.event_id, "f_7", "f_8"): None,
                mu2: batch1.results[1].record.forecast_id,  # stale! actual head is rev 2
            },
        )
    assert exc_info.value.matchup_id == mu2
    assert exc_info.value.actual_head_forecast_id == mixed.results[1].record.forecast_id
    assert ledger.list_forecasts() == before_all  # s4 was rolled back too!


def test_batch_duplicate_matchups_conflicting_rejected_and_identical_deduplicated(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    s_a = _sub(fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", prob_a=0.60, rounds=5, is_title=True)
    s_conflict = _sub(fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", prob_a=0.60, rounds=3, is_title=False)
    s_reversed = _sub(fa_id="f_2", fa_name="Beta", fb_id="f_1", fb_name="Alpha", prob_a=0.40, rounds=5, is_title=True)

    # Conflicting context for same matchup in one batch -> rejected pre-lock, 0 rows written.
    with pytest.raises(ForecastValidationError, match="conflicting submissions for matchup"):
        ledger.record_forecasts_batch([s_a, s_conflict])
    assert ledger.list_forecasts() == []

    # Reversed orientation of same matchup in one batch -> rejected pre-lock, 0 rows written.
    with pytest.raises(ForecastValidationError, match="conflicting submissions for matchup"):
        ledger.record_forecasts_batch([s_a, s_reversed])
    assert ledger.list_forecasts() == []

    # Identical duplicate rows in one batch -> stores exactly 1 forecast row (2nd deduplicates).
    res = ledger.record_forecasts_batch([s_a, s_a])
    assert res.total_count == 2
    assert res.new_forecast_count == 1
    assert res.deduplicated_count == 1
    assert res.results[0].record.forecast_id == res.results[1].record.forecast_id
    assert len(ledger.list_forecasts()) == 1


# ------------------------------------------------------------------ 4. concurrency, optimistic locking & A->B->A
def test_concurrent_batches_optimistic_concurrency_and_intentional_a_to_b_to_a(tmp_path: Path):
    db_path = tmp_path / "concurrent_batch.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc))
    base = ForecastLedger(db_path, clock=clock)
    base.initialize()

    s1 = _sub(fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", prob_a=0.62)
    s2 = _sub(fa_id="f_3", fa_name="Gamma", fb_id="f_4", fb_name="Delta", prob_a=0.54, rounds=3, is_title=False)
    ev_id = derive_event_id("2026-12-22", "UFC Batch Night", "wikipedia:UFC_Batch_Night")
    mu1 = derive_matchup_id(ev_id, "f_1", "f_2")
    mu2 = derive_matchup_id(ev_id, "f_3", "f_4")

    # 1. 6 concurrent identical batches with expected_head=None: 1 creates, 5 deduplicate cleanly!
    n_workers = 6
    barrier = threading.Barrier(n_workers)

    def _run_identical(i: int):
        wl = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 10, 0, i, tzinfo=timezone.utc)))
        barrier.wait()
        return wl.record_forecasts_batch([s1, s2], expected_head_forecast_ids={mu1: None, mu2: None})

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_identical, range(n_workers)))

    assert sum(r.new_forecast_count for r in results) == 2
    assert sum(r.deduplicated_count for r in results) == 2 * (n_workers - 1)
    assert len(base.list_forecasts()) == 2

    head1 = base.get_latest_forecast(mu1)
    assert head1 is not None and head1.revision_number == 1

    # 2. Two concurrent sessions preview head1 and submit DIFFERENT revisions (B vs C):
    #    exactly ONE succeeds (rev 2), the other is blocked by StaleRevisionConflictError!
    s1_b = _sub(fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", prob_a=0.68)
    s1_c = _sub(fa_id="f_1", fa_name="Alpha", fb_id="f_2", fb_name="Beta", prob_a=0.45)
    b2 = threading.Barrier(2)

    def _compete(sub: ForecastSubmission):
        wl = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 11, 0, 0, tzinfo=timezone.utc)))
        b2.wait()
        try:
            return ("ok", wl.record_forecasts_batch([sub], expected_head_forecast_ids={mu1: head1.forecast_id}))
        except StaleRevisionConflictError as exc:
            return ("conflict", exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_compete, [s1_b, s1_c]))

    statuses = sorted(o[0] for o in outcomes)
    assert statuses == ["conflict", "ok"]
    revs = base.get_matchup_forecasts(mu1)
    assert [r.revision_number for r in revs] == [1, 2]

    # 3. Stale session trying to confirm old A (expected_head=rev1) after rev 2 exists MUST fail!
    with pytest.raises(StaleRevisionConflictError):
        base.record_forecasts_batch([s1], expected_head_forecast_ids={mu1: head1.forecast_id})
    assert len(base.get_matchup_forecasts(mu1)) == 2

    # 4. Intentional A -> B -> A revert with fresh preview (expected_head=rev2) SUCCEEDS as rev 3!
    head2 = base.get_latest_forecast(mu1)
    assert head2 is not None and head2.revision_number == 2
    clock.advance(hours=2)
    rev3 = base.record_forecasts_batch([s1], expected_head_forecast_ids={mu1: head2.forecast_id})
    assert rev3.revision_count == 1
    assert rev3.results[0].record.revision_number == 3
    assert rev3.results[0].record.supersedes_forecast_id == head2.forecast_id
    assert rev3.results[0].record.dedup_fingerprint == head1.dedup_fingerprint


def test_batch_authoritative_timestamp_inside_write_lock_past_cutoff(tmp_path: Path):
    db_path = tmp_path / "batch_lock_cutoff.sqlite3"
    # Scheduled date 2026-12-22 -> conservative cutoff 2026-12-21T00:00:00+00:00.
    clock = SteppableClock(datetime(2026, 12, 20, 23, 59, 45, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    locker = sqlite3.connect(db_path, isolation_level=None)
    locker.execute("BEGIN IMMEDIATE")

    s1 = _sub(fa_id="f_1", fb_id="f_2", prob_a=0.60)
    s2 = _sub(fa_id="f_3", fb_id="f_4", prob_a=0.55, rounds=3, is_title=False)

    started = threading.Event()
    box: list = []
    errs: list = []

    def _writer():
        started.set()
        try:
            box.append(ledger.record_forecasts_batch([s1, s2]))
        except BaseException as exc:
            errs.append(exc)

    t = threading.Thread(target=_writer)
    t.start()
    assert started.wait(timeout=5)
    threading.Event().wait(0.2)
    assert t.is_alive()

    # Cross cutoff while waiting on write lock.
    post_cutoff = datetime(2026, 12, 21, 0, 0, 10, tzinfo=timezone.utc)
    clock.current = post_cutoff
    locker.execute("ROLLBACK")
    locker.close()

    t.join(timeout=15)
    assert not t.is_alive() and not errs and len(box) == 1
    batch = box[0]
    assert batch.recorded_at_utc == post_cutoff.isoformat()
    assert batch.excluded_count == 2
    assert all("recorded_at_or_after_cutoff" in r.record.exclusion_reasons for r in batch.results)


# ------------------------------------------------------------------ 5. snapshot, provenance & cutoff crossing
def test_snapshot_provenance_drift_cutoff_crossing_and_missing_optional_models(tmp_path: Path):
    from src.predict import Predictor

    # 1. Disposable models + processed data copy -> test SOURCE_COMMIT drift and artifact drift.
    tmp_models = _copy_models(tmp_path / "models_full")
    tmp_data = _copy_processed(tmp_path / "data_copy")
    pred = Predictor(model_path=tmp_models / "model.joblib", data_dir=tmp_data)

    event_date = date.fromisoformat(pred.provenance.latest_historical_fight_date) + timedelta(days=14)
    cutoff_dt = datetime(event_date.year, event_date.month, event_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1)
    clock = SteppableClock(cutoff_dt - timedelta(minutes=1))
    db_path = tmp_path / "snap.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    cfg = resolve_local_ledger_config({LOCAL_LEDGER_ENABLE_ENV: "1", LOCAL_LEDGER_PATH_ENV: str(db_path)})

    card = pd.DataFrame([
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Max Holloway", "notes": "For the UFC Championship."},
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Max Holloway", "notes": "For the UFC Championship."},  # conflicting rounds (3 vs 5)
        {"segment": "Prelims", "weight_class": "Lightweight", "fighter_1": "Andre Fili", "fighter_2": "Zzyzx Notarealfighter", "notes": ""},
        {"segment": "Prelims", "weight_class": "Lightweight", "fighter_1": "Andre Fili", "fighter_2": "Zzyzx Notarealfighter", "notes": ""},  # exact duplicate card row
    ])
    ev_key = make_event_key("UFC_Snap", "UFC Snap Night", event_date)
    bouts, _ = resolve_card(card, pred.fighters, pred.roster, event_key=ev_key)
    rows = []
    raw_preds = []
    for idx, (r, b) in enumerate(zip(card.itertuples(), bouts)):
        is_title = "championship" in str(r.notes).lower()
        sched_r = 5 if (is_title or idx == 0) else 3
        p = pred.predict_ids(b.res_1.prediction_fighter_id, b.res_2.prediction_fighter_id,
                             weight_class=r.weight_class, scheduled_rounds=sched_r, is_title=is_title)
        raw_preds.append(p)
        rows.append({
            "segment": r.segment, "Weight class": r.weight_class,
            "Fighter 1": r.fighter_1, "Fighter 2": r.fighter_2,
            "scheduled_rounds": sched_r, "is_title": is_title,
        })
    preds_df = pd.DataFrame(rows)
    # Force bout 1 to non-title 3-round so bout 0 and bout 1 are conflicting duplicates of same matchup!
    preds_df.at[1, "scheduled_rounds"] = 3
    preds_df.at[1, "is_title"] = False
    raw_preds[1] = pred.predict_ids(
        bouts[1].res_1.prediction_fighter_id,
        bouts[1].res_2.prediction_fighter_id,
        weight_class="Featherweight",
        scheduled_rounds=3,
        is_title=False,
    )

    snap = build_card_forecast_snapshot(
        event_key=ev_key,
        event_ref=build_event_ref("UFC Snap Night", event_date, "UFC_Snap"),
        preds_df=preds_df,
        bouts=bouts,
        raw_predictions=raw_preds,
        predictor=pred,
        preview_time_utc=clock(),
    )
    # Exact duplicate row #4 is suppressed as blocked; conflicting rows #1 and #2 are flagged!
    assert snap.bouts[3].recordable is False
    assert snap.bouts[3].duplicate_of_slot_key == snap.bouts[2].slot_key
    assert snap.bouts[0].has_conflicting_duplicate is True
    assert snap.bouts[1].has_conflicting_duplicate is True
    assert snap.non_conflicting_recordable_slot_keys == (snap.bouts[2].slot_key,)

    # Selecting both conflicting rows is rejected at preview time.
    with pytest.raises(ForecastValidationError, match="conflicting card rows"):
        build_recording_preview(
            snapshot=snap,
            selected_slot_keys=[snap.bouts[0].slot_key, snap.bouts[1].slot_key],
            ledger=ledger,
            ledger_config=cfg,
            predictor=pred,
            preview_time_utc=clock(),
        )

    # Preview bouts #1 and #3 (one known, one unknown_external), both expected eligible before cutoff.
    # Verify NO second independent predict_ids inference is ever performed during preview or commit!
    orig_predict_ids = pred.predict_ids

    def _forbid_second_inference(*args, **kwargs):
        raise AssertionError("Recording snapshot/preview/commit must not run a second inference")

    pred.predict_ids = _forbid_second_inference
    try:
        sel_keys = [snap.bouts[0].slot_key, snap.bouts[2].slot_key]
        preview = build_recording_preview(
            snapshot=snap,
            selected_slot_keys=sel_keys,
            ledger=ledger,
            ledger_config=cfg,
            predictor=pred,
            preview_time_utc=clock(),
        )
    finally:
        pred.predict_ids = orig_predict_ids

    assert preview.expected_new_count == 2
    assert preview.expected_prospective_eligible_count == 2
    assert preview.unknown_external_count == 1
    assert preview.items[0].expected_action is PreviewAction.NEW

    # Mutate SOURCE_COMMIT on disk -> commit MUST fail loudly with ModelProvenanceMismatchError!
    orig_commit = (tmp_data / "SOURCE_COMMIT").read_text(encoding="utf-8")
    (tmp_data / "SOURCE_COMMIT").write_text("9" * 40 + "\n", encoding="utf-8")
    with pytest.raises(ModelProvenanceMismatchError, match="SOURCE_COMMIT|data_source_commit"):
        commit_recording_preview(
            preview,
            current_config=cfg,
            current_snapshot=snap,
            current_selected_slot_keys=sel_keys,
            ledger=ledger,
            predictor=pred,
        )
    assert ledger.list_forecasts() == []
    (tmp_data / "SOURCE_COMMIT").write_text(orig_commit, encoding="utf-8")

    # Mutate round_split.json on disk -> commit MUST fail loudly with ModelProvenanceMismatchError!
    orig_rs = (tmp_models / "round_split.json").read_bytes()
    (tmp_models / "round_split.json").write_text(
        json.dumps({"3": [0.5, 0.3, 0.2], "5": [0.35, 0.25, 0.2, 0.1, 0.1]}),
        encoding="utf-8",
    )
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        commit_recording_preview(
            preview,
            current_config=cfg,
            current_snapshot=snap,
            current_selected_slot_keys=sel_keys,
            ledger=ledger,
            predictor=pred,
        )
    assert ledger.list_forecasts() == []
    (tmp_models / "round_split.json").write_bytes(orig_rs)

    # Unavailable card invalidates preview cleanly.
    ok, reasons = validate_pending_preview(
        preview,
        current_config=cfg,
        current_snapshot=None,
        current_selected_slot_keys=None,
    )
    assert not ok and any("unavailable or empty" in r.lower() for r in reasons)
    with pytest.raises(StalePreviewError):
        commit_recording_preview(
            preview,
            current_config=cfg,
            current_snapshot=None,
            current_selected_slot_keys=None,
            ledger=ledger,
            predictor=pred,
        )

    # Cross the eligibility cutoff between preview and commit -> persisted as EXCLUDED and reported!
    clock.advance(minutes=2)
    summary = commit_recording_preview(
        preview,
        current_config=cfg,
        current_snapshot=snap,
        current_selected_slot_keys=sel_keys,
        ledger=ledger,
        predictor=pred,
    )
    assert summary.new_forecast_count == 2
    assert summary.prospective_eligible_count == 0
    assert summary.excluded_count == 2
    assert summary.unknown_external_count == 1
    assert len(summary.eligibility_changes) == 2
    assert all(out.eligibility_changed_at_commit for out in summary.outcomes)
    stored0 = ledger.get_forecast(summary.outcomes[0].write_result.record.forecast_id)
    assert stored0 is not None
    assert stored0.prob_a == raw_preds[0]["prob_a"]
    assert stored0.method_overall == raw_preds[0]["method"]["overall"]
    assert stored0.joint_a == raw_preds[0]["method"]["A"]
    assert stored0.given_a_wins == raw_preds[0]["method"]["given_A_wins"]
    assert stored0.round_distance_prob == raw_preds[0]["method"]["rounds"]["distance"]
    assert stored0.round_probs == tuple(raw_preds[0]["method"]["rounds"]["by_round"])

    # 2. Missing method model & missing round_split.json preserve None faithfully!
    no_method_dir = _copy_models(tmp_path / "models_no_method", include_method=False, include_rounds=False)
    p_no_m = Predictor(model_path=no_method_dir / "model.joblib", data_dir=tmp_data)
    r_no_m = p_no_m.predict_ids(
        bouts[0].res_1.prediction_fighter_id,
        bouts[0].res_2.prediction_fighter_id,
        weight_class="Featherweight",
        scheduled_rounds=5,
        is_title=True,
    )
    assert r_no_m["method"] is None
    sub_no_m = ForecastSubmission.from_prediction(
        event=build_event_ref("UFC No Method", event_date, "UFC_No_Method"),
        fighter_a=bouts[0].res_1,
        fighter_b=bouts[0].res_2,
        context=BoutContext("Featherweight", 5, True),
        prediction=r_no_m,
        provenance=p_no_m.provenance,
    )
    wr_no_m = ledger.record_forecast(sub_no_m)
    assert wr_no_m.record.method_overall is None
    assert wr_no_m.record.round_probs is None
    assert wr_no_m.record.prob_a == r_no_m["prob_a"]

    no_rounds_dir = _copy_models(tmp_path / "models_no_rounds", include_method=True, include_rounds=False)
    p_no_r = Predictor(model_path=no_rounds_dir / "model.joblib", data_dir=tmp_data)
    r_no_r = p_no_r.predict_ids(
        bouts[0].res_1.prediction_fighter_id,
        bouts[0].res_2.prediction_fighter_id,
        weight_class="Featherweight",
        scheduled_rounds=5,
        is_title=True,
    )
    assert r_no_r["method"] is not None and r_no_r["method"]["rounds"] is None
    sub_no_r = ForecastSubmission.from_prediction(
        event=build_event_ref("UFC No Rounds", event_date, "UFC_No_Rounds"),
        fighter_a=bouts[0].res_1,
        fighter_b=bouts[0].res_2,
        context=BoutContext("Featherweight", 5, True),
        prediction=r_no_r,
        provenance=p_no_r.provenance,
    )
    wr_no_r = ledger.record_forecast(sub_no_r)
    assert wr_no_r.record.method_overall == r_no_r["method"]["overall"]
    assert wr_no_r.record.round_distance_prob is None
    assert wr_no_r.record.round_probs is None


# ------------------------------------------------------------------ 6. history query filtering, ordering & pagination
def test_query_forecast_history_filters_current_flag_ordering_and_pagination(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 8, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    # Empty history
    empty_page = ledger.query_forecast_history(limit=25, offset=0)
    assert empty_page.total_ledger_forecasts == 0
    assert empty_page.total_count == 0
    assert empty_page.entries == ()

    ev1 = EventRef("UFC History One", "2026-12-22", event_source_ref="wikipedia:UFC_History_One")
    ev2 = EventRef("UFC History Two", "2026-12-29", event_source_ref="wikipedia:UFC_History_Two")

    # Rev 1 eligible -> Rev 2 excluded (recorded after cutoff!) to verify is_current_revision stays
    # FALSE for rev 1 even when filtering eligibility_status=PROSPECTIVE_ELIGIBLE!
    r1 = ledger.record_forecast(_sub(event=ev1, fa_id="f_a", fa_name="Alex Pereira", fb_id="f_b", fb_name="Magomed Ankalaev", prob_a=0.58))
    clock.advance(hours=1)
    r_unk = ledger.record_forecast(
        _sub(
            event=ev2,
            fa_id="f_c",
            fa_name="Max Holloway",
            fb_id="new_prospectx",
            fb_name="Prospect X",
            fb_status=ResolutionStatus.UNKNOWN,
            fb_prior=0,
            prob_a=0.72,
            rounds=3,
            is_title=False,
        )
    )
    # Move past ev1 cutoff (2026-12-21T00:00:00Z) and write rev 2 for ev1 matchup
    clock.current = datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc)
    r2 = ledger.record_forecast(_sub(event=ev1, fa_id="f_a", fa_name="Alex Pereira", fb_id="f_b", fb_name="Magomed Ankalaev", prob_a=0.61))
    assert r1.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert r2.record.eligibility_status is EligibilityStatus.EXCLUDED

    # Filtering to prospective_eligible returns r1 (which MUST still be marked superseded, NOT current!)
    elig_page = ledger.query_forecast_history(eligibility_status=EligibilityStatus.PROSPECTIVE_ELIGIBLE)
    by_id = {e.record.forecast_id: e for e in elig_page.entries}
    assert r1.record.forecast_id in by_id
    assert by_id[r1.record.forecast_id].is_current_revision is False
    assert by_id[r1.record.forecast_id].latest_revision_number == 2
    assert by_id[r_unk.record.forecast_id].is_current_revision is True

    # Event, fighter (case-insensitive & wildcard-safe), cohort, and revision filters
    ev1_page = ledger.query_forecast_history(event_id=r1.record.event_id)
    assert [e.record.forecast_id for e in ev1_page.entries] == [r2.record.forecast_id, r1.record.forecast_id]
    assert ledger.query_forecast_history(fighter_query="pereira").total_count == 2
    assert ledger.query_forecast_history(fighter_query="%").total_count == 0  # SQL wildcard escaped
    assert ledger.query_forecast_history(matchup_cohort=MatchupCohort.UNKNOWN_EXTERNAL).total_count == 1
    assert ledger.query_forecast_history(current_only=True).total_count == 2
    assert ledger.query_forecast_history(current_only=False).total_count == 1

    # Bounded pagination & deterministic ordering across many rows
    clock.current = datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc)
    many = [
        _sub(
            event=ev2,
            fa_id=f"f_x_{i:02d}",
            fa_name=f"Fighter X {i:02d}",
            fb_id=f"f_y_{i:02d}",
            fb_name=f"Fighter Y {i:02d}",
            prob_a=0.50 + 0.01 * (i % 10),
            rounds=3,
            is_title=False,
        )
        for i in range(12)
    ]
    ledger.record_forecasts_batch(many)
    p1 = ledger.query_forecast_history(limit=5, offset=0)
    p2 = ledger.query_forecast_history(limit=5, offset=5)
    p3 = ledger.query_forecast_history(limit=5, offset=10)
    all_ids = [e.record.forecast_id for e in (*p1.entries, *p2.entries, *p3.entries)]
    assert len(all_ids) == 15 == len(set(all_ids))
    assert p1.total_count == 15 and p1.total_ledger_forecasts == 15

    # Human-readable exclusion reasons helper
    assert "pre-event eligibility cutoff" in format_exclusion_reasons("recorded_at_or_after_cutoff").lower()
    assert format_exclusion_reasons(None) == ""
    assert inspect_forecast_submission(many[0], as_of_utc=clock()).expected_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE


# ------------------------------------------------------------------ 7. P1 review regressions: strict SOURCE_COMMIT verification
def test_p1_recording_requires_valid_source_commit_marker_and_preserves_existing_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from src.predict import Predictor

    tmp_data = _copy_processed(tmp_path / "processed_p1")
    marker = tmp_data / "SOURCE_COMMIT"
    valid_commit_bytes = marker.read_bytes()

    pred = Predictor(data_dir=tmp_data)
    prov = pred.provenance
    assert prov is not None

    ev_date = date.fromisoformat(prov.latest_historical_fight_date) + timedelta(days=14)
    cutoff_dt = datetime(ev_date.year, ev_date.month, ev_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1)
    clock = SteppableClock(cutoff_dt - timedelta(hours=3))

    db_path = tmp_path / "p1_ledger.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    cfg = resolve_local_ledger_config({LOCAL_LEDGER_ENABLE_ENV: "1", LOCAL_LEDGER_PATH_ENV: str(db_path)})

    # Seed one pre-existing record to confirm failed verifications never alter existing DB contents.
    seeded = ledger.record_forecast(
        _sub(
            event=EventRef("UFC Preexisting", ev_date, event_source_ref="wikipedia:UFC_Preexisting"),
            fa_id="f_seed_1",
            fa_name="Seed One",
            fb_id="f_seed_2",
            fb_name="Seed Two",
            provenance=prov,
        )
    )
    assert seeded.created is True

    card = pd.DataFrame([
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Max Holloway", "notes": ""},
    ])
    ev_key = make_event_key("UFC_P1", "UFC P1 Marker", ev_date)
    bouts, _ = resolve_card(card, pred.fighters, pred.roster, event_key=ev_key)
    p0 = pred.predict_ids(
        bouts[0].res_1.prediction_fighter_id,
        bouts[0].res_2.prediction_fighter_id,
        weight_class="Featherweight",
        scheduled_rounds=5,
        is_title=False,
    )
    preds_df = pd.DataFrame([{
        "segment": "Main card",
        "Weight class": "Featherweight",
        "Fighter 1": "Andre Fili",
        "Fighter 2": "Max Holloway",
        "scheduled_rounds": 5,
        "is_title": False,
    }])
    snap = build_card_forecast_snapshot(
        event_key=ev_key,
        event_ref=build_event_ref("UFC P1 Marker", ev_date, "UFC_P1"),
        preds_df=preds_df,
        bouts=bouts,
        raw_predictions=[p0],
        predictor=pred,
        preview_time_utc=clock(),
    )
    sel_keys = [snap.bouts[0].slot_key]

    def _assert_only_seeded_exists() -> None:
        assert [r.forecast_id for r in ledger.list_forecasts()] == [seeded.record.forecast_id]
        assert [e.event_id for e in ledger.list_events()] == [seeded.record.event_id]
        assert [m.matchup_id for m in ledger.list_matchups()] == [seeded.record.matchup_id]

    # Build a valid preview first so we can test post-preview corruption too.
    valid_preview = build_recording_preview(
        snapshot=snap,
        selected_slot_keys=sel_keys,
        ledger=ledger,
        ledger_config=cfg,
        predictor=pred,
        preview_time_utc=clock(),
    )

    # 1-5 & 7. Missing, empty, whitespace-only, invalid UTF-8, malformed multi-line, mismatched markers
    #          MUST be rejected BOTH before preview AND immediately before commit!
    bad_cases: list[tuple[str, bytes | None, str]] = [
        ("missing", None, "missing"),
        ("empty", b"", "empty or whitespace"),
        ("whitespace_only", b"   \n\t \r\n", "empty or whitespace"),
        ("invalid_utf8", b"\xff\xfe\x00notutf8", "invalid utf-8"),
        ("malformed_multiline", b"abc123\ndef456\n", "malformed"),
        ("mismatched", b"0000000000000000000000000000000000000000\n", "disagrees"),
    ]
    for case_name, payload_bytes, match_text in bad_cases:
        if payload_bytes is None:
            marker.unlink(missing_ok=True)
        else:
            marker.write_bytes(payload_bytes)

        with pytest.raises(ModelProvenanceError, match=f"(?i){match_text}"):
            build_recording_preview(
                snapshot=snap,
                selected_slot_keys=sel_keys,
                ledger=ledger,
                ledger_config=cfg,
                predictor=pred,
                preview_time_utc=clock(),
            )
        with pytest.raises(ModelProvenanceError, match=f"(?i){match_text}"):
            commit_recording_preview(
                valid_preview,
                current_config=cfg,
                current_snapshot=snap,
                current_selected_slot_keys=sel_keys,
                ledger=ledger,
                predictor=pred,
            )
        _assert_only_seeded_exists()

    # 6. Unreadable marker via controlled filesystem mock (PermissionError -> ModelProvenanceError)
    marker.write_bytes(valid_commit_bytes)
    orig_read_bytes = Path.read_bytes

    def _mock_unreadable(self: Path) -> bytes:
        if self == marker:
            raise PermissionError(f"Permission denied: {self}")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _mock_unreadable)
    try:
        with pytest.raises(ModelProvenanceError, match="(?i)could not read|permission denied"):
            build_recording_preview(
                snapshot=snap,
                selected_slot_keys=sel_keys,
                ledger=ledger,
                ledger_config=cfg,
                predictor=pred,
                preview_time_utc=clock(),
            )
        with pytest.raises(ModelProvenanceError, match="(?i)could not read|permission denied"):
            commit_recording_preview(
                valid_preview,
                current_config=cfg,
                current_snapshot=snap,
                current_selected_slot_keys=sel_keys,
                ledger=ledger,
                predictor=pred,
            )
        _assert_only_seeded_exists()
    finally:
        monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)

    # 8. Restored valid marker -> fresh preview and confirmation succeed cleanly!
    marker.write_bytes(valid_commit_bytes)
    restored_preview = build_recording_preview(
        snapshot=snap,
        selected_slot_keys=sel_keys,
        ledger=ledger,
        ledger_config=cfg,
        predictor=pred,
        preview_time_utc=clock(),
    )
    summary = commit_recording_preview(
        restored_preview,
        current_config=cfg,
        current_snapshot=snap,
        current_selected_slot_keys=sel_keys,
        ledger=ledger,
        predictor=pred,
    )
    assert summary.new_forecast_count == 1
    assert len(ledger.list_forecasts()) == 2


# ------------------------------------------------------------------ 8. P2 review regressions: duplicate preview eligibility
def test_p2_duplicate_preview_preserves_persisted_eligibility_mixed_batch_cutoff_and_concurrency(
    tmp_path: Path, predictor
):
    prov = predictor.provenance
    assert prov is not None
    ev_date = date.fromisoformat(prov.latest_historical_fight_date) + timedelta(days=14)
    cutoff_dt = datetime(ev_date.year, ev_date.month, ev_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1)

    clock = SteppableClock(cutoff_dt - timedelta(hours=3))
    db_path = tmp_path / "p2_dup_elig.sqlite3"
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    cfg = resolve_local_ledger_config({LOCAL_LEDGER_ENABLE_ENV: "1", LOCAL_LEDGER_PATH_ENV: str(db_path)})

    card = pd.DataFrame([
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Max Holloway", "notes": ""},
        {"segment": "Main card", "weight_class": "Lightweight", "fighter_1": "Islam Makhachev", "fighter_2": "Charles Oliveira", "notes": ""},
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Kai Kamaka III", "notes": ""},
    ])
    ev_key = make_event_key("UFC_DupElig", "UFC Dup Elig", ev_date)

    def _build_snap(card_df: pd.DataFrame, *, force_title_idx: int | None = None):
        bouts, _ = resolve_card(card_df, predictor.fighters, predictor.roster, event_key=ev_key)
        rows = []
        raw_preds = []
        for idx, (r, b) in enumerate(zip(card_df.itertuples(), bouts)):
            is_title = ("championship" in str(r.notes).lower()) or (force_title_idx == idx)
            sched_r = 5 if (is_title or idx == 0) else 3
            p = predictor.predict_ids(
                b.res_1.prediction_fighter_id,
                b.res_2.prediction_fighter_id,
                weight_class=r.weight_class,
                scheduled_rounds=sched_r,
                is_title=is_title,
            )
            raw_preds.append(p)
            rows.append({
                "segment": r.segment,
                "Weight class": r.weight_class,
                "Fighter 1": r.fighter_1,
                "Fighter 2": r.fighter_2,
                "scheduled_rounds": sched_r,
                "is_title": is_title,
            })
        return build_card_forecast_snapshot(
            event_key=ev_key,
            event_ref=build_event_ref("UFC Dup Elig", ev_date, "UFC_DupElig"),
            preds_df=pd.DataFrame(rows),
            bouts=bouts,
            raw_predictions=raw_preds,
            predictor=predictor,
            preview_time_utc=clock(),
        )

    snap1 = _build_snap(card)
    sk0, sk1, sk2 = [b.slot_key for b in snap1.bouts]

    # 1. Record bout 0 BEFORE cutoff (prospectively eligible) and bout 1 BEFORE cutoff (will later be revised).
    pre_pv = build_recording_preview(
        snapshot=snap1,
        selected_slot_keys=[sk0, sk1],
        ledger=ledger,
        ledger_config=cfg,
        predictor=predictor,
        preview_time_utc=clock(),
    )
    pre_res = commit_recording_preview(
        pre_pv,
        current_config=cfg,
        current_snapshot=snap1,
        current_selected_slot_keys=[sk0, sk1],
        ledger=ledger,
        predictor=predictor,
    )
    assert pre_res.new_forecast_count == 2
    assert pre_res.prospective_eligible_count == 2
    orig_rec0 = pre_res.outcomes[0].write_result.record
    orig_ts0 = orig_rec0.recorded_at_utc

    # 2. Advance clock PAST cutoff; preview identical bout 0 -> MUST show persisted eligible status & orig timestamp!
    clock.current = cutoff_dt + timedelta(hours=2)
    dup_pv = build_recording_preview(
        snapshot=snap1,
        selected_slot_keys=[sk0],
        ledger=ledger,
        ledger_config=cfg,
        predictor=predictor,
        preview_time_utc=clock(),
    )
    item0 = dup_pv.items[0]
    assert item0.expected_action is PreviewAction.DUPLICATE
    assert item0.effective_eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert item0.effective_exclusion_reasons == ()
    assert item0.existing_head_recorded_at_utc == orig_ts0
    assert dup_pv.expected_prospective_eligible_count == 1
    assert dup_pv.expected_excluded_count == 0
    assert dup_pv.expected_new_or_revised_excluded_count == 0
    assert dup_pv.existing_excluded_duplicate_count == 0

    dup_res = commit_recording_preview(
        dup_pv,
        current_config=cfg,
        current_snapshot=snap1,
        current_selected_slot_keys=[sk0],
        ledger=ledger,
        predictor=predictor,
    )
    assert dup_res.deduplicated_count == 1
    assert dup_res.prospective_eligible_count == 1
    assert dup_res.excluded_count == 0
    assert dup_res.eligibility_changes == ()  # NO misleading eligibility-change warning!
    assert dup_res.outcomes[0].write_result.record == orig_rec0

    # 3. Record bout 2 AFTER cutoff (persisted as EXCLUDED), then preview it as a duplicate!
    late_pv = build_recording_preview(
        snapshot=snap1,
        selected_slot_keys=[sk2],
        ledger=ledger,
        ledger_config=cfg,
        predictor=predictor,
        preview_time_utc=clock(),
    )
    assert late_pv.expected_new_or_revised_excluded_count == 1
    late_res = commit_recording_preview(
        late_pv,
        current_config=cfg,
        current_snapshot=snap1,
        current_selected_slot_keys=[sk2],
        ledger=ledger,
        predictor=predictor,
    )
    orig_excl2 = late_res.outcomes[0].write_result.record
    assert orig_excl2.eligibility_status is EligibilityStatus.EXCLUDED

    # Preview previously-excluded duplicate (even if evaluated at an earlier clock, persisted status wins!)
    dup_excl_pv = build_recording_preview(
        snapshot=snap1,
        selected_slot_keys=[sk2],
        ledger=ledger,
        ledger_config=cfg,
        predictor=predictor,
        preview_time_utc=cutoff_dt - timedelta(hours=1),
    )
    assert dup_excl_pv.items[0].expected_action is PreviewAction.DUPLICATE
    assert dup_excl_pv.items[0].effective_eligibility_status is EligibilityStatus.EXCLUDED
    assert dup_excl_pv.items[0].effective_exclusion_reasons == orig_excl2.exclusion_reasons
    assert dup_excl_pv.items[0].existing_head_recorded_at_utc == orig_excl2.recorded_at_utc
    assert dup_excl_pv.existing_excluded_duplicate_count == 1
    assert dup_excl_pv.expected_new_or_revised_excluded_count == 0
    dup_excl_res = commit_recording_preview(
        dup_excl_pv,
        current_config=cfg,
        current_snapshot=snap1,
        current_selected_slot_keys=[sk2],
        ledger=ledger,
        predictor=predictor,
    )
    assert dup_excl_res.deduplicated_count == 1
    assert dup_excl_res.eligibility_changes == ()

    # 4. Mixed batch AFTER cutoff: bout 0 (eligible dup) + bout 1 (revised -> excluded) + bout 3 (new -> excluded)
    card_mixed = pd.concat(
        [
            card.iloc[[0, 1]],
            pd.DataFrame([{"segment": "Prelims", "weight_class": "Lightweight", "fighter_1": "Max Holloway", "fighter_2": "Charles Oliveira", "notes": ""}]),
        ],
        ignore_index=True,
    )
    snap_mixed = _build_snap(card_mixed, force_title_idx=1)
    m_keys = [b.slot_key for b in snap_mixed.bouts]
    mixed_pv = build_recording_preview(
        snapshot=snap_mixed,
        selected_slot_keys=m_keys,
        ledger=ledger,
        ledger_config=cfg,
        predictor=predictor,
        preview_time_utc=clock(),
    )
    assert mixed_pv.expected_duplicate_count == 1
    assert mixed_pv.expected_revision_count == 1
    assert mixed_pv.expected_new_count == 1
    assert mixed_pv.expected_prospective_eligible_count == 1  # bout 0 preserved eligible!
    assert mixed_pv.expected_excluded_count == 2              # bout 1 revision + bout 3 new
    assert mixed_pv.expected_new_or_revised_excluded_count == 2
    assert mixed_pv.existing_excluded_duplicate_count == 0

    # Concurrent change to bout 0 AFTER previewing it as a duplicate MUST still raise StaleRevisionConflictError!
    other_ledger = ForecastLedger(db_path, clock=SteppableClock(clock()))
    other_sub0 = ForecastSubmission.from_prediction(
        event=build_event_ref("UFC Dup Elig", ev_date, "UFC_DupElig"),
        fighter_a=snap_mixed.bouts[0].bout_resolution.res_1,
        fighter_b=snap_mixed.bouts[0].bout_resolution.res_2,
        context=BoutContext("Catch Weight", 3, False),
        prediction=predictor.predict_ids(
            snap_mixed.bouts[0].bout_resolution.res_1.prediction_fighter_id,
            snap_mixed.bouts[0].bout_resolution.res_2.prediction_fighter_id,
            weight_class="Catch Weight",
            scheduled_rounds=3,
            is_title=False,
        ),
        provenance=prov,
    )
    other_ledger.record_forecast(other_sub0)

    with pytest.raises(StaleRevisionConflictError):
        commit_recording_preview(
            mixed_pv,
            current_config=cfg,
            current_snapshot=snap_mixed,
            current_selected_slot_keys=m_keys,
            ledger=ledger,
            predictor=predictor,
        )


# ------------------------------------------------------------------ 9. P2 review regressions: DB-bounded matchup revisions
def test_p2_query_forecast_history_bounded_matchup_revisions_over_100(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock, name="revs105.sqlite3")

    ev = EventRef("UFC 105 Revisions", "2026-12-22", event_source_ref="wikipedia:UFC_105_Revs")
    # Seed 105 revisions for matchup A and 3 revisions for matchup B.
    for i in range(105):
        clock.advance(seconds=1)
        pa = 0.20 + i * 0.005
        ledger.record_forecast(_sub(event=ev, fa_id="f_a1", fa_name="Alpha One", fb_id="f_a2", fb_name="Alpha Two", prob_a=pa))
    for i in range(3):
        clock.advance(seconds=1)
        pa = 0.40 + i * 0.05
        ledger.record_forecast(_sub(event=ev, fa_id="f_b1", fa_name="Beta One", fb_id="f_b2", fb_name="Beta Two", prob_a=pa, rounds=3, is_title=False))

    ev_id = derive_event_id("2026-12-22", "UFC 105 Revisions", "wikipedia:UFC_105_Revs")
    mu_a = derive_matchup_id(ev_id, "f_a1", "f_a2")
    mu_b = derive_matchup_id(ev_id, "f_b1", "f_b2")

    # First, middle, and final pages of matchup A (25 per page -> 5 pages: 25, 25, 25, 25, 5)
    p1 = ledger.query_forecast_history(matchup_id=mu_a, limit=25, offset=0)
    p3 = ledger.query_forecast_history(matchup_id=mu_a, limit=25, offset=50)
    p5 = ledger.query_forecast_history(matchup_id=mu_a, limit=25, offset=100)

    assert p1.total_count == 105 and p1.total_ledger_forecasts == 108
    assert [e.record.revision_number for e in p1.entries] == list(range(105, 80, -1))
    assert [e.is_current_revision for e in p1.entries] == [True] + [False] * 24
    assert all(e.latest_revision_number == 105 for e in p1.entries)

    assert [e.record.revision_number for e in p3.entries] == list(range(55, 30, -1))
    assert all(e.is_current_revision is False and e.latest_revision_number == 105 for e in p3.entries)

    assert [e.record.revision_number for e in p5.entries] == [5, 4, 3, 2, 1]
    assert all(e.is_current_revision is False and e.latest_revision_number == 105 for e in p5.entries)
    assert p5.entries[-1].record.supersedes_forecast_id is None

    # Every revision 1..105 is reachable across the 5 bounded pages with zero overlap.
    all_revs: list[int] = []
    for off in range(0, 105, 25):
        pg = ledger.query_forecast_history(matchup_id=mu_a, limit=25, offset=off)
        all_revs.extend(e.record.revision_number for e in pg.entries)
    assert all_revs == list(range(105, 0, -1))

    # Matchup B is completely isolated with its own head rev 3.
    pb = ledger.query_forecast_history(matchup_id=mu_b, limit=25, offset=0)
    assert pb.total_count == 3
    assert [e.record.revision_number for e in pb.entries] == [3, 2, 1]
    assert [e.is_current_revision for e in pb.entries] == [True, False, False]
