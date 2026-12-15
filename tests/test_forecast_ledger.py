"""Comprehensive regression, negative, concurrency, and integration tests for M5A.1.

All tests use temporary SQLite databases exclusively and never modify committed
model artifacts or touch data/local/.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, PROCESSED_DIR
from src.forecast_ledger import (
    DEFAULT_LEDGER_PATH,
    FORECAST_FORMAT_VERSION,
    PROBABILITY_TOLERANCE,
    SCHEMA_VERSION,
    ArtifactDigest,
    BoutContext,
    CutoffSource,
    EligibilityStatus,
    EventRef,
    FighterCohort,
    FighterEntry,
    FighterOrientation,
    ForecastLedger,
    ForecastSubmission,
    ForecastValidationError,
    LedgerError,
    LedgerNotInitializedError,
    MatchupCohort,
    MatchupNotFoundError,
    ModelProvenance,
    ModelProvenanceError,
    ModelProvenanceMismatchError,
    OutcomeStatus,
    OutcomeSubmission,
    OutcomeValidationError,
    SchemaVersionError,
    UnsupportedSchemaVersionError,
    collect_model_provenance,
    compute_artifact_fingerprint,
    compute_eligibility_cutoff,
    derive_event_id,
    derive_matchup_id,
    verify_model_provenance,
)
from src.identity import ResolutionStatus, resolve_card, resolve_fighter


# ------------------------------------------------------------------ test fixtures & helpers
class SteppableClock:
    """Deterministic timezone-aware UTC clock for testing timestamps and retries."""

    def __init__(self, start: datetime):
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


def _sample_provenance(
    *,
    fingerprint: str = "a" * 64,
    data_source_commit: str = "32a944381ee622963a979cc40fa6a9c12d401f4e",
    latest_historical_fight_date: str = "2026-12-12",
    predictor_as_of_date: str = "2026-12-13",
    model_trained_at_utc: str | None = "2026-12-15T05:53:28+00:00",
    model_type: str = "logistic_regression",
    model_version: str = "1.0",
    app_git_revision: str | None = "ff15711e21714bccae61854a561c4cdea8fbedae",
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
        app_git_revision=app_git_revision,
    )


def _sample_submission(
    *,
    event: EventRef | None = None,
    fighter_a: FighterEntry | None = None,
    fighter_b: FighterEntry | None = None,
    context: BoutContext | None = None,
    prob_a: float = 0.625,
    prob_b: float | None = None,
    provenance: ModelProvenance | None = None,
    include_method: bool = True,
    include_rounds: bool = True,
    is_historical_replay: bool = False,
) -> ForecastSubmission:
    ev = event or EventRef(
        event_name="UFC 340: Makhachev vs. Topuria",
        scheduled_date="2026-12-20",
        event_start_utc=None,
        event_source_ref="UFC 340",
    )
    fa = fighter_a or FighterEntry(
        fighter_id="f_001_makhachev",
        display_name="Islam Makhachev",
        resolution_status=ResolutionStatus.EXACT,
        prior_fights=16,
        resolution_reason="Exact match to Islam Makhachev.",
    )
    fb = fighter_b or FighterEntry(
        fighter_id="f_002_topuria",
        display_name="Ilia Topuria",
        resolution_status=ResolutionStatus.EXACT,
        prior_fights=8,
        resolution_reason="Exact match to Ilia Topuria.",
    )
    ctx = context or BoutContext(weight_class="Lightweight", scheduled_rounds=5, is_title=True)
    pb = (1.0 - prob_a) if prob_b is None else prob_b
    prov = provenance or _sample_provenance()

    method_overall = None
    joint_a = None
    joint_b = None
    given_a = None
    given_b = None
    round_distance = None
    round_probs = None

    if include_method:
        given_a = {"KO/TKO": 0.25, "SUB": 0.45, "DEC": 0.30}
        given_b = {"KO/TKO": 0.50, "SUB": 0.15, "DEC": 0.35}
        joint_a = {m: prob_a * given_a[m] for m in ("KO/TKO", "SUB", "DEC")}
        joint_b = {m: pb * given_b[m] for m in ("KO/TKO", "SUB", "DEC")}
        method_overall = {m: joint_a[m] + joint_b[m] for m in ("KO/TKO", "SUB", "DEC")}
        if include_rounds:
            round_distance = method_overall["DEC"]
            finish_prob = 1.0 - round_distance
            if ctx.scheduled_rounds == 5:
                weights = (0.36, 0.27, 0.17, 0.11, 0.09)
            else:
                weights = (0.52, 0.32, 0.16)
            round_probs = tuple(finish_prob * w for w in weights)

    return ForecastSubmission(
        event=ev,
        fighter_a=fa,
        fighter_b=fb,
        context=ctx,
        prob_a=prob_a,
        prob_b=pb,
        provenance=prov,
        method_overall=method_overall,
        joint_a=joint_a,
        joint_b=joint_b,
        given_a_wins=given_a,
        given_b_wins=given_b,
        round_distance_prob=round_distance,
        round_probs=round_probs,
        is_historical_replay=is_historical_replay,
    )


def _init_ledger(tmp_path: Path, clock: SteppableClock | None = None, name: str = "ledger.sqlite3") -> ForecastLedger:
    clk = clock or SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(tmp_path / name, clock=clk)
    ledger.initialize()
    return ledger


# ------------------------------------------------------------------ 1. opt-in, init, reopen, schema versions
def test_no_import_time_or_instantiation_database_creation(tmp_path: Path):
    """Importing modules or constructing ForecastLedger must create no files or directories."""
    custom_db = tmp_path / "nested" / "dir" / "forecasts.sqlite3"
    ledger = ForecastLedger(custom_db)
    assert not custom_db.exists()
    assert not custom_db.parent.exists()

    with pytest.raises(LedgerNotInitializedError):
        ledger.list_forecasts()
    assert not custom_db.exists()

    # Subprocess clean-import check verifying DEFAULT_LEDGER_PATH is untouched.
    before_default = DEFAULT_LEDGER_PATH.exists()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.model_provenance, src.forecast_ledger; "
            "from src.forecast_ledger import DEFAULT_LEDGER_PATH, ForecastLedger; "
            "ForecastLedger(DEFAULT_LEDGER_PATH)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert DEFAULT_LEDGER_PATH.exists() == before_default


def test_initialize_repeatable_and_reopen_preserves_records(tmp_path: Path):
    db_path = tmp_path / "sub" / "forecasts.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    assert ledger.initialize() == SCHEMA_VERSION
    assert db_path.is_file()
    assert ledger.schema_version() == SCHEMA_VERSION

    res = ledger.record_forecast(_sample_submission())
    assert res.created is True

    # Repeatable initialize() must preserve existing rows cleanly.
    assert ledger.initialize() == SCHEMA_VERSION

    # Reopen with a brand-new ForecastLedger instance.
    reopened = ForecastLedger(db_path, clock=clock)
    assert reopened.schema_version() == SCHEMA_VERSION
    fetched = reopened.get_forecast(res.record.forecast_id)
    assert fetched == res.record


def test_reject_memory_path(tmp_path: Path):
    with pytest.raises(LedgerError):
        ForecastLedger(":memory:")


def test_schema_version_handling_rejects_newer_and_corrupt_databases(tmp_path: Path):
    # 1. Newer schema_meta.schema_version must be rejected without modifying the file.
    db_newer_meta = tmp_path / "newer_meta.sqlite3"
    ledger = _init_ledger(tmp_path, name="newer_meta.sqlite3")
    conn = sqlite3.connect(db_newer_meta)
    try:
        conn.execute("UPDATE schema_meta SET schema_version = ?", (SCHEMA_VERSION + 1,))
        conn.commit()
    finally:
        conn.close()

    before_bytes = db_newer_meta.read_bytes()
    with pytest.raises(UnsupportedSchemaVersionError):
        ForecastLedger(db_newer_meta).initialize()
    with pytest.raises(UnsupportedSchemaVersionError):
        ForecastLedger(db_newer_meta).list_forecasts()
    assert db_newer_meta.read_bytes() == before_bytes

    # 2. Newer PRAGMA user_version must be rejected without modifying the file.
    db_newer_pragma = tmp_path / "newer_pragma.sqlite3"
    conn = sqlite3.connect(db_newer_pragma)
    try:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
        conn.commit()
    finally:
        conn.close()
    before_pragma_bytes = db_newer_pragma.read_bytes()
    with pytest.raises(UnsupportedSchemaVersionError):
        ForecastLedger(db_newer_pragma).initialize()
    assert db_newer_pragma.read_bytes() == before_pragma_bytes

    # 3. Non-ledger SQLite database with unrelated tables must fail cleanly.
    db_foreign = tmp_path / "unrelated.sqlite3"
    conn = sqlite3.connect(db_foreign)
    try:
        conn.execute("CREATE TABLE other_app (id INTEGER PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(SchemaVersionError):
        ForecastLedger(db_foreign).initialize()

    # 4. Dropped immutability trigger must be detected on open/initialize.
    db_tampered = tmp_path / "missing_trigger.sqlite3"
    _init_ledger(tmp_path, name="missing_trigger.sqlite3")
    conn = sqlite3.connect(db_tampered)
    try:
        conn.execute("DROP TRIGGER trg_forecasts_no_delete")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(SchemaVersionError, match="missing required integrity/immutability triggers"):
        ForecastLedger(db_tampered).list_forecasts()

    # 5. Empty existing 0-byte file fails reads until explicitly initialized.
    db_empty = tmp_path / "empty.sqlite3"
    db_empty.touch()
    with pytest.raises(LedgerNotInitializedError):
        ForecastLedger(db_empty).list_forecasts()
    assert ForecastLedger(db_empty).initialize() == SCHEMA_VERSION


# ------------------------------------------------------------------ 2. foreign keys & transaction rollback
def test_foreign_keys_enforced_and_transaction_rollback_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ledger = _init_ledger(tmp_path)

    # Verify foreign-key enforcement directly on ledger connection.
    conn = ledger._connect_existing()
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO matchups (matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc)
                VALUES ('mu_orphan', 'ev_does_not_exist', 'a', 'b', '2026-12-16T00:00:00+00:00')
                """
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO outcomes (
                    outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                    source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
                ) VALUES ('oc_orphan', 'mu_missing', '2026-12-21T00:00:00+00:00', 'draw', NULL,
                          'manual:test', 1, NULL, ?)
                """,
                ("b" * 64,),
            )
    finally:
        conn.close()

    # Verify transaction rollback: inject failure after events/matchups insert, before forecasts commit.
    orig_uuid4 = sys.modules["src.forecast_ledger"].uuid.uuid4

    def _boom():
        raise RuntimeError("simulated mid-transaction failure")

    monkeypatch.setattr(sys.modules["src.forecast_ledger"].uuid, "uuid4", _boom)
    with pytest.raises(RuntimeError, match="simulated mid-transaction failure"):
        ledger.record_forecast(_sample_submission())
    monkeypatch.setattr(sys.modules["src.forecast_ledger"].uuid, "uuid4", orig_uuid4)

    # Zero orphaned events, matchups, or forecasts remain after rollback.
    conn = ledger._connect_existing()
    try:
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM matchups").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 0
    finally:
        conn.close()


# ------------------------------------------------------------------ 3. insertion, retrieval & full-precision round trips
def test_forecast_insertion_retrieval_and_full_precision_round_trip(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 34, 56, 789123, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    # Tricky IEEE-754 float64 values that display rounding would corrupt.
    pa = 0.6123456789012345
    pb = 1.0 - pa
    ga = {"KO/TKO": 0.21345678901234568, "SUB": 0.43219876543219877, "DEC": 1.0 - 0.21345678901234568 - 0.43219876543219877}
    gb = {"KO/TKO": 0.5123456789012346, "SUB": 0.14321987654321988, "DEC": 1.0 - 0.5123456789012346 - 0.14321987654321988}
    ja = {m: pa * ga[m] for m in ("KO/TKO", "SUB", "DEC")}
    jb = {m: pb * gb[m] for m in ("KO/TKO", "SUB", "DEC")}
    ov = {m: ja[m] + jb[m] for m in ("KO/TKO", "SUB", "DEC")}
    dist = ov["DEC"]
    split = (0.5238095238095238, 0.3169734151329243, 0.15921706105755185)
    rprobs = tuple((1.0 - dist) * s for s in split)

    sub = ForecastSubmission(
        event=EventRef("UFC Fight Night: Exact", "2026-12-20", event_source_ref="UFC_FN_Exact"),
        fighter_a=FighterEntry("f_alpha", "Alpha Fighter", ResolutionStatus.EXACT, 10, "Exact match"),
        fighter_b=FighterEntry("f_beta", "Beta Fighter", ResolutionStatus.ALIAS, 5, "Alias match"),
        context=BoutContext("Welterweight", 3, False),
        prob_a=pa,
        prob_b=pb,
        provenance=_sample_provenance(),
        method_overall=ov,
        joint_a=ja,
        joint_b=jb,
        given_a_wins=ga,
        given_b_wins=gb,
        round_distance_prob=dist,
        round_probs=rprobs,
    )

    wr = ledger.record_forecast(sub)
    assert wr.created is True
    assert wr.deduplicated is False
    rec = wr.record

    assert rec.forecast_format_version == FORECAST_FORMAT_VERSION
    assert rec.recorded_at_utc == "2026-12-16T12:34:56.789123+00:00"
    assert rec.original_orientation is FighterOrientation.CANONICAL
    assert rec.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert rec.exclusion_reason is None
    assert rec.eligibility_cutoff_source is CutoffSource.SCHEDULED_DATE_PREV_DAY_00_UTC
    assert rec.eligibility_cutoff_utc == "2026-12-19T00:00:00+00:00"
    assert rec.revision_number == 1
    assert rec.supersedes_forecast_id is None

    # Exact bit-for-bit IEEE-754 double round-trip (no display rounding!).
    fetched = ledger.get_forecast(rec.forecast_id)
    assert fetched is not None
    assert fetched.prob_a == pa
    assert fetched.prob_b == pb
    assert fetched.method_overall == ov
    assert fetched.joint_a == ja
    assert fetched.joint_b == jb
    assert fetched.given_a_wins == ga
    assert fetched.given_b_wins == gb
    assert fetched.round_distance_prob == dist
    assert fetched.round_probs == rprobs
    assert fetched.probability_for("f_alpha") == pa
    assert fetched.probability_for("f_beta") == pb
    with pytest.raises(KeyError):
        fetched.probability_for("f_unknown")

    # Query helpers work cleanly.
    assert ledger.get_event(rec.event_id) is not None
    assert ledger.get_matchup(rec.matchup_id) is not None
    assert len(ledger.list_matchups(event_id=rec.event_id)) == 1
    assert ledger.get_latest_forecast(rec.matchup_id) == fetched
    assert ledger.list_forecasts(event_id=rec.event_id) == [fetched]
    assert ledger.list_forecasts(eligibility_status=EligibilityStatus.PROSPECTIVE_ELIGIBLE) == [fetched]
    assert ledger.list_forecasts(matchup_cohort=MatchupCohort.KNOWN_WITH_HISTORY) == [fetched]

    # Tiny unrounded probability shift (1e-12, identical at 1-decimal % display) MUST produce rev 2!
    pa2 = pa + 1e-12
    pb2 = 1.0 - pa2
    sub2 = _sample_submission(
        event=sub.event,
        fighter_a=sub.fighter_a,
        fighter_b=sub.fighter_b,
        context=sub.context,
        prob_a=pa2,
        prob_b=pb2,
        include_method=False,
    )
    wr2 = ledger.record_forecast(sub2)
    assert wr2.created is True
    assert wr2.record.revision_number == 2
    assert wr2.record.supersedes_forecast_id == rec.forecast_id
    assert wr2.record.prob_a == pa2


# ------------------------------------------------------------------ 4. deduplication, concurrency & revision chains
def test_duplicate_submissions_ignore_timestamp_and_random_id(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    sub = _sample_submission()
    first = ledger.record_forecast(sub)
    assert first.created is True and first.deduplicated is False

    # Advance clock by hours: identical retry MUST deduplicate against rev 1.
    clock.advance(hours=6, minutes=15)
    retry = ledger.record_forecast(sub)
    assert retry.created is False and retry.deduplicated is True
    assert retry.record.forecast_id == first.record.forecast_id
    assert retry.record.recorded_at_utc == first.record.recorded_at_utc
    assert len(ledger.get_matchup_forecasts(first.record.matchup_id)) == 1


def test_concurrent_duplicate_submissions_deduplicate_atomically(tmp_path: Path):
    db_path = tmp_path / "concurrent.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    n_workers = 8
    barrier = threading.Barrier(n_workers)
    sub = _sample_submission()

    def _submit(i: int):
        worker_clock = SteppableClock(datetime(2026, 12, 16, 10, 0, i, tzinfo=timezone.utc))
        worker_ledger = ForecastLedger(db_path, clock=worker_clock)
        barrier.wait()
        return worker_ledger.record_forecast(sub)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_submit, range(n_workers)))

    created_count = sum(1 for r in results if r.created)
    dedup_count = sum(1 for r in results if r.deduplicated)
    assert created_count == 1
    assert dedup_count == n_workers - 1
    ids = {r.record.forecast_id for r in results}
    assert len(ids) == 1
    assert len(ledger.get_matchup_forecasts(results[0].record.matchup_id)) == 1


def test_concurrent_distinct_revisions_form_clean_linear_chain(tmp_path: Path):
    db_path = tmp_path / "concurrent_revs.sqlite3"
    base_ledger = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 10, 0, 0, tzinfo=timezone.utc)))
    base_ledger.initialize()

    n_workers = 6
    barrier = threading.Barrier(n_workers)

    def _submit(i: int):
        worker_ledger = ForecastLedger(
            db_path,
            clock=SteppableClock(datetime(2026, 12, 16, 10, i, 0, tzinfo=timezone.utc)),
        )
        sub = _sample_submission(prob_a=0.50 + 0.01 * i)
        barrier.wait()
        return worker_ledger.record_forecast(sub)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_submit, range(n_workers)))

    assert all(r.created for r in results)
    revs = base_ledger.get_matchup_forecasts(results[0].record.matchup_id)
    assert [r.revision_number for r in revs] == list(range(1, n_workers + 1))
    assert revs[0].supersedes_forecast_id is None
    for prev, cur in zip(revs, revs[1:]):
        assert cur.supersedes_forecast_id == prev.forecast_id


def test_context_model_dataset_and_a_to_b_to_a_revisions(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 8, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    sub_a = _sample_submission(context=BoutContext("Lightweight", 3, False))
    r1 = ledger.record_forecast(sub_a)
    assert r1.created and r1.record.revision_number == 1

    # Context change (3 rounds -> 5 rounds title) -> rev 2.
    clock.advance(hours=1)
    sub_b = _sample_submission(context=BoutContext("Lightweight", 5, True))
    r2 = ledger.record_forecast(sub_b)
    assert r2.created and r2.record.revision_number == 2
    assert r2.record.supersedes_forecast_id == r1.record.forecast_id
    assert r2.record.matchup_id == r1.record.matchup_id

    # Legitimate A -> B -> A revert -> MUST create rev 3 superseding rev 2!
    clock.advance(hours=1)
    r3 = ledger.record_forecast(sub_a)
    assert r3.created and r3.deduplicated is False
    assert r3.record.revision_number == 3
    assert r3.record.supersedes_forecast_id == r2.record.forecast_id
    assert r3.record.dedup_fingerprint == r1.record.dedup_fingerprint

    # Retry of A immediately after rev 3 -> deduplicates against rev 3.
    clock.advance(minutes=10)
    r3_retry = ledger.record_forecast(sub_a)
    assert r3_retry.deduplicated and r3_retry.record.forecast_id == r3.record.forecast_id

    # Model artifact change -> rev 4.
    clock.advance(hours=1)
    sub_model = _sample_submission(
        context=BoutContext("Lightweight", 3, False),
        provenance=_sample_provenance(fingerprint="b" * 64),
    )
    r4 = ledger.record_forecast(sub_model)
    assert r4.created and r4.record.revision_number == 4
    assert r4.record.supersedes_forecast_id == r3.record.forecast_id

    # Dataset source commit change -> rev 5.
    clock.advance(hours=1)
    sub_data = _sample_submission(
        context=BoutContext("Lightweight", 3, False),
        provenance=_sample_provenance(
            fingerprint="b" * 64,
            data_source_commit="9999999999999999999999999999999999999999",
        ),
    )
    r5 = ledger.record_forecast(sub_data)
    assert r5.created and r5.record.revision_number == 5
    assert r5.record.supersedes_forecast_id == r4.record.forecast_id

    chain = ledger.get_matchup_forecasts(r1.record.matchup_id)
    assert [r.revision_number for r in chain] == [1, 2, 3, 4, 5]


# ------------------------------------------------------------------ 5. reversal, card reordering, replacements
def test_fighter_reversal_and_card_reordering_preserve_matchup_identity(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    ev = EventRef("UFC 341", "2026-12-20", event_source_ref="UFC 341")
    fa = FighterEntry("f_001", "Fighter One", ResolutionStatus.EXACT, 10)
    fb = FighterEntry("f_002", "Fighter Two", ResolutionStatus.EXACT, 8)
    fc = FighterEntry("f_003", "Fighter Three", ResolutionStatus.EXACT, 6)
    fd = FighterEntry("f_004", "Fighter Four", ResolutionStatus.EXACT, 4)

    # Canonical orientation (f_001 vs f_002)
    s_ab = _sample_submission(event=ev, fighter_a=fa, fighter_b=fb, prob_a=0.62, prob_b=0.38, include_method=False)
    r_ab = ledger.record_forecast(s_ab)
    assert r_ab.record.original_orientation is FighterOrientation.CANONICAL

    # Reversed orientation (f_002 vs f_001): MUST map to the EXACT same matchup_id!
    s_ba = _sample_submission(event=ev, fighter_a=fb, fighter_b=fa, prob_a=0.38, prob_b=0.62, include_method=False)
    r_ba = ledger.record_forecast(s_ba)
    assert r_ba.record.matchup_id == r_ab.record.matchup_id
    assert r_ba.record.original_orientation is FighterOrientation.REVERSED
    assert r_ba.record.fighter_a_id == "f_002"
    assert r_ba.record.fighter_b_id == "f_001"
    assert r_ba.record.probability_for("f_001") == r_ab.record.probability_for("f_001")
    assert len(ledger.list_matchups(event_id=r_ab.record.event_id)) == 1

    # Card reordering: submit two bouts in order [B1, B2], then re-submit in reversed order [B2, B1].
    s_b2 = _sample_submission(event=ev, fighter_a=fc, fighter_b=fd, prob_a=0.55, prob_b=0.45, include_method=False)
    r_b2_first = ledger.record_forecast(s_b2)
    assert r_b2_first.created

    # Reversed card submission order produces identical matchup IDs and deduplicates both.
    r_b2_again = ledger.record_forecast(s_b2)
    r_ba_again = ledger.record_forecast(s_ba)
    assert r_b2_again.deduplicated and r_b2_again.record.matchup_id == r_b2_first.record.matchup_id
    assert r_ba_again.deduplicated and r_ba_again.record.matchup_id == r_ab.record.matchup_id
    assert len(ledger.list_matchups(event_id=r_ab.record.event_id)) == 2


def test_opponent_replacement_creates_distinct_matchup_and_links_outcome(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    ev = EventRef("UFC 342", "2026-12-20", event_source_ref="UFC 342")
    fa = FighterEntry("f_001", "Fighter One", ResolutionStatus.EXACT, 10)
    fb = FighterEntry("f_002", "Original Opponent", ResolutionStatus.EXACT, 8)
    fc = FighterEntry("f_003", "Short Notice Replacement", ResolutionStatus.EXACT, 4)

    orig = ledger.record_forecast(_sample_submission(event=ev, fighter_a=fa, fighter_b=fb))
    repl = ledger.record_forecast(_sample_submission(event=ev, fighter_a=fa, fighter_b=fc, prob_a=0.72))

    assert orig.record.event_id == repl.record.event_id
    assert orig.record.matchup_id != repl.record.matchup_id
    assert len(ledger.list_matchups(event_id=orig.record.event_id)) == 2

    oc = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=orig.record.matchup_id,
            outcome_status=OutcomeStatus.OPPONENT_REPLACED,
            replacement_matchup_id=repl.record.matchup_id,
            source_ref="ufc:official_card_update",
            notes="f_002 withdrew due to injury",
        )
    )
    assert oc.created is True
    assert oc.record.outcome_status is OutcomeStatus.OPPONENT_REPLACED
    assert oc.record.replacement_matchup_id == repl.record.matchup_id
    assert oc.record.winner_fighter_id is None


# ------------------------------------------------------------------ 6. cohorts, unknown, zero-history, ambiguous & placeholders
def test_unknown_external_and_known_zero_history_cohorts_kept_distinct(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    ev = EventRef("UFC 343", "2026-12-20", event_source_ref="UFC 343")

    vet = FighterEntry("f_vet", "Veteran Fighter", ResolutionStatus.EXACT, 12)
    known_zero = FighterEntry("f_known_zero", "Known Prospect", ResolutionStatus.EXACT, 0)
    unknown_ext = FighterEntry("new_zzyzxexternal", "Zzyzx External", ResolutionStatus.UNKNOWN, 0)

    r_hist = ledger.record_forecast(_sample_submission(event=ev, fighter_a=vet, fighter_b=FighterEntry("f_vet2", "Veteran Two", ResolutionStatus.MANUAL, 7)))
    assert r_hist.record.fighter_a_history_cohort is FighterCohort.KNOWN_WITH_HISTORY
    assert r_hist.record.fighter_b_history_cohort is FighterCohort.KNOWN_WITH_HISTORY
    assert r_hist.record.matchup_cohort is MatchupCohort.KNOWN_WITH_HISTORY

    r_zero = ledger.record_forecast(_sample_submission(event=ev, fighter_a=vet, fighter_b=known_zero))
    assert r_zero.record.fighter_a_history_cohort is FighterCohort.KNOWN_WITH_HISTORY
    assert r_zero.record.fighter_b_history_cohort is FighterCohort.KNOWN_ZERO_HISTORY
    assert r_zero.record.fighter_b_resolution_status is ResolutionStatus.EXACT
    assert r_zero.record.fighter_b_prior_fights == 0
    assert r_zero.record.matchup_cohort is MatchupCohort.KNOWN_ZERO_HISTORY
    assert r_zero.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    r_unk = ledger.record_forecast(_sample_submission(event=ev, fighter_a=vet, fighter_b=unknown_ext))
    assert r_unk.record.fighter_b_history_cohort is FighterCohort.UNKNOWN_EXTERNAL
    assert r_unk.record.fighter_b_resolution_status is ResolutionStatus.UNKNOWN
    assert r_unk.record.fighter_b_id == "new_zzyzxexternal"
    assert r_unk.record.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL
    assert r_unk.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    # Separate cohort queries distinguish them cleanly.
    assert [r.forecast_id for r in ledger.list_forecasts(matchup_cohort=MatchupCohort.KNOWN_WITH_HISTORY)] == [r_hist.record.forecast_id]
    assert [r.forecast_id for r in ledger.list_forecasts(matchup_cohort=MatchupCohort.KNOWN_ZERO_HISTORY)] == [r_zero.record.forecast_id]
    assert [r.forecast_id for r in ledger.list_forecasts(matchup_cohort=MatchupCohort.UNKNOWN_EXTERNAL)] == [r_unk.record.forecast_id]

    # Negative cross-checks: unknown with prior_fights > 0 or non-'new_' ID rejected; known with 'new_' ID rejected.
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(event=ev, fighter_b=FighterEntry("new_bad", "Bad Unknown", ResolutionStatus.UNKNOWN, 2)))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(event=ev, fighter_b=FighterEntry("f_not_new", "Bad Unknown", ResolutionStatus.UNKNOWN, 0)))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(event=ev, fighter_b=FighterEntry("new_pretend", "Pretend Known", ResolutionStatus.EXACT, 0)))


@pytest.mark.parametrize(
    "bad_fighter",
    [
        FighterEntry("f_002", "Bruno Silva", ResolutionStatus.AMBIGUOUS, 5),
        FighterEntry("f_002", "Bad Fighter", ResolutionStatus.INVALID, 0),
        FighterEntry("f_002", "Unknown Status", "guessed", 0),
        FighterEntry("new_tbd", "TBD", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("new_tba", "TBA", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("new_tbc", "TBC", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("new_tobedetermined", "To Be Determined", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("new_tobeannounced", "To Be Announced", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("new_tobeconfirmed", "To Be Confirmed", ResolutionStatus.UNKNOWN, 0),
        FighterEntry("f_002", "TBD", ResolutionStatus.EXACT, 0),
        FighterEntry("amb_bruno_123", "Bruno Silva", ResolutionStatus.EXACT, 1),
        FighterEntry("", "Missing ID", ResolutionStatus.EXACT, 1),
        FighterEntry("f_002", "   ", ResolutionStatus.EXACT, 1),
        FighterEntry("f_001_makhachev", "Duplicate Fighter", ResolutionStatus.EXACT, 16),  # same as fighter_a
    ],
)
def test_reject_ambiguous_invalid_placeholder_missing_and_duplicate_identities(tmp_path: Path, bad_fighter: FighterEntry):
    ledger = _init_ledger(tmp_path)
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(fighter_b=bad_fighter))
    assert ledger.list_forecasts() == []


def test_identity_resolution_adapter_rejects_ambiguous_and_placeholders():
    fighters = pd.DataFrame([
        {"fighter_id": "f1", "name": "Alex Twin", "tott_weight_lbs": 155.0, "name_norm": "alextwin", "synthetic": False},
        {"fighter_id": "f2", "name": "Alex Twin", "tott_weight_lbs": 155.0, "name_norm": "alextwin", "synthetic": False},
    ])
    roster = pd.DataFrame(columns=["fighter_id", "name", "last_fight", "last_weight_class", "n_fights", "display_name"])

    amb = resolve_fighter("Alex Twin", "Lightweight", fighters, roster)
    assert amb.status is ResolutionStatus.AMBIGUOUS
    with pytest.raises(ForecastValidationError, match="ambiguous"):
        FighterEntry.from_identity_resolution(amb)

    tbd = resolve_fighter("TBD", "Lightweight", fighters, roster)
    assert tbd.is_unannounced_placeholder
    with pytest.raises(ForecastValidationError, match="placeholder"):
        FighterEntry.from_identity_resolution(tbd)

    blank = resolve_fighter("   ", "Lightweight", fighters, roster)
    assert blank.status is ResolutionStatus.INVALID
    with pytest.raises(ForecastValidationError, match="invalid"):
        FighterEntry.from_identity_resolution(blank)


# ------------------------------------------------------------------ 7. missing optional outputs & numerical validation
def test_missing_optional_method_and_round_outputs_preserved_as_null(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    ev = EventRef("UFC 344", "2026-12-20", event_source_ref="UFC 344")

    # No method model -> all method, joint, given, and round fields MUST be None.
    r_win_only = ledger.record_forecast(_sample_submission(event=ev, include_method=False, include_rounds=False))
    rec = r_win_only.record
    assert rec.method_overall is None
    assert rec.joint_a is None
    assert rec.joint_b is None
    assert rec.given_a_wins is None
    assert rec.given_b_wins is None
    assert rec.round_distance_prob is None
    assert rec.round_probs is None

    # Method model present, round_split absent -> method fields present, round fields None.
    r_no_rounds = ledger.record_forecast(
        _sample_submission(
            event=ev,
            fighter_b=FighterEntry("f_003", "Third Fighter", ResolutionStatus.EXACT, 4),
            include_method=True,
            include_rounds=False,
        )
    )
    rec2 = r_no_rounds.record
    assert rec2.method_overall is not None
    assert rec2.joint_a is not None
    assert rec2.joint_b is not None
    assert rec2.given_a_wins is not None
    assert rec2.given_b_wins is not None
    assert rec2.round_distance_prob is None
    assert rec2.round_probs is None

    # Partial optional distributions (joint_a without joint_b, round_distance without round_probs) rejected.
    base = _sample_submission(event=ev, include_method=True, include_rounds=True)
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "joint_b": None}))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "given_b_wins": None}))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "round_probs": None}))


@pytest.mark.parametrize(
    "bad_prob_a,bad_prob_b",
    [
        (float("nan"), 0.5),
        (0.5, float("nan")),
        (float("inf"), 0.5),
        (float("-inf"), 0.5),
        (True, False),
        (np.bool_(True), np.bool_(False)),
        ("0.5", "0.5"),
        (-0.01, 1.01),
        (1.01, -0.01),
        (0.6, 0.6),  # fails normalization
        (0.4, 0.4),  # fails normalization
        (0.5 + 1e-6, 0.5),  # exceeds PROBABILITY_TOLERANCE (1e-9)
    ],
)
def test_reject_invalid_numerical_win_probabilities(tmp_path: Path, bad_prob_a, bad_prob_b):
    ledger = _init_ledger(tmp_path)
    sub = _sample_submission(prob_a=0.5, prob_b=0.5, include_method=False)
    bad = ForecastSubmission(**{**sub.__dict__, "prob_a": bad_prob_a, "prob_b": bad_prob_b})
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(bad)


def test_reject_invalid_method_joint_given_round_distributions_and_context(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    base = _sample_submission(include_method=True, include_rounds=True)

    # Bad scheduled rounds & booleans
    for bad_rounds in (1, 2, 4, 6, 0, -3, True, False, 3.0, "3"):
        bad_ctx = BoutContext("Lightweight", bad_rounds, False)  # type: ignore[arg-type]
        with pytest.raises(ForecastValidationError):
            ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "context": bad_ctx, "round_distance_prob": None, "round_probs": None}))

    # Non-bool is_title
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "context": BoutContext("Lightweight", 5, 1)}))  # type: ignore[arg-type]

    # Method overall fails normalization
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "method_overall": {"KO/TKO": 0.5, "SUB": 0.5, "DEC": 0.5}}))

    # Missing method key
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "method_overall": {"KO/TKO": 0.5, "SUB": 0.5}}))

    # Joint marginal != prob_a
    bad_ja = dict(base.joint_a)  # type: ignore[arg-type]
    bad_ja["DEC"] += 0.05
    bad_jb = dict(base.joint_b)  # type: ignore[arg-type]
    bad_jb["DEC"] -= 0.05
    with pytest.raises(ForecastValidationError, match="marginal"):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "joint_a": bad_ja, "joint_b": bad_jb}))

    # Joint sum by method disagrees with method_overall
    bad_ov = {"KO/TKO": base.method_overall["KO/TKO"] + 0.05, "SUB": base.method_overall["SUB"] - 0.05, "DEC": base.method_overall["DEC"]}  # type: ignore[index]
    with pytest.raises(ForecastValidationError, match="method_overall"):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "method_overall": bad_ov}))

    # Conditional given_a_wins disagrees with joint_a
    bad_ga = {"KO/TKO": 0.80, "SUB": 0.10, "DEC": 0.10}
    with pytest.raises(ForecastValidationError, match="given_a_wins"):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "given_a_wins": bad_ga}))

    # Round probs length != scheduled_rounds (3 entries on 5-round bout)
    with pytest.raises(ForecastValidationError, match="round_probs length"):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "round_probs": (0.2, 0.2, 0.2), "round_distance_prob": 0.4}))

    # Round probs + distance != 1.0
    bad_rp = list(base.round_probs)  # type: ignore[arg-type]
    bad_rp[0] += 0.05
    with pytest.raises(ForecastValidationError, match="round_distance_prob"):
        ledger.record_forecast(ForecastSubmission(**{**base.__dict__, "round_probs": tuple(bad_rp)}))

    # Round distance disagrees with method_overall['DEC']
    bad_dist = base.round_distance_prob + 0.05  # type: ignore[operator]
    rem = 1.0 - bad_dist
    with pytest.raises(ForecastValidationError, match="DEC"):
        ledger.record_forecast(
            ForecastSubmission(**{**base.__dict__, "round_distance_prob": bad_dist, "round_probs": (rem / 5,) * 5})
        )


# ------------------------------------------------------------------ 8. UTC cutoffs, late/same-day & leakage
def test_utc_cutoff_boundaries_with_and_without_event_start(tmp_path: Path):
    # Case A: Date-only scheduled_date = 2026-12-20 -> conservative cutoff = 2026-12-19T00:00:00+00:00
    ev_date_only = EventRef("UFC DateOnly", "2026-12-20", event_start_utc=None, event_source_ref="UFC_DateOnly")

    cutoff_dt, cutoff_src = compute_eligibility_cutoff(date(2026, 12, 20), None)
    assert cutoff_dt == datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc)
    assert cutoff_src is CutoffSource.SCHEDULED_DATE_PREV_DAY_00_UTC

    # 1 microsecond BEFORE cutoff -> prospective_eligible
    l_before = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 18, 23, 59, 59, 999999, tzinfo=timezone.utc)),
        name="date_before.sqlite3",
    )
    r_before = l_before.record_forecast(_sample_submission(event=ev_date_only))
    assert r_before.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert r_before.record.eligibility_cutoff_utc == "2026-12-19T00:00:00+00:00"
    assert r_before.record.eligibility_cutoff_source is CutoffSource.SCHEDULED_DATE_PREV_DAY_00_UTC

    # EXACT cutoff -> excluded (must be strictly before)
    l_exact = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc)),
        name="date_exact.sqlite3",
    )
    r_exact = l_exact.record_forecast(_sample_submission(event=ev_date_only))
    assert r_exact.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "recorded_at_or_after_cutoff" in r_exact.record.exclusion_reasons

    # Same-day forecast (no event_start_utc) -> stored with explicit exclusion
    l_same_day = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 20, 14, 0, 0, tzinfo=timezone.utc)),
        name="date_sameday.sqlite3",
    )
    r_same_day = l_same_day.record_forecast(_sample_submission(event=ev_date_only))
    assert r_same_day.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert r_same_day.record.exclusion_reason == "recorded_at_or_after_cutoff"

    # Case B: Authoritative timezone-aware event_start_utc (non-UTC offset converted cleanly to UTC)
    # 2026-12-20 17:00:00-05:00 == 2026-12-20T22:00:00+00:00
    ev_with_start = EventRef(
        "UFC Timed",
        "2026-12-20",
        event_start_utc="2026-12-20T17:00:00-05:00",
        event_source_ref="UFC_Timed",
    )

    l_start_before = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 20, 21, 59, 59, 999999, tzinfo=timezone.utc)),
        name="start_before.sqlite3",
    )
    r_sb = l_start_before.record_forecast(_sample_submission(event=ev_with_start))
    assert r_sb.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert r_sb.record.event_start_utc == "2026-12-20T22:00:00+00:00"
    assert r_sb.record.eligibility_cutoff_utc == "2026-12-20T22:00:00+00:00"
    assert r_sb.record.eligibility_cutoff_source is CutoffSource.EVENT_START_UTC

    l_start_exact = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 20, 22, 0, 0, tzinfo=timezone.utc)),
        name="start_exact.sqlite3",
    )
    r_se = l_start_exact.record_forecast(_sample_submission(event=ev_with_start))
    assert r_se.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "recorded_at_or_after_cutoff" in r_se.record.exclusion_reasons


def test_reject_invalid_dates_and_naive_timestamps(tmp_path: Path):
    ledger = _init_ledger(tmp_path)

    # Naive event_start_utc string and datetime
    for bad_start in ("2026-12-20T22:00:00", datetime(2026, 12, 20, 22, 0, 0)):
        with pytest.raises(ForecastValidationError, match="timezone-aware"):
            ledger.record_forecast(
                _sample_submission(event=EventRef("UFC Naive", "2026-12-20", event_start_utc=bad_start))
            )

    # event_start_utc wildly inconsistent with scheduled_date (> 1 calendar day)
    with pytest.raises(ForecastValidationError, match="calendar day"):
        ledger.record_forecast(
            _sample_submission(
                event=EventRef("UFC Mismatch", "2026-12-20", event_start_utc="2026-12-25T22:00:00+00:00")
            )
        )

    # Invalid calendar dates and datetime passed where date expected
    for bad_date in ("2026-02-30", "2026-13-01", "not-a-date", "", datetime(2026, 12, 20, 0, 0)):
        with pytest.raises(ForecastValidationError):
            ledger.record_forecast(_sample_submission(event=EventRef("UFC BadDate", bad_date)))  # type: ignore[arg-type]

    # Naive model_trained_at_utc
    with pytest.raises(ForecastValidationError, match="timezone-aware"):
        ledger.record_forecast(
            _sample_submission(provenance=_sample_provenance(model_trained_at_utc="2026-12-15T05:53:28"))
        )

    # Naive custom clock rejected
    bad_clock_ledger = ForecastLedger(tmp_path / "bad_clock.sqlite3", clock=lambda: datetime(2026, 12, 16, 12, 0, 0))
    with pytest.raises(ForecastValidationError, match="timezone-aware"):
        bad_clock_ledger.initialize()


def test_historical_data_leakage_and_temporal_provenance_exclusions(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    # 1. Historical data reaches target event date (2026-12-12 == 2026-12-12) -> excluded + replay
    ev_same = EventRef("UFC Past", "2026-12-12", event_source_ref="UFC_Past")
    r_leak_eq = ledger.record_forecast(_sample_submission(event=ev_same))
    assert r_leak_eq.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert r_leak_eq.record.is_historical_replay is True
    assert "historical_data_reaches_or_exceeds_event_date" in r_leak_eq.record.exclusion_reasons

    # 2. Historical data exceeds target event date (even if clock were backdated!) -> excluded + replay
    backdated_ledger = _init_ledger(
        tmp_path,
        clock=SteppableClock(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)),
        name="backdated.sqlite3",
    )
    ev_dec10 = EventRef("UFC Dec10", "2026-12-10", event_source_ref="UFC_Dec10")
    r_leak_gt = backdated_ledger.record_forecast(_sample_submission(event=ev_dec10))
    assert r_leak_gt.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert r_leak_gt.record.is_historical_replay is True
    assert "historical_data_reaches_or_exceeds_event_date" in r_leak_gt.record.exclusion_reasons
    assert "historical_data_after_recording_date" in r_leak_gt.record.exclusion_reasons
    assert "model_trained_after_recording" in r_leak_gt.record.exclusion_reasons

    # 3. Future-dated model_trained_at_utc relative to recording clock -> excluded
    r_future_train = ledger.record_forecast(
        _sample_submission(
            event=EventRef("UFC FutureTrain", "2026-12-20", event_source_ref="UFC_FT"),
            provenance=_sample_provenance(model_trained_at_utc="2026-12-17T00:00:00+00:00"),
        )
    )
    assert r_future_train.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "model_trained_after_recording" in r_future_train.record.exclusion_reasons

    # 4. predictor_as_of_date > scheduled_date (even if latest fight < scheduled_date) -> excluded
    r_as_of_after = ledger.record_forecast(
        _sample_submission(
            event=EventRef("UFC AsOfAfter", "2026-12-20", event_source_ref="UFC_AsOf"),
            provenance=_sample_provenance(
                latest_historical_fight_date="2026-12-12",
                predictor_as_of_date="2026-12-21",
            ),
        )
    )
    assert r_as_of_after.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "predictor_as_of_after_event_date" in r_as_of_after.record.exclusion_reasons

    # 5. Explicit historical replay flag -> never prospective_eligible
    r_explicit_replay = ledger.record_forecast(
        _sample_submission(
            event=EventRef("UFC ExplicitReplay", "2026-12-20", event_source_ref="UFC_ER"),
            is_historical_replay=True,
        )
    )
    assert r_explicit_replay.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert r_explicit_replay.record.is_historical_replay is True
    assert "historical_replay" in r_explicit_replay.record.exclusion_reasons

    # 6. Structurally impossible provenance: predictor_as_of_date < latest_historical_fight_date -> REJECTED
    with pytest.raises(ForecastValidationError, match="Inconsistent temporal provenance"):
        ledger.record_forecast(
            _sample_submission(
                provenance=_sample_provenance(
                    latest_historical_fight_date="2026-12-12",
                    predictor_as_of_date="2026-12-11",
                )
            )
        )

    # 7. Missing required provenance fields -> REJECTED
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(provenance=_sample_provenance(data_source_commit="")))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(provenance=_sample_provenance(fingerprint="not-a-sha256")))
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(_sample_submission(provenance=_sample_provenance(model_type="")))


# ------------------------------------------------------------------ 9. database-level immutability & outcomes
def test_database_level_immutability_blocks_update_and_delete(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    fr = ledger.record_forecast(_sample_submission())
    oc = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=fr.record.fighter_a_id,
            outcome_method="SUB",
            end_round=2,
            source_ref="ufcstats:fight_001",
        )
    )

    conn = ledger._connect_existing()
    try:
        # UPDATE and DELETE must abort on forecasts, outcomes, matchups, and events.
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE forecasts SET prob_a = 0.99 WHERE forecast_id = ?", (fr.record.forecast_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM forecasts WHERE forecast_id = ?", (fr.record.forecast_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE outcomes SET outcome_status = 'draw' WHERE outcome_id = ?", (oc.record.outcome_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM outcomes WHERE outcome_id = ?", (oc.record.outcome_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE matchups SET event_id = 'x' WHERE matchup_id = ?", (fr.record.matchup_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM matchups WHERE matchup_id = ?", (fr.record.matchup_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE events SET event_name = 'Tampered' WHERE event_id = ?", (fr.record.event_id,))
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM events WHERE event_id = ?", (fr.record.event_id,))

        # Raw SQL attempt to insert a non-participant winner MUST fail at the DB trigger level too.
        with pytest.raises(sqlite3.IntegrityError, match="not a participant"):
            conn.execute(
                """
                INSERT INTO outcomes (
                    outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                    source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
                ) VALUES ('oc_bad_winner', ?, '2026-12-21T00:00:00+00:00', 'win', 'f_intruder',
                          'manual:raw', 2, ?, ?)
                """,
                (fr.record.matchup_id, oc.record.outcome_id, "c" * 64),
            )
    finally:
        conn.close()

    # Original forecast and outcome remain completely untouched.
    assert ledger.get_forecast(fr.record.forecast_id) == fr.record
    assert ledger.get_outcome(oc.record.outcome_id) == oc.record


def test_database_triggers_block_invalid_revision_chains_and_replays_in_raw_sql(tmp_path: Path):
    ledger = _init_ledger(tmp_path)
    fr = ledger.record_forecast(_sample_submission())

    conn = ledger._connect_existing()
    try:
        # 1. Second root forecast for same matchup blocked by partial unique index.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    'fc_second_root', '1.0', '2026-12-16T13:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    0.5, 0.5,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    1, NULL, ?
                )
                """,
                (fr.record.event_id, fr.record.matchup_id, fr.record.fighter_a_id, fr.record.fighter_b_id, "a" * 64, "d" * 64),
            )

        # 2. Consecutive duplicate fingerprint on rev 2 blocked by BEFORE INSERT trigger.
        with pytest.raises(sqlite3.IntegrityError, match="distinct fingerprint"):
            conn.execute(
                """
                INSERT INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    'fc_dup_rev2', '1.0', '2026-12-16T13:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    0.625, 0.375,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    2, ?, ?
                )
                """,
                (
                    fr.record.event_id,
                    fr.record.matchup_id,
                    fr.record.fighter_a_id,
                    fr.record.fighter_b_id,
                    "a" * 64,
                    fr.record.forecast_id,
                    fr.record.dedup_fingerprint,
                ),
            )

        # 3. Historical replay marked prospective_eligible blocked by table CHECK constraint.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    'fc_bad_replay', '1.0', '2026-12-16T13:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    0.5, 0.5,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    1,
                    2, ?, ?
                )
                """,
                (
                    fr.record.event_id,
                    fr.record.matchup_id,
                    fr.record.fighter_a_id,
                    fr.record.fighter_b_id,
                    "a" * 64,
                    fr.record.forecast_id,
                    "e" * 64,
                ),
            )
    finally:
        conn.close()


def test_concurrent_duplicate_outcomes_and_event_id_stability(tmp_path: Path):
    db_path = tmp_path / "concurrent_outcomes.sqlite3"
    ledger = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)))
    ledger.initialize()

    # Same source ref + date with headline update yields identical event_id.
    ev1 = EventRef("UFC 350", "2026-12-20", event_source_ref="UFC 350")
    ev2 = EventRef("UFC 350: Headline Announced", "2026-12-20", event_source_ref="UFC 350")
    assert derive_event_id(ev1.scheduled_date, ev1.event_name, ev1.event_source_ref) == derive_event_id(
        ev2.scheduled_date, ev2.event_name, ev2.event_source_ref
    )

    fr = ledger.record_forecast(_sample_submission(event=ev1))
    # Explicit conflicting scheduled_date on the same event_id must fail cleanly.
    with pytest.raises(ForecastValidationError, match="conflicting date"):
        ledger.record_forecast(
            _sample_submission(
                event=EventRef("UFC 350", "2026-12-27", event_id=fr.record.event_id)
            )
        )

    n_workers = 6
    barrier = threading.Barrier(n_workers)
    oc_sub = OutcomeSubmission(
        matchup_id=fr.record.matchup_id,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id=fr.record.fighter_a_id,
        outcome_method="DEC",
        end_round=5,
        source_ref="ufcstats:concurrent_test",
    )

    def _submit(i: int):
        worker = ForecastLedger(
            db_path,
            clock=SteppableClock(datetime(2026, 12, 21, 10, 0, i, tzinfo=timezone.utc)),
        )
        barrier.wait()
        return worker.record_outcome(oc_sub)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_submit, range(n_workers)))

    assert sum(1 for r in results if r.created) == 1
    assert sum(1 for r in results if r.deduplicated) == n_workers - 1
    assert len({r.record.outcome_id for r in results}) == 1
    assert len(ledger.get_matchup_outcomes(fr.record.matchup_id)) == 1


def test_outcomes_wins_orientation_independence_corrections_and_non_win_statuses(tmp_path: Path):
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = _init_ledger(tmp_path, clock=clock)

    ev = EventRef("UFC 345", "2026-12-20", event_source_ref="UFC 345")
    fa = FighterEntry("f_001", "Fighter Alpha", ResolutionStatus.EXACT, 10)
    fb = FighterEntry("f_002", "Fighter Beta", ResolutionStatus.EXACT, 10)

    # Record both canonical and reversed forecast revisions for the same matchup.
    r_canon = ledger.record_forecast(_sample_submission(event=ev, fighter_a=fa, fighter_b=fb, prob_a=0.60, include_method=False))
    r_rev = ledger.record_forecast(_sample_submission(event=ev, fighter_a=fb, fighter_b=fa, prob_a=0.40, include_method=False))
    assert r_canon.record.matchup_id == r_rev.record.matchup_id
    mid = r_canon.record.matchup_id

    # 1. Fighter B win associated by fighter_id (independent of display orientation).
    clock.advance(days=5)
    oc1 = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=mid,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_002",
            outcome_method="KO/TKO",
            end_round=1,
            source_ref="ufcstats:fight_345_1",
        )
    )
    assert oc1.created is True and oc1.deduplicated is False
    assert oc1.record.revision_number == 1
    assert oc1.record.winner_fighter_id == "f_002"
    assert oc1.record.winner_side_for(r_canon.record) == "B"
    assert oc1.record.winner_side_for(r_rev.record) == "A"

    # 2. Repeated identical outcome submission at a later timestamp -> idempotent.
    clock.advance(hours=3)
    oc1_retry = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=mid,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_002",
            outcome_method="KO/TKO",
            end_round=1,
            source_ref="ufcstats:fight_345_1",
        )
    )
    assert oc1_retry.created is False and oc1_retry.deduplicated is True
    assert oc1_retry.record.outcome_id == oc1.record.outcome_id
    assert oc1_retry.record.recorded_at_utc == oc1.record.recorded_at_utc

    # 3. Commission overturns result to No Contest -> appends rev 2 preserving rev 1.
    clock.advance(days=14)
    oc2 = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=mid,
            outcome_status=OutcomeStatus.NO_CONTEST,
            source_ref="nsac:order_2027_01",
            correction_reason="overturned_to_nc_post_fight_test",
        )
    )
    assert oc2.created is True and oc2.record.revision_number == 2
    assert oc2.record.supersedes_outcome_id == oc1.record.outcome_id
    assert oc2.record.winner_fighter_id is None
    assert oc2.record.winner_side_for(r_canon.record) is None

    # 4. Appeal reinstates Fighter A win -> appends rev 3 preserving rev 1 & rev 2.
    clock.advance(days=30)
    oc3 = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=mid,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id="f_001",
            outcome_method="DEC",
            end_round=5,
            source_ref="nsac:appeal_2027_02",
            correction_reason="clerical_scoring_correction",
        )
    )
    assert oc3.created is True and oc3.record.revision_number == 3
    assert oc3.record.supersedes_outcome_id == oc2.record.outcome_id
    assert oc3.record.winner_side_for(r_canon.record) == "A"
    assert oc3.record.winner_side_for(r_rev.record) == "B"

    history = ledger.get_matchup_outcomes(mid)
    assert [o.outcome_id for o in history] == [oc1.record.outcome_id, oc2.record.outcome_id, oc3.record.outcome_id]
    assert ledger.get_latest_outcome(mid) == oc3.record

    # 5. Draw and Cancellation on separate matchups.
    f_draw = ledger.record_forecast(
        _sample_submission(event=ev, fighter_a=FighterEntry("f_010", "Draw A", ResolutionStatus.EXACT, 5), fighter_b=FighterEntry("f_011", "Draw B", ResolutionStatus.EXACT, 5))
    )
    oc_draw = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=f_draw.record.matchup_id,
            outcome_status=OutcomeStatus.DRAW,
            outcome_method="DEC",
            end_round=3,
            source_ref="ufcstats:fight_draw",
        )
    )
    assert oc_draw.record.outcome_status is OutcomeStatus.DRAW and oc_draw.record.winner_fighter_id is None

    f_cancel = ledger.record_forecast(
        _sample_submission(event=ev, fighter_a=FighterEntry("f_012", "Cancel A", ResolutionStatus.EXACT, 5), fighter_b=FighterEntry("f_013", "Cancel B", ResolutionStatus.EXACT, 5))
    )
    oc_cancel = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=f_cancel.record.matchup_id,
            outcome_status=OutcomeStatus.CANCELLED,
            source_ref="ufc:official_announcement",
            notes="Cancelled on weigh-in day",
        )
    )
    assert oc_cancel.record.outcome_status is OutcomeStatus.CANCELLED
    assert oc_cancel.record.outcome_method is None and oc_cancel.record.end_round is None

    # 6. Negative outcome validation checks.
    with pytest.raises(MatchupNotFoundError):
        ledger.record_outcome(OutcomeSubmission("mu_unknown", OutcomeStatus.DRAW, "manual:test"))
    with pytest.raises(OutcomeValidationError, match="not a participant"):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.WIN, "manual:test", winner_fighter_id="f_outsider"))
    with pytest.raises(OutcomeValidationError, match="required"):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.WIN, "manual:test", winner_fighter_id=None))
    with pytest.raises(OutcomeValidationError, match="must be None"):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.DRAW, "manual:test", winner_fighter_id="f_001"))
    with pytest.raises(OutcomeValidationError):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.CANCELLED, "manual:test", outcome_method="KO/TKO"))
    with pytest.raises(OutcomeValidationError):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.CANCELLED, "manual:test", end_round=1))
    with pytest.raises(OutcomeValidationError):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.WIN, "", winner_fighter_id="f_001"))
    with pytest.raises(OutcomeValidationError):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.OPPONENT_REPLACED, "manual:test", replacement_matchup_id=mid))
    with pytest.raises(OutcomeValidationError):
        ledger.record_outcome(OutcomeSubmission(mid, OutcomeStatus.DRAW, "manual:test", replacement_matchup_id=f_draw.record.matchup_id))


# ------------------------------------------------------------------ 10. model artifact provenance & drift
def test_artifact_digest_reproducibility_framing_and_change_detection(tmp_path: Path):
    models_copy = tmp_path / "models_copy"
    models_copy.mkdir()
    for fname in ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json"):
        shutil.copy2(MODELS_DIR / fname, models_copy / fname)

    fp1, manifest1 = compute_artifact_fingerprint(models_copy)
    fp2, manifest2 = compute_artifact_fingerprint(models_copy)
    assert fp1 == fp2
    assert len(fp1) == 64
    assert manifest1 == manifest2
    assert all(item.present for item in manifest1)

    prov1 = collect_model_provenance(
        models_copy,
        data_dir=None,
        predictor_as_of_date="2026-12-13",
        detect_git=False,
    )
    assert prov1.model_artifact_fingerprint == fp1
    verify_model_provenance(prov1, models_copy)  # passes while unchanged

    # Modify one byte of round_split.json -> fingerprint MUST change and verify MUST fail.
    (models_copy / "round_split.json").write_bytes((models_copy / "round_split.json").read_bytes() + b"\n")
    fp_mod, _ = compute_artifact_fingerprint(models_copy)
    assert fp_mod != fp1
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        verify_model_provenance(prov1, models_copy)

    # Restore round_split.json and remove optional method_model.joblib -> explicit ABSENT marker.
    shutil.copy2(MODELS_DIR / "round_split.json", models_copy / "round_split.json")
    (models_copy / "method_model.joblib").unlink()
    fp_absent, manifest_absent = compute_artifact_fingerprint(models_copy)
    assert fp_absent != fp1
    method_entry = next(m for m in manifest_absent if m.name == "method_model.joblib")
    assert method_entry.present is False and method_entry.sha256 is None and method_entry.size_bytes is None
    with pytest.raises(ModelProvenanceMismatchError, match="method_model.joblib \\(removed\\)"):
        verify_model_provenance(prov1, models_copy)

    # A file literally containing b"missing" MUST NOT collide with an absent optional artifact!
    (models_copy / "method_model.joblib").write_bytes(b"missing")
    fp_literal_missing, _ = compute_artifact_fingerprint(models_copy)
    assert fp_literal_missing != fp_absent

    # Missing required model.joblib MUST fail loudly.
    (models_copy / "model.joblib").unlink()
    with pytest.raises(ModelProvenanceError, match="Required model artifact is missing"):
        compute_artifact_fingerprint(models_copy)


# ------------------------------------------------------------------ 11. real Predictor integration (no model mutation)
def test_integration_with_real_predictor_and_identity_resolution(tmp_path: Path, predictor):
    """Exercise actual Predictor.predict_ids, predict_fight, resolve_card, and real provenance."""
    # Capture real provenance from committed models + processed dataset without mutating anything.
    provenance = collect_model_provenance(
        MODELS_DIR,
        predictor=predictor,
        data_dir=PROCESSED_DIR,
    )
    assert len(provenance.model_artifact_fingerprint) == 64
    assert provenance.model_type == predictor.model.kind
    assert provenance.predictor_as_of_date == str(predictor.as_of.date())
    assert provenance.latest_historical_fight_date == str(predictor.appearances["event_date"].max().date())
    verify_model_provenance(provenance, MODELS_DIR)

    # Schedule an event strictly after latest historical fight date and recording clock.
    latest_dt = date.fromisoformat(provenance.latest_historical_fight_date)
    event_date = latest_dt + timedelta(days=14)
    # Ensure recording clock is >= model_trained_at_utc AND < event_date - 1 day 00:00 UTC.
    trained_dt = datetime.fromisoformat(provenance.model_trained_at_utc) if provenance.model_trained_at_utc else datetime(2026, 12, 15, 6, 0, 0, tzinfo=timezone.utc)
    rec_dt = max(
        trained_dt + timedelta(hours=1),
        datetime(latest_dt.year, latest_dt.month, latest_dt.day, 12, 0, 0, tzinfo=timezone.utc) + timedelta(days=2),
    )
    if rec_dt >= datetime(event_date.year, event_date.month, event_date.day, 0, 0, 0, tzinfo=timezone.utc) - timedelta(days=1):
        event_date = (rec_dt + timedelta(days=7)).date()

    clock = SteppableClock(rec_dt)
    ledger = _init_ledger(tmp_path, clock=clock)
    ev = EventRef("UFC Integration Night", event_date, event_source_ref="UFC_Integration_Night")

    # 1. Real predict_ids + resolve_card covering known fighter, alias, and unknown external fighter.
    card = pd.DataFrame([
        {"segment": "Main card", "weight_class": "Featherweight", "fighter_1": "Andre Fili", "fighter_2": "Kai Kamaka III"},
        {"segment": "Prelims", "weight_class": "Lightweight", "fighter_1": "Andre Fili", "fighter_2": "Zzyzx Notarealfighter"},
    ])
    bouts, stale = resolve_card(card, predictor.fighters, predictor.roster, event_key="ev_int")
    assert stale == []
    assert all(b.predictable for b in bouts)

    # Record bout 0 (5-round main event)
    b0 = bouts[0]
    ctx0 = BoutContext("Featherweight", 5, False)
    pred0 = predictor.predict_ids(
        b0.res_1.prediction_fighter_id,
        b0.res_2.prediction_fighter_id,
        weight_class=ctx0.weight_class,
        scheduled_rounds=ctx0.scheduled_rounds,
        is_title=ctx0.is_title,
    )
    sub0 = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=b0.res_1,
        fighter_b=b0.res_2,
        context=ctx0,
        prediction=pred0,
        provenance=provenance,
    )
    w0 = ledger.record_forecast(sub0)
    assert w0.created is True
    assert w0.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    assert w0.record.matchup_cohort is MatchupCohort.KNOWN_WITH_HISTORY
    assert w0.record.fighter_b_resolution_status is ResolutionStatus.ALIAS
    assert w0.record.prob_a == pred0["prob_a"]
    assert w0.record.prob_b == pred0["prob_b"]
    assert w0.record.round_probs is not None and len(w0.record.round_probs) == 5

    # Reversed real Predictor call maps to the exact same matchup_id!
    pred0_rev = predictor.predict_ids(
        b0.res_2.prediction_fighter_id,
        b0.res_1.prediction_fighter_id,
        weight_class=ctx0.weight_class,
        scheduled_rounds=ctx0.scheduled_rounds,
        is_title=ctx0.is_title,
    )
    sub0_rev = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=b0.res_2,
        fighter_b=b0.res_1,
        context=ctx0,
        prediction=pred0_rev,
        provenance=provenance,
    )
    w0_rev = ledger.record_forecast(sub0_rev)
    assert w0_rev.record.matchup_id == w0.record.matchup_id
    assert math.isclose(
        w0_rev.record.probability_for(b0.res_1.prediction_fighter_id),
        w0.record.probability_for(b0.res_1.prediction_fighter_id),
        abs_tol=1e-12,
    )

    # Record bout 1 (unknown external fighter cohort)
    b1 = bouts[1]
    ctx1 = BoutContext("Lightweight", 3, False)
    pred1 = predictor.predict_ids(
        b1.res_1.prediction_fighter_id,
        b1.res_2.prediction_fighter_id,
        weight_class=ctx1.weight_class,
        scheduled_rounds=ctx1.scheduled_rounds,
        is_title=ctx1.is_title,
    )
    sub1 = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=b1.res_1,
        fighter_b=b1.res_2,
        context=ctx1,
        prediction=pred1,
        provenance=provenance,
    )
    w1 = ledger.record_forecast(sub1)
    assert w1.created is True
    assert w1.record.matchup_cohort is MatchupCohort.UNKNOWN_EXTERNAL
    assert w1.record.fighter_b_history_cohort is FighterCohort.UNKNOWN_EXTERNAL
    assert w1.record.fighter_b_id.startswith("new_")
    assert w1.record.round_probs is not None and len(w1.record.round_probs) == 3

    # Record a real known zero-history fighter from fighters.parquet (absent from roster)
    roster_ids = set(predictor.roster["fighter_id"])
    name_counts = predictor.fighters["name_norm"].value_counts()
    unique_norms = set(name_counts[name_counts == 1].index)
    zero_hist = predictor.fighters[
        ~predictor.fighters["fighter_id"].isin(roster_ids)
        & ~predictor.fighters["fighter_id"].str.startswith("amb_")
        & predictor.fighters["name_norm"].isin(unique_norms)
    ]
    assert not zero_hist.empty
    zero_row = zero_hist.iloc[0]
    res_zero = resolve_fighter(zero_row["name"], "Lightweight", predictor.fighters, predictor.roster)
    assert res_zero.status is ResolutionStatus.EXACT and res_zero.is_known_zero_history
    pred_zero = predictor.predict_ids(
        b0.res_1.prediction_fighter_id,
        res_zero.prediction_fighter_id,
        weight_class="Lightweight",
        scheduled_rounds=3,
        is_title=False,
    )
    sub_zero = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=b0.res_1,
        fighter_b=res_zero,
        context=BoutContext("Lightweight", 3, False),
        prediction=pred_zero,
        provenance=provenance,
    )
    w_zero = ledger.record_forecast(sub_zero)
    assert w_zero.created is True
    assert w_zero.record.matchup_cohort is MatchupCohort.KNOWN_ZERO_HISTORY
    assert w_zero.record.fighter_b_history_cohort is FighterCohort.KNOWN_ZERO_HISTORY
    assert w_zero.record.fighter_b_id == zero_row["fighter_id"]
    assert w_zero.record.fighter_b_prior_fights == 0

    # 2. Real predict_fight output integration.
    fid_a, fid_b = predictor.roster["fighter_id"].iloc[0], predictor.roster["fighter_id"].iloc[1]
    ctx_pf = BoutContext("Welterweight", 5, True)
    pf = predictor.predict_fight(
        fid_a, fid_b, explain=False,
        weight_class=ctx_pf.weight_class,
        scheduled_rounds=ctx_pf.scheduled_rounds,
        is_title=ctx_pf.is_title,
    )
    sub_pf = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=FighterEntry(pf["fighter_a"]["fighter_id"], pf["fighter_a"]["display_name"], ResolutionStatus.EXACT, pf["fighter_a"]["n_fights"]),
        fighter_b=FighterEntry(pf["fighter_b"]["fighter_id"], pf["fighter_b"]["display_name"], ResolutionStatus.EXACT, pf["fighter_b"]["n_fights"]),
        context=ctx_pf,
        prediction=pf,
        provenance=provenance,
    )
    w_pf = ledger.record_forecast(sub_pf)
    assert w_pf.created is True
    assert w_pf.record.prob_a == pf["prob_a"]
    assert w_pf.record.method_overall == pf["method"]["overall"]

    # 3. Real predictor with missing method_model (temporarily swapped in-memory only) stores NULL method fields.
    orig_method = predictor.method_model
    try:
        predictor.method_model = None
        # Provenance mismatch detection when disk still has method_model.joblib while predictor has None!
        with pytest.raises(ModelProvenanceMismatchError, match="method_model"):
            collect_model_provenance(MODELS_DIR, predictor=predictor, data_dir=PROCESSED_DIR)

        pred_no_m = predictor.predict_ids(fid_a, fid_b, weight_class="Welterweight", scheduled_rounds=3, is_title=False)
        assert pred_no_m["method"] is None
    finally:
        predictor.method_model = orig_method

    # Build a temp models dir without method_model.joblib so provenance genuinely matches.
    models_no_m = tmp_path / "models_no_method"
    models_no_m.mkdir()
    shutil.copy2(MODELS_DIR / "model.joblib", models_no_m / "model.joblib")
    shutil.copy2(MODELS_DIR / "model_metadata.json", models_no_m / "model_metadata.json")
    prov_no_m = collect_model_provenance(
        models_no_m,
        data_dir=PROCESSED_DIR,
        predictor_as_of_date=str(predictor.as_of.date()),
    )
    sub_no_m = ForecastSubmission.from_prediction(
        event=ev,
        fighter_a=FighterEntry(pf["fighter_a"]["fighter_id"], pf["fighter_a"]["display_name"], ResolutionStatus.EXACT, pf["fighter_a"]["n_fights"]),
        fighter_b=FighterEntry(pf["fighter_b"]["fighter_id"], pf["fighter_b"]["display_name"], ResolutionStatus.EXACT, pf["fighter_b"]["n_fights"]),
        context=BoutContext("Welterweight", 3, False),
        prediction=pred_no_m,
        provenance=prov_no_m,
    )
    w_no_m = ledger.record_forecast(sub_no_m)
    assert w_no_m.created is True
    assert w_no_m.record.method_overall is None
    assert w_no_m.record.round_probs is None
    assert w_no_m.record.revision_number == 2
    assert w_no_m.record.model_artifact_fingerprint != w_pf.record.model_artifact_fingerprint


# ------------------------------------------------------------------ 12. Independent review regressions (P1-1..P2-3)
def test_p1_1_insert_or_replace_blocked_on_independent_connection(tmp_path: Path):
    """P1-1: Independent sqlite3 connection (default recursive_triggers=OFF) cannot overwrite via INSERT OR REPLACE."""
    db_path = tmp_path / "p1_1_replace.sqlite3"
    ledger = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)))
    ledger.initialize()

    fr = ledger.record_forecast(_sample_submission())
    oc = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=fr.record.fighter_a_id,
            outcome_method="SUB",
            end_round=2,
            source_ref="ufcstats:p1_1",
        )
    )

    # Independent connection with default SQLite settings (recursive_triggers = 0).
    ext = sqlite3.connect(db_path)
    try:
        assert ext.execute("PRAGMA recursive_triggers").fetchone()[0] == 0

        # 1. INSERT OR REPLACE on forecasts PK collision
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    ?, '1.0', '2026-12-16T13:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    0.99, 0.01,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    1, NULL, ?
                )
                """,
                (
                    fr.record.forecast_id,
                    fr.record.event_id,
                    fr.record.matchup_id,
                    fr.record.fighter_a_id,
                    fr.record.fighter_b_id,
                    "a" * 64,
                    "f" * 64,
                ),
            )

        # 2. INSERT OR REPLACE on forecasts UNIQUE (matchup_id, revision_number) collision with new forecast_id
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    'fc_hijack_root', '1.0', '2026-12-16T13:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    0.99, 0.01,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    1, NULL, ?
                )
                """,
                (
                    fr.record.event_id,
                    fr.record.matchup_id,
                    fr.record.fighter_a_id,
                    fr.record.fighter_b_id,
                    "a" * 64,
                    "e" * 64,
                ),
            )

        # 3. INSERT OR REPLACE on outcomes PK and UNIQUE (matchup_id, revision_number)
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO outcomes (
                    outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                    source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
                ) VALUES (?, ?, '2026-12-21T00:00:00+00:00', 'draw', NULL, 'tampered', 1, NULL, ?)
                """,
                (oc.record.outcome_id, fr.record.matchup_id, "d" * 64),
            )
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO outcomes (
                    outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                    source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
                ) VALUES ('oc_hijack', ?, '2026-12-21T00:00:00+00:00', 'draw', NULL, 'tampered', 1, NULL, ?)
                """,
                (fr.record.matchup_id, "c" * 64),
            )

        # 4. INSERT OR REPLACE on events and matchups (PK and UNIQUE pair)
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, 'Tampered Event', '2026-12-20', NULL, NULL, '2026-12-16T13:00:00+00:00')
                """,
                (fr.record.event_id,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO matchups (
                    matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc
                ) VALUES (?, ?, ?, ?, '2026-12-16T13:00:00+00:00')
                """,
                (fr.record.matchup_id, fr.record.event_id, fr.record.canonical_pair[0], fr.record.canonical_pair[1]),
            )
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO matchups (
                    matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc
                ) VALUES ('mu_hijack', ?, ?, ?, '2026-12-16T13:00:00+00:00')
                """,
                (fr.record.event_id, fr.record.canonical_pair[0], fr.record.canonical_pair[1]),
            )
    finally:
        ext.close()

    # Original records, fingerprints, revision numbers and relationships must be preserved intact.
    assert ledger.get_forecast(fr.record.forecast_id) == fr.record
    assert ledger.get_matchup_forecasts(fr.record.matchup_id) == [fr.record]
    assert ledger.get_outcome(oc.record.outcome_id) == oc.record
    assert ledger.get_matchup_outcomes(fr.record.matchup_id) == [oc.record]
    assert ledger.get_event(fr.record.event_id).event_name == fr.record.event_name  # type: ignore[union-attr]
    assert ledger.get_matchup(fr.record.matchup_id) is not None

    # Ledger-owned connections also enable recursive_triggers as defense-in-depth.
    own = ledger._connect_existing()
    try:
        assert own.execute("PRAGMA recursive_triggers").fetchone()[0] == 1
    finally:
        own.close()

    # Legitimate append-only revision 2 and idempotent retries still succeed cleanly.
    fr2 = ledger.record_forecast(_sample_submission(context=BoutContext("Lightweight", 3, False)))
    assert fr2.created and fr2.record.revision_number == 2
    assert fr2.record.supersedes_forecast_id == fr.record.forecast_id
    retry2 = ledger.record_forecast(_sample_submission(context=BoutContext("Lightweight", 3, False)))
    assert retry2.deduplicated and retry2.record.forecast_id == fr2.record.forecast_id

    # Independent connection also cannot replace rev 2 via supersedes_forecast_id, rowid, or UPSERT.
    ext2 = sqlite3.connect(db_path)
    try:
        assert ext2.execute("PRAGMA recursive_triggers").fetchone()[0] == 0
        with pytest.raises(sqlite3.IntegrityError):
            ext2.execute(
                """
                INSERT OR REPLACE INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    'fc_hijack_supersedes', '1.0', '2026-12-16T14:00:00+00:00',
                    ?, 'UFC 340', '2026-12-20', NULL, 'UFC 340',
                    ?, ?, ?, 'Islam Makhachev', 'Ilia Topuria', 'canonical',
                    'exact', 'exact',
                    16, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 3, 0,
                    0.99, 0.01,
                    'commit1', '2026-12-12', '2026-12-13',
                    ?, '[]',
                    'logistic_regression', '1.0',
                    'prospective_eligible', NULL, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    2, ?, ?
                )
                """,
                (
                    fr.record.event_id,
                    fr.record.matchup_id,
                    fr.record.fighter_a_id,
                    fr.record.fighter_b_id,
                    "a" * 64,
                    fr.record.forecast_id,
                    "9" * 64,
                ),
            )
        # Explicit rowid collision on events via INSERT OR REPLACE
        existing_rowid = ext2.execute(
            "SELECT rowid FROM events WHERE event_id = ?", (fr.record.event_id,)
        ).fetchone()[0]
        with pytest.raises(sqlite3.IntegrityError):
            ext2.execute(
                """
                INSERT OR REPLACE INTO events (
                    rowid, event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, 'ev_rowid_hijack', 'Hijacked', '2026-12-20', NULL, NULL, '2026-12-16T14:00:00+00:00')
                """,
                (existing_rowid,),
            )
        # UPSERT (ON CONFLICT DO UPDATE) also blocked
        with pytest.raises(sqlite3.IntegrityError):
            ext2.execute(
                """
                INSERT INTO events (
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, 'Upserted', '2026-12-20', NULL, NULL, '2026-12-16T14:00:00+00:00')
                ON CONFLICT(event_id) DO UPDATE SET event_name = excluded.event_name
                """,
                (fr.record.event_id,),
            )
    finally:
        ext2.close()

    assert [r.forecast_id for r in ledger.get_matchup_forecasts(fr.record.matchup_id)] == [
        fr.record.forecast_id,
        fr2.record.forecast_id,
    ]


def test_p1_1_schema_v1_to_v2_migration_preserves_records_and_enables_anti_replace(tmp_path: Path):
    """P1-1 migration: existing v1 ledger databases migrate cleanly to v2 without mutating historical records."""
    db_path = tmp_path / "v1_legacy.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()
    fr = ledger.record_forecast(_sample_submission())
    oc = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=fr.record.fighter_a_id,
            outcome_method="DEC",
            end_round=5,
            source_ref="ufcstats:v1_legacy",
        )
    )

    # Simulate an existing v1 database (schema_version=1, user_version=1, no v2 insert triggers).
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()

    # Opening v1 DB without initialize() must instruct migration rather than silently running with weaker rules.
    reopened = ForecastLedger(db_path, clock=clock)
    with pytest.raises(SchemaVersionError, match="initialize\\(\\)"):
        reopened.list_forecasts()

    # Explicit initialize() atomically migrates v1 -> v2 while preserving all records.
    assert reopened.initialize() == SCHEMA_VERSION
    assert reopened.schema_version() == SCHEMA_VERSION
    assert reopened.get_forecast(fr.record.forecast_id) == fr.record
    assert reopened.get_outcome(oc.record.outcome_id) == oc.record

    # After migration, INSERT OR REPLACE is blocked even on an independent connection.
    ext = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            ext.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, 'Tampered After Migration', '2026-12-20', NULL, NULL, '2026-12-16T13:00:00+00:00')
                """,
                (fr.record.event_id,),
            )
    finally:
        ext.close()

    # Corrupted v1 database with an invalid cross-event replacement link must refuse migration atomically.
    bad_v1_path = tmp_path / "v1_corrupt_repl.sqlite3"
    bad_ledger = ForecastLedger(bad_v1_path, clock=clock)
    bad_ledger.initialize()
    ev1 = EventRef("UFC Mig 1", "2026-12-20", event_source_ref="UFC_Mig_1")
    ev2 = EventRef("UFC Mig 2", "2026-12-27", event_source_ref="UFC_Mig_2")
    f1 = bad_ledger.record_forecast(_sample_submission(event=ev1))
    f2 = bad_ledger.record_forecast(_sample_submission(event=ev2))
    conn2 = sqlite3.connect(bad_v1_path)
    try:
        # Downgrade to v1 trigger set and inject a cross-event replacement_matchup_id that v1 allowed.
        conn2.execute("DROP TRIGGER trg_events_validate_insert")
        conn2.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn2.execute("DROP TRIGGER trg_outcomes_validate_insert")
        conn2.execute(
            """
            CREATE TRIGGER trg_outcomes_validate_insert BEFORE INSERT ON outcomes
            BEGIN SELECT 1; END
            """
        )
        conn2.execute(
            """
            INSERT INTO outcomes (
                outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                replacement_matchup_id, source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
            ) VALUES ('oc_bad_v1', ?, '2026-12-21T00:00:00+00:00', 'opponent_replaced', NULL,
                      ?, 'legacy:bad', 1, NULL, ?)
            """,
            (f1.record.matchup_id, f2.record.matchup_id, "8" * 64),
        )
        conn2.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn2.execute("PRAGMA user_version = 1")
        conn2.commit()
    finally:
        conn2.close()

    with pytest.raises(SchemaVersionError, match="invalid replacement_matchup_id"):
        ForecastLedger(bad_v1_path, clock=clock).initialize()
    conn3 = sqlite3.connect(bad_v1_path)
    try:
        assert conn3.execute("SELECT schema_version FROM schema_meta").fetchone()[0] == 1
        assert conn3.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        conn3.close()


def test_p1_2_predictor_provenance_binding_detects_content_drift_on_old_predictor(tmp_path: Path):
    """P1-2: Modifying any artifact on disk must NOT silently rebind an old Predictor; missing optional components supported."""
    from src.forecast_ledger import get_predictor_provenance
    from src.predict import Predictor

    models_copy = tmp_path / "models_p1_2"
    models_copy.mkdir()
    for fname in ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json"):
        shutil.copy2(MODELS_DIR / fname, models_copy / fname)

    old_predictor = Predictor(model_path=models_copy / "model.joblib", data_dir=PROCESSED_DIR)
    prov_before = get_predictor_provenance(old_predictor, verify_disk=True)
    assert prov_before == collect_model_provenance(models_copy, predictor=old_predictor, data_dir=PROCESSED_DIR)
    assert old_predictor.artifact_fingerprint == prov_before.model_artifact_fingerprint

    # Predictions match committed Predictor numerically (zero behavioral drift).
    committed = Predictor()
    fid_a, fid_b = committed.roster["fighter_id"].iloc[0], committed.roster["fighter_id"].iloc[1]
    assert old_predictor.predict_ids(fid_a, fid_b) == committed.predict_ids(fid_a, fid_b)

    # 1. Modify round_split.json with valid normalized probabilities (same filename & presence).
    new_split = {
        "3": [0.50, 0.30, 0.20],
        "5": [0.35, 0.25, 0.20, 0.10, 0.10],
    }
    (models_copy / "round_split.json").write_text(json.dumps(new_split, indent=2), encoding="utf-8")
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        collect_model_provenance(models_copy, predictor=old_predictor, data_dir=PROCESSED_DIR)
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        get_predictor_provenance(old_predictor, verify_disk=True)
    # The old predictor's immutable load-time binding still preserves its original fingerprint.
    assert get_predictor_provenance(old_predictor, verify_disk=False).model_artifact_fingerprint == prov_before.model_artifact_fingerprint

    # Freshly loaded Predictor from the modified directory matches the new provenance cleanly.
    new_predictor = Predictor(model_path=models_copy / "model.joblib", data_dir=PROCESSED_DIR)
    prov_after = get_predictor_provenance(new_predictor, verify_disk=True)
    assert prov_after.model_artifact_fingerprint != prov_before.model_artifact_fingerprint
    assert prov_after == collect_model_provenance(models_copy, predictor=new_predictor, data_dir=PROCESSED_DIR)

    # 2. Detect content drift on model_metadata.json, model.joblib, and method_model.joblib (same filenames & presence).
    for target_name in ("model_metadata.json", "model.joblib", "method_model.joblib"):
        drift_dir = tmp_path / f"drift_{target_name.replace('.', '_')}"
        drift_dir.mkdir()
        for fname in ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json"):
            shutil.copy2(MODELS_DIR / fname, drift_dir / fname)
        p_loaded = Predictor(model_path=drift_dir / "model.joblib", data_dir=PROCESSED_DIR)
        if target_name == "model_metadata.json":
            meta = json.loads((drift_dir / "model_metadata.json").read_text(encoding="utf-8"))
            meta["note"] = "content_changed"
            (drift_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        else:
            (drift_dir / target_name).write_bytes((drift_dir / target_name).read_bytes() + b"\x00")
        with pytest.raises(ModelProvenanceMismatchError, match=target_name.replace(".", "\\.")):
            collect_model_provenance(drift_dir, predictor=p_loaded, data_dir=PROCESSED_DIR)
        with pytest.raises(ModelProvenanceMismatchError, match=target_name.replace(".", "\\.")):
            get_predictor_provenance(p_loaded, verify_disk=True)

    # 3. Support missing optional components (method_model.joblib and round_split.json absent).
    min_dir = tmp_path / "models_minimal"
    min_dir.mkdir()
    shutil.copy2(MODELS_DIR / "model.joblib", min_dir / "model.joblib")
    shutil.copy2(MODELS_DIR / "model_metadata.json", min_dir / "model_metadata.json")
    p_min = Predictor(model_path=min_dir / "model.joblib", data_dir=PROCESSED_DIR)
    assert p_min.method_model is None and p_min.round_split is None
    min_prov = get_predictor_provenance(p_min, verify_disk=True)
    min_map = {a.name: a for a in min_prov.artifacts}
    assert min_map["model.joblib"].present is True
    assert min_map["method_model.joblib"].present is False and min_map["method_model.joblib"].sha256 is None
    assert min_map["round_split.json"].present is False and min_map["round_split.json"].sha256 is None

    # Adding round_split.json on disk after load triggers drift detection on old minimal predictor.
    shutil.copy2(MODELS_DIR / "round_split.json", min_dir / "round_split.json")
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        get_predictor_provenance(p_min, verify_disk=True)


def test_p1_3_provenance_validation_rejects_empty_manifest_and_impossible_chronology(tmp_path: Path):
    """P1-3: Validate manifest completeness/consistency and training-vs-historical-cutoff chronology."""
    ledger = _init_ledger(tmp_path)
    base_prov = _sample_provenance()

    # 1. Empty, incomplete, duplicate, unexpected, missing mandatory, malformed digest/size, contradictory manifests -> REJECTED.
    bad_manifests = [
        (),  # empty manifest
        (ArtifactDigest("model.joblib", True, 3715, "1" * 64),),  # missing expected entries
        (
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # duplicate entry
        (
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("unexpected.bin", True, 100, "4" * 64),
        ),  # unexpected entry
        (
            ArtifactDigest("model.joblib", False, None, None),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # mandatory model.joblib absent
        (
            ArtifactDigest("model.joblib", True, 0, "1" * 64),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # mandatory model.joblib zero-byte size
        (
            ArtifactDigest("model.joblib", True, 3715, "not-a-sha"),
            ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # malformed sha256
        (
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", False, 123, None),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # absent optional artifact with non-None size
        (
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", False, None, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # absent optional artifact with non-None sha256
        (
            ArtifactDigest("model.joblib", True, 3715, "1" * 64),
            ArtifactDigest("method_model.joblib", True, -5, "2" * 64),
            ArtifactDigest("round_split.json", True, 224, "3" * 64),
            ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
        ),  # negative size
    ]
    for bad_manifest in bad_manifests:
        bad_prov = ModelProvenance(**{**base_prov.__dict__, "artifacts": bad_manifest})
        with pytest.raises(ForecastValidationError):
            ledger.record_forecast(_sample_submission(provenance=bad_prov, include_method=False, include_rounds=False))

    # Contradictory manifest vs supplied optional predictions: method absent in manifest but method probs supplied!
    no_method_prov = ModelProvenance(
        **{
            **base_prov.__dict__,
            "artifacts": (
                ArtifactDigest("model.joblib", True, 3715, "1" * 64),
                ArtifactDigest("method_model.joblib", False, None, None),
                ArtifactDigest("round_split.json", True, 224, "3" * 64),
                ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
            ),
        }
    )
    with pytest.raises(ForecastValidationError, match="method_model.joblib"):
        ledger.record_forecast(_sample_submission(provenance=no_method_prov, include_method=True, include_rounds=False))

    # Round split absent in manifest but round probs supplied!
    no_round_prov = ModelProvenance(
        **{
            **base_prov.__dict__,
            "artifacts": (
                ArtifactDigest("model.joblib", True, 3715, "1" * 64),
                ArtifactDigest("method_model.joblib", True, 4161, "2" * 64),
                ArtifactDigest("round_split.json", False, None, None),
                ArtifactDigest("model_metadata.json", True, 5075, "4" * 64),
            ),
        }
    )
    with pytest.raises(ForecastValidationError, match="round_split.json"):
        ledger.record_forecast(_sample_submission(provenance=no_round_prov, include_method=True, include_rounds=True))

    # 2. Training timestamp in 2025 with claimed historical data cutoff in Dec 2026 MUST NOT qualify as prospective.
    impossible_chrono_prov = _sample_provenance(
        model_trained_at_utc="2025-06-01T00:00:00+00:00",
        latest_historical_fight_date="2026-12-12",
        predictor_as_of_date="2026-12-13",
    )
    res_chrono = ledger.record_forecast(_sample_submission(provenance=impossible_chrono_prov))
    assert res_chrono.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "model_trained_before_historical_data_cutoff" in res_chrono.record.exclusion_reasons

    # Contradictory model_metadata.json on disk (2025 trained_at_utc vs Dec 2026 latest_fight_date) rejected by collect_model_provenance!
    bad_meta_dir = tmp_path / "models_bad_chrono"
    bad_meta_dir.mkdir()
    for fname in ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json"):
        shutil.copy2(MODELS_DIR / fname, bad_meta_dir / fname)
    meta = json.loads((bad_meta_dir / "model_metadata.json").read_text(encoding="utf-8"))
    meta["trained_at_utc"] = "2025-06-01T00:00:00+00:00"
    (bad_meta_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with pytest.raises(ModelProvenanceError, match="chronology"):
        collect_model_provenance(bad_meta_dir, data_dir=None, predictor_as_of_date="2026-12-13", detect_git=False)

    # 3. Missing optional training timestamp (None) remains valid and prospectively eligible!
    no_train_ts_prov = _sample_provenance(model_trained_at_utc=None)
    res_none_ts = ledger.record_forecast(
        _sample_submission(
            event=EventRef("UFC NoTrainTS", "2026-12-20", event_source_ref="UFC_NoTrainTS"),
            provenance=no_train_ts_prov,
        )
    )
    assert res_none_ts.created is True
    assert res_none_ts.record.model_trained_at_utc is None
    assert res_none_ts.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE


def test_p2_1_opponent_replacement_validates_event_and_single_shared_fighter(tmp_path: Path):
    """P2-1: replacement_matchup_id must be distinct, same event, and share exactly one fighter (and None still allowed)."""
    ledger = _init_ledger(tmp_path)

    ev1 = EventRef("UFC 360", "2026-12-20", event_source_ref="UFC 360")
    ev2 = EventRef("UFC 361", "2026-12-27", event_source_ref="UFC 361")
    fa = FighterEntry("f_001", "Fighter A", ResolutionStatus.EXACT, 10)
    fb = FighterEntry("f_002", "Fighter B", ResolutionStatus.EXACT, 10)
    fc = FighterEntry("f_003", "Fighter C", ResolutionStatus.EXACT, 10)
    fd = FighterEntry("f_004", "Fighter D", ResolutionStatus.EXACT, 10)

    orig = ledger.record_forecast(_sample_submission(event=ev1, fighter_a=fa, fighter_b=fb))
    unrelated_same_event = ledger.record_forecast(_sample_submission(event=ev1, fighter_a=fc, fighter_b=fd))
    same_pair_other_event = ledger.record_forecast(_sample_submission(event=ev2, fighter_a=fa, fighter_b=fb))
    one_shared_other_event = ledger.record_forecast(_sample_submission(event=ev2, fighter_a=fa, fighter_b=fc))
    valid_repl_reversed = ledger.record_forecast(_sample_submission(event=ev1, fighter_a=fc, fighter_b=fa))

    # Reject unrelated matchup on same event (0 shared fighters).
    with pytest.raises(OutcomeValidationError, match="exactly one"):
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=orig.record.matchup_id,
                outcome_status=OutcomeStatus.OPPONENT_REPLACED,
                replacement_matchup_id=unrelated_same_event.record.matchup_id,
                source_ref="ufc:test",
            )
        )

    # Reject same-pair matchup from another event.
    with pytest.raises(OutcomeValidationError, match="same event"):
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=orig.record.matchup_id,
                outcome_status=OutcomeStatus.OPPONENT_REPLACED,
                replacement_matchup_id=same_pair_other_event.record.matchup_id,
                source_ref="ufc:test",
            )
        )

    # Reject 1-shared-fighter matchup from another event.
    with pytest.raises(OutcomeValidationError, match="same event"):
        ledger.record_outcome(
            OutcomeSubmission(
                matchup_id=orig.record.matchup_id,
                outcome_status=OutcomeStatus.OPPONENT_REPLACED,
                replacement_matchup_id=one_shared_other_event.record.matchup_id,
                source_ref="ufc:test",
            )
        )

    # Raw SQLite trigger also rejects invalid replacement_matchup_id (cross-event or unrelated).
    ext = sqlite3.connect(ledger.db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="sharing exactly one fighter"):
            ext.execute(
                """
                INSERT INTO outcomes (
                    outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                    replacement_matchup_id, source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
                ) VALUES ('oc_bad_repl', ?, '2026-12-20T00:00:00+00:00', 'opponent_replaced', NULL,
                          ?, 'raw:test', 1, NULL, ?)
                """,
                (orig.record.matchup_id, unrelated_same_event.record.matchup_id, "7" * 64),
            )
    finally:
        ext.close()

    # Preserve recording opponent_replaced when replacement_matchup_id is not yet available (None).
    pending_repl = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=orig.record.matchup_id,
            outcome_status=OutcomeStatus.OPPONENT_REPLACED,
            replacement_matchup_id=None,
            source_ref="ufc:withdrawal_notice",
            notes="Replacement opponent TBD",
        )
    )
    assert pending_repl.created is True and pending_repl.record.replacement_matchup_id is None

    # Accept valid replacement matchup on same event sharing 1 fighter (even in reversed orientation!) as rev 2.
    ok = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=orig.record.matchup_id,
            outcome_status=OutcomeStatus.OPPONENT_REPLACED,
            replacement_matchup_id=valid_repl_reversed.record.matchup_id,
            source_ref="ufc:replacement_announced",
        )
    )
    assert ok.created is True and ok.record.revision_number == 2
    assert ok.record.replacement_matchup_id == valid_repl_reversed.record.matchup_id


def test_p2_2_conditional_and_overall_consistency_without_joint_and_distance(tmp_path: Path):
    """P2-2: Validate overall[m] == prob_a*given_a[m] + prob_b*given_b[m] and distance without fabricating joint."""
    ledger = _init_ledger(tmp_path)
    base = _sample_submission(prob_a=0.6, prob_b=0.4, include_method=True, include_rounds=True)

    # 1. Valid given_a + given_b + method_overall WITHOUT joint_a/joint_b succeeds and preserves joint=None!
    valid_no_joint = ledger.record_forecast(
        ForecastSubmission(
            **{
                **base.__dict__,
                "joint_a": None,
                "joint_b": None,
            }
        )
    )
    assert valid_no_joint.created is True
    assert valid_no_joint.record.joint_a is None and valid_no_joint.record.joint_b is None
    assert valid_no_joint.record.method_overall == base.method_overall
    assert valid_no_joint.record.given_a_wins == base.given_a_wins

    # 2. Valid given_a + given_b + rounds WITHOUT method_overall and WITHOUT joint succeeds and preserves None!
    ev2 = EventRef("UFC CondOnly", "2026-12-20", event_source_ref="UFC_CondOnly")
    valid_cond_rounds = ledger.record_forecast(
        ForecastSubmission(
            **{
                **base.__dict__,
                "event": ev2,
                "method_overall": None,
                "joint_a": None,
                "joint_b": None,
            }
        )
    )
    assert valid_cond_rounds.created is True
    assert valid_cond_rounds.record.method_overall is None
    assert valid_cond_rounds.record.joint_a is None
    assert valid_cond_rounds.record.round_distance_prob == base.round_distance_prob

    # 3. Omit joint_a and joint_b, corrupt method_overall while keeping it summing to 1.0 -> REJECTED.
    bad_overall = {"KO/TKO": 0.10, "SUB": 0.10, "DEC": 0.80}
    with pytest.raises(ForecastValidationError, match="given|overall"):
        ledger.record_forecast(
            ForecastSubmission(
                **{
                    **base.__dict__,
                    "joint_a": None,
                    "joint_b": None,
                    "method_overall": bad_overall,
                    "round_distance_prob": None,
                    "round_probs": None,
                }
            )
        )

    # 4. Omit joint_a, joint_b, AND method_overall, supply inconsistent round_distance_prob vs given_*['DEC'] -> REJECTED.
    with pytest.raises(ForecastValidationError, match="round_distance_prob|DEC"):
        ledger.record_forecast(
            ForecastSubmission(
                **{
                    **base.__dict__,
                    "joint_a": None,
                    "joint_b": None,
                    "method_overall": None,
                    "round_distance_prob": 0.90,
                    "round_probs": (0.02, 0.02, 0.02, 0.02, 0.02),
                }
            )
        )


def test_p2_3_authoritative_timestamp_generated_inside_write_transaction(tmp_path: Path):
    """P2-3: Lock-waiting forecasts & outcomes use post-lock timestamps; retries keep originals; invalid inputs don't lock."""
    db_path = tmp_path / "p2_3_lock_ts.sqlite3"
    # Scheduled date 2026-12-20 -> conservative cutoff is 2026-12-19T00:00:00+00:00.
    clock = SteppableClock(datetime(2026, 12, 18, 23, 59, 50, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    # Pre-store an eligible forecast so we can also verify retries preserve original pre-cutoff timestamp.
    existing_ev = EventRef("UFC Retry Preserved", "2026-12-20", event_source_ref="UFC_Retry_Preserved")
    existing_sub = _sample_submission(event=existing_ev)
    pre_existing = ledger.record_forecast(existing_sub)
    assert pre_existing.created is True
    assert pre_existing.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE
    orig_ts = pre_existing.record.recorded_at_utc

    # 1. Hold a write lock using another SQLite connection.
    locker = sqlite3.connect(db_path, isolation_level=None)
    locker.execute("BEGIN IMMEDIATE")

    # Non-temporal validation runs OUTSIDE the write lock (fails immediately without blocking on locker!).
    bad_sub = ForecastSubmission(**{**_sample_submission(include_method=False).__dict__, "prob_a": float("nan")})
    with pytest.raises(ForecastValidationError):
        ledger.record_forecast(bad_sub)

    sub = _sample_submission(
        event=EventRef("UFC Lock Test", "2026-12-20", event_source_ref="UFC_Lock_Test")
    )

    started = threading.Event()
    result_box: list = []
    error_box: list = []

    def _writer():
        started.set()
        try:
            result_box.append(ledger.record_forecast(sub))
        except BaseException as exc:
            error_box.append(exc)

    # 2. Begin recording before cutoff while external connection holds write lock.
    t = threading.Thread(target=_writer)
    t.start()
    assert started.wait(timeout=5)
    threading.Event().wait(0.25)
    assert t.is_alive(), "Writer thread unexpectedly completed while write lock was held"

    # 3. Advance injected clock beyond cutoff while writer is waiting.
    post_cutoff = datetime(2026, 12, 19, 0, 0, 5, tzinfo=timezone.utc)
    clock.current = post_cutoff

    # 4. Release external write lock.
    locker.execute("ROLLBACK")
    locker.close()

    t.join(timeout=15)
    assert not t.is_alive()
    assert not error_box, error_box
    assert len(result_box) == 1

    # 5. New forecast MUST carry the post-cutoff timestamp and be EXCLUDED.
    wr = result_box[0]
    assert wr.created is True
    assert wr.record.recorded_at_utc == post_cutoff.isoformat()
    assert wr.record.eligibility_status is EligibilityStatus.EXCLUDED
    assert "recorded_at_or_after_cutoff" in wr.record.exclusion_reasons

    # 6. Idempotent retry of previously stored pre-cutoff forecast preserves its original timestamp and eligibility.
    retry_after_cutoff = ledger.record_forecast(existing_sub)
    assert retry_after_cutoff.deduplicated is True
    assert retry_after_cutoff.record.forecast_id == pre_existing.record.forecast_id
    assert retry_after_cutoff.record.recorded_at_utc == orig_ts
    assert retry_after_cutoff.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    # 7. Outcome recording also stamps its authoritative recorded_at_utc inside the acquired write transaction.
    locker2 = sqlite3.connect(db_path, isolation_level=None)
    locker2.execute("BEGIN IMMEDIATE")
    oc_sub = OutcomeSubmission(
        matchup_id=pre_existing.record.matchup_id,
        outcome_status=OutcomeStatus.WIN,
        winner_fighter_id=pre_existing.record.fighter_a_id,
        outcome_method="DEC",
        end_round=5,
        source_ref="ufcstats:lock_test",
    )
    oc_started = threading.Event()
    oc_results: list = []
    oc_errors: list = []

    def _oc_writer():
        oc_started.set()
        try:
            oc_results.append(ledger.record_outcome(oc_sub))
        except BaseException as exc:
            oc_errors.append(exc)

    t_oc = threading.Thread(target=_oc_writer)
    t_oc.start()
    assert oc_started.wait(timeout=5)
    threading.Event().wait(0.25)
    assert t_oc.is_alive()

    post_oc_ts = datetime(2026, 12, 21, 5, 0, 0, tzinfo=timezone.utc)
    clock.current = post_oc_ts
    locker2.execute("ROLLBACK")
    locker2.close()

    t_oc.join(timeout=15)
    assert not t_oc.is_alive()
    assert not oc_errors, oc_errors
    assert len(oc_results) == 1
    assert oc_results[0].created is True
    assert oc_results[0].record.recorded_at_utc == post_oc_ts.isoformat()


# ------------------------------------------------------------------ 13. Focused review regressions (P1 & P2)
def _copy_processed_dataset(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("fights.parquet", "appearances.parquet", "fighters.parquet", "SOURCE_COMMIT"):
        shutil.copy2(PROCESSED_DIR / fname, dest / fname)
    return dest


def test_p1_dataset_provenance_rebinding_rejected_on_bound_predictor(tmp_path: Path):
    """P1: Changing SOURCE_COMMIT on disk must not cause collect_model_provenance to rebind a loaded Predictor."""
    from src.forecast_ledger import get_predictor_provenance
    from src.predict import Predictor

    tmp_data = _copy_processed_dataset(tmp_path / "processed_copy")
    original_commit = (tmp_data / "SOURCE_COMMIT").read_text(encoding="utf-8").strip()

    # Load Predictor against disposable processed data copy.
    predictor = Predictor(data_dir=tmp_data)
    orig_prov = get_predictor_provenance(predictor)
    assert orig_prov.data_source_commit == original_commit
    assert (
        collect_model_provenance(predictor.models_dir, predictor=predictor, data_dir=tmp_data)
        == orig_prov
    )

    # Change ONLY SOURCE_COMMIT on disk while predictor retains its original in-memory data.
    new_commit = "1111111111111111111111111111111111111111"
    assert new_commit != original_commit
    (tmp_data / "SOURCE_COMMIT").write_text(new_commit + "\n", encoding="utf-8")

    # 1. get_predictor_provenance preserves the immutable load-time dataset commit.
    assert get_predictor_provenance(predictor).data_source_commit == original_commit

    # 2. collect_model_provenance MUST NOT silently rebind to the changed SOURCE_COMMIT
    # (whether data_dir is passed explicitly or defaulted via predictor.data_dir)!
    with pytest.raises(ModelProvenanceMismatchError, match="data_source_commit|SOURCE_COMMIT"):
        collect_model_provenance(predictor.models_dir, predictor=predictor, data_dir=tmp_data)
    with pytest.raises(ModelProvenanceMismatchError, match="data_source_commit|SOURCE_COMMIT"):
        collect_model_provenance(predictor.models_dir, predictor=predictor)

    # Matching explicit overrides with data_dir=None verify and return the original bound provenance.
    assert (
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            data_source_commit=original_commit,
            latest_historical_fight_date=orig_prov.latest_historical_fight_date,
            predictor_as_of_date=orig_prov.predictor_as_of_date,
        )
        == orig_prov
    )

    # 3. Conflicting explicit provenance overrides against a bound predictor MUST be rejected.
    with pytest.raises(ModelProvenanceMismatchError, match="data_source_commit"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            data_source_commit=new_commit,
        )
    with pytest.raises(ModelProvenanceMismatchError, match="latest_historical_fight_date"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            latest_historical_fight_date="2020-01-01",
        )
    with pytest.raises(ModelProvenanceMismatchError, match="predictor_as_of_date"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            predictor_as_of_date="2020-01-02",
        )
    with pytest.raises(ModelProvenanceMismatchError, match="model_trained_at_utc"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            model_trained_at_utc="2026-12-16T00:00:00+00:00",
        )
    with pytest.raises(ModelProvenanceMismatchError, match="model_type"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            model_type="xgboost",
        )
    with pytest.raises(ModelProvenanceMismatchError, match="model_version"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            model_version="9.9",
        )
    with pytest.raises(ModelProvenanceMismatchError, match="app_git_revision"):
        collect_model_provenance(
            predictor.models_dir,
            predictor=predictor,
            data_dir=None,
            app_git_revision="0" * 40,
        )

    # Model artifact drift detection still fires alongside bound dataset protection.
    tmp_models = tmp_path / "models_drift_p1"
    tmp_models.mkdir()
    for fname in ("model.joblib", "method_model.joblib", "round_split.json", "model_metadata.json"):
        shutil.copy2(MODELS_DIR / fname, tmp_models / fname)
    p_both = Predictor(model_path=tmp_models / "model.joblib", data_dir=tmp_data)
    (tmp_models / "round_split.json").write_text(
        json.dumps({"3": [0.5, 0.3, 0.2], "5": [0.35, 0.25, 0.2, 0.1, 0.1]}),
        encoding="utf-8",
    )
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        collect_model_provenance(tmp_models, predictor=p_both, data_dir=tmp_data)
    with pytest.raises(ModelProvenanceMismatchError, match="round_split.json"):
        get_predictor_provenance(p_both, verify_disk=True)

    # 4. Standalone collection (no predictor) still reads the changed temporary directory cleanly.
    standalone = collect_model_provenance(
        predictor.models_dir,
        data_dir=tmp_data,
        predictor_as_of_date=orig_prov.predictor_as_of_date,
    )
    assert standalone.data_source_commit == new_commit

    # 5. A newly loaded Predictor establishes a legitimate binding to the updated dataset directory.
    reloaded = Predictor(data_dir=tmp_data)
    reloaded_prov = get_predictor_provenance(reloaded)
    assert reloaded_prov.data_source_commit == new_commit
    assert (
        collect_model_provenance(reloaded.models_dir, predictor=reloaded, data_dir=tmp_data)
        == reloaded_prov
    )


def _create_genuine_v1_database(db_path: Path, *, seed_forecasts: list[dict]) -> None:
    """Create a genuine v1 ledger database matching commit 8b82b9f schema & triggers."""
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    # Downgrade schema triggers and version markers to genuine v1 (commit 8b82b9f).
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("DROP TRIGGER trg_forecasts_validate_insert")
        conn.execute("DROP TRIGGER trg_outcomes_validate_insert")
        conn.execute(
            """
            CREATE TRIGGER trg_forecasts_validate_insert
            BEFORE INSERT ON forecasts
            BEGIN
                SELECT CASE
                    WHEN NEW.supersedes_forecast_id IS NULL AND NEW.revision_number <> 1
                    THEN RAISE(ABORT, 'root forecast revision must have revision_number = 1')
                END;
            END
            """
        )
        conn.execute(
            """
            CREATE TRIGGER trg_outcomes_validate_insert
            BEFORE INSERT ON outcomes
            BEGIN
                SELECT CASE
                    WHEN NEW.supersedes_outcome_id IS NULL AND NEW.revision_number <> 1
                    THEN RAISE(ABORT, 'root outcome revision must have revision_number = 1')
                END;
            END
            """
        )

        for row in seed_forecasts:
            conn.execute(
                """
                INSERT OR IGNORE INTO events (
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row["event_id"],
                    row["event_name"],
                    row["scheduled_date"],
                    row.get("event_start_utc"),
                    row.get("event_source_ref"),
                    row["recorded_at_utc"],
                ),
            )
            c1, c2 = sorted((row["fighter_a_id"], row["fighter_b_id"]))
            conn.execute(
                """
                INSERT OR IGNORE INTO matchups (
                    matchup_id, event_id, canonical_fighter_1_id, canonical_fighter_2_id, created_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (row["matchup_id"], row["event_id"], c1, c2, row["recorded_at_utc"]),
            )
            conn.execute(
                """
                INSERT INTO forecasts (
                    forecast_id, forecast_format_version, recorded_at_utc,
                    event_id, event_name, scheduled_date, event_start_utc, event_source_ref,
                    matchup_id, fighter_a_id, fighter_b_id, fighter_a_name, fighter_b_name, original_orientation,
                    fighter_a_resolution_status, fighter_b_resolution_status,
                    fighter_a_resolution_reason, fighter_b_resolution_reason,
                    fighter_a_prior_fights, fighter_b_prior_fights,
                    fighter_a_history_cohort, fighter_b_history_cohort, matchup_cohort,
                    weight_class, canonical_weight_class, scheduled_rounds, is_title,
                    prob_a, prob_b,
                    method_overall_ko_tko, method_overall_sub, method_overall_dec,
                    joint_a_ko_tko, joint_a_sub, joint_a_dec,
                    joint_b_ko_tko, joint_b_sub, joint_b_dec,
                    given_a_ko_tko, given_a_sub, given_a_dec,
                    given_b_ko_tko, given_b_sub, given_b_dec,
                    round_distance_prob, round_probs_json,
                    data_source_commit, latest_historical_fight_date, predictor_as_of_date,
                    model_trained_at_utc, model_artifact_fingerprint, model_artifact_manifest_json,
                    model_type, model_version, app_git_revision,
                    eligibility_status, exclusion_reason, eligibility_cutoff_utc, eligibility_cutoff_source,
                    is_historical_replay,
                    revision_number, supersedes_forecast_id, dedup_fingerprint
                ) VALUES (
                    ?, '1.0', ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    'exact', 'exact',
                    'Exact match', 'Exact match',
                    10, 8,
                    'known_with_history', 'known_with_history', 'known_with_history',
                    'Lightweight', 'Lightweight', 5, 1,
                    ?, ?,
                    ?, ?, ?,
                    NULL, NULL, NULL,
                    NULL, NULL, NULL,
                    ?, ?, ?,
                    ?, ?, ?,
                    NULL, NULL,
                    '32a944381ee622963a979cc40fa6a9c12d401f4e', '2026-12-12', '2026-12-13',
                    ?, ?, ?,
                    'logistic_regression', '1.0', '8b82b9f2bb65df3b9620f8a448587e60dc2b0ffc',
                    ?, ?, '2026-12-19T00:00:00+00:00', 'scheduled_date_prev_day_00_utc',
                    0,
                    1, NULL, ?
                )
                """,
                (
                    row["forecast_id"],
                    row["recorded_at_utc"],
                    row["event_id"],
                    row["event_name"],
                    row["scheduled_date"],
                    row.get("event_start_utc"),
                    row.get("event_source_ref"),
                    row["matchup_id"],
                    row["fighter_a_id"],
                    row["fighter_b_id"],
                    row["fighter_a_name"],
                    row["fighter_b_name"],
                    "canonical" if row["fighter_a_id"] < row["fighter_b_id"] else "reversed",
                    row["prob_a"],
                    row["prob_b"],
                    row.get("method_overall_ko_tko"),
                    row.get("method_overall_sub"),
                    row.get("method_overall_dec"),
                    row.get("given_a_ko_tko"),
                    row.get("given_a_sub"),
                    row.get("given_a_dec"),
                    row.get("given_b_ko_tko"),
                    row.get("given_b_sub"),
                    row.get("given_b_dec"),
                    row["model_trained_at_utc"],
                    "a" * 64,
                    row["model_artifact_manifest_json"],
                    row["eligibility_status"],
                    row.get("exclusion_reason"),
                    row["dedup_fingerprint"],
                ),
            )

        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()


def _base_v1_forecast_row(forecast_id: str, matchup_suffix: str) -> dict:
    ev_id = derive_event_id("2026-12-20", "UFC Legacy V1", "UFC_Legacy_V1")
    fa = f"f_a_{matchup_suffix}"
    fb = f"f_b_{matchup_suffix}"
    return {
        "forecast_id": forecast_id,
        "recorded_at_utc": "2026-12-16T12:00:00+00:00",
        "event_id": ev_id,
        "event_name": "UFC Legacy V1",
        "scheduled_date": "2026-12-20",
        "event_source_ref": "UFC_Legacy_V1",
        "matchup_id": derive_matchup_id(ev_id, fa, fb),
        "fighter_a_id": fa,
        "fighter_b_id": fb,
        "fighter_a_name": f"Fighter A {matchup_suffix}",
        "fighter_b_name": f"Fighter B {matchup_suffix}",
        "prob_a": 0.6,
        "prob_b": 0.4,
        "model_trained_at_utc": "2026-12-15T05:53:28+00:00",
        "model_artifact_manifest_json": _sample_provenance().manifest_json(),
        "eligibility_status": "prospective_eligible",
        "exclusion_reason": None,
        "dedup_fingerprint": "f" * 64,
    }


@pytest.mark.parametrize(
    "case_name,mutator,expected_reason_fragment",
    [
        (
            "empty_manifest",
            lambda r: r.update({"model_artifact_manifest_json": "[]"}),
            "manifest",
        ),
        (
            "impossible_training_chronology",
            lambda r: r.update({"model_trained_at_utc": "2025-06-01T00:00:00+00:00"}),
            "model_trained_before_historical_data_cutoff",
        ),
        (
            "contradictory_conditional_overall_without_joint",
            lambda r: r.update({
                "method_overall_ko_tko": 0.10,
                "method_overall_sub": 0.10,
                "method_overall_dec": 0.80,
                "given_a_ko_tko": 0.25,
                "given_a_sub": 0.45,
                "given_a_dec": 0.30,
                "given_b_ko_tko": 0.50,
                "given_b_sub": 0.15,
                "given_b_dec": 0.35,
            }),
            "method_overall",
        ),
    ],
)
def test_p2_v1_to_v2_migration_rejects_invalid_prospective_forecasts_and_rolls_back(
    tmp_path: Path,
    case_name: str,
    mutator,
    expected_reason_fragment: str,
):
    """P2: Invalid v1 prospective forecasts must block migration with actionable diagnostics and full rollback."""
    db_path = tmp_path / f"v1_invalid_{case_name}.sqlite3"
    bad_fid = f"fc_bad_{case_name}"
    row = _base_v1_forecast_row(bad_fid, case_name)
    mutator(row)
    _create_genuine_v1_database(db_path, seed_forecasts=[row])

    # Capture original v1 state before attempted migration.
    before_conn = sqlite3.connect(db_path)
    try:
        before_triggers = sorted(
            r[0] for r in before_conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        )
        before_rows = before_conn.execute("SELECT * FROM forecasts").fetchall()
    finally:
        before_conn.close()

    with pytest.raises(SchemaVersionError) as exc_info:
        ForecastLedger(db_path).initialize()

    msg = str(exc_info.value)
    assert bad_fid in msg
    assert expected_reason_fragment in msg

    # Verify full rollback: schema version, triggers, and records are untouched.
    after_conn = sqlite3.connect(db_path)
    try:
        assert after_conn.execute("SELECT schema_version FROM schema_meta").fetchone()[0] == 1
        assert after_conn.execute("PRAGMA user_version").fetchone()[0] == 1
        after_triggers = sorted(
            r[0] for r in after_conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        )
        assert after_triggers == before_triggers
        assert after_conn.execute("SELECT * FROM forecasts").fetchall() == before_rows
    finally:
        after_conn.close()


def test_p2_v1_to_v2_migration_multi_violation_diagnostics_and_outcome_preservation(tmp_path: Path):
    """P2: Multiple invalid v1 forecasts are all reported together; valid forecasts and outcomes remain intact."""
    db_path = tmp_path / "v1_multi_bad.sqlite3"
    valid_row = _base_v1_forecast_row("fc_valid_keep", "keep")
    bad_empty = _base_v1_forecast_row("fc_bad_1_empty", "bad1")
    bad_empty["model_artifact_manifest_json"] = "[]"
    bad_chrono = _base_v1_forecast_row("fc_bad_2_chrono", "bad2")
    bad_chrono["model_trained_at_utc"] = "2025-06-01T00:00:00+00:00"
    bad_cond = _base_v1_forecast_row("fc_bad_3_cond", "bad3")
    bad_cond.update({
        "method_overall_ko_tko": 0.10,
        "method_overall_sub": 0.10,
        "method_overall_dec": 0.80,
        "given_a_ko_tko": 0.25,
        "given_a_sub": 0.45,
        "given_a_dec": 0.30,
        "given_b_ko_tko": 0.50,
        "given_b_sub": 0.15,
        "given_b_dec": 0.35,
    })

    _create_genuine_v1_database(db_path, seed_forecasts=[valid_row, bad_empty, bad_chrono, bad_cond])
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO outcomes (
                outcome_id, matchup_id, recorded_at_utc, outcome_status, winner_fighter_id,
                source_ref, revision_number, supersedes_outcome_id, dedup_fingerprint
            ) VALUES ('oc_valid_keep', ?, '2026-12-21T00:00:00+00:00', 'win', ?,
                      'ufcstats:keep', 1, NULL, ?)
            """,
            (valid_row["matchup_id"], valid_row["fighter_a_id"], "5" * 64),
        )
        conn.commit()
        before_outcomes = conn.execute("SELECT * FROM outcomes").fetchall()
        before_forecasts = conn.execute("SELECT * FROM forecasts").fetchall()
    finally:
        conn.close()

    with pytest.raises(SchemaVersionError) as exc_info:
        ForecastLedger(db_path).initialize()

    msg = str(exc_info.value)
    assert "fc_bad_1_empty" in msg
    assert "fc_bad_2_chrono" in msg
    assert "fc_bad_3_cond" in msg
    assert "fc_valid_keep" not in msg

    conn_after = sqlite3.connect(db_path)
    try:
        assert conn_after.execute("SELECT schema_version FROM schema_meta").fetchone()[0] == 1
        assert conn_after.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn_after.execute("SELECT * FROM forecasts").fetchall() == before_forecasts
        assert conn_after.execute("SELECT * FROM outcomes").fetchall() == before_outcomes
    finally:
        conn_after.close()


def test_p2_v1_to_v2_valid_migration_preserves_excluded_rows_and_idempotent_retries(tmp_path: Path):
    """P2: Valid v1 databases (incl. already-excluded 2025-trained rows) migrate cleanly and preserve idempotent retries."""
    db_path = tmp_path / "v1_valid_retry.sqlite3"
    clock = SteppableClock(datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc))
    ledger = ForecastLedger(db_path, clock=clock)
    ledger.initialize()

    # Record a genuine valid prospective forecast + outcome, plus an already-excluded forecast (late, 2025 train ts).
    valid_sub = _sample_submission(
        event=EventRef("UFC Valid V1", "2026-12-20", event_source_ref="UFC_Valid_V1"),
    )
    fr_valid = ledger.record_forecast(valid_sub)
    assert fr_valid.record.eligibility_status is EligibilityStatus.PROSPECTIVE_ELIGIBLE

    clock_late = SteppableClock(datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc))
    ledger_late = ForecastLedger(db_path, clock=clock_late)
    excl_sub = _sample_submission(
        event=EventRef("UFC Valid V1", "2026-12-20", event_source_ref="UFC_Valid_V1"),
        fighter_a=FighterEntry("f_010", "Late A", ResolutionStatus.EXACT, 5),
        fighter_b=FighterEntry("f_011", "Late B", ResolutionStatus.EXACT, 5),
        provenance=_sample_provenance(model_trained_at_utc="2025-06-01T00:00:00+00:00"),
    )
    fr_excl = ledger_late.record_forecast(excl_sub)
    assert fr_excl.record.eligibility_status is EligibilityStatus.EXCLUDED

    oc = ledger.record_outcome(
        OutcomeSubmission(
            matchup_id=fr_valid.record.matchup_id,
            outcome_status=OutcomeStatus.WIN,
            winner_fighter_id=fr_valid.record.fighter_a_id,
            outcome_method="SUB",
            end_round=2,
            source_ref="ufcstats:v1_valid",
        )
    )

    # Downgrade schema triggers/version to genuine v1.
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TRIGGER trg_events_validate_insert")
        conn.execute("DROP TRIGGER trg_matchups_validate_insert")
        conn.execute("UPDATE schema_meta SET schema_version = 1 WHERE id = 1")
        conn.execute("PRAGMA user_version = 1")
        conn.commit()
    finally:
        conn.close()

    # Migrate cleanly to v2.
    migrated = ForecastLedger(db_path, clock=SteppableClock(datetime(2026, 12, 17, 12, 0, 0, tzinfo=timezone.utc)))
    assert migrated.initialize() == SCHEMA_VERSION
    assert migrated.schema_version() == SCHEMA_VERSION
    assert migrated.get_forecast(fr_valid.record.forecast_id) == fr_valid.record
    assert migrated.get_forecast(fr_excl.record.forecast_id) == fr_excl.record
    assert migrated.get_outcome(oc.record.outcome_id) == oc.record

    # Idempotent retry of the migrated forecast after upgrade preserves original forecast_id and timestamp!
    retry = migrated.record_forecast(valid_sub)
    assert retry.created is False and retry.deduplicated is True
    assert retry.record.forecast_id == fr_valid.record.forecast_id
    assert retry.record.recorded_at_utc == fr_valid.record.recorded_at_utc
    assert len(migrated.get_matchup_forecasts(fr_valid.record.matchup_id)) == 1
