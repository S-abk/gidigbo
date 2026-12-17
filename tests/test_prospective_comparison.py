"""Paired selection on isolated schema-v2 ledgers."""
from dataclasses import FrozenInstanceError
import sqlite3
import subprocess
import sys
from contextlib import closing
from time import perf_counter

import pytest

from test_prospective_evaluation import _isolate_ledger_env, _make_sub, _new_ledger, _prov
from src import prospective_evaluation as ev
from src.forecast_ledger import EventRef, MatchupCohort, OutcomeStatus, OutcomeSubmission
from src.forecast_ledger import LedgerNotInitializedError, SchemaVersionError
from src.identity import ResolutionStatus
from src.prospective_comparison import ComparisonConfig, select_paired_forecasts

A, B, C = (x * 64 for x in "abc")
FIRST = ev.ForecastSelectionPolicy.FIRST_ELIGIBLE
LATEST = ev.ForecastSelectionPolicy.LATEST_ELIGIBLE


def read(path, **kwargs):
    return select_paired_forecasts(path, ComparisonConfig(A, B, **kwargs))


def put(ledger, model, **kwargs):
    return ledger.record_forecast(_make_sub(provenance=_prov(fingerprint=model), **kwargs)).record


@pytest.mark.parametrize("models", [(A, B, A), (B, A, B)])
@pytest.mark.parametrize("policy,index", [(FIRST, 0), (LATEST, 2)])
def test_partition(tmp_path, models, policy, index):
    ledger, _, path = _new_ledger(tmp_path)
    records = [put(ledger, m, prob_a=p) for m, p in zip(models, (.8, .65, .7))]
    assert put(ledger, models[-1], prob_a=.7).forecast_id == records[-1].forecast_id
    global_report = ev.evaluate_prospective_ledger(path, ev.EvaluationConfig(policy=policy))
    assert global_report.selected_forecast_refs == (
        (records[index].matchup_id, records[index].forecast_id, index + 1),)
    put(ledger, C)
    pair, = read(path, policy=policy).pairs
    expected = (index, 1) if models[0] == A else (1, index)
    assert (pair.reference.forecast_id, pair.candidate.forecast_id) == tuple(
        records[i].forecast_id for i in expected)


@pytest.mark.parametrize("bad", [A, "a", "x"*64, B+"\n", None, ""])
def test_digest(bad):
    with pytest.raises(ValueError):
        ComparisonConfig(A, bad)


@pytest.mark.parametrize("bad", [-1, True, float("nan"), float("inf")])
def test_gap_validation(bad):
    with pytest.raises(ValueError):
        ComparisonConfig(A, B, max_gap_seconds=bad)


def test_population(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    assert read(path).coverage.total_matchups == 0
    for i in range(13):
        put(ledger, A, fa_id=f"a_{i}")
    report = read(path)
    assert report.pairs == ()
    assert report.coverage.reference_only == report.coverage.reference_present == 13
    assert report.coverage.candidate_present == 0
    put(ledger, B, fa_id="other")
    put(ledger, C)
    put(ledger, A, fa_id="replay", is_historical_replay=True)
    put(ledger, B, fa_id="a_0")
    report = read(path)
    c = report.coverage
    assert (c.reference_only, c.candidate_only, c.neither, c.both) == (12, 1, 2, 1)
    assert sum(dict(c.dispositions).values()) == c.total_matchups == 16
    assert c.count("pending") == c.compatible_pairs == c.excluded_revisions == 1
    assert c.candidate_present == 2
    assert any("historical_replay" in m.reference.reasons for m in report.matchups)
    assert read(path, event_ids=["absent"]).coverage.count("event_filter") == 16
    for item in (report, report.config, c, report.pairs[0], report.matchups[0]):
        with pytest.raises(FrozenInstanceError):
            item.extra = True


@pytest.mark.parametrize("change,reason", [
    (dict(rounds=5), "scheduled_rounds"), (dict(is_title=True), "is_title"),
    (dict(wc="Heavyweight"), "canonical_weight_class"),
])
def test_context(tmp_path, change, reason):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, B, **change)
    row, = read(path).matchups
    assert row.disposition == "incompatible_context" and reason in row.reasons
    assert row.pair is None


@pytest.mark.parametrize("status,cohort", [
    (ResolutionStatus.EXACT, MatchupCohort.KNOWN_ZERO_HISTORY),
    (ResolutionStatus.UNKNOWN, MatchupCohort.UNKNOWN_EXTERNAL),
])
def test_cohort(tmp_path, status, cohort):
    ledger, _, path = _new_ledger(tmp_path)
    if status == ResolutionStatus.EXACT:
        put(ledger, A)
    for model in (B, A):
        put(ledger, model, fa_prior=0, fa_status=status,
            fa_id="new_fighter_alpha" if status == ResolutionStatus.UNKNOWN else "f_001")
    if status == ResolutionStatus.EXACT:
        assert read(path).coverage.count("cohort_mismatch") == 1
    assert read(path, policy=LATEST).coverage.count("cohort_filter") == 1
    assert len(read(path, policy=LATEST, cohort=cohort).pairs) == 1


def test_gap_and_provenance(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    put(ledger, A)
    clock.advance(seconds=2, microseconds=1)
    ledger.record_forecast(_make_sub(provenance=_prov(
        fingerprint=B, data_source_commit="2"*40, as_of="2026-12-12")))
    pair, = read(path).pairs
    assert pair.gap_seconds == 2.000001
    assert pair.provenance_differences == ("data_source_commit", "predictor_as_of_date")
    assert read(path, max_gap_seconds=pair.gap_seconds).pairs == (pair,)
    assert read(path, max_gap_seconds=2).coverage.count("gap_exceeded") == 1


def mutate(path, table, statement, params=()):
    with closing(sqlite3.connect(path)) as conn, conn:
        trigger = conn.execute("SELECT sql FROM sqlite_master WHERE name=?",
                               (f"trg_{table}_no_update",)).fetchone()[0]
        conn.execute(f"DROP TRIGGER trg_{table}_no_update")
        conn.execute(f"UPDATE {table} SET " + statement, params)
        conn.execute(trigger)


@pytest.mark.parametrize("value,expected", [
    ("eligibility_cutoff_utc", "reference_only"),
    ("'2026-12-21T00:00:00Z'", "reference_only"),
    ("'invalid'", "invalid_record"),
])
def test_timestamp(tmp_path, value, expected):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    rec = put(ledger, B)
    put(ledger, B, prob_a=.4, is_historical_replay=True)
    mutate(path, "forecasts", f"recorded_at_utc={value} WHERE forecast_id=?", (rec.forecast_id,))
    assert read(path).coverage.count(expected) == 1


def test_malformed_superseded(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    rec = put(ledger, A)
    put(ledger, B)
    put(ledger, A, prob_a=.7)
    mutate(path, "forecasts", "recorded_at_utc='bad' WHERE forecast_id=?", (rec.forecast_id,))
    assert read(path).coverage.count("invalid_record") == 1


@pytest.mark.parametrize("change,expected", [
    ("eligibility_cutoff_utc='2026-12-18T00:00:00+00:00'", "incompatible_context"),
    ("original_orientation='reversed'", "invalid_record"),
    ("event_id=(SELECT event_id FROM forecasts WHERE fighter_a_id='extra')", "invalid_record"),
])
def test_corruption(tmp_path, change, expected):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    rec = put(ledger, B)
    put(ledger, C, fa_id="extra", event=EventRef("Other", "2026-12-20", None, "test:2"))
    mutate(path, "forecasts", change+" WHERE forecast_id=?", (rec.forecast_id,))
    assert read(path).coverage.count(expected) == 1


def win(ledger, rec, winner, **kwargs):
    ledger.record_outcome(OutcomeSubmission(rec.matchup_id, OutcomeStatus.WIN, "test:decision",
                                           winner_fighter_id=winner, outcome_method="DEC", **kwargs))


def test_orientation_and_corrections(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A, prob_a=.8, prob_b=.2)
    put(ledger, B, fa_id="f_002", fb_id="f_001", prob_a=.9, prob_b=.1)
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    pair, = read(path).competitive_pairs
    assert pair.probabilities == ((.8, .1), (.2, .9))
    assert pair.candidate.fighter_a_id == "f_002"
    clock.advance(days=1)
    win(ledger, rec, "f_002", correction_reason="Scorecard correction")
    pair, = read(path).competitive_pairs
    assert pair.outcome.winner_fighter_id == "f_002"
    assert pair.outcome.revision_number == 2
    assert pair.outcome.correction_reason == "Scorecard correction"
    mutate(path, "outcomes", "winner_fighter_id='other' WHERE revision_number=2")
    assert read(path).coverage.count("invalid_outcome") == 1
    assert not read(path).competitive_pairs


@pytest.mark.parametrize("stamp,expected", [
    ("bad", "invalid_outcome"), ("2026-12-16T12:00:00+00:00", "neither"),
    ("2026-12-16T11:59:59+00:00", "neither"),
])
def test_first_outcome(tmp_path, stamp, expected):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A)
    put(ledger, B)
    clock.advance(days=6)
    win(ledger, rec, "f_001")
    win(ledger, rec, "f_002", correction_reason="Official update")
    mutate(path, "outcomes", "recorded_at_utc=? WHERE revision_number=1", (stamp,))
    assert read(path).coverage.count(expected) == 1


def test_noncompetitive(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    ids = []
    for i in range(5):
        ids.append(put(ledger, A, fa_id=f"a{i}").matchup_id)
        put(ledger, B, fa_id=f"a{i}")
    clock.advance(days=6)
    for mid, status in zip(ids, list(OutcomeStatus)[1:]):
        replacement = ids[-1] if status == OutcomeStatus.OPPONENT_REPLACED else None
        ledger.record_outcome(OutcomeSubmission(mid, status, "test:official",
                                                 replacement_matchup_id=replacement))
    report = read(path)
    assert len(report.pairs) == 5 and not report.competitive_pairs
    for name in ("pending", "draw", "cancelled", "no_contest", "opponent_replaced"):
        assert report.coverage.count(name) == 1


def test_readonly(tmp_path):
    missing = tmp_path / "missing" / "ledger"
    with pytest.raises(LedgerNotInitializedError):
        read(missing)
    assert not missing.parent.exists()
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, B)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    before = path.read_bytes()
    subprocess.run([sys.executable, "-c", f"""
import sys
import joblib
def forbidden(*args, **kwargs):
    raise AssertionError("model loading")
joblib.load = forbidden
from src.prospective_comparison import ComparisonConfig, select_paired_forecasts
assert select_paired_forecasts({str(path)!r}, ComparisonConfig('a'*64, 'b'*64)).pairs
assert not set(sys.modules).intersection(('src.predict', 'src.train', 'streamlit'))
"""], check=True)
    assert before == path.read_bytes()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE schema_meta SET schema_version=1")
        conn.execute("PRAGMA user_version=1")
    before = path.read_bytes()
    with pytest.raises(SchemaVersionError):
        read(path)
    assert before == path.read_bytes()


def test_wal(tmp_path, monkeypatch):
    ledger, clock, path = _new_ledger(tmp_path)
    rec = put(ledger, A)
    original = ev._open_readonly_connection
    queries = []

    def trace(sql):
        if "forecast_classified AS" in sql:
            queries.append(sql)
            if len(queries) == 2:
                put(ledger, B)
                clock.advance(days=6)
                win(ledger, rec, "f_001")

    def connect(path):
        conn = original(path)
        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(ev, "_open_readonly_connection", connect)
    row, = read(path).matchups
    assert row.disposition == "reference_only" and row.outcome is None
    assert len(queries) == 2
    assert len(read(path).competitive_pairs) == 1


def test_scale(tmp_path, monkeypatch):
    ledger, _, path = _new_ledger(tmp_path)
    events = [EventRef(f"Card {i}", "2026-12-20", None, f"test:{i}") for i in range(50)]
    for model, p in ((A, .8), (B, .65), (A, .7)):
        ledger.record_forecasts_batch([
            _make_sub(event=e, fa_id=f"a_{j}", prob_a=p, provenance=_prov(fingerprint=model))
            for e in events for j in range(10)])
    start = perf_counter()
    report = read(path)
    print(f"50 events, 500 matchups, 1500 revisions: {perf_counter()-start:.4f}s")
    assert len(report.pairs) == len({p.matchup_id for p in report.pairs}) == 500
    original = ev._open_readonly_connection

    def reverse(path):
        conn = original(path)
        conn.execute("PRAGMA reverse_unordered_selects=ON")
        return conn

    monkeypatch.setattr(ev, "_open_readonly_connection", reverse)
    assert read(path) == report


def test_excluded_revision_and_filter_precedence(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, B, rounds=5, fa_prior=0)
    clock.advance(days=6)
    late = put(ledger, B, prob_a=.66)
    assert late.eligibility_status.value == "excluded"
    row, = read(path, policy=LATEST).matchups
    assert row.candidate.selected_revision == 2
    assert row.candidate.qualifying == 1 and row.candidate.revisions == 2
    assert row.disposition == "incompatible_context"
    assert read(path, event_ids=()).coverage.count("event_filter") == 1


def test_identity_and_fk(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    put(ledger, A)
    put(ledger, B)
    mutate(path, "forecasts", "supersedes_forecast_id='gone' WHERE revision_number=2")
    with pytest.raises(ev.CorruptLedgerError, match="foreign"):
        read(path)


def test_separate_events(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    first = put(ledger, A)
    put(ledger, B, event=EventRef("Different", "2026-12-20", None, "test:other"))
    report = read(path, event_ids=[first.event_id])
    assert not report.pairs
    assert report.coverage.count("reference_only") == report.coverage.count("event_filter") == 1


def test_reassigned_matchup(tmp_path):
    ledger, _, path = _new_ledger(tmp_path)
    first = put(ledger, A)
    put(ledger, B)
    other = put(ledger, C, fa_id="other", event=EventRef("Other", "2026-12-20", None, "test:2"))
    mutate(path, "matchups", "event_id=? WHERE matchup_id=?", (other.event_id, first.matchup_id))
    report = read(path)
    assert not report.pairs
    assert any(m.reasons == ("matchup_identity",) for m in report.matchups)


@pytest.mark.parametrize("reference,candidate,compatible", [
    ("Catch Weight (160 lb)", "Catch Weight (180 lb)", False),
    ("Catchweight (160 lb)", "Catchweight (180 lb)", False),
    ("Catchweight", "Openweight", False),
    ("Lightweight", "Lightweight", True),
    ("Catch Weight", "Open Weight", False),
    ("Catch Weight (160 lb)", "Catch Weight (160 lb)", True),
    ("Catch Weight (160 lb)", " catch   WEIGHT (160   LB) ", True),
    ("Catch Weight (160 lb)", "Catchweight (160 lb)", True),
    ("Open Weight", "Openweight", True),
    ("Catch Weight (160 lb)", "Catch Weight", False),
    ("Catchweight (160 kg)", "Catchweight (160 lb)", False),
    ("Special rules", "Exhibition", False),
    ("Special rules", "SPECIAL  rules", True),
    ("Lightweight", "Welterweight", False),
    ("Lightweight Bout", "Lightweight", True),
    ("Lightweight (155 lb)", "Lightweight (160 lb)", False),
    ("Lightweight (155 lb)", "Lightweight", False),
    ("Lightweight / Openweight", "Lightweight", False),
])
def test_weight_context(tmp_path, reference, candidate, compatible):
    ledger, clock, path = _new_ledger(tmp_path)
    first = put(ledger, A, wc=reference)
    second = put(ledger, B, wc=candidate)
    clock.advance(days=6)
    win(ledger, first, "f_001")
    report = read(path)
    assert len(report.competitive_pairs) == int(compatible)
    row, = report.matchups
    for stored, side in ((first, row.reference), (second, row.candidate)):
        assert side.forecast.weight_class == stored.weight_class
        assert side.forecast.canonical_weight_class == stored.canonical_weight_class
    assert report.coverage.count("incompatible_context") == int(not compatible)
    if not compatible and first.canonical_weight_class == second.canonical_weight_class:
        assert row.reasons == ("weight_context",)


def test_reversed_weight_coverage(tmp_path):
    ledger, clock, path = _new_ledger(tmp_path)
    records = []
    for i, limit in enumerate((160, 180, 180)):
        records.append(put(ledger, A, fa_id=f"a{i}", wc="Catch Weight (160 lb)"))
        put(ledger, B, fa_id="f_002", fb_id=f"a{i}", wc=f"Catch Weight ({limit} lb)")
    clock.advance(days=6)
    for i in (0, 1):
        win(ledger, records[i], f"a{i}")
    report = read(path)
    coverage = report.coverage
    assert coverage.total_matchups == coverage.both == sum(dict(coverage.dispositions).values()) == 3
    assert coverage.count("incompatible_context") == 2
    assert coverage.count("pending") == 0
    assert coverage.compatible_pairs == coverage.count("win") == 1
    assert report.pairs == report.competitive_pairs
    pair, = report.competitive_pairs
    assert pair.matchup_id == records[0].matchup_id
    assert pair.candidate.fighter_a_id == "f_002"
