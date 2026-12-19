"""Dataset checks independent of the candidate's forward protocol and counts."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import calibration_membership as membership
from src.calibration_protocol import validate_calibration_protocol
from src.quality_gate import check
from test_calibration_protocol import release, trainer_evidence
from test_model_quality import make_synthetic_release

PIN = "b" * 40
OTHER = "c" * 40


@pytest.fixture
def fights():
    # Independent source for the controlled select_winner fixture plus exclusions and test.
    blocks = [("2001-02-23", 4), ("2021-12-18", 4), ("2022-01-15", 4),
              ("2022-07-01", 2), ("2023-01-01", 3), ("2023-12-16", 5),
              ("2024-01-13", 1), ("2026-06-15", 1), ("1999-01-01", 1)]
    rows = [(f"{day}-{i}", day, day, "win") for day, n in blocks for i in range(n)]
    rows.extend([("draw", "2022-07-01", "2022-07-01", "draw"),
                 ("nc", "later", "2026-06-16", "no_contest")])
    return pd.DataFrame(rows, columns=["fight_id", "event", "event_date", "result_type"])


@pytest.fixture
def reports(release):
    _, original, _ = release
    meta, ev, _ = make_synthetic_release(
        train_n=8, val_n=14, test_n=2, n_fights=27, n_binary=25, commit=PIN,
        method_train_n=4, method_val_n=12, method_test_n=2, round_val_n=11, round_test_n=2,
    )
    meta["data_source"]["latest_fight_date"] = "2026-06-16"
    for key in ("validation", "selection_rule", "calibration_protocol"):
        ev[key] = original[key]
    return meta, ev


def _fake_pool(ev):
    ev["calibration_protocol"]["pooled"]["fight_ids_sha256"] = "a" * 64
    for entry in ev["validation"].values():
        entry["pooled_fight_ids_sha256"] = "a" * 64


def test_consistent_forgery_passes_json_gate_but_fails_dataset_check(release, fights):
    # Satisfy the real gate's dataset floor and full test counts for the same reports.
    meta, ev, _ = release
    meta["data_source"]["commit"] = PIN
    blocks = [("1998-01-01", 7377, "win"), ("2025-01-01", 1598, "win"), ("2022-01-15", 199, "draw")]
    extra = [(f"extra-{day}-{i}", day, day, result) for day, n, result in blocks for i in range(n)]
    rows = pd.concat([fights[fights.fight_id != "nc"], pd.DataFrame(extra, columns=fights.columns)])
    evidence = _reconstruct(rows)
    assert membership.compare_membership(meta, ev, evidence) == []
    _fake_pool(ev)
    assert check(meta, ev) == []
    failures = membership.compare_membership(meta, ev, evidence)
    assert any("pooled.fight_ids_sha256" in f and evidence.plan.pooled.digest in f for f in failures)
    for family in ev["validation"]:
        assert any(f"validation[{family}].pooled_fight_ids_sha256" in f for f in failures)


def _reconstruct(fights):
    return membership.reconstruct_membership(fights, source_commit=PIN)


def _write_reports(directory, reports):
    for name, obj in zip(("model_metadata.json", "evaluation.json"), reports, strict=True):
        (directory / name).write_text(json.dumps(obj))


@pytest.fixture
def inputs(tmp_path, reports, fights):
    models, processed, raw = (tmp_path / name for name in ("release", "processed", "raw"))
    for directory in (models, processed, raw):
        directory.mkdir()
    _write_reports(models, reports)
    for directory in (processed, raw):
        (directory / "SOURCE_COMMIT").write_text(PIN + "\n")
    fights.to_parquet(processed / "fights.parquet", index=False)
    return dict(models_dir=models, processed_dir=processed, raw_dir=raw, expected_commit=PIN)


def _parquet(inputs):
    return inputs["processed_dir"] / "fights.parquet"


def _reject(failures, *paths):
    for path in paths:
        assert any(path in f for f in failures), failures


def test_reconstruction_and_order_independence(fights, reports, inputs):
    before = copy.deepcopy(reports)
    original = fights.copy()
    evidence = _reconstruct(fights)
    assert membership.compare_membership(*reports, evidence) == []
    assert reports == before
    pd.testing.assert_frame_equal(fights, original)
    assert (evidence.dated_count, evidence.binary_count, evidence.eligible_count) == (27, 25, 24)
    assert (evidence.draws, evidence.no_contests) == (1, 1)
    assert evidence.plan.before_base.fight_ids == ("1999-01-01-0",)
    assert evidence.plan.non_binary.fight_ids == ("draw", "nc")
    assert evidence.validation.fight_count == 14
    assert evidence.plan.pooled.fight_count == 10
    shuffled = fights.sample(frac=1, random_state=4)
    shuffled.index = [0] * len(fights)
    shuffled.to_parquet(_parquet(inputs))
    assert _reconstruct(shuffled) == evidence
    assert membership.verify_forward_release(**inputs) == []
    del inputs["raw_dir"]
    assert membership.verify_forward_release(**inputs) == []


def test_only_four_projected_columns(fights, inputs, monkeypatch):
    fights.assign(winner_side="invalid", is_binary=False, label=-1, fighter_stats=0).to_parquet(_parquet(inputs))
    read = pq.ParquetFile.read
    calls = []

    def projected(self, **kwargs):
        calls.append(kwargs["columns"])
        return read(self, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", projected)
    assert membership.verify_forward_release(**inputs) == []
    assert calls == [["fight_id", "event", "event_date", "result_type"]]


def test_legacy_stays_legacy(inputs):
    meta, ev, _ = make_synthetic_release()
    assert check(meta, ev) == []
    _write_reports(inputs["models_dir"], (meta, ev))
    _reject(membership.verify_forward_release(**inputs), "no forward evidence")


@pytest.mark.parametrize("strip_all", [False, True])
def test_downgrade_fails_even_when_undetectable_by_json_alone(reports, inputs, strip_all):
    meta, ev = reports
    del ev["calibration_protocol"]
    if strip_all:
        del ev["selection_rule"]
        for entry in ev["validation"].values():
            for key in ("estimator_backend", "pooled_fight_ids_sha256", "calibration_fold_log_loss"):
                del entry[key]
        assert validate_calibration_protocol(meta, ev) == []
    else:
        assert validate_calibration_protocol(meta, ev)
    _write_reports(inputs["models_dir"], reports)
    _reject(membership.verify_forward_release(**inputs), "calibration_protocol")


@pytest.mark.parametrize("version", [None, [], "forward_pooled_v2", 1])
def test_version(reports, inputs, version):
    reports[1]["calibration_protocol"]["version"] = version
    _write_reports(inputs["models_dir"], reports)
    _reject(membership.verify_forward_release(**inputs), "calibration_protocol.version")


@pytest.mark.parametrize("key", ["scoring_start", "scoring_end_exclusive"])
def test_cannot_move_schedule(reports, fights, key):
    reports[1]["calibration_protocol"]["folds"][0][key] = "2022-08-01"
    _reject(membership.compare_membership(*reports, _reconstruct(fights)), f"folds[0].{key}")


@pytest.mark.parametrize("which", ["raw_dir", "processed_dir"])
@pytest.mark.parametrize("value", [None, "", "unknown", "a123456", OTHER, PIN + "\n" + PIN, " " + PIN])
def test_required_markers(inputs, which, value):
    marker = inputs[which] / "SOURCE_COMMIT"
    if value is None:
        marker.unlink()
    else:
        marker.write_text(value)
    _reject(membership.verify_forward_release(**inputs), str(marker))


@pytest.mark.parametrize("pin", [None, "", "unknown", "a" * 39, "g" * 40, "0" * 40, PIN.upper(), PIN + "\n", OTHER])
def test_independent_pin(inputs, pin):
    inputs["expected_commit"] = pin
    _reject(membership.verify_forward_release(**inputs), "SOURCE_COMMIT" if pin == OTHER else "expected_commit")


@pytest.mark.parametrize("pin", [None, "unknown", "b" * 7, OTHER, []])
def test_release_pin(inputs, reports, pin):
    source = reports[0]["data_source"]
    if pin is None:
        del source["commit"]
    else:
        source["commit"] = pin
    _write_reports(inputs["models_dir"], reports)
    _reject(membership.verify_forward_release(**inputs), "meta.data_source.commit")


def test_distinct_marker_paths(inputs):
    inputs["raw_dir"] = inputs["processed_dir"]
    _reject(membership.verify_forward_release(**inputs), "distinct SOURCE_COMMIT")


@pytest.mark.parametrize("directory", ["models_dir", "processed_dir", "raw_dir"])
def test_no_directory_fallback(inputs, directory):
    inputs[directory] = ""
    _reject(membership.verify_forward_release(**inputs), directory)


@pytest.mark.parametrize("bad", ["missing", "directory", "unreadable", "malformed"])
def test_parquet_errors(inputs, monkeypatch, bad):
    path = _parquet(inputs)
    if bad == "malformed":
        path.write_bytes(b"PAR1broken")
    elif bad == "unreadable":
        original = Path.open

        def open_file(self, *args, **kwargs):
            if self == path:
                raise PermissionError(f"cannot read {path}")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_file)
    else:
        path.unlink()
        if bad == "directory":
            path.mkdir()
    _reject(membership.verify_forward_release(**inputs), "fights.parquet")


@pytest.mark.parametrize("column", ["fight_id", "event", "event_date", "result_type"])
@pytest.mark.parametrize("duplicate", [True, False])
def test_parquet_schema(inputs, fights, column, duplicate):
    table = pa.Table.from_pandas(fights, preserve_index=False)
    table = table.append_column(column, table[column]) if duplicate else table.drop([column])
    pq.write_table(table, _parquet(inputs))
    _reject(membership.verify_forward_release(**inputs), f"exactly one {column} column")


@pytest.mark.parametrize(("field", "bad", "error"), [
    ("fight_id", "2022-07-01-1", "duplicate fight_id"),
    ("fight_id", None, "fight_id"), ("fight_id", " a", "fight_id"),
    ("fight_id", "a\nb", "fight_id"), ("event", "", "event"),
    ("event", "2022-01-15", "conflicting dates"),
    ("event_date", "2001-02-29", "event_date"),
    ("event_date", "2001-02-24", "conflicting dates"),
    ("event_date", None, "event_date"),
    ("result_type", "unknown", "result_type"), ("result_type", None, "result_type"),
    ("result_type", "WIN", "result_type"), ("result_type", "draw ", "result_type"),
])
def test_bad_row(inputs, fights, field, bad, error):
    fights.loc[0, field] = bad
    fights.to_parquet(_parquet(inputs))
    _reject(membership.verify_forward_release(**inputs), error)


def test_empty_protected_period(inputs, fights):
    fights.loc[fights.event_date >= "2024-01-01", "result_type"] = "draw"
    fights.to_parquet(_parquet(inputs))
    _reject(membership.verify_forward_release(**inputs), "periods.test")


@pytest.mark.parametrize(("row", "field"), [
    (0, "base"), (8, "folds[0].calibration"), (12, "folds[0].scoring"),
    (14, "folds[1].scoring"), (17, "folds[2].scoring"),
])
def test_changed_id_equal_counts(reports, inputs, fights, row, field):
    assert validate_calibration_protocol(*reports) == []
    fights.loc[row, "fight_id"] = "replacement"
    fights.to_parquet(_parquet(inputs))
    failures = membership.verify_forward_release(**inputs)
    _reject(failures, f"{field}.fight_ids_sha256")
    assert all("sha256" in failure for failure in failures)


def test_shared_day_and_observable_event_change(fights, reports):
    fights.loc[12, "event"] = "second event"
    evidence = _reconstruct(fights)
    _reject(membership.compare_membership(*reports, evidence), "folds[0].scoring.n_events",
            "folds[1].calibration.n_events", "pooled.n_events")
    protocol = reports[1]["calibration_protocol"]
    protocol["folds"][0]["scoring"]["n_events"] += 1
    for fold in protocol["folds"][1:]:
        fold["calibration"]["n_events"] += 1
    protocol["pooled"]["n_events"] += 1
    assert membership.compare_membership(*reports, evidence) == []


def test_unobservable_reassignment_and_test_ids_require_byte_pin(fights, inputs):
    path = _parquet(inputs)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert membership.verify_forward_release(**inputs, fights_sha256=digest) == []
    fights.loc[12:13, "event"] = "renamed event"
    fights.loc[22, "fight_id"] = "other test id"
    fights.to_parquet(path)
    assert membership.verify_forward_release(**inputs) == []
    _reject(membership.verify_forward_release(**inputs, fights_sha256=digest), digest)
    _reject(membership.verify_forward_release(**inputs, fights_sha256="abc"), "fights_sha256")


@pytest.mark.parametrize("day", ["2023-01-02", "2022-12-31"])
def test_scoring_date_move_within_or_across_scheduled_window(fights, reports, day):
    fights.loc[14, ["event", "event_date"]] = ["other", day]
    failures = membership.compare_membership(*reports, _reconstruct(fights))
    if day == "2022-12-31":
        _reject(failures, "folds[0].scoring.n_fights", "folds[1].calibration.fight_ids_sha256")
    else:
        _reject(failures, "folds[1].scoring.end", "folds[2].calibration.end")


@pytest.mark.parametrize("fault", ["eligibility", "missing", "extra"])
def test_source_population_change(fights, reports, fault):
    if fault == "eligibility":
        fights.loc[12, "result_type"] = "draw"
    elif fault == "missing":
        fights = fights.drop(index=12)
    else:
        fights.loc[len(fights)] = ["extra", "2022-07-01", "2022-07-01", "win"]
    failures = membership.compare_membership(*reports, _reconstruct(fights))
    _reject(failures, "folds[0].scoring.n_fights", "folds[1].calibration.n_fights",
            "pooled.n_fights", "periods.validation.n_fights", "meta.data_source.n_binary_outcome_fights",
            "meta.production_fit.n_fights")
    assert any("data_source.n_fights" in f for f in failures) == (fault != "eligibility")


def test_fabricate_all_eight_digests(reports, fights):
    protocol = reports[1]["calibration_protocol"]
    protocol["base"]["fight_ids_sha256"] = "0" * 64
    for i, fold in enumerate(protocol["folds"]):
        fold["calibration"]["fight_ids_sha256"] = str(2 * i + 1) * 64
        fold["scoring"]["fight_ids_sha256"] = str(2 * i + 2) * 64
    _fake_pool(reports[1])
    assert validate_calibration_protocol(*reports) == []
    failures = membership.compare_membership(*reports, _reconstruct(fights))
    assert len(failures) == 8 + 3
    assert all("sha256" in f and "expected" in f and "got" in f for f in failures)


def test_false_fold_weight_consistent_with_pool_and_validation(reports, fights):
    meta, ev = reports
    protocol = ev["calibration_protocol"]
    protocol["folds"][2]["scoring"]["n_fights"] += 1
    protocol["pooled"]["n_fights"] += 1
    for report in reports:
        report["periods"]["validation"]["n_fights"] += 1
    meta["production_fit"]["n_fights"] += 1
    # Only the logistic identity losses vary by fold in the controlled fixture.
    entry = ev["validation"]["logistic_regression"]
    weighted = (2 * .60 + 3 * .63 + 6 * .66) / 11
    entry["calibration_crossfit_log_loss"]["none"] = weighted
    entry["validation_log_loss_crossfit"] = weighted
    assert validate_calibration_protocol(meta, ev) == []
    _reject(membership.compare_membership(meta, ev, _reconstruct(fights)),
            "folds[2].scoring.n_fights", "pooled.n_fights", "meta.production_fit.n_fights",
            "meta.periods.validation.n_fights", "evaluation.periods.validation.n_fights")


@pytest.mark.parametrize(("key", "value"), [
    ("n_fights", 3), ("start", "2024-02-01"), ("end", "2026-06-16"),
])
def test_consistent_protected_fabrication(reports, fights, key, value):
    for report in reports:
        report["periods"]["test"][key] = value
    assert validate_calibration_protocol(*reports) == []
    _reject(membership.compare_membership(*reports, _reconstruct(fights)),
            f"meta.periods.test.{key}", f"evaluation.periods.test.{key}")


@pytest.mark.parametrize(("section", "field", "value"), [
    ("data_source", "latest_fight_date", "2026-06-15"),
    ("data_source", "n_binary_outcome_fights", 24),
    ("data_source", "n_fights", 25),
    ("production_fit", "n_fights", 25), ("production_fit", "refit_on_all_data", 1),
    ("production_fit", "end", "2026-06-16"), ("production_fit", "start", "1999-01-01"),
    ("test_metrics", "n", 2.0), ("", "n_training_examples", 16),
    ("", "n_training_rows_mirrored", 8),
])
def test_dataset_and_fit_fields(reports, fights, section, field, value):
    meta, ev = reports
    (meta[section] if section else meta)[field] = value
    assert validate_calibration_protocol(meta, ev) == []
    _reject(membership.compare_membership(meta, ev, _reconstruct(fights)), f".{field}")


def test_non_refit_counts_train_only_through_validation(reports, fights):
    fit = reports[0]["production_fit"]
    fit.update(refit_on_all_data=False, n_fights=8, end="2023-12-16")
    evidence = _reconstruct(fights)
    assert membership.compare_membership(*reports, evidence) == []
    fit.update(n_fights=22, end="2021-12-18")
    _reject(membership.compare_membership(*reports, evidence), "production_fit.n_fights", "production_fit.end")


def test_test_counts_and_diagnostic_totals(reports, fights):
    ev = reports[1]
    diag = {"probability_histogram": {"counts": [1, 0, 1]},
            "confusion_matrix": {"matrix": [[0, 1], [0, 1]]}}
    ev["test_diagnostics"] = {"logistic_regression": diag}
    evidence = _reconstruct(fights)
    assert membership.compare_membership(*reports, evidence) == []
    ev["test_results"][0]["n"] = 1
    ev["test_results"][-1]["n"] = 3
    diag["probability_histogram"]["counts"][1] = 1
    diag["confusion_matrix"]["matrix"][0][1] = False
    _reject(membership.compare_membership(*reports, evidence), "test_results[0].n", "test_results[5].n",
            "probability_histogram.counts", "confusion_matrix.matrix")


@pytest.mark.parametrize(("name", "bad"), [
    ("evaluation.json", None), ("evaluation.json", b"{"), ("model_metadata.json", b"[]"),
    ("model_metadata.json", b"\xff"), ("model_metadata.json", b'{"commit":1,"commit":2}'),
    ("evaluation.json", b'{"calibration_protocol":NaN}'),
])
def test_report_read_errors(inputs, name, bad):
    path = inputs["models_dir"] / name
    if bad is None:
        path.unlink()
    else:
        path.write_bytes(bad)
    _reject(membership.verify_forward_release(**inputs), name)


@pytest.mark.parametrize(("name", "field"), [
    (0, "data_source"), (0, "production_fit"), (0, "test_metrics"), (1, "test_results"),
    (1, "periods"), (1, "calibration_protocol"), (1, "test_diagnostics"),
])
def test_malformed_sections(inputs, reports, name, field):
    reports[name][field] = None
    _write_reports(inputs["models_dir"], reports)
    _reject(membership.verify_forward_release(**inputs), field)


def _arguments(inputs):
    return [item for key, value in inputs.items() for item in ("--" + key.replace("_", "-"), str(value))]


def test_cli_read_only_without_training_network_or_models(inputs, tmp_path):
    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    # In a fresh process even importing the selector/trainer or joblib is a failure.
    guard = """
import runpy, sys
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError(event)
    if event == 'import' and args[0] in (
        'src.train', 'src.calibration_selection', 'src.build_dataset', 'src.fetch_data',
        'src.modeling', 'joblib', 'sklearn',
    ):
        raise AssertionError(args[0])
sys.addaudithook(audit)
runpy.run_module('src.calibration_membership', run_name='__main__')
"""
    passed = subprocess.run([sys.executable, "-c", guard, *_arguments(inputs)], capture_output=True, text=True)
    assert passed.returncode == 0, passed.stderr
    assert "forward_pooled_v1 membership verified" in passed.stdout
    inputs["expected_commit"] = OTHER
    failed = subprocess.run([sys.executable, "-m", "src.calibration_membership", *_arguments(inputs)],
                            capture_output=True, text=True)
    assert failed.returncode == 1
    assert "SOURCE_COMMIT" in failed.stdout and PIN in failed.stdout and OTHER in failed.stdout
    assert "verified" not in failed.stdout
    assert snapshot() == before


def test_cli_rejects_ambiguous_configuration(inputs):
    with pytest.raises(SystemExit) as exc:
        membership.main(["--expected-commit", OTHER, *_arguments(inputs)])
    assert exc.value.code == 2
