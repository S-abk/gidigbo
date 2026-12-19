"""Exercise release policy with real gates, synthetic reports and independent parquet."""
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src import calibration_membership, evaluate, quality_gate, release_verification as policy
from src.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from src.fetch_data import checked_commit
from test_calibration_membership import OTHER, PIN, _fake_pool, fights
from test_calibration_protocol import RF, release, trainer_evidence
from test_model_quality import _write_release_dir


@pytest.fixture
def candidate(tmp_path, fights, release):
    meta, ev, _ = release
    meta["data_source"]["commit"] = PIN
    # Meet the real gate's history floor without changing the controlled selection folds.
    blocks = [("1998-01-01", 7377, "win"), ("2025-01-01", 1598, "win"), ("2022-01-15", 199, "draw")]
    extra = [(f"extra-{day}-{i}", day, day, result) for day, n, result in blocks for i in range(n)]
    rows = pd.concat([fights[fights.fight_id != "nc"], pd.DataFrame(extra, columns=fights.columns)])
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    for directory in raw, processed:
        directory.mkdir()
        (directory / "SOURCE_COMMIT").write_text(PIN + "\n")
    rows.to_parquet(processed / "fights.parquet", index=False)

    ev["test_diagnostics"] = {}
    y = np.array([0] * 500 + [1] * 300 + [0] * 300 + [1] * 500)
    p = np.repeat((np.arange(20) + .5) / 20, 80)
    for row in ev["test_results"]:
        if row["model"] in ev["validation"]:
            row["accuracy"] = .625
            diag = evaluate.diagnostics(y, p.astype("float32") if row["model"] == RF else p)
            diag["mean_abs_reversal_gap_before_symmetrisation"] = .01
            ev["test_diagnostics"][row["model"]] = diag
    meta["test_metrics"]["accuracy"] = .625
    return dict(models_dir=_write_release_dir(tmp_path, release=release), raw_dir=raw,
                processed_dir=processed, expected_commit=PIN)


@pytest.mark.parametrize("omit", ["forest", "diagnostics"])
def test_protected_omission(candidate, release, omit):
    ev = release[1]
    if omit == "forest":
        ev["test_results"] = [r for r in ev["test_results"] if r["model"] != RF]
        del ev["test_diagnostics"][RF]
    else:
        del ev["test_diagnostics"]
    (candidate["models_dir"] / "evaluation.json").write_text(json.dumps(ev))
    assert quality_gate.check_release(candidate["models_dir"]) == []
    assert calibration_membership.verify_forward_release(**candidate) == []
    with pytest.raises(ValueError, match="test_results|test_diagnostics"):
        policy.verify(**candidate)


def _integration_raw(raw, expected, tmp_path):
    """Adapt a user-managed clone for this test only. Downloads use their own marker."""
    git_dir = raw / ".git"
    if not git_dir.exists() and not git_dir.is_symlink():
        return raw
    # Explicit Git directory prevents discovery of an enclosing repository.
    try:
        head = subprocess.check_output(
            ["git", "--git-dir", str(git_dir), "rev-parse", "--verify", "HEAD^{commit}"], text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError("missing raw checkout HEAD") from exc
    head = checked_commit(head.removesuffix("\n"))
    if head != checked_commit(expected):
        raise ValueError("raw checkout HEAD disagrees with the model pin")
    marker = raw / "SOURCE_COMMIT"
    if marker.exists() or marker.is_symlink():
        return raw  # Also require agreement with any existing marker.
    proxy = tmp_path / "checkout-marker"
    proxy.mkdir()
    (proxy / "SOURCE_COMMIT").write_text(head + "\n")
    return proxy


def test_shipped_release_and_strict_candidate(tmp_path):
    # This suite also runs after training, when the committed files have been moved away.
    meta, ev = quality_gate.load(MODELS_DIR)
    pin = meta["data_source"]["commit"]
    inputs = dict(models_dir=MODELS_DIR, raw_dir=_integration_raw(RAW_DIR, pin, tmp_path),
                  processed_dir=PROCESSED_DIR, expected_commit=pin)
    if "calibration_protocol" in ev:
        policy.verify(**inputs)
        return
    policy.verify(**inputs, shipped=True)
    with pytest.raises(ValueError, match="no forward evidence"):
        policy.verify(**inputs)
    models = shutil.copytree(MODELS_DIR, tmp_path / "models")
    inputs["models_dir"] = models
    for name in ("evaluation.json", "model_metadata.json", "model.joblib"):
        path = models / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="no forward evidence"):
            policy.verify(**inputs, shipped=True)
        path.write_bytes(original)


@pytest.mark.parametrize("marker", [PIN, None, OTHER, "malformed"])
@pytest.mark.parametrize("checkout", [False, True])
def test_integration_raw_layout(candidate, tmp_path, monkeypatch, marker, checkout):
    raw = candidate["raw_dir"]
    path = raw / "SOURCE_COMMIT"
    if marker is None:
        path.unlink()
    else:
        path.write_text(marker + "\n")

    def git_head(command, *, text):
        assert checkout and text
        assert command == ["git", "--git-dir", str(raw / ".git"), "rev-parse", "--verify", "HEAD^{commit}"]
        return PIN + "\n"

    if checkout:
        (raw / ".git").mkdir()
    monkeypatch.setattr(subprocess, "check_output", git_head)
    candidate["raw_dir"] = _integration_raw(raw, PIN, tmp_path)
    if marker == PIN or (checkout and marker is None):
        policy.verify(**candidate)
    else:
        with pytest.raises(ValueError, match="SOURCE_COMMIT"):
            policy.verify(**candidate)
    assert (path.read_text() if path.exists() else None) == (None if marker is None else marker + "\n")


@pytest.mark.parametrize("head", [OTHER, None, "", "0" * 40, "malformed", PIN + " "])
def test_checkout_identity_required_even_with_matching_marker(tmp_path, monkeypatch, head):
    (tmp_path / ".git").mkdir()
    (tmp_path / "SOURCE_COMMIT").write_text(PIN)

    def git_head(command, **kwargs):
        if head is None:
            raise subprocess.CalledProcessError(128, command)
        return head + "\n"

    monkeypatch.setattr(subprocess, "check_output", git_head)
    with pytest.raises(ValueError, match="checkout HEAD|Git commit"):
        _integration_raw(tmp_path, PIN, tmp_path)


@pytest.mark.parametrize("shift,reported,valid", [
    (0, .0100, False), (0, .5000, True),
    (0, .5001, True), (0, .500101, False), (0, .499899, False),
    (50, .5625, True), (50, .4375, False), (-50, .4375, True),
    (1, .5012, True), (1, .5014, False),  # 802 / 1600 = 0.50125
])
def test_constant_baseline_accuracy(candidate, release, shift, reported, valid):
    ev = release[1]
    # Preserve all prediction counts and family accuracies while varying the true class split.
    for entry in ev["test_diagnostics"].values():
        entry["confusion_matrix"]["matrix"] = [[500 - shift, 300 - shift], [300 + shift, 500 + shift]]
    baseline = next(row for row in ev["test_results"] if row["model"] == "baseline_always_50")
    baseline["accuracy"] = reported
    (candidate["models_dir"] / "evaluation.json").write_text(json.dumps(ev))
    assert quality_gate.check_release(candidate["models_dir"]) == []
    assert calibration_membership.verify_forward_release(**candidate) == []
    if valid:
        policy.verify(**candidate)
    else:
        with pytest.raises(ValueError, match="baseline_always_50.*Fighter A"):
            policy.verify(**candidate)


@pytest.mark.parametrize("shipped", [False, True])
def test_forward_and_fabricated_membership(candidate, release, shipped):
    policy.verify(**candidate, shipped=shipped)
    _fake_pool(release[1])
    (candidate["models_dir"] / "evaluation.json").write_text(json.dumps(release[1]))
    assert quality_gate.check_release(candidate["models_dir"]) == []
    with pytest.raises(ValueError, match="pooled.fight_ids_sha256"):
        policy.verify(**candidate, shipped=shipped)


@pytest.mark.parametrize("fault", ["stripped", "unsupported", "substitute"])
def test_no_protocol_downgrade(candidate, release, fault):
    ev = release[1]
    if fault == "stripped":
        del ev["calibration_protocol"], ev["selection_rule"]
        for entry in ev["validation"].values():
            for field in ("calibration_fold_log_loss", "pooled_fight_ids_sha256", "estimator_backend"):
                del entry[field]
    elif fault == "unsupported":
        ev["calibration_protocol"]["version"] = "other"
    else:
        _write_release_dir(candidate["models_dir"].parent)
    if fault != "substitute":
        (candidate["models_dir"] / "evaluation.json").write_text(json.dumps(ev))
    for shipped in (False, True):
        with pytest.raises(ValueError, match="calibration_protocol"):
            policy.verify(**candidate, shipped=shipped)


@pytest.mark.parametrize("change", ["metadata", "raw_dir", "processed_dir", "expected_commit", "all_claims"])
def test_independent_pin(candidate, release, change):
    if change == "expected_commit":
        candidate[change] = OTHER
    if change in ("metadata", "all_claims"):
        release[0]["data_source"]["commit"] = OTHER
        (candidate["models_dir"] / "model_metadata.json").write_text(json.dumps(release[0]))
    for directory in ("raw_dir", "processed_dir"):
        if change in (directory, "all_claims"):
            (candidate[directory] / "SOURCE_COMMIT").write_text(OTHER)
    with pytest.raises(ValueError, match="SOURCE_COMMIT|data_source.commit"):
        policy.verify(**candidate)


@pytest.mark.parametrize("fault", [
    "duplicate", "replacement", "missing_result", "missing_diagnostic", "extra_diagnostic", "sample",
    "matrix_shape", "ragged", "labels", "negative", "boolean", "matrix_total", "hist_total", "bins", "edges",
    "hist_boolean", "hist_shape", "accuracy", "actual", "predicted", "duplicate_key",
    "identity", "curve", "gap",
])
def test_protected_contradictions(candidate, release, fault):
    ev = release[1]
    rows, diagnostics = ev["test_results"], ev["test_diagnostics"]
    row = next(r for r in rows if r["model"] == RF)
    cm = diagnostics[RF]["confusion_matrix"]
    hist = diagnostics[RF]["probability_histogram"]
    match fault:
        case "duplicate":
            rows.append(row)
        case "replacement":
            row["model"] = "other"
        case "missing_result":
            rows.remove(row)
        case "missing_diagnostic":
            del diagnostics[RF]
        case "extra_diagnostic":
            diagnostics["other"] = diagnostics[RF]
        case "sample":
            row["n"] = 1599
        case "matrix_shape":
            cm["matrix"] = [[500, 300, 300, 500]]
        case "ragged":
            cm["matrix"] = [[500], [300, 300, 500]]
        case "labels":
            cm["labels"].reverse()
        case "negative":
            cm["matrix"][0] = [-1, 801]
        case "boolean":
            cm["matrix"][0] = [True, 799]
        case "matrix_total":
            cm["matrix"][0][0] += 1
        case "hist_total":
            hist["counts"][0] += 1
        case "bins":
            hist["counts"] = [800, 800]
        case "edges":
            hist["bin_edges"][10] = False
        case "hist_boolean":
            hist["counts"][:2] = [False, 160]
        case "hist_shape":
            hist["counts"] = [[1600]]
        case "accuracy":
            row["accuracy"] = .7
        case "actual":
            cm["matrix"] = [[501, 301], [299, 499]]
        case "predicted":
            hist["counts"][9:11] = [81, 79]
        case "identity":
            diagnostics[RF]["model"] = "xgboost"
        case "curve":
            diagnostics[RF]["calibration"]["mean_predicted"].pop()
        case "gap":
            del diagnostics[RF]["mean_abs_reversal_gap_before_symmetrisation"]
    report = json.dumps(ev)
    if fault == "duplicate_key":
        report = report.replace('"test_diagnostics": {', '"test_diagnostics": {"random_forest": {}, ')
    (candidate["models_dir"] / "evaluation.json").write_text(report)
    with pytest.raises(ValueError, match="test_results|test_diagnostics|duplicate JSON"):
        policy.verify(**candidate)


def test_previous_release_is_compared(candidate, tmp_path):
    previous = _write_release_dir(tmp_path, "previous")
    policy.verify(**candidate, previous_dir=previous)
    path = previous / "model_metadata.json"
    meta = json.loads(path.read_text())
    meta["data_source"]["n_fights"] += 1
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="dataset shrank"):
        policy.verify(**candidate, previous_dir=previous)


@pytest.mark.parametrize("fault", ["missing", "empty", "symlink", "extra", "scratch", "changed", "filter", "dirty", None])
def test_stage_only_verified_bytes(tmp_path, monkeypatch, fault):
    models = _write_release_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    for family in ("logistic_regression", "random_forest", "xgboost"):
        (models / f"candidate_{family}.joblib").write_bytes(b"not for release")
    digest = policy.digest(policy.inventory(models))
    path = models / "model.joblib"
    calls = []

    def run(command, *, check):
        assert check
        calls.append(command)
        if fault == "dirty":
            raise policy.subprocess.CalledProcessError(1, command)

    def staged(command):
        assert command[:3] == ["git", "cat-file", "blob"]
        return b"filtered" if fault == "filter" else (tmp_path / command[-1].removeprefix(":")).read_bytes()

    monkeypatch.setattr(policy.subprocess, "run", run)
    monkeypatch.setattr(policy.subprocess, "check_output", staged)
    match fault:
        case "missing":
            path.unlink()
        case "empty":
            path.write_bytes(b"")
        case "symlink":
            path.unlink()
            path.symlink_to("method_model.joblib")
        case "extra":
            (models / "surprise").mkdir()
        case "scratch":
            (models / "candidate_other.joblib").write_bytes(b"extra")
        case "changed":
            path.write_bytes(b"replaced")
    if fault:
        with pytest.raises((ValueError, policy.subprocess.CalledProcessError)):
            policy.stage(digest)
        if fault != "filter":
            assert all(cmd[1] != "add" for cmd in calls)
    else:
        policy.stage(digest)
        assert calls == [["git", "diff", "--cached", "--quiet"],
                         ["git", "add", "--", *sorted(f"models/{f}" for f in quality_gate.REQUIRED_RELEASE_ARTIFACTS)]]


def test_candidate_cli_binds_generation_to_verification(candidate, monkeypatch, capsys):
    for name in ("models_dir", "raw_dir", "processed_dir"):
        monkeypatch.setattr(policy, name.upper(), candidate[name])
    policy.main(["inventory"])
    original = capsys.readouterr().out.strip()
    args = ["candidate", "--expected-commit", PIN, "--digest", original]
    policy.main(args)
    (candidate["models_dir"] / "model.joblib").write_bytes(b"changed during tests")
    with pytest.raises(SystemExit) as exc:
        policy.main(args)
    assert exc.value.code == 1
    assert "changed since training" in capsys.readouterr().err


def test_change_during_verification(candidate, monkeypatch):
    check_release = quality_gate.check_release

    def change_after_gate(*args):
        failures = check_release(*args)
        (candidate["models_dir"] / "model.joblib").write_bytes(b"replaced during checks")
        return failures

    monkeypatch.setattr(quality_gate, "check_release", change_after_gate)
    with pytest.raises(ValueError, match="changed during verification"):
        policy.verify(**candidate)
