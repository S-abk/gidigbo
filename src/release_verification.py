"""CI release policy on top of the JSON gate and strict dataset membership checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from src import quality_gate
from src.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR
from src.fetch_data import checked_commit

# Only the unmodified shipped release can take the non-forward path.
_LEGACY = {
    "evaluation.json": "decba983eaedc73804878f1223c249eae4932f84ac4507ee32d4b5b5d7bbad36",
    "model_metadata.json": "d56f5f9a489ec5109a0f3e3cb2b8d09408d402953fe411c6959f79d6203714b3",
    "evaluated_method_model.joblib": "5c558d163abf8bcdf9c11337b69f489aea1898d0dae1ad499351e9a8ffebd6ba",
    "evaluated_model.joblib": "618f38913e81a275fce50aabdc43d4bf1b94798c4d61283c170f2bd7d63708c1",
    "method_model.joblib": "24f69a371da9b03c0724c521cc94f7a9e145380e2bb184dd10fa90c4e2248435",
    "model.joblib": "41d662451c8bd0af1b0dbd8bcb38404064ae6557c721bc30c664f3a47ec975b6",
    "round_split.json": "746925477efd4949bcb91e025dea58bbbd8f7931d2ea593d12f05584b6570255",
}
_FAMILIES = {"logistic_regression", "random_forest", "xgboost"}
_BASELINES = {"baseline_always_50", *quality_gate.REQUIRED_WINNER_BASELINES}
_RELEASE = set(quality_gate.REQUIRED_RELEASE_ARTIFACTS)
_SCRATCH = {f"candidate_{family}.joblib" for family in _FAMILIES}


def inventory(models_dir: Path, *, shipped: bool = False) -> dict[str, str]:
    if models_dir.is_symlink() or not models_dir.is_dir():
        raise ValueError(f"invalid models directory: {models_dir}")
    names = {p.name for p in models_dir.iterdir()}
    unexpected = names - _RELEASE - (set() if shipped else _SCRATCH)
    if unexpected or _RELEASE - names:
        raise ValueError(f"missing artifacts: {sorted(_RELEASE - names)}, unexpected: {sorted(unexpected)}")
    hashes = {}
    for name in sorted(names):
        path = models_dir / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"{path}: expected a regular nonempty file")
        if name in _RELEASE:
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _unit(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _protected_results(ev: dict) -> None:
    # Called only after the gate rejects duplicate rows and membership verifies
    # every n, count type and total against the reconstructed protected population.
    n = ev["periods"]["test"]["n_fights"]
    rows = {row["model"]: row for row in ev["test_results"]}
    if rows.keys() != _FAMILIES | _BASELINES:
        raise ValueError("test_results: expected the three training families and three baselines")
    diagnostics = ev.get("test_diagnostics")
    if not isinstance(diagnostics, dict) or diagnostics.keys() != _FAMILIES:
        raise ValueError("test_diagnostics: expected exactly the three training families")

    actual_b = None
    for family, entry in diagnostics.items():
        prefix = f"test_diagnostics[{family}]"
        for obj in (rows[family], entry):
            if obj.get("family", family) != family or obj.get("model", family) != family:
                raise ValueError(f"{prefix}: contradictory model identity")
        curve = entry.get("calibration")
        if not isinstance(curve, dict):
            raise ValueError(f"{prefix}.calibration: expected an object")
        means, rates = curve.get("mean_predicted"), curve.get("fraction_positive")
        if (not isinstance(means, list) or not isinstance(rates, list) or len(means) != len(rates)
                or not 1 <= len(means) <= min(n, 10) or not all(map(_unit, means + rates))
                or not _unit(entry.get("mean_abs_reversal_gap_before_symmetrisation"))):
            raise ValueError(f"{prefix}: invalid calibration curve or reversal gap")
        histogram = entry["probability_histogram"]
        counts, edges = histogram["counts"], histogram.get("bin_edges")
        # np.histogram returns edges in the input probability dtype (including float32).
        if (len(counts) != 20 or not isinstance(edges, list) or len(edges) != 21
                or any(not _unit(x) or abs(x - i / 20) > 1e-7 for i, x in enumerate(edges))):
            raise ValueError(f"{prefix}.probability_histogram: expected 20 equal bins over [0, 1]")
        confusion = entry["confusion_matrix"]
        matrix = confusion["matrix"]
        if (confusion.get("labels") != ["B wins", "A wins"] or len(matrix) != 2
                or any(len(row) != 2 for row in matrix)):
            raise ValueError(f"{prefix}.confusion_matrix: expected a labelled 2x2 matrix")
        (bb, ba), (ab, aa) = matrix
        if actual_b is None:
            actual_b = bb + ba
        if (bb + ba != actual_b or bb + ab != sum(counts[:10])
                or abs((bb + aa) / n - rows[family]["accuracy"]) > quality_gate.METRIC_ROUNDING_TOLERANCE):
            raise ValueError(f"{prefix}.confusion_matrix: inconsistent outcomes, predictions or accuracy")

    # The evaluator resolves p == 0.5 in favour of A on every fight.
    share_a = (n - actual_b) / n
    if abs(rows["baseline_always_50"]["accuracy"] - share_a) > quality_gate.METRIC_ROUNDING_TOLERANCE:
        raise ValueError(f"test_results[baseline_always_50].accuracy: expected Fighter A win share {share_a}")


def verify(models_dir: Path, *, raw_dir: Path, processed_dir: Path, expected_commit: str,
           shipped: bool = False, previous_dir: Path | None = None) -> str:
    """Return the verified release digest, raising on any failed gate."""
    # Keep staging in the publication job independent of the training dependencies.
    from src import calibration_membership

    checked_commit(expected_commit)
    before = inventory(models_dir, shipped=shipped)
    failures = quality_gate.check_release(models_dir, previous_dir)
    if failures:
        raise ValueError("\n".join(failures))
    if shipped and before == _LEGACY:
        if json.loads((models_dir / "model_metadata.json").read_text())["data_source"]["commit"] != expected_commit:
            raise ValueError("legacy model pin mismatch")
        calibration_membership.load_membership(processed_dir, expected_commit=expected_commit, raw_dir=raw_dir)
    else:
        failures = calibration_membership.verify_forward_release(
            models_dir, processed_dir=processed_dir, raw_dir=raw_dir, expected_commit=expected_commit,
        )
        if failures:
            raise ValueError("\n".join(failures))
        _protected_results(json.loads((models_dir / "evaluation.json").read_text()))
    if inventory(models_dir, shipped=shipped) != before:
        raise ValueError("release artifacts changed during verification")
    return digest(before)


def stage(expected_digest: str, *, from_dir: Path | None = None) -> None:
    """Stage only the verified bytes, including a check after Git clean filters."""
    models = Path("models")
    hashes = inventory(from_dir or models, shipped=from_dir is not None)
    if digest(hashes) != expected_digest:
        raise ValueError("release artifacts changed since verification")
    subprocess.run(["git", "diff", "--cached", "--quiet"], check=True)
    if from_dir is not None:
        inventory(models, shipped=True)  # Require regular checkout files before copying.
        for name in hashes:
            shutil.copyfile(from_dir / name, models / name)
    subprocess.run(["git", "add", "--", *(f"models/{name}" for name in hashes)], check=True)
    for name, expected in hashes.items():
        blob = subprocess.check_output(["git", "cat-file", "blob", f":models/{name}"])
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"staged bytes differ for {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("inventory")
    staging = actions.add_parser("stage")
    staging.add_argument("--digest", required=True)
    staging.add_argument("--from-dir", type=Path, help="require exactly the seven transferred release files")
    for action in ("shipped", "candidate"):
        command = actions.add_parser(action)
        command.add_argument("--expected-commit", required=True, type=checked_commit)
        if action == "candidate":
            command.add_argument("--previous-dir", type=Path)
            command.add_argument("--digest", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "inventory":
            print(digest(inventory(MODELS_DIR)))
        elif args.action == "stage":
            stage(args.digest, from_dir=args.from_dir)
        else:
            verified = verify(MODELS_DIR, raw_dir=RAW_DIR, processed_dir=PROCESSED_DIR,
                              expected_commit=args.expected_commit, shipped=args.action == "shipped",
                              previous_dir=getattr(args, "previous_dir", None))
            if args.action == "candidate" and verified != args.digest:
                raise ValueError("release artifacts changed since training")
            print(f"[release_verification] {args.action} passed quality and release checks")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[release_verification] FAIL: {exc}\n")


if __name__ == "__main__":
    main()
