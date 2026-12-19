"""Strict forward calibration membership checks against independently pinned local data.

Use verify_forward_release for a candidate directory. Reconstruction never consumes
report fields. The JSON quality gate remains a separate release requirement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.calibration_protocol import validate_calibration_protocol
from src.chronological_benchmark import BenchmarkConfig, BenchmarkPlan, Population, plan_benchmark

_KEYS = ["fight_id", "event", "event_date"]
_COLUMNS = [*_KEYS, "result_type"]
_RESULTS = ("win", "draw", "no_contest")


@dataclass(frozen=True, slots=True)
class Membership:
    """Source evidence including history excluded from winner evaluation."""

    source_commit: str
    plan: BenchmarkPlan
    draws: int
    no_contests: int

    @property
    def validation(self) -> Population:
        return Population(self.plan.folds[0].calibration.fights + self.plan.pooled.fights)

    @property
    def eligible_count(self) -> int:
        return self.plan.base.fight_count + self.validation.fight_count + self.plan.protected.fight_count

    @property
    def binary_count(self) -> int:
        return self.eligible_count + self.plan.before_base.fight_count

    @property
    def dated_count(self) -> int:
        return self.binary_count + self.plan.non_binary.fight_count


def _check_pin(pin: str) -> None:
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{40}", pin) or pin == "0" * 40:
        raise ValueError(f"expected_commit: expected a full lowercase Git commit, got {pin!r}")


def _check_columns(names: list) -> None:
    for column in _COLUMNS:
        count = names.count(column)
        if count != 1:
            raise ValueError(f"expected exactly one {column} column, got {count}")


def reconstruct_membership(fights: pd.DataFrame, *, source_commit: str) -> Membership:
    """Plan the fixed v1 schedule from caller-authenticated processed rows or raise ValueError."""
    _check_pin(source_commit)
    if not isinstance(fights, pd.DataFrame):
        raise ValueError("fights: expected a DataFrame")
    _check_columns(list(fights.columns))
    results = fights["result_type"]
    for fight_id, result in zip(fights["fight_id"], results):
        if not isinstance(result, str) or result not in _RESULTS:
            raise ValueError(f"result_type for {fight_id!r}: expected one of {_RESULTS}, got {result!r}")
    plan = plan_benchmark(fights[_KEYS].assign(is_binary=results.eq("win")), BenchmarkConfig())
    if not plan.protected.fights:
        raise ValueError("periods.test: expected nonempty protected population, got 0 fights")
    return Membership(source_commit, plan, int(results.eq("draw").sum()), int(results.eq("no_contest").sum()))


def _file(directory: Path, name: str) -> Path:
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: expected a regular file, missing or invalid path")
    return path


def _directory(value: Path | str, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or not Path(value).is_dir():
        raise ValueError(f"{field}: expected an existing local directory, got {value!r}")
    return Path(value)


def _marker(directory: Path, expected: str) -> Path:
    path = _file(directory, "SOURCE_COMMIT")
    try:
        observed = path.read_text(encoding="utf-8").removesuffix("\n")
    except UnicodeError as exc:
        raise ValueError(f"{path}: expected a UTF-8 commit marker: {exc}") from exc
    if observed != expected:
        raise ValueError(f"{path}: expected {expected!r}, got {observed!r}")
    return path


def load_membership(processed_dir: Path | str, *, expected_commit: str,
                    raw_dir: Path | str | None = None, fights_sha256: str | None = None) -> Membership:
    """Check markers and optional independent file hash, then project only fight metadata.

    Raises ValueError or OSError for invalid inputs. No discovery, downloads or rebuilds.
    """
    _check_pin(expected_commit)
    processed = _directory(processed_dir, "processed_dir")
    marker = _marker(processed, expected_commit)
    if raw_dir is not None:
        raw = _marker(_directory(raw_dir, "raw_dir"), expected_commit)
        if raw.samefile(marker):
            raise ValueError("raw_dir and processed_dir must supply distinct SOURCE_COMMIT files")

    path = _file(processed, "fights.parquet")
    with path.open("rb") as stream:
        if fights_sha256 is not None:
            if not isinstance(fights_sha256, str) or not re.fullmatch("[0-9a-f]{64}", fights_sha256):
                raise ValueError(f"fights_sha256: expected lowercase SHA-256, got {fights_sha256!r}")
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
            if observed != fights_sha256:
                raise ValueError(f"{path}: expected SHA-256 {fights_sha256}, got {observed}")
            stream.seek(0)
        try:
            # One open local file. Ignore stored pandas index metadata, which can
            # otherwise add columns or reinterpret the projected fields.
            parquet = pq.ParquetFile(stream)
            _check_columns(parquet.schema_arrow.names)
            table = parquet.read(columns=_COLUMNS, use_threads=False)
            table.validate(full=True)
            fights = table.to_pandas(ignore_metadata=True, use_threads=False)
        except Exception as exc:
            # Arrow codecs and type converters can raise backend-specific errors.
            raise ValueError(f"{path}: invalid parquet metadata or data: {exc}") from exc
    return reconstruct_membership(fights, source_commit=expected_commit)


def _period(population: Population) -> dict:
    return dict(start=str(population.min_date), end=str(population.max_date),
                n_fights=population.fight_count)


def _population(population: Population) -> dict:
    return dict(**_period(population), n_events=population.event_count,
                fight_ids_sha256=population.digest)


def _diagnostic_counts(diagnostics: object, expected: int) -> list[str]:
    """Only totals are observable from membership, never individual bin assignments."""
    if not isinstance(diagnostics, dict):
        return ["evaluation.test_diagnostics: expected an object"]
    failures = []
    for family, entry in diagnostics.items():
        prefix = f"evaluation.test_diagnostics[{family}]"
        if not isinstance(entry, dict):
            failures.append(f"{prefix}: expected an object")
            continue
        for section, field in (("probability_histogram", "counts"), ("confusion_matrix", "matrix")):
            obj = entry.get(section)
            values = obj.get(field) if isinstance(obj, dict) else None
            path = f"{prefix}.{section}.{field}"
            if field == "matrix" and isinstance(values, list) and all(isinstance(row, list) for row in values):
                values = [n for row in values for n in row]
            elif field == "matrix":
                values = None
            if not isinstance(values, list) or any(type(n) is not int or n < 0 for n in values):
                failures.append(f"{path}: expected nonnegative integer counts")
            elif sum(values) != expected:
                failures.append(f"{path}: expected total {expected}, got {sum(values)}")
    return failures


def compare_membership(meta: dict, evaluation: dict, evidence: Membership) -> list[str]:
    """Pure strict-forward check against trusted reconstructed evidence. Empty means agreement."""
    if not isinstance(meta, dict) or not isinstance(evaluation, dict):
        return ["model_metadata.json and evaluation.json: expected JSON objects"]
    failures = validate_calibration_protocol(meta, evaluation)
    if failures:
        return failures
    if "calibration_protocol" not in evaluation:
        return ["evaluation.calibration_protocol: expected forward_pooled_v1, got no forward evidence"]

    plan = evidence.plan
    config = BenchmarkConfig()
    if plan.config != config:
        return ["membership: expected the default forward_pooled_v1 benchmark schedule"]

    def expect(obj: object, path: str, **fields) -> None:
        if not isinstance(obj, dict):
            failures.append(f"{path}: expected an object, got {type(obj).__name__}")
            return
        for key, expected in fields.items():
            actual = obj.get(key)
            if type(actual) is not type(expected) or actual != expected:
                observed = repr(actual) if key in obj else "<missing>"
                failures.append(f"{path}.{key}: expected {expected!r}, got {observed}")

    protocol = evaluation["calibration_protocol"]
    prefix = "evaluation.calibration_protocol"
    expect(protocol, prefix, base_start=str(config.base_start), calibration_start=str(config.calibration_start),
           min_calibration_fights=config.min_calibration_fights)
    expect(protocol["base"], f"{prefix}.base", **_population(plan.base))
    for i, fold in enumerate(plan.folds):
        report = protocol["folds"][i]
        path = f"{prefix}.folds[{i}]"
        expect(report, path, scoring_start=str(config.scoring_edges[i]),
               scoring_end_exclusive=str(config.scoring_edges[i + 1]))
        expect(report["calibration"], f"{path}.calibration", **_population(fold.calibration))
        expect(report["scoring"], f"{path}.scoring", **_population(fold.scoring))
    pool = _population(plan.pooled)
    expect(protocol["pooled"], f"{prefix}.pooled", **pool)
    for family, entry in evaluation["validation"].items():
        expect(entry, f"evaluation.validation[{family}]", pooled_fight_ids_sha256=pool["fight_ids_sha256"])

    validation = evidence.validation
    test = plan.protected
    for name, report in (("meta", meta), ("evaluation", evaluation)):
        periods = report["periods"]
        expect(periods, f"{name}.periods", min_train_date=str(config.base_start))
        for split, population in (("train", plan.base), ("validation", validation), ("test", test)):
            expect(periods[split], f"{name}.periods.{split}", **_period(population))

    # A protected win is required, so only nonbinary history can extend the dataset.
    latest = max(day for day in (test.max_date, plan.non_binary.max_date) if day is not None)
    expect(meta.get("data_source"), "meta.data_source", commit=evidence.source_commit,
           n_fights=evidence.dated_count, n_binary_outcome_fights=evidence.binary_count,
           latest_fight_date=str(latest))
    expect(meta, "meta", n_training_examples=plan.base.fight_count,
           n_training_rows_mirrored=2 * plan.base.fight_count)
    fit = meta["production_fit"]
    refit = fit.get("refit_on_all_data")
    if type(refit) is not bool:
        failures.append(f"meta.production_fit.refit_on_all_data: expected boolean, got {refit!r}")
    else:
        # The non-refit end includes final validation calibration, its count is base only.
        expect(fit, "meta.production_fit", start=str(plan.base.min_date),
               end=str(test.max_date if refit else validation.max_date),
               n_fights=evidence.eligible_count if refit else plan.base.fight_count)

    expect(meta.get("test_metrics"), "meta.test_metrics", n=test.fight_count)
    results = evaluation.get("test_results")
    if not isinstance(results, list) or not results:
        failures.append("evaluation.test_results: expected a nonempty list of protected results")
    else:
        for i, result in enumerate(results):
            expect(result, f"evaluation.test_results[{i}]", n=test.fight_count)
    failures.extend(_diagnostic_counts(evaluation.get("test_diagnostics", {}), test.fight_count))
    return failures


def _unique_object(pairs: list) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _invalid_number(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _read_report(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                         parse_constant=_invalid_number)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(obj).__name__}")
    return obj


def verify_forward_release(models_dir: Path | str, *, processed_dir: Path | str,
                           expected_commit: str, raw_dir: Path | str | None = None,
                           fights_sha256: str | None = None) -> list[str]:
    """Read two release reports and verify strict forward membership. Return failures."""
    try:
        directory = _directory(models_dir, "models_dir")
        meta = _read_report(_file(directory, "model_metadata.json"))
        evaluation = _read_report(_file(directory, "evaluation.json"))
        evidence = load_membership(processed_dir, expected_commit=expected_commit,
                                   raw_dir=raw_dir, fights_sha256=fights_sha256)
        return compare_membership(meta, evaluation, evidence)
    except (OSError, ValueError) as exc:
        return [str(exc)]


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"{option_string} must be supplied only once")
        setattr(namespace, self.dest, values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    parser.add_argument("--models-dir", action=_Once, required=True, help="candidate release JSON directory")
    parser.add_argument("--processed-dir", action=_Once, required=True, help="SOURCE_COMMIT and fights.parquet directory")
    parser.add_argument("--expected-commit", action=_Once, required=True, help="independent full upstream Git commit")
    parser.add_argument("--raw-dir", action=_Once, help="also require this directory's SOURCE_COMMIT")
    parser.add_argument("--fights-sha256", action=_Once, help="independent SHA-256 of the complete fights.parquet file")
    failures = verify_forward_release(**vars(parser.parse_args(argv)))
    for failure in failures:
        print(f"[calibration_membership] FAIL: {failure}")
    if failures:
        return 1
    print("[calibration_membership] forward_pooled_v1 membership verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
