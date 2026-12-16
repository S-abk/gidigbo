"""Deterministic model artifact fingerprinting and reusable prediction provenance.

This module is independent of SQLite storage and Streamlit caching so it can be
bound directly at Predictor load time and reused by the prospective forecast ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import numbers
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from src.config import MODELS_DIR, PROCESSED_DIR, ROOT

PREDICTION_ARTIFACTS: tuple[str, ...] = (
    "model.joblib",
    "method_model.joblib",
    "round_split.json",
    "model_metadata.json",
)
REQUIRED_ARTIFACTS: tuple[str, ...] = ("model.joblib",)
FINGERPRINT_DOMAIN_HEADER: bytes = b"gidigbo-model-artifacts-v1\x00"
DEFAULT_MODEL_FORMAT_VERSION: str = "1.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CHUNK_SIZE = 65536
_UNSET: Any = object()


class ModelProvenanceError(ValueError):
    """Raised when model artifacts or provenance metadata are missing or inconsistent."""


class ModelProvenanceMismatchError(ModelProvenanceError):
    """Raised when on-disk model artifacts no longer match a captured provenance snapshot."""


@dataclass(frozen=True)
class ArtifactDigest:
    """Deterministic integrity summary for one prediction-relevant artifact."""

    name: str
    present: bool
    size_bytes: int | None
    sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "present": self.present,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ArtifactDigest:
        return cls(
            name=str(raw["name"]),
            present=bool(raw["present"]),
            size_bytes=None if raw.get("size_bytes") is None else int(raw["size_bytes"]),
            sha256=None if raw.get("sha256") is None else str(raw["sha256"]),
        )


@dataclass(frozen=True)
class ModelProvenance:
    """Reusable provenance snapshot bound to a set of loaded model artifacts and data.

    Captures what artifacts and dataset state produced a forecast so forecasts are
    never silently attributed to different model files after on-disk updates.
    """

    model_artifact_fingerprint: str
    artifacts: tuple[ArtifactDigest, ...]
    model_type: str
    model_version: str
    data_source_commit: str
    latest_historical_fight_date: str
    predictor_as_of_date: str
    model_trained_at_utc: str | None = None
    app_git_revision: str | None = None

    def manifest_json(self) -> str:
        """Canonical deterministic JSON serialization of the artifact manifest."""
        return json.dumps(
            [a.to_dict() for a in self.artifacts],
            sort_keys=True,
            separators=(",", ":"),
        )


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelProvenanceError(f"Missing or empty required provenance field: {field_name}")
    return value.strip()


def _validate_iso_date_str(value: Any, field_name: str) -> str:
    if isinstance(value, datetime):
        raise ModelProvenanceError(f"{field_name} must be a calendar date (YYYY-MM-DD), not a datetime")
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str) or not _DATE_RE.match(value.strip()):
        raise ModelProvenanceError(f"{field_name} must be a valid YYYY-MM-DD date, got {value!r}")
    text = value.strip()
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ModelProvenanceError(f"Invalid calendar date for {field_name}: {value!r}") from exc
    return parsed.isoformat()


def _normalize_optional_utc_timestamp(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ModelProvenanceError(f"{field_name} cannot be an empty string; use None if unavailable")
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ModelProvenanceError(f"Invalid ISO-8601 timestamp for {field_name}: {value!r}") from exc
    else:
        raise ModelProvenanceError(f"{field_name} must be an aware datetime, ISO string, or None")

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ModelProvenanceError(f"{field_name} must be timezone-aware, got naive timestamp {value!r}")
    return dt.astimezone(timezone.utc).isoformat()


def validate_sha256_hex(digest: Any, field_name: str = "model_artifact_fingerprint") -> str:
    if not isinstance(digest, str) or not _SHA256_RE.match(digest):
        raise ModelProvenanceError(
            f"{field_name} must be a 64-character lowercase hexadecimal SHA-256 digest, got {digest!r}"
        )
    return digest


def _validate_artifact_names(artifacts: Sequence[str]) -> tuple[str, ...]:
    names = tuple(artifacts)
    if not names:
        raise ModelProvenanceError("Artifact list must not be empty")
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name or name in (".", ".."):
            raise ModelProvenanceError(f"Invalid artifact filename: {name!r}")
        if name in seen:
            raise ModelProvenanceError(f"Duplicate artifact filename: {name!r}")
        seen.add(name)
    return names


def validate_artifact_manifest(
    artifacts: Any,
    *,
    expected_artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> tuple[ArtifactDigest, ...]:
    """Validate completeness, uniqueness, format, and internal consistency of an artifact manifest."""
    if not isinstance(artifacts, (tuple, list)):
        raise ModelProvenanceError("Artifact manifest must be a tuple of ArtifactDigest entries")
    if not artifacts:
        raise ModelProvenanceError("Artifact manifest cannot be empty")

    expected_names = _validate_artifact_names(expected_artifacts)
    expected_set = set(expected_names)
    required_set = set(required_artifacts)

    seen_names: set[str] = set()
    validated: list[ArtifactDigest] = []
    for item in artifacts:
        if not isinstance(item, ArtifactDigest):
            raise ModelProvenanceError(f"Artifact manifest entry must be ArtifactDigest, got {type(item).__name__}")
        name = item.name
        if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name or name in (".", ".."):
            raise ModelProvenanceError(f"Invalid artifact name in manifest: {name!r}")
        if name in seen_names:
            raise ModelProvenanceError(f"Duplicate artifact entry in manifest: {name!r}")
        if name not in expected_set:
            raise ModelProvenanceError(
                f"Unexpected artifact entry in manifest: {name!r} (expected {list(expected_names)})"
            )
        seen_names.add(name)

        if not isinstance(item.present, bool):
            raise ModelProvenanceError(f"Artifact {name!r} present flag must be bool, got {item.present!r}")

        if item.present:
            if _is_bool_like(item.size_bytes) or not isinstance(item.size_bytes, numbers.Integral):
                raise ModelProvenanceError(
                    f"Present artifact {name!r} must have non-negative integer size_bytes, got {item.size_bytes!r}"
                )
            size_int = int(item.size_bytes)
            if size_int < 0 or (name in required_set and size_int == 0):
                raise ModelProvenanceError(
                    f"Present artifact {name!r} has invalid size_bytes: {size_int}"
                )
            validate_sha256_hex(item.sha256, f"artifact[{name!r}].sha256")
            validated.append(
                ArtifactDigest(name=name, present=True, size_bytes=size_int, sha256=item.sha256)
            )
        else:
            if name in required_set:
                raise ModelProvenanceError(f"Mandatory artifact {name!r} cannot be marked absent in manifest")
            if item.size_bytes is not None:
                raise ModelProvenanceError(
                    f"Absent optional artifact {name!r} must have size_bytes=None, got {item.size_bytes!r}"
                )
            if item.sha256 is not None:
                raise ModelProvenanceError(
                    f"Absent optional artifact {name!r} must have sha256=None, got {item.sha256!r}"
                )
            validated.append(ArtifactDigest(name=name, present=False, size_bytes=None, sha256=None))

    missing_entries = [n for n in expected_names if n not in seen_names]
    if missing_entries:
        raise ModelProvenanceError(
            f"Artifact manifest is missing expected prediction artifact entries: {missing_entries}"
        )

    return tuple(validated)


def compute_artifact_fingerprint_from_bytes(
    artifact_bytes: Mapping[str, bytes | None],
    *,
    artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> tuple[str, tuple[ArtifactDigest, ...]]:
    """Compute the canonical SHA-256 fingerprint directly from loaded in-memory artifact bytes.

    Uses the exact same binary framing as ``compute_artifact_fingerprint`` so hashing
    bytes read at Predictor load time produces bit-for-bit identical digests to on-disk
    verification without a TOCTOU gap.
    """
    artifact_names = _validate_artifact_names(artifacts)
    required_set = set(required_artifacts)

    overall = hashlib.sha256()
    overall.update(FINGERPRINT_DOMAIN_HEADER)
    manifest: list[ArtifactDigest] = []

    for name in artifact_names:
        name_bytes = name.encode("utf-8")
        overall.update(f"NAME:{len(name_bytes)}:".encode("ascii"))
        overall.update(name_bytes)
        overall.update(b"\x00")

        raw = artifact_bytes.get(name)
        if raw is None:
            if name in required_set:
                raise ModelProvenanceError(f"Required model artifact is missing: {name}")
            overall.update(b"ABSENT:0:\x00END\x00")
            manifest.append(ArtifactDigest(name=name, present=False, size_bytes=None, sha256=None))
            continue

        if not isinstance(raw, (bytes, bytearray)):
            raise ModelProvenanceError(f"Artifact {name!r} payload must be bytes or None")
        data = bytes(raw)
        if name in required_set and len(data) == 0:
            raise ModelProvenanceError(f"Required model artifact {name!r} is empty (0 bytes)")

        file_sha = hashlib.sha256(data).hexdigest()
        overall.update(f"PRESENT:{len(data)}:".encode("ascii"))
        overall.update(data)
        overall.update(b"\x00END\x00")
        manifest.append(ArtifactDigest(name=name, present=True, size_bytes=len(data), sha256=file_sha))

    return overall.hexdigest(), tuple(manifest)


def load_model_artifacts_snapshot(
    models_dir: Path | str = MODELS_DIR,
    *,
    artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> tuple[dict[str, bytes | None], str, tuple[ArtifactDigest, ...]]:
    """Read prediction artifacts once into memory and bind their canonical SHA-256 fingerprint."""
    base_dir = Path(models_dir)
    if not base_dir.is_dir():
        raise ModelProvenanceError(f"Models directory does not exist or is not a directory: {base_dir}")

    artifact_names = _validate_artifact_names(artifacts)
    required_set = set(required_artifacts)
    raw_map: dict[str, bytes | None] = {}

    for name in artifact_names:
        path = base_dir / name
        if not path.exists():
            if name in required_set:
                raise ModelProvenanceError(f"Required model artifact is missing: {path}")
            raw_map[name] = None
            continue
        if not path.is_file():
            raise ModelProvenanceError(f"Model artifact path is not a regular file: {path}")
        expected_size = path.stat().st_size
        data = path.read_bytes()
        if len(data) != expected_size:
            raise ModelProvenanceMismatchError(
                f"Model artifact changed size while reading: {path} "
                f"(expected {expected_size} bytes, read {len(data)} bytes)"
            )
        raw_map[name] = data

    fingerprint, manifest = compute_artifact_fingerprint_from_bytes(
        raw_map,
        artifacts=artifact_names,
        required_artifacts=required_artifacts,
    )
    return raw_map, fingerprint, manifest


def compute_artifact_fingerprint(
    models_dir: Path | str = MODELS_DIR,
    *,
    artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> tuple[str, tuple[ArtifactDigest, ...]]:
    """Compute a deterministic full SHA-256 fingerprint over prediction artifacts.

    Framing guarantees unambiguous boundaries:
    - Fixed domain header: ``gidigbo-model-artifacts-v1\\x00``
    - For each artifact in canonical order:
      - ``NAME:<byte_len>:<utf8_name>\\x00``
      - If present: ``PRESENT:<byte_len>:<raw_bytes>\\x00END\\x00``
      - If optional and absent: ``ABSENT:0:\\x00END\\x00``

    A present file containing literal bytes such as ``b"missing"`` can therefore
    never collide with an absent optional artifact.
    """
    base_dir = Path(models_dir)
    if not base_dir.is_dir():
        raise ModelProvenanceError(f"Models directory does not exist or is not a directory: {base_dir}")

    artifact_names = _validate_artifact_names(artifacts)
    required_set = set(required_artifacts)

    overall = hashlib.sha256()
    overall.update(FINGERPRINT_DOMAIN_HEADER)
    manifest: list[ArtifactDigest] = []

    for name in artifact_names:
        name_bytes = name.encode("utf-8")
        overall.update(f"NAME:{len(name_bytes)}:".encode("ascii"))
        overall.update(name_bytes)
        overall.update(b"\x00")

        path = base_dir / name
        if not path.exists():
            if name in required_set:
                raise ModelProvenanceError(f"Required model artifact is missing: {path}")
            overall.update(b"ABSENT:0:\x00END\x00")
            manifest.append(ArtifactDigest(name=name, present=False, size_bytes=None, sha256=None))
            continue

        if not path.is_file():
            raise ModelProvenanceError(f"Model artifact path is not a regular file: {path}")

        expected_size = path.stat().st_size
        if name in required_set and expected_size == 0:
            raise ModelProvenanceError(f"Required model artifact is empty (0 bytes): {path}")

        file_hash = hashlib.sha256()
        total_size = 0
        overall.update(f"PRESENT:{expected_size}:".encode("ascii"))
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_CHUNK_SIZE), b""):
                file_hash.update(chunk)
                overall.update(chunk)
                total_size += len(chunk)
        if total_size != expected_size:
            raise ModelProvenanceMismatchError(
                f"Model artifact changed size while hashing: {path} "
                f"(expected {expected_size} bytes, read {total_size} bytes)"
            )
        overall.update(b"\x00END\x00")

        manifest.append(
            ArtifactDigest(
                name=name,
                present=True,
                size_bytes=total_size,
                sha256=file_hash.hexdigest(),
            )
        )

    return overall.hexdigest(), tuple(manifest)


def detect_app_git_revision(repo_root: Path | str = ROOT) -> str | None:
    """Read the current repository Git HEAD revision without spawning git.

    Returns ``None`` when ``.git`` metadata is absent or unreadable (for example
    in packaged deployments without Git history).
    """
    root = Path(repo_root)
    git_entry = root / ".git"
    if not git_entry.exists():
        return None

    if git_entry.is_file():
        try:
            content = git_entry.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not content.startswith("gitdir:"):
            return None
        git_dir = Path(content.split(":", 1)[1].strip())
        if not git_dir.is_absolute():
            git_dir = (root / git_dir).resolve()
    else:
        git_dir = git_entry

    head_path = git_dir / "HEAD"
    if not head_path.is_file():
        return None
    try:
        head_text = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None

    if not head_text:
        return None
    if head_text.startswith("ref:"):
        ref_name = head_text.split(":", 1)[1].strip()
        ref_path = git_dir / ref_name
        if ref_path.is_file():
            try:
                sha = ref_path.read_text(encoding="utf-8").strip()
                return sha if re.fullmatch(r"[0-9a-fA-F]{40}", sha) else None
            except OSError:
                return None
        search_dirs = [git_dir]
        commondir_file = git_dir / "commondir"
        if commondir_file.is_file():
            try:
                common = Path(commondir_file.read_text(encoding="utf-8").strip())
                if not common.is_absolute():
                    common = (git_dir / common).resolve()
                search_dirs.append(common)
            except OSError:
                pass
        for d in search_dirs:
            common_ref = d / ref_name
            if common_ref.is_file():
                try:
                    sha = common_ref.read_text(encoding="utf-8").strip()
                    return sha if re.fullmatch(r"[0-9a-fA-F]{40}", sha) else None
                except OSError:
                    return None
            packed = d / "packed-refs"
            if packed.is_file():
                try:
                    for line in packed.read_text(encoding="utf-8").splitlines():
                        if not line or line.startswith("#") or line.startswith("^"):
                            continue
                        parts = line.split(" ", 1)
                        if len(parts) == 2 and parts[1].strip() == ref_name:
                            sha = parts[0].strip()
                            return sha if re.fullmatch(r"[0-9a-fA-F]{40}", sha) else None
                except OSError:
                    return None
        return None

    return head_text if re.fullmatch(r"[0-9a-fA-F]{40}", head_text) else None


def _parse_metadata_bytes(raw_bytes: bytes | None, source_label: str) -> dict[str, Any]:
    if raw_bytes is None:
        return {}
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelProvenanceError(f"Failed to parse model metadata from {source_label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelProvenanceError(f"Model metadata at {source_label} must be a JSON object")
    return parsed


def _read_metadata(models_dir: Path) -> dict[str, Any]:
    meta_path = models_dir / "model_metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = meta_path.read_bytes()
    except OSError as exc:
        raise ModelProvenanceError(f"Failed to read model metadata at {meta_path}: {exc}") from exc
    return _parse_metadata_bytes(raw, str(meta_path))


def _read_processed_source_commit(data_dir: Path | None) -> str | None:
    if data_dir is None:
        return None
    marker = data_dir / "SOURCE_COMMIT"
    if not marker.is_file():
        return None
    try:
        raw = marker.read_bytes()
    except OSError as exc:
        raise ModelProvenanceError(f"Failed to read dataset SOURCE_COMMIT marker at {marker}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelProvenanceError(
            f"Dataset SOURCE_COMMIT marker at {marker} is not valid UTF-8: {exc}"
        ) from exc
    cleaned = text.strip()
    return cleaned or None


def _describe_manifest_diff(
    before: Sequence[ArtifactDigest],
    after: Sequence[ArtifactDigest],
) -> str:
    before_map = {a.name: a for a in before}
    diffs: list[str] = []
    for cur in after:
        prev = before_map.get(cur.name)
        if prev is None:
            diffs.append(f"{cur.name} (unexpected)")
        elif prev.present != cur.present:
            diffs.append(f"{cur.name} ({'added' if cur.present else 'removed'})")
        elif prev.sha256 != cur.sha256:
            diffs.append(f"{cur.name} (modified)")
    return ", ".join(diffs) if diffs else "fingerprint mismatch"


def _validate_metadata_internal_chronology(metadata: Mapping[str, Any], resolved_trained: str | None) -> None:
    """Validate that model_metadata.json does not claim training prior to its own data cutoffs."""
    if resolved_trained is None:
        return
    trained_date = datetime.fromisoformat(resolved_trained).date()

    data_source = metadata.get("data_source")
    if isinstance(data_source, Mapping) and data_source.get("latest_fight_date") is not None:
        ds_latest = date.fromisoformat(
            _validate_iso_date_str(data_source["latest_fight_date"], "model_metadata.data_source.latest_fight_date")
        )
        if trained_date < ds_latest:
            raise ModelProvenanceError(
                f"Impossible model_metadata.json chronology: trained_at_utc ({resolved_trained}) "
                f"precedes data_source.latest_fight_date ({ds_latest.isoformat()})"
            )

    prod_fit = metadata.get("production_fit")
    if isinstance(prod_fit, Mapping) and prod_fit.get("end") is not None:
        pf_end = date.fromisoformat(
            _validate_iso_date_str(prod_fit["end"], "model_metadata.production_fit.end")
        )
        if trained_date < pf_end:
            raise ModelProvenanceError(
                f"Impossible model_metadata.json chronology: trained_at_utc ({resolved_trained}) "
                f"precedes production_fit.end ({pf_end.isoformat()})"
            )


def build_provenance_from_loaded_artifacts(
    *,
    fingerprint: str,
    manifest: tuple[ArtifactDigest, ...],
    metadata_bytes: bytes | None,
    metadata_source_label: str = "model_metadata.json",
    predictor: Any | None = None,
    data_dir: Path | str | None = PROCESSED_DIR,
    data_source_commit: str | None = None,
    latest_historical_fight_date: date | str | None = None,
    predictor_as_of_date: date | str | None = None,
    model_trained_at_utc: datetime | str | None = None,
    model_type: str | None = None,
    model_version: str | None = None,
    app_git_revision: str | None = None,
    detect_git: bool = True,
    repo_root: Path | str = ROOT,
    expected_artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> ModelProvenance:
    """Build a validated ``ModelProvenance`` from already-loaded artifact bytes and manifest."""
    validate_sha256_hex(fingerprint, "model_artifact_fingerprint")
    validated_manifest = validate_artifact_manifest(
        manifest,
        expected_artifacts=expected_artifacts,
        required_artifacts=required_artifacts,
    )
    metadata = _parse_metadata_bytes(metadata_bytes, metadata_source_label)
    data_source = metadata.get("data_source") if isinstance(metadata.get("data_source"), Mapping) else {}

    resolved_commit = data_source_commit
    if resolved_commit is None and data_dir is not None:
        resolved_commit = _read_processed_source_commit(Path(data_dir))
    if resolved_commit is None:
        resolved_commit = data_source.get("commit")
    resolved_commit = _require_non_empty_str(resolved_commit, "data_source_commit")

    resolved_latest = latest_historical_fight_date
    if resolved_latest is None and predictor is not None:
        appearances = getattr(predictor, "appearances", None)
        if appearances is not None and len(appearances) > 0:
            max_dt = appearances["event_date"].max()
            resolved_latest = str(max_dt.date())
    if resolved_latest is None:
        resolved_latest = data_source.get("latest_fight_date")
    resolved_latest_iso = _validate_iso_date_str(resolved_latest, "latest_historical_fight_date")

    resolved_as_of = predictor_as_of_date
    if resolved_as_of is None and predictor is not None:
        as_of_val = getattr(predictor, "as_of", None)
        if as_of_val is not None:
            resolved_as_of = str(as_of_val.date()) if hasattr(as_of_val, "date") else as_of_val
    resolved_as_of_iso = _validate_iso_date_str(resolved_as_of, "predictor_as_of_date")

    if date.fromisoformat(resolved_as_of_iso) < date.fromisoformat(resolved_latest_iso):
        raise ModelProvenanceError(
            f"predictor_as_of_date ({resolved_as_of_iso}) cannot precede "
            f"latest_historical_fight_date ({resolved_latest_iso})"
        )

    resolved_model_type = model_type
    if resolved_model_type is None and predictor is not None:
        resolved_model_type = getattr(getattr(predictor, "model", None), "kind", None)
    if resolved_model_type is None:
        resolved_model_type = metadata.get("model_type")
    resolved_model_type = _require_non_empty_str(resolved_model_type, "model_type")

    resolved_model_version = model_version
    if resolved_model_version is None:
        resolved_model_version = metadata.get("model_version") or DEFAULT_MODEL_FORMAT_VERSION
    resolved_model_version = _require_non_empty_str(resolved_model_version, "model_version")

    raw_trained = model_trained_at_utc if model_trained_at_utc is not None else metadata.get("trained_at_utc")
    resolved_trained = _normalize_optional_utc_timestamp(raw_trained, "model_trained_at_utc")
    _validate_metadata_internal_chronology(metadata, resolved_trained)

    resolved_git = app_git_revision
    if resolved_git is None and detect_git:
        resolved_git = detect_app_git_revision(repo_root)
    elif resolved_git is not None:
        resolved_git = _require_non_empty_str(resolved_git, "app_git_revision")

    return ModelProvenance(
        model_artifact_fingerprint=fingerprint,
        artifacts=validated_manifest,
        model_type=resolved_model_type,
        model_version=resolved_model_version,
        data_source_commit=resolved_commit,
        latest_historical_fight_date=resolved_latest_iso,
        predictor_as_of_date=resolved_as_of_iso,
        model_trained_at_utc=resolved_trained,
        app_git_revision=resolved_git,
    )


def _check_predictor_matches_disk(
    predictor: Any,
    base_dir: Path,
    disk_fp: str,
    disk_manifest: tuple[ArtifactDigest, ...],
    metadata: Mapping[str, Any],
) -> None:
    """Verify a loaded predictor's load-time binding and live components match ``base_dir``."""
    manifest_by_name = {item.name: item for item in disk_manifest}

    # 1. Primary load-time cryptographic binding check (catches ANY content change across all 4 artifacts).
    bound_fp = getattr(predictor, "artifact_fingerprint", None)
    bound_manifest = getattr(predictor, "artifact_manifest", None)
    if bound_fp is not None:
        if bound_fp != disk_fp:
            detail = (
                _describe_manifest_diff(bound_manifest, disk_manifest)
                if isinstance(bound_manifest, tuple)
                else "artifact fingerprint mismatch"
            )
            raise ModelProvenanceMismatchError(
                f"Loaded predictor artifacts do not match {base_dir}: {detail}. "
                "Reload Predictor from disk rather than rebinding an existing predictor to changed artifacts."
            )

    bound_prov = getattr(predictor, "provenance", None)
    if isinstance(bound_prov, ModelProvenance) and bound_prov.model_artifact_fingerprint != disk_fp:
        detail = _describe_manifest_diff(bound_prov.artifacts, disk_manifest)
        raise ModelProvenanceMismatchError(
            f"Loaded predictor bound provenance does not match {base_dir}: {detail}"
        )

    # 2. Live component presence and content checks (catches in-memory mutation or unbound mocks).
    if "method_model.joblib" in manifest_by_name:
        disk_has_method = manifest_by_name["method_model.joblib"].present
        loaded_has_method = getattr(predictor, "method_model", None) is not None
        if disk_has_method != loaded_has_method:
            raise ModelProvenanceMismatchError(
                "Loaded predictor method_model presence does not match "
                f"{base_dir / 'method_model.joblib'} (loaded={loaded_has_method}, disk={disk_has_method})"
            )

    if "round_split.json" in manifest_by_name:
        disk_has_round = manifest_by_name["round_split.json"].present
        loaded_round = getattr(predictor, "round_split", None)
        loaded_has_round = loaded_round is not None
        if disk_has_round != loaded_has_round:
            raise ModelProvenanceMismatchError(
                "Loaded predictor round_split presence does not match "
                f"{base_dir / 'round_split.json'} (loaded={loaded_has_round}, disk={disk_has_round})"
            )
        if disk_has_round:
            try:
                disk_round = json.loads((base_dir / "round_split.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ModelProvenanceError(f"Failed to parse {base_dir / 'round_split.json'}: {exc}") from exc
            if loaded_round != disk_round:
                raise ModelProvenanceMismatchError(
                    f"Loaded predictor round_split content disagrees with {base_dir / 'round_split.json'}"
                )

    loaded_kind = getattr(getattr(predictor, "model", None), "kind", None)
    meta_kind = metadata.get("model_type")
    if loaded_kind and meta_kind and loaded_kind != meta_kind:
        raise ModelProvenanceMismatchError(
            f"Loaded predictor model.kind ({loaded_kind!r}) disagrees with "
            f"model_metadata.json model_type ({meta_kind!r})"
        )


def _check_predictor_live_data_matches_bounds(
    predictor: Any,
    *,
    expected_latest: str | None,
    expected_as_of: str | None,
    expected_model_type: str | None,
) -> None:
    """Verify in-memory predictor data/model metadata agrees with expected provenance bounds."""
    appearances = getattr(predictor, "appearances", None)
    if expected_latest is not None and appearances is not None and len(appearances) > 0:
        live_latest = str(appearances["event_date"].max().date())
        if live_latest != expected_latest:
            raise ModelProvenanceMismatchError(
                f"latest_historical_fight_date ({expected_latest!r}) disagrees with loaded predictor "
                f"appearances max date ({live_latest!r})"
            )

    as_of_val = getattr(predictor, "as_of", None)
    if expected_as_of is not None and as_of_val is not None:
        live_as_of = str(as_of_val.date()) if hasattr(as_of_val, "date") else str(as_of_val)
        if live_as_of != expected_as_of:
            raise ModelProvenanceMismatchError(
                f"predictor_as_of_date ({expected_as_of!r}) disagrees with loaded predictor "
                f"as_of date ({live_as_of!r})"
            )

    loaded_kind = getattr(getattr(predictor, "model", None), "kind", None)
    if expected_model_type is not None and loaded_kind is not None and loaded_kind != expected_model_type:
        raise ModelProvenanceMismatchError(
            f"model_type ({expected_model_type!r}) disagrees with loaded predictor model.kind ({loaded_kind!r})"
        )


def _verify_bound_predictor_provenance_request(
    bound_prov: ModelProvenance,
    *,
    predictor: Any,
    data_dir: Path | str | None,
    data_source_commit: str | None,
    latest_historical_fight_date: date | str | None,
    predictor_as_of_date: date | str | None,
    model_trained_at_utc: datetime | str | None,
    model_type: str | None,
    model_version: str | None,
    app_git_revision: str | None,
) -> ModelProvenance:
    """Verify disk dataset markers and explicit overrides against a bound predictor's provenance.

    Never mutates or silently replaces the load-time bound provenance; raises
    ``ModelProvenanceMismatchError`` on any conflicting marker or override and
    returns the existing immutable ``bound_prov`` once verified.
    """
    _check_predictor_live_data_matches_bounds(
        predictor,
        expected_latest=bound_prov.latest_historical_fight_date,
        expected_as_of=bound_prov.predictor_as_of_date,
        expected_model_type=bound_prov.model_type,
    )

    if data_dir is not None:
        disk_commit = _read_processed_source_commit(Path(data_dir))
        if disk_commit is not None and disk_commit != bound_prov.data_source_commit:
            raise ModelProvenanceMismatchError(
                f"Loaded predictor data_source_commit ({bound_prov.data_source_commit!r}) disagrees with "
                f"on-disk SOURCE_COMMIT in {Path(data_dir)} ({disk_commit!r}). "
                "Reload Predictor from disk rather than rebinding an existing predictor to changed data."
            )

    if data_source_commit is not None:
        override_commit = _require_non_empty_str(data_source_commit, "data_source_commit")
        if override_commit != bound_prov.data_source_commit:
            raise ModelProvenanceMismatchError(
                f"Explicit data_source_commit ({override_commit!r}) contradicts bound predictor "
                f"data_source_commit ({bound_prov.data_source_commit!r})"
            )

    if latest_historical_fight_date is not None:
        override_latest = _validate_iso_date_str(latest_historical_fight_date, "latest_historical_fight_date")
        if override_latest != bound_prov.latest_historical_fight_date:
            raise ModelProvenanceMismatchError(
                f"Explicit latest_historical_fight_date ({override_latest!r}) contradicts bound predictor "
                f"latest_historical_fight_date ({bound_prov.latest_historical_fight_date!r})"
            )

    if predictor_as_of_date is not None:
        override_as_of = _validate_iso_date_str(predictor_as_of_date, "predictor_as_of_date")
        if override_as_of != bound_prov.predictor_as_of_date:
            raise ModelProvenanceMismatchError(
                f"Explicit predictor_as_of_date ({override_as_of!r}) contradicts bound predictor "
                f"predictor_as_of_date ({bound_prov.predictor_as_of_date!r})"
            )

    if model_trained_at_utc is not None:
        override_trained = _normalize_optional_utc_timestamp(model_trained_at_utc, "model_trained_at_utc")
        if override_trained != bound_prov.model_trained_at_utc:
            raise ModelProvenanceMismatchError(
                f"Explicit model_trained_at_utc ({override_trained!r}) contradicts bound predictor "
                f"model_trained_at_utc ({bound_prov.model_trained_at_utc!r})"
            )

    if model_type is not None:
        override_type = _require_non_empty_str(model_type, "model_type")
        if override_type != bound_prov.model_type:
            raise ModelProvenanceMismatchError(
                f"Explicit model_type ({override_type!r}) contradicts bound predictor "
                f"model_type ({bound_prov.model_type!r})"
            )

    if model_version is not None:
        override_version = _require_non_empty_str(model_version, "model_version")
        if override_version != bound_prov.model_version:
            raise ModelProvenanceMismatchError(
                f"Explicit model_version ({override_version!r}) contradicts bound predictor "
                f"model_version ({bound_prov.model_version!r})"
            )

    if app_git_revision is not None:
        override_git = _require_non_empty_str(app_git_revision, "app_git_revision")
        if override_git != bound_prov.app_git_revision:
            raise ModelProvenanceMismatchError(
                f"Explicit app_git_revision ({override_git!r}) contradicts bound predictor "
                f"app_git_revision ({bound_prov.app_git_revision!r})"
            )

    return bound_prov


def collect_model_provenance(
    models_dir: Path | str = MODELS_DIR,
    *,
    predictor: Any | None = None,
    data_dir: Path | str | None = _UNSET,
    data_source_commit: str | None = None,
    latest_historical_fight_date: date | str | None = None,
    predictor_as_of_date: date | str | None = None,
    model_trained_at_utc: datetime | str | None = None,
    model_type: str | None = None,
    model_version: str | None = None,
    app_git_revision: str | None = None,
    detect_git: bool = True,
    repo_root: Path | str = ROOT,
    artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> ModelProvenance:
    """Capture or verify a deterministic provenance snapshot from model artifacts.

    - **Standalone mode (``predictor is None``):** Hashes ``models_dir`` and reads
      ``data_dir`` (default ``PROCESSED_DIR``) to construct a fresh ``ModelProvenance``.
    - **Bound-predictor mode (``predictor is not None``):** Verifies both the
      predictor's load-time model artifact binding and its load-time dataset/metadata
      attribution against ``models_dir``, ``data_dir`` (defaulting to
      ``predictor.data_dir``), and any explicit overrides. Any mismatch raises
      ``ModelProvenanceMismatchError``; when consistent, the predictor's immutable
      load-time ``ModelProvenance`` is returned directly without rebinding.
    """
    base_dir = Path(models_dir)
    raw_map, fingerprint, manifest = load_model_artifacts_snapshot(
        base_dir,
        artifacts=artifacts,
        required_artifacts=required_artifacts,
    )
    metadata_bytes = raw_map.get("model_metadata.json")
    metadata = _parse_metadata_bytes(metadata_bytes, str(base_dir / "model_metadata.json"))

    if predictor is not None:
        _check_predictor_matches_disk(predictor, base_dir, fingerprint, manifest, metadata)
        resolved_data_dir = getattr(predictor, "data_dir", PROCESSED_DIR) if data_dir is _UNSET else data_dir
        bound_prov = getattr(predictor, "provenance", None)
        if isinstance(bound_prov, ModelProvenance):
            _validate_metadata_internal_chronology(metadata, bound_prov.model_trained_at_utc)
            return _verify_bound_predictor_provenance_request(
                bound_prov,
                predictor=predictor,
                data_dir=resolved_data_dir,
                data_source_commit=data_source_commit,
                latest_historical_fight_date=latest_historical_fight_date,
                predictor_as_of_date=predictor_as_of_date,
                model_trained_at_utc=model_trained_at_utc,
                model_type=model_type,
                model_version=model_version,
                app_git_revision=app_git_revision,
            )

        # Unbound predictor fallback (e.g. test mock or predictor loaded without metadata/SOURCE_COMMIT):
        # still reject explicit overrides that contradict the loaded predictor's in-memory state.
        _check_predictor_live_data_matches_bounds(
            predictor,
            expected_latest=(
                _validate_iso_date_str(latest_historical_fight_date, "latest_historical_fight_date")
                if latest_historical_fight_date is not None
                else None
            ),
            expected_as_of=(
                _validate_iso_date_str(predictor_as_of_date, "predictor_as_of_date")
                if predictor_as_of_date is not None
                else None
            ),
            expected_model_type=(
                _require_non_empty_str(model_type, "model_type")
                if model_type is not None
                else None
            ),
        )
    else:
        resolved_data_dir = PROCESSED_DIR if data_dir is _UNSET else data_dir

    return build_provenance_from_loaded_artifacts(
        fingerprint=fingerprint,
        manifest=manifest,
        metadata_bytes=metadata_bytes,
        metadata_source_label=str(base_dir / "model_metadata.json"),
        predictor=predictor,
        data_dir=resolved_data_dir,
        data_source_commit=data_source_commit,
        latest_historical_fight_date=latest_historical_fight_date,
        predictor_as_of_date=predictor_as_of_date,
        model_trained_at_utc=model_trained_at_utc,
        model_type=model_type,
        model_version=model_version,
        app_git_revision=app_git_revision,
        detect_git=detect_git,
        repo_root=repo_root,
        expected_artifacts=artifacts,
        required_artifacts=required_artifacts,
    )


def get_predictor_provenance(
    predictor: Any,
    *,
    verify_disk: bool = True,
    models_dir: Path | str | None = None,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> ModelProvenance:
    """Return a loaded predictor's immutable load-time bound ``ModelProvenance``.

    Never replaces the predictor's load-time model or dataset binding with freshly
    hashed disk values. When ``verify_disk=True`` (default), verifies that on-disk
    model artifacts in ``models_dir`` (or ``predictor.models_dir``) and live
    in-memory predictor state still match the bound snapshot, raising
    ``ModelProvenanceMismatchError`` if model artifacts drifted.
    """
    bound_prov = getattr(predictor, "provenance", None)
    if not isinstance(bound_prov, ModelProvenance):
        raise ModelProvenanceError(
            "Predictor does not carry a load-time bound ModelProvenance; "
            "load Predictor with complete model/dataset metadata or build provenance explicitly."
        )

    bound_fp = getattr(predictor, "artifact_fingerprint", None)
    if bound_fp is not None and bound_fp != bound_prov.model_artifact_fingerprint:
        raise ModelProvenanceMismatchError(
            "Predictor artifact_fingerprint disagrees with its bound provenance"
        )

    _check_predictor_live_data_matches_bounds(
        predictor,
        expected_latest=bound_prov.latest_historical_fight_date,
        expected_as_of=bound_prov.predictor_as_of_date,
        expected_model_type=bound_prov.model_type,
    )

    if verify_disk:
        target_dir = Path(models_dir) if models_dir is not None else getattr(predictor, "models_dir", None)
        if target_dir is None:
            raise ModelProvenanceError("Cannot verify disk provenance without models_dir")
        verify_model_provenance(bound_prov, target_dir, required_artifacts=required_artifacts)
        metadata = _read_metadata(target_dir)
        _check_predictor_matches_disk(
            predictor,
            target_dir,
            bound_prov.model_artifact_fingerprint,
            bound_prov.artifacts,
            metadata,
        )

    return bound_prov


def verify_model_provenance(
    provenance: ModelProvenance,
    models_dir: Path | str = MODELS_DIR,
    *,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> None:
    """Verify that on-disk model artifacts still match a previously captured provenance.

    Raises ``ModelProvenanceMismatchError`` with concrete changed/added/removed
    filenames if any tracked artifact has changed since ``provenance`` was captured.
    """
    artifact_names = tuple(a.name for a in provenance.artifacts) or PREDICTION_ARTIFACTS
    current_fp, current_manifest = compute_artifact_fingerprint(
        models_dir,
        artifacts=artifact_names,
        required_artifacts=required_artifacts,
    )
    if current_fp == provenance.model_artifact_fingerprint:
        return

    detail = _describe_manifest_diff(provenance.artifacts, current_manifest)
    raise ModelProvenanceMismatchError(
        f"Model artifacts in {Path(models_dir)} no longer match captured provenance: {detail}"
    )
