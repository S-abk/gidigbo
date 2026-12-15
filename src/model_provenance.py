"""Deterministic model artifact fingerprinting and reusable prediction provenance.

This module is independent of SQLite storage and Streamlit caching so it can be
reused both by the prospective forecast ledger and by future predictor bindings.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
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


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelProvenanceError(f"Missing or empty required provenance field: {field_name}")
    cleaned = value.strip()
    if cleaned != value:
        return cleaned
    return value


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
        # Check packed-refs (including commondir for worktrees)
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


def _read_metadata(models_dir: Path) -> dict[str, Any]:
    meta_path = models_dir / "model_metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelProvenanceError(f"Failed to parse model metadata at {meta_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelProvenanceError(f"Model metadata at {meta_path} must be a JSON object")
    return parsed


def _read_processed_source_commit(data_dir: Path | None) -> str | None:
    if data_dir is None:
        return None
    marker = data_dir / "SOURCE_COMMIT"
    if not marker.is_file():
        return None
    text = marker.read_text(encoding="utf-8").strip()
    return text or None


def collect_model_provenance(
    models_dir: Path | str = MODELS_DIR,
    *,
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
    artifacts: Sequence[str] = PREDICTION_ARTIFACTS,
    required_artifacts: Sequence[str] = REQUIRED_ARTIFACTS,
) -> ModelProvenance:
    """Capture a validated, deterministic provenance snapshot from model artifacts.

    When ``predictor`` is passed, validates that the loaded predictor's optional
    components (``method_model``, ``round_split``) and ``model.kind`` agree with
    the artifact directory so forecasts are never misattributed across mismatched
    loaded models and on-disk files.
    """
    base_dir = Path(models_dir)
    fingerprint, manifest = compute_artifact_fingerprint(
        base_dir,
        artifacts=artifacts,
        required_artifacts=required_artifacts,
    )
    manifest_by_name = {item.name: item for item in manifest}
    metadata = _read_metadata(base_dir)
    data_source = metadata.get("data_source") if isinstance(metadata.get("data_source"), Mapping) else {}

    # Guard against loaded predictor / on-disk artifact drift.
    if predictor is not None:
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
            loaded_has_round = getattr(predictor, "round_split", None) is not None
            if disk_has_round != loaded_has_round:
                raise ModelProvenanceMismatchError(
                    "Loaded predictor round_split presence does not match "
                    f"{base_dir / 'round_split.json'} (loaded={loaded_has_round}, disk={disk_has_round})"
                )
        loaded_kind = getattr(getattr(predictor, "model", None), "kind", None)
        meta_kind = metadata.get("model_type")
        if loaded_kind and meta_kind and loaded_kind != meta_kind:
            raise ModelProvenanceMismatchError(
                f"Loaded predictor model.kind ({loaded_kind!r}) disagrees with "
                f"model_metadata.json model_type ({meta_kind!r})"
            )

    # Resolve dataset source commit: explicit > processed marker > model_metadata.json.
    resolved_commit = data_source_commit
    if resolved_commit is None and data_dir is not None:
        resolved_commit = _read_processed_source_commit(Path(data_dir))
    if resolved_commit is None:
        resolved_commit = data_source.get("commit")
    resolved_commit = _require_non_empty_str(resolved_commit, "data_source_commit")

    # Resolve latest historical fight date: explicit > predictor.appearances > metadata.
    resolved_latest = latest_historical_fight_date
    if resolved_latest is None and predictor is not None:
        appearances = getattr(predictor, "appearances", None)
        if appearances is not None and len(appearances) > 0:
            max_dt = appearances["event_date"].max()
            resolved_latest = str(max_dt.date())
    if resolved_latest is None:
        resolved_latest = data_source.get("latest_fight_date")
    resolved_latest_iso = _validate_iso_date_str(resolved_latest, "latest_historical_fight_date")

    # Resolve predictor as-of date: explicit > predictor.as_of.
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

    # Resolve model type, version, trained timestamp.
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

    resolved_git = app_git_revision
    if resolved_git is None and detect_git:
        resolved_git = detect_app_git_revision(repo_root)
    elif resolved_git is not None:
        resolved_git = _require_non_empty_str(resolved_git, "app_git_revision")

    return ModelProvenance(
        model_artifact_fingerprint=fingerprint,
        artifacts=manifest,
        model_type=resolved_model_type,
        model_version=resolved_model_version,
        data_source_commit=resolved_commit,
        latest_historical_fight_date=resolved_latest_iso,
        predictor_as_of_date=resolved_as_of_iso,
        model_trained_at_utc=resolved_trained,
        app_git_revision=resolved_git,
    )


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

    before_map = {a.name: a for a in provenance.artifacts}
    diffs: list[str] = []
    for cur in current_manifest:
        prev = before_map.get(cur.name)
        if prev is None:
            diffs.append(f"{cur.name} (unexpected)")
        elif prev.present != cur.present:
            diffs.append(f"{cur.name} ({'added' if cur.present else 'removed'})")
        elif prev.sha256 != cur.sha256:
            diffs.append(f"{cur.name} (modified)")
    detail = ", ".join(diffs) if diffs else "fingerprint mismatch"
    raise ModelProvenanceMismatchError(
        f"Model artifacts in {Path(models_dir)} no longer match captured provenance: {detail}"
    )
