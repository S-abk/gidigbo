"""Read-only release and event discovery, without any eligibility filters."""
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from . import prospective_evaluation as ev
from .model_provenance import validate_sha256_hex


class CatalogError(ev.CorruptLedgerError):
    """Malformed release or event metadata."""


@dataclass(frozen=True)
class Release:
    fingerprint: str
    versions: tuple[str, ...]
    revisions: int
    matchups: int
    first: str | None
    last: str | None
    invalid_times: int


@dataclass(frozen=True)
class Catalog:
    releases: tuple[Release, ...]
    events: tuple[tuple[str, str], ...]


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise CatalogError("Invalid catalog text")
    return value


def discover_catalog(path: Path) -> Catalog:
    """Stream narrow rows ordered by release and matchup to count distinct IDs."""
    path = ev._resolve_db_path(path)
    releases = []
    with closing(ev._open_readonly_connection(path)) as conn, ev._readonly_snapshot_transaction(conn):
        ev._validate_schema_v2_readonly(conn, path)
        ev._validate_foreign_keys_readonly(conn, path)
        events = []
        for eid, name, day in conn.execute(
            "SELECT event_id, event_name, scheduled_date FROM events ORDER BY scheduled_date, event_id"
        ):
            if ev._parse_iso_date_safe(day) is None:
                raise CatalogError("Invalid event date")
            events.append((_text(eid), f"{day} · {_text(name)} · {eid}"))
        rows = conn.execute("""
            SELECT model_artifact_fingerprint, matchup_id, model_version, recorded_at_utc
            FROM forecasts ORDER BY model_artifact_fingerprint, matchup_id, revision_number
        """)
        for fp, group in groupby(rows, itemgetter(0)):
            try:
                if len(validate_sha256_hex(fp)) != 64:
                    raise ValueError
            except ValueError:
                raise CatalogError("Invalid release fingerprint") from None
            versions = set()
            previous = first = last = None
            revisions = matchups = invalid = 0
            for _, mid, version, stamp in group:
                versions.add(_text(version))
                revisions += 1
                if _text(mid) != previous:
                    matchups += 1
                    previous = mid
                instant = ev._iso_to_utc_microseconds(stamp)
                if instant is None:
                    invalid += 1
                    continue
                point = (instant, stamp)
                if first is None or point < first:
                    first = point
                if last is None or point > last:
                    last = point
            releases.append(Release(fp, tuple(sorted(versions)), revisions, matchups,
                                    first and first[1], last and last[1], invalid))
    return Catalog(tuple(releases), tuple(events))
