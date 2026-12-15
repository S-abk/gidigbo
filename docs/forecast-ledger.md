# Prospective Forecast Ledger (M5A.1)

This document describes Gidigbo's standalone, opt-in SQLite prospective forecast ledger
implemented in [`src/forecast_ledger.py`](../src/forecast_ledger.py) and
[`src/model_provenance.py`](../src/model_provenance.py).

The ledger records pre-event fight forecasts and post-event outcomes in an append-only
SQLite database so prospective model performance can later be audited without relying on
historical backtests or silent overwrites.

> **Scope note (M5A.1):** This milestone provides the core storage, validation,
> provenance, and outcome-recording layer only. Streamlit UI integration, automated
> outcome ingestion, and the prospective performance dashboard are intentionally deferred
> to subsequent milestones.

---

## 1. Database Location and Initialization

- **Opt-in persistence:** Importing `src.forecast_ledger` or `src.model_provenance`,
  instantiating `ForecastLedger(db_path)`, or starting the Streamlit app (`app.py`)
  never creates directories or database files.
- **Default local path:** `data/local/forecasts.sqlite3` (`DEFAULT_LEDGER_PATH`).
  Callers may supply any filesystem path (tests use temporary paths exclusively).
- **Explicit initialization:** Call `ledger.initialize()` to create the parent directory
  and SQLite database, enable WAL mode (`PRAGMA journal_mode = WAL`) and full durability
  (`PRAGMA synchronous = FULL`), apply the v1 schema and triggers, and record schema
  version `1` in both `schema_meta` and `PRAGMA user_version`.
- **Repeatable & version-checked:** Calling `initialize()` on an already-initialized v1
  database is a safe no-op that verifies all tables and triggers remain intact.
- **Forward-version safety:** Opening or initializing a database whose `schema_version`
  or `PRAGMA user_version` exceeds the supported `SCHEMA_VERSION` (`1`) fails loudly
  with `UnsupportedSchemaVersionError` without modifying the file. Calling read or write
  methods on a missing or uninitialized database fails with `LedgerNotInitializedError`.
- **Git hygiene:** `.gitignore` excludes `data/local/` and all `*.sqlite`, `*.sqlite3`,
  `-journal`, `-wal`, and `-shm` files so local ledgers are never committed accidentally.

---

## 2. Schema and Relationships

Every connection executes `PRAGMA foreign_keys = ON` and runs SQL statements exclusively
with bound parameters inside explicit transactions (`BEGIN IMMEDIATE` for writes, `BEGIN`
for consistent reads).

| Table | Purpose | Immutability |
|---|---|---|
| `schema_meta` | Singleton row (`id = 1`) storing `schema_version`, `created_at_utc`, `updated_at_utc`. | Checked on every open/transaction. |
| `events` | Canonical event registry keyed by `event_id` (`event_name`, `scheduled_date`, optional `event_start_utc`, optional `event_source_ref`). | Append-only (`BEFORE UPDATE` and `BEFORE DELETE` triggers abort). |
| `matchups` | Order-independent bout identity keyed by `matchup_id`, referencing `events(event_id)` with `UNIQUE(event_id, canonical_fighter_1_id, canonical_fighter_2_id)` and `CHECK(canonical_fighter_1_id < canonical_fighter_2_id)`. | Append-only (`BEFORE UPDATE` and `BEFORE DELETE` triggers abort). |
| `forecasts` | Append-only forecast revisions referencing `events(event_id)`, `matchups(matchup_id)`, and self-referencing `supersedes_forecast_id`. Snapshots event metadata, fighter identities/cohorts, submitted orientation, bout context, full-precision probabilities, model/data provenance, eligibility, and `dedup_fingerprint`. | Append-only (`BEFORE UPDATE` / `BEFORE DELETE` abort; `BEFORE INSERT` validates matchup membership & linear revision chain). |
| `outcomes` | Separate append-only outcome and correction log referencing `matchups(matchup_id)`, optional `replacement_matchup_id`, and self-referencing `supersedes_outcome_id`. | Append-only (`BEFORE UPDATE` / `BEFORE DELETE` abort; `BEFORE INSERT` validates winner membership in the matchup & linear revision chain). |

### Relationships

```text
events (1) ────────< matchups (N)
                        │
                        ├────────< forecasts (N, linear revision chain 1 -> 2 -> ...)
                        │
                        └────────< outcomes  (N, linear revision/correction chain 1 -> 2 -> ...)
```

- Optional model outputs (`method_overall_*`, `joint_a_*`/`joint_b_*`,
  `given_a_*`/`given_b_*`, `round_distance_prob`/`round_probs_json`) are explicitly
  nullable with all-or-nothing `CHECK` constraints. Unavailable outputs are stored as
  `NULL` and never fabricated.
- Probabilities are stored at full IEEE-754 double precision (`REAL` / lossless JSON for
  variable-length `round_probs_json`), never rounded display values.

---

## 3. Identity Semantics: Event, Matchup, Revision, and Submission

The ledger deliberately separates four distinct concepts of identity:

1. **Event identity (`event_id`, prefix `ev_`):**
   Derived deterministically from `(scheduled_date, event_source_ref)` when an external
   source reference (such as a Wikipedia event page) is supplied, or from
   `(scheduled_date, event_name)` otherwise. Using `event_source_ref` keeps the event
   identity stable across minor headline title edits on the same date. Callers may also
   provide an explicit stable `event_id`; conflicting `scheduled_date` values for an
   existing `event_id` are rejected.

2. **Matchup identity (`matchup_id`, prefix `mu_`):**
   Derived deterministically from `(event_id, canonical_fighter_1_id, canonical_fighter_2_id)`,
   where the two resolved fighter IDs are sorted lexicographically.
   - **Fighter reversal:** Submitting `(B vs A)` instead of `(A vs B)` produces the
     exact same `matchup_id`. Original submitted corner orientation (`canonical` vs
     `reversed`) and submitted A/B fields are preserved separately on each forecast row.
   - **Card row reordering:** Card row positions and segment order are excluded from
     identity and deduplication; moving a bout up or down a fight card does not change
     `matchup_id` or create duplicate forecasts.
   - **Opponent replacement:** Replacing Fighter B with Fighter C changes the canonical
     fighter pair and creates a new `matchup_id`, while the original matchup can record
     an `opponent_replaced` outcome optionally linked to the replacement `matchup_id`.
   - **Historical training IDs:** Existing UFCStats fighter IDs (and `unk_*` historical
     IDs) are preserved verbatim. Unknown external fighters use `new_<normalized_name>`
     consistent with `src/identity.py`.

3. **Forecast revision identity (`forecast_id`, `revision_number`, `supersedes_forecast_id`):**
   Every persisted forecast state receives an immutable `forecast_id` (`fc_<uuid4>`),
   a monotonic `revision_number` (`1, 2, 3, ...`) within its `matchup_id`, and
   `supersedes_forecast_id` pointing to the immediately preceding revision (`NULL` for
   revision 1). Database constraints (`uq_forecasts_single_root`,
   `UNIQUE(supersedes_forecast_id)`, `UNIQUE(matchup_id, revision_number)`, and
   `trg_forecasts_validate_insert`) guarantee a single, unbranched linear chain per
   matchup.

4. **Submission / deduplication identity (`dedup_fingerprint`):**
   A deterministic 64-character lowercase SHA-256 over the canonicalized forecast
   content: event snapshot, matchup and submitted fighter orientation/names/resolutions/
   cohorts, bout context, **exact IEEE-754 `float.hex()`** probabilities (never rounded),
   and full model/dataset provenance.
   - **Excluded from `dedup_fingerprint`:** `forecast_id`, `recorded_at_utc`,
     `revision_number`, `supersedes_forecast_id`, and card display order.
   - **Why orientation is included in `dedup_fingerprint`:** Because full IEEE-754
     probabilities are never rounded, real symmetric `Predictor` outputs for `(A, B)` vs
     `(B, A)` can differ by 1 ULP (`~1e-16`), and each forecast row records its submitted
     corner orientation explicitly. Both orientations always share one `matchup_id`, while
     identical retries of the same orientation deduplicate cleanly.

---

## 4. Forecast and Outcome Lifecycle, Idempotency, and Revisions

### Forecasts
1. Validate inputs (identities, resolution statuses, placeholders, context, dates, aware
   UTC timestamps, provenance, probability ranges/normalization/joint-marginal-round
   consistency within `PROBABILITY_TOLERANCE = 1e-9`).
2. Generate `recorded_at_utc` internally from an injectable UTC clock.
3. Evaluate prospective eligibility and cutoff metadata.
4. Acquire a `BEGIN IMMEDIATE` write transaction and inspect the current head revision
   for `matchup_id`:
   - If the head row's `dedup_fingerprint` equals the submission's `dedup_fingerprint`,
     return the existing head row (`created=False, deduplicated=True`) without inserting
     a new row—even when retries occur at different timestamps or concurrently.
   - Otherwise (new matchup, changed context, changed model/data provenance, changed
     probabilities even by 1 ULP, or a revert **A → B → A** back to an earlier state
     that differs from the current head B), insert a new revision row (`revision_number + 1`,
     `supersedes_forecast_id = head.forecast_id`) and return `created=True, deduplicated=False`.

### Outcomes
Outcomes are stored in a separate append-only `outcomes` table linked by `matchup_id`:
- Supported statuses: `win` (with `winner_fighter_id` verified to be one of the two
  participants in `matchups`, independent of any forecast's A/B display orientation),
  `draw`, `no_contest`, `cancelled`, and `opponent_replaced` (optionally referencing
  `replacement_matchup_id`).
- Optional `outcome_method` (`KO/TKO`, `SUB`, `DEC`, `DQ`, `OTHER`) and `end_round`
  (`1..5`) are supported for completed fights and disallowed for `cancelled` /
  `opponent_replaced`.
- Every outcome stores an internally generated UTC `recorded_at_utc` and a required
  `source_ref`, plus optional `correction_reason` and `notes`.
- Repeated identical outcome submissions match the head outcome's `dedup_fingerprint`
  and are idempotent.
- Corrections (for example, a win later overturned to a no contest, or a corrected winner)
  append a new revision row superseding the prior outcome while leaving all prior outcome
  rows permanently intact.

---

## 5. Prospective Eligibility, Cohorts, and Validation Policy

### Hard Rejections (`ForecastValidationError`)
Submissions are rejected and never stored when they contain:
- Missing, whitespace, duplicate, or `amb_*` fighter identities.
- `ambiguous` or `invalid` resolution statuses, or unrecognized status strings.
- Unannounced opponent placeholders (`TBD`, `TBA`, `TBC`, `To Be Determined`,
  `To Be Announced`, `To Be Confirmed`), checked on normalized names and `new_*` IDs.
- Invalid `scheduled_rounds` (only integer `3` or `5`; booleans rejected) or non-boolean
  `is_title`.
- Invalid calendar dates, timezone-naive timestamps where absolute UTC timestamps are
  required, `event_start_utc` differing from `scheduled_date` by more than 1 calendar day,
  or `predictor_as_of_date < latest_historical_fight_date`.
- Missing required model or dataset provenance fields, or malformed SHA-256 digests.
- Non-finite (`NaN`, `±Inf`), boolean, string, or out-of-range (`< 0` or `> 1`)
  probabilities, failed normalization, or inconsistent joint/marginal/conditional/round
  distributions exceeding `PROBABILITY_TOLERANCE = 1e-9`.

### Fighter and Matchup Cohorts
- `known_with_history`: known UFCStats fighter (`exact`, `alias`, `inferred`, or `manual`)
  with `prior_fights >= 1`.
- `known_zero_history`: known UFCStats fighter in `fighters.parquet` with `prior_fights == 0`.
  Preserved distinctly from unknown external fighters.
- `unknown_external`: fighter not found in UFCStats (`status = unknown`,
  `fighter_id = new_<normalized_name>`, `prior_fights == 0`), segregated into an explicit
  separate `matchup_cohort = 'unknown_external'`.

### Prospective Eligibility Cutoffs and Leakage Exclusions
A valid forecast is stored with `eligibility_status = 'prospective_eligible'` **only**
when **all** temporal integrity rules pass; otherwise it is stored with
`eligibility_status = 'excluded'` and one or more semicolon-separated canonical reasons:

1. **Event-start cutoff (`event_start_utc`):** When a trustworthy timezone-aware
   `event_start_utc` is supplied, recording must satisfy `recorded_at_utc < event_start_utc`
   (strictly before start).
2. **Date-only conservative cutoff (`scheduled_date_prev_day_00_utc`):** When only
   `scheduled_date` is known, the cutoff is `00:00:00 UTC` on the calendar day preceding
   `scheduled_date` (`scheduled_date - 1 day`). Same-day and at-boundary forecasts without
   a verified start time are excluded (`recorded_at_or_after_cutoff`).
3. **Historical data leakage:** If `latest_historical_fight_date >= scheduled_date`, the
   forecast is marked `is_historical_replay = True` and excluded
   (`historical_data_reaches_or_exceeds_event_date`). If `predictor_as_of_date > scheduled_date`,
   it is excluded (`predictor_as_of_after_event_date`).
4. **Future-dated data or training provenance:** Forecasts with
   `latest_historical_fight_date > recorded_at_utc.date()`,
   `model_trained_at_utc > recorded_at_utc`, or `model_trained_at_utc >= eligibility_cutoff_utc`
   are excluded and can never qualify as prospective.
5. **Explicit historical replays:** Setting `is_historical_replay=True` always excludes
   the forecast; historical replays are never described as prospective (also enforced by a
   database `CHECK` constraint).

---

## 6. Model Provenance

`src/model_provenance.py` computes a deterministic full 64-character SHA-256 fingerprint
over the canonical prediction artifact tuple:

1. `model.joblib` (required)
2. `method_model.joblib` (optional)
3. `round_split.json` (optional)
4. `model_metadata.json` (optional at low-level hash; required metadata fields enforced on submission)

### Unambiguous Framing
Each artifact is streamed into SHA-256 with a versioned domain header
(`gidigbo-model-artifacts-v1\x00`), explicit UTF-8 byte length for its filename
(`NAME:<len>:<name>\x00`), and either:
- `PRESENT:<size_bytes>:<raw_file_bytes>\x00END\x00` (with mid-read size verification), or
- `ABSENT:0:\x00END\x00` for missing optional artifacts.

Because missing artifacts use a distinct framing tag and length-prefixed boundaries, a
present file containing literal bytes such as `b"missing"` can never collide with an
absent optional file, and filenames can never bleed into file content.

### Preventing Silent Misattribution
`collect_model_provenance(models_dir, predictor=...)` captures a frozen `ModelProvenance`
snapshot (including the per-file `ArtifactDigest` manifest) and verifies that the loaded
predictor's `model.kind`, `method_model`, and `round_split` presence match disk at load
time. `verify_model_provenance(provenance, models_dir)` detects any later on-disk
modification, addition, or removal. `ForecastLedger` persists the explicit snapshot bound
to the prediction rather than re-reading `models/` on write.

---

## 7. Backup and Recovery Considerations

Because the ledger uses SQLite Write-Ahead Logging (`WAL`), active database state may be
split across `forecasts.sqlite3`, `forecasts.sqlite3-wal`, and `forecasts.sqlite3-shm`:

- **Do not back up a live ledger by copying only the main `.sqlite3` file** while writers
  or readers may be active—copying without the `-wal` file or mid-checkpoint can produce a
  corrupt or incomplete snapshot.
- **Safe online backups:** Use SQLite's online backup API (`sqlite3.Connection.backup()`)
  or `VACUUM INTO '<backup_path>'`, which produce a single self-contained, transactionally
  consistent database file without blocking readers.
- **Cold backups:** Only copy the file directly when no process holds an open connection
  and after a full WAL checkpoint (`PRAGMA wal_checkpoint(TRUNCATE)`).
- **Restore verification:** After restoring a backup, instantiate `ForecastLedger(path)`
  and run `ledger.schema_version()` and `PRAGMA integrity_check` to confirm schema
  compatibility and database integrity before resuming writes.

---

## 8. Concurrency Limitations

- **Single-writer model:** SQLite allows concurrent readers alongside one writer in WAL
  mode, serializing writers via `BEGIN IMMEDIATE` and `PRAGMA busy_timeout = 30000` (with
  bounded retry on transient busy lock acquisition). This safely handles local
  multi-threaded or multi-process retries on a single machine.
- **Not designed for high-write distributed workloads:** High-frequency concurrent write
  storms from many processes will queue on the single writer lock and eventually raise
  `sqlite3.OperationalError` if lock wait exceeds the timeout.
- **Local filesystems only:** SQLite WAL mode uses shared memory (`-shm`) and POSIX/OS
  file locks that are **not** safe across network filesystems (NFS, SMB/CIFS, FUSE cloud
  mounts). Always keep the ledger on a local disk.

---

## 9. Local Clock and Tampering Limitations

The ledger is an **audit-friendly local engineering record**, not a cryptographic
notary or tamper-proof commitment scheme:

- **No cryptographic proof of forecast timing:** `recorded_at_utc` comes from the local
  machine's system clock (or an injected clock in tests). Anyone with administrative or
  shell control over the host can set the system clock backward or supply a synthetic
  clock. Do **not** present local ledger timestamps as cryptographic proof that a forecast
  was generated prior to an event.
- **Local tampering:** SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers block
  accidental mutation or deletion through normal SQL statements, and SHA-256 digests
  ensure deterministic provenance and retry deduplication. However, a local user with
  write access to the database file can open it directly, drop triggers, edit bytes, or
  replace the SQLite file altogether.
- **Independent timing attestation (out of scope for M5A.1):** Proving pre-event timing
  to skeptical third parties requires publishing hashes or records to an external,
  independently timestamped append-only service (for example, signed Git commits pushed
  before the event, RFC 3161 timestamps, or an externally operated ledger).

---

## 10. Local vs. Hosted Persistence Separation

- **Local persistence (M5A.1):** `data/local/forecasts.sqlite3` is explicitly local and
  ignored by Git. It works offline on a developer workstation using only Python's
  standard library.
- **Hosted persistence (deferred):** Cloud deployments such as Streamlit Community Cloud
  use ephemeral container filesystems that reset on redeploy or sleep and cannot reliably
  host a durable local SQLite file across restarts or replicas. Enabling prospective
  ledger persistence in a hosted deployment requires a separate architectural decision
  (for example, a managed external relational database with authenticated server-side
  timestamps and clear multi-user write policies).
