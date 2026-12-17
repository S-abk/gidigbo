# Prospective Forecast Ledger (M5A.1, M5A.2a & M5A.2b)

This document describes Gidigbo's standalone, opt-in SQLite prospective forecast ledger
implemented in [`src/forecast_ledger.py`](../src/forecast_ledger.py),
[`src/model_provenance.py`](../src/model_provenance.py), load-time predictor
provenance binding in [`src/predict.py`](../src/predict.py), the opt-in local
forecast recording and read-only history UI in [`src/local_ledger.py`](../src/local_ledger.py)
and [`app.py`](../app.py), and the local-only outcome settlement and correction workflow in
[`src/outcome_settlement.py`](../src/outcome_settlement.py) and
[`src/outcome_settlement_ui.py`](../src/outcome_settlement_ui.py).

The ledger records pre-event fight forecasts and post-event outcomes in an append-only
SQLite database so prospective model performance can later be audited without relying on
historical backtests or silent overwrites.

> **Scope note (M5A.1 + M5A.2a + M5A.2b):** M5A.1 provides the core append-only SQLite
> storage, validation, load-time model provenance binding, and outcome-recording layer
> (schema v2). M5A.2a adds opt-in local Streamlit forecast recording (with explicit
> initialization, snapshot-bound preview/confirmation, atomic batch writes, and optimistic
> concurrency) plus a read-only local **Forecast History** view. M5A.2b adds the opt-in
> local **Outcome Settlement** workflow, temporal safeguards, optimistic concurrency for
> outcome writes, append-only corrections, and paginated outcome audit history on schema v2.
> Read-only prospective forecast evaluation (M5B.1) and the local **Forecast Performance**
> dashboard tab (M5B.2) are documented in
> [`docs/prospective-evaluation.md`](prospective-evaluation.md); hosted persistence remains
> deferred to subsequent milestones.

---

## 1. Database Location, Initialization, and Schema Versioning

- **Opt-in persistence:** Importing `src.forecast_ledger` or `src.model_provenance`,
  instantiating `ForecastLedger(db_path)`, or starting the Streamlit app (`app.py`)
  never creates directories or database files.
- **Default local path:** `data/local/forecasts.sqlite3` (`DEFAULT_LEDGER_PATH`).
  Callers may supply any filesystem path (tests use temporary paths exclusively).
- **Explicit initialization:** Call `ledger.initialize()` to create the parent directory
  and SQLite database, enable WAL mode (`PRAGMA journal_mode = WAL`) and full durability
  (`PRAGMA synchronous = FULL`), apply the v2 schema and triggers, and record schema
  version `2` in both `schema_meta` and `PRAGMA user_version`.
- **Repeatable & migration-aware:** Calling `initialize()` on an already-initialized v2
  database is a safe no-op that verifies all tables and integrity triggers remain intact.
  - **v1 → v2 migration:** Existing initialized v1 databases are detected explicitly.
    Direct read/write operations on an un-migrated v1 database raise `SchemaVersionError`
    instructing callers to run `initialize()`. Calling `initialize()` runs inside a single
    `BEGIN IMMEDIATE` transaction that:
    1. Validates every existing historical forecast using the current v2 payload and
       eligibility rules (`_validate_forecast_payload` and `_evaluate_forecast_eligibility`)
       plus existing `outcomes.replacement_matchup_id` links.
    2. **Rejects migration** with an actionable `SchemaVersionError` naming every affected
       `forecast_id` and violation reason if any invalid historical forecast would
       otherwise fail v2 structural checks or retain `prospective_eligible` status (for
       example, empty/malformed manifests, impossible training-vs-cutoff chronology, or
       contradictory conditional/overall probabilities). Existing immutable rows are never
       silently rewritten or deleted; on rejection, the transaction rolls back completely,
       preserving schema version `1`, v1 triggers, forecasts, and outcomes intact.
    3. On clean validation, upgrades the `BEFORE INSERT` anti-replace and
       replacement-matchup triggers and bumps `schema_meta` and `PRAGMA user_version` to
       `2` while preserving all historical records and post-migration idempotent retries.
- **Forward-version safety:** Opening or initializing a database whose `schema_version`
  or `PRAGMA user_version` exceeds `SCHEMA_VERSION` (`2`) fails loudly with
  `UnsupportedSchemaVersionError` without modifying the file. Calling read or write
  methods on a missing or uninitialized database fails with `LedgerNotInitializedError`.
- **Git hygiene:** `.gitignore` excludes `data/local/` and all `*.sqlite`, `*.sqlite3`,
  `-journal`, `-wal`, and `-shm` files so local ledgers are never committed accidentally.

---

## 2. Schema, Relationships, and Append-Only Protections

Every ledger-owned connection executes:
- `PRAGMA foreign_keys = ON`
- `PRAGMA recursive_triggers = ON`
- `PRAGMA busy_timeout = 30000`

All SQL queries use bound parameters inside explicit transactions (`BEGIN IMMEDIATE` for
writes, `BEGIN` for consistent reads).

| Table | Purpose | Database-Level Immutability |
|---|---|---|
| `schema_meta` | Singleton row (`id = 1`) storing `schema_version`, `created_at_utc`, `updated_at_utc`. | Validated on every open/transaction. |
| `events` | Canonical event registry keyed by `event_id` (`event_name`, `scheduled_date`, optional `event_start_utc`, optional `event_source_ref`). | `BEFORE UPDATE`, `BEFORE DELETE`, and `BEFORE INSERT` anti-replace triggers (blocks `rowid` and `event_id` replacement). |
| `matchups` | Order-independent bout identity keyed by `matchup_id`, referencing `events(event_id)` with `UNIQUE(event_id, canonical_fighter_1_id, canonical_fighter_2_id)` and `CHECK(canonical_fighter_1_id < canonical_fighter_2_id)`. | `BEFORE UPDATE`, `BEFORE DELETE`, and `BEFORE INSERT` anti-replace triggers (blocks `rowid`, `matchup_id`, and `(event_id, c1, c2)` replacement). |
| `forecasts` | Append-only forecast revisions referencing `events(event_id)`, `matchups(matchup_id)`, and self-referencing `supersedes_forecast_id`. | `BEFORE UPDATE`, `BEFORE DELETE`, and `BEFORE INSERT` triggers blocking `rowid`/PK/UNIQUE/root/`supersedes_forecast_id` replacement, enforcing matchup membership and strict linear revision chains with distinct consecutive fingerprints. |
| `outcomes` | Separate append-only outcome and correction log referencing `matchups(matchup_id)`, optional `replacement_matchup_id`, and self-referencing `supersedes_outcome_id`. | `BEFORE UPDATE`, `BEFORE DELETE`, and `BEFORE INSERT` triggers blocking `rowid`/PK/UNIQUE/root/`supersedes_outcome_id` replacement, enforcing winner membership, replacement-matchup validity, and strict linear chains. |

### Why `BEFORE INSERT` Anti-Replace Protections Matter
In SQLite, `PRAGMA recursive_triggers` defaults to `OFF` (`0`) on independent connections,
which causes `INSERT OR REPLACE` / `REPLACE INTO` to bypass `DELETE` triggers during
primary-key or unique-constraint conflict resolution. Schema v2 therefore enforces
collision checks inside `BEFORE INSERT` triggers on `events`, `matchups`, `forecasts`,
and `outcomes` (using `RAISE(ABORT, ...)`), which execute **before** SQLite's conflict
deletion even on independent connections with default settings. Enabling
`PRAGMA recursive_triggers = ON` on ledger-owned connections provides additional
defense in depth without relying exclusively on connection-local settings.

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
   revision 1). Unique indexes and `BEFORE INSERT` triggers guarantee a single,
   unbranched linear chain per matchup.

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

## 4. Forecast and Outcome Lifecycle, Authoritative Timestamps, and Revisions

### Forecasts
1. **Pre-lock validation:** Validate all non-temporal inputs (identities, resolution
   statuses, placeholders, context, dates, aware UTC timestamps, manifest completeness
   and consistency, probability distributions, and deterministic `dedup_fingerprint`)
   **outside** the SQLite write lock so invalid submissions fail immediately without
   blocking concurrent writers.
2. **Acquire `BEGIN IMMEDIATE` write transaction:** Inspect schema version, check event
   date consistency, and read the current head revision for `matchup_id`:
   - **Idempotent retry:** If the head row's `dedup_fingerprint` matches, return the
     existing head row (`created=False, deduplicated=True`) with its **original
     `recorded_at_utc`** and eligibility unchanged.
   - **New revision (including legitimate A → B → A reverts):** Generate the
     **authoritative `recorded_at_utc` inside the acquired write transaction** from the
     UTC clock, evaluate prospective eligibility from that post-lock timestamp, insert
     missing `events`/`matchups` rows (plain `INSERT`, never `OR REPLACE`), and append
     the new revision row (`revision_number + 1`, `supersedes_forecast_id = head.forecast_id`).
     Generating `recorded_at_utc` inside the write lock prevents a submission that began
     before cutoff—but waited on a lock past cutoff—from being stamped pre-cutoff.

### Outcomes
Outcomes are stored in a separate append-only `outcomes` table linked by `matchup_id`:
- Supported statuses: `win` (with `winner_fighter_id` verified to be one of the two
  participants in `matchups`, independent of display orientation), `draw`, `no_contest`,
  `cancelled`, and `opponent_replaced`.
- **Opponent replacement validation:** `replacement_matchup_id` may be omitted (`None`)
  when the replacement matchup has not been recorded yet. When supplied, both Python
  validation and the SQLite `BEFORE INSERT` trigger require that `replacement_matchup_id`
  refer to an existing **distinct** matchup belonging to the **same `event_id`** and
  sharing **exactly one** fighter identity (compared independently of orientation).
  Unrelated matchups and same-pair or cross-event matchups are rejected.
- Optional `outcome_method` (`KO/TKO`, `SUB`, `DEC`, `DQ`, `OTHER`) and `end_round`
  (`1..5`) are supported for completed fights and disallowed for `cancelled` /
  `opponent_replaced`.
- Every new outcome generates its authoritative `recorded_at_utc` inside the acquired
  `BEGIN IMMEDIATE` write transaction and requires a non-empty `source_ref`, plus
  optional `correction_reason` and `notes`.
- Repeated identical outcome submissions match the head outcome's `dedup_fingerprint`
  and are idempotent (preserving the original timestamp).
- Corrections append a new revision row superseding the prior outcome while leaving all
  prior outcome rows permanently intact.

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
- Missing required model or dataset provenance fields, malformed SHA-256 digests, empty
  or incomplete artifact manifests, missing mandatory `model.joblib`, duplicate/unexpected
  manifest entries, malformed per-artifact digests/sizes, non-`None` metadata on absent
  optional artifacts, or contradictory manifest presence vs. supplied optional method or
  round predictions.
- Non-finite (`NaN`, `±Inf`), boolean (including NumPy `np.bool_`), string, or
  out-of-range (`< 0` or `> 1`) probabilities, failed normalization, or inconsistent
  distributions exceeding `PROBABILITY_TOLERANCE = 1e-9`:
  - `prob_a + prob_b == 1`
  - `sum(joint_a) == prob_a`, `sum(joint_b) == prob_b`, `joint_a[m] + joint_b[m] == method_overall[m]`
  - `prob_a * given_a_wins[m] == joint_a[m]` and `prob_b * given_b_wins[m] == joint_b[m]`
  - `prob_a * given_a_wins[m] + prob_b * given_b_wins[m] == method_overall[m]` (enforced
    even when `joint_a` and `joint_b` are omitted, without fabricating missing joint rows)
  - `sum(round_probs) + round_distance_prob == 1` and `round_distance_prob` consistent
    with every derivable `P(DEC)` source present (`method_overall['DEC']`,
    `joint_a['DEC'] + joint_b['DEC']`, and `prob_a * given_a_wins['DEC'] + prob_b * given_b_wins['DEC']`).

### Fighter and Matchup Cohorts
- `known_with_history`: known UFCStats fighter (`exact`, `alias`, `inferred`, or `manual`)
  with `prior_fights >= 1`.
- `known_zero_history`: known UFCStats fighter in `fighters.parquet` with `prior_fights == 0`.
  Preserved distinctly from unknown external fighters.
- `unknown_external`: fighter not found in UFCStats (`status = unknown`,
  `fighter_id = new_<normalized_name>`, `prior_fights == 0`), segregated into an explicit
  separate `matchup_cohort = 'unknown_external'`.

### Prospective Eligibility Cutoffs and Chronology Exclusions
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
4. **Impossible or future-dated training/data chronology:**
   - If `model_trained_at_utc` is supplied and `model_trained_at_utc.date() < latest_historical_fight_date`
     (impossible for Gidigbo's pinned training pipeline where models and datasets are
     released together; for example a 2025 training timestamp paired with a December 2026
     historical cutoff), the forecast is excluded (`model_trained_before_historical_data_cutoff`).
     When `model_metadata.json` itself contains contradictory chronology,
     `collect_model_provenance` rejects it outright (`ModelProvenanceError`).
   - Missing optional `model_trained_at_utc` (`None`) remains valid and is preserved as `None`.
   - Forecasts with `latest_historical_fight_date > recorded_at_utc.date()`,
     `model_trained_at_utc > recorded_at_utc`, or `model_trained_at_utc >= eligibility_cutoff_utc`
     are excluded and can never qualify as prospective.
5. **Explicit historical replays:** Setting `is_historical_replay=True` always excludes
   the forecast; historical replays are never described as prospective (also enforced by a
   database `CHECK` constraint).

---

## 6. Model Provenance and Load-Time Binding Lifecycle

`src/model_provenance.py` computes a deterministic full 64-character SHA-256 fingerprint
over the canonical prediction artifact tuple:

1. `model.joblib` (mandatory, non-empty)
2. `method_model.joblib` (optional)
3. `round_split.json` (optional)
4. `model_metadata.json` (optional at low-level hash; required metadata fields enforced on submission)

### Unambiguous Framing
Each artifact is encoded into SHA-256 with a versioned domain header
(`gidigbo-model-artifacts-v1\x00`), explicit UTF-8 byte length for its filename
(`NAME:<len>:<name>\x00`), and either:
- `PRESENT:<size_bytes>:<raw_file_bytes>\x00END\x00`, or
- `ABSENT:0:\x00END\x00` for missing optional artifacts.

A present file containing literal bytes such as `b"missing"` can never collide with an
absent optional file, and filenames can never bleed into file content.

### Load-Time Binding vs. Standalone Artifact Collection
Gidigbo distinguishes two explicit provenance modes:

1. **Load-time bound predictor provenance (preferred whenever a `Predictor` is loaded):**
   - `Predictor(model_path=..., data_dir=...)` reads the artifact tuple once from
     `model_path.parent` via `load_model_artifacts_snapshot`, hashes those **exact
     in-memory bytes** before deserializing `model.joblib`, `method_model.joblib`,
     `round_split.json`, and `model_metadata.json`, and binds immutable
     `predictor.models_dir`, `predictor.data_dir`, `predictor.artifact_fingerprint`,
     `predictor.artifact_manifest`, and `predictor.provenance` (including the load-time
     `data_source_commit`, `latest_historical_fight_date`, and `predictor_as_of_date`).
   - `get_predictor_provenance(predictor, verify_disk=True)` verifies on-disk model
     artifacts in `models_dir` and live predictor state against that load-time binding,
     and returns the immutable load-time `ModelProvenance`—preserving the predictor's
     original dataset commit even if `SOURCE_COMMIT` changes on disk afterward.
     Passing `verify_disk=False` returns the load-time binding without re-hashing disk.
   - `collect_model_provenance(models_dir, predictor=predictor, ...)` verifies both model
     artifacts in `models_dir` and dataset/metadata attribution (`data_dir`, defaulting to
     `predictor.data_dir`, plus any explicit overrides such as `data_source_commit`,
     `latest_historical_fight_date`, `predictor_as_of_date`, `model_trained_at_utc`,
     `model_type`, `model_version`, or `app_git_revision`) against the bound predictor.
     Any model drift, changed on-disk `SOURCE_COMMIT`, or conflicting override raises
     `ModelProvenanceMismatchError`; when everything matches, the existing immutable
     `predictor.provenance` is returned directly without rebinding.
   - To record forecasts from updated model artifacts or a refreshed processed dataset,
     callers must instantiate a **new** `Predictor` so in-memory predictions and
     bound provenance come from the same loaded files.

2. **Standalone artifact collection (`collect_model_provenance` with `predictor=None`):**
   - Used for offline inspection, auditing, or CLI/tooling checks when no `Predictor`
     instance is loaded. Reads `models_dir` and `data_dir` (default `PROCESSED_DIR`) from
     disk, validates manifest/chronology rules, and constructs a fresh `ModelProvenance`.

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
  bounded retry on transient busy lock acquisition). Non-temporal validation executes
  before acquiring the write lock, and authoritative timestamps are stamped inside the
  acquired write transaction.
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
- **Privileged database owners / local tampering:** Database-level `BEFORE UPDATE`,
  `BEFORE DELETE`, and `BEFORE INSERT` anti-replace triggers protect against accidental
  mutation, deletion, or `INSERT OR REPLACE` overwrites via normal SQL statements (even
  on independent connections with default settings), and SHA-256 digests ensure
  deterministic provenance and retry deduplication. However, a privileged local user with
  filesystem write access to the database file can deliberately drop triggers, modify the
  schema, edit raw bytes, or replace the SQLite file altogether.
- **Independent timing attestation (out of scope for M5A.1):** Proving pre-event timing
  to skeptical third parties requires publishing hashes or records to an external,
  independently timestamped append-only service (for example, signed Git commits pushed
  before the event, RFC 3161 timestamps, or an externally operated ledger).

---

## 10. Local vs. Hosted Persistence Separation

- **Local persistence (M5A.1 & M5A.2a):** `data/local/forecasts.sqlite3` is explicitly
  local and ignored by Git. It works offline on a developer workstation using only
  Python's standard library.
- **Hosted persistence (deferred):** Cloud deployments such as Streamlit Community Cloud
  use ephemeral container filesystems that reset on redeploy or sleep and cannot reliably
  host a durable local SQLite file across restarts or replicas. Leave
  `GIDIGBO_ENABLE_LOCAL_LEDGER` unset on hosted deployments; the app runs in its standard
  five-tab mode with zero database access. Enabling prospective ledger persistence in a
  hosted deployment requires a separate architectural decision (for example, a managed
  external relational database with authenticated server-side timestamps and clear
  multi-user write policies).

---

## 11. Local Streamlit Recording and Read-Only History UI (M5A.2a)

### Feature Activation and Local-Only Trust Boundary
- **Disabled by default:** Local ledger UI features are completely inactive unless the
  server environment explicitly sets `GIDIGBO_ENABLE_LOCAL_LEDGER=1` (accepted explicit
  enable tokens: `1`, `true`, `yes`, `on`; all other or unset values remain disabled).
- **Zero DB access when disabled:** When disabled, `app.py` preserves its exact five-tab
  experience and never initializes, opens, reads, or writes a forecast database.
- **Server-side path only (never browser-editable):** By default the UI uses
  `data/local/forecasts.sqlite3` (`DEFAULT_LEDGER_PATH`). For isolated local development
  or testing, set `GIDIGBO_LOCAL_LEDGER_PATH=/path/to/ledger.sqlite3` in the server
  environment. `:memory:` is rejected and no browser input can choose or alter the
  database path.
- **Local-only trust boundary:** The UI is intended strictly for a trusted local machine.
  Recording timestamps come from the host clock, and filesystem access rests with the
  local OS user.

### Explicit Database Initialization and Migration
- **No silent database creation:** Enabling `GIDIGBO_ENABLE_LOCAL_LEDGER=1` and starting
  Streamlit, switching tabs, loading fight cards, or editing widgets never creates a
  database file or parent directory.
- **Explicit initialization:** When the database is missing or empty, both **Upcoming
  Card** and **Forecast History** display an explicit **Initialize local forecast
  ledger** button that invokes `ForecastLedger.initialize()`.
- **Explicit migration:** Existing schema v1 databases are detected without modifying the
  file and require clicking **Migrate local forecast ledger (v1 → v2)** explicitly. If any
  historical row fails v2 integrity/eligibility checks, migration rolls back completely
  with actionable diagnostics and preserves the v1 database intact.
- **No silent reset or deletion:** Inaccessible, corrupt, foreign, tampered, or newer
  unsupported-version databases produce actionable errors without ever recreating,
  resetting, or deleting the file.

### Structured Recording Workflow, Preview, and Confirmation Semantics
1. **Single inference & structured snapshots:** On the **Upcoming Card** tab,
   `evaluate_card_predictions()` runs `Predictor.predict_ids()` once per predictable bout
   and preserves the complete structured output (fighter resolutions, prior fight counts,
   resolved bout context, full-precision win/method/joint/conditional/round probabilities,
   and bound predictor provenance). Display strings and rounded table values are never
   parsed, unavailable optional outputs remain `None`, and no second inference is run to
   build recording snapshots.
2. **Distinguishing predictable, recordable, and eligible bouts:**
   - **Predictable:** Both fighters resolved or mapped as unknown external (`new_*`) with
     distinct IDs.
   - **Recordable:** Predictable, passes full ledger payload & provenance validation, and
     not a suppressed identical duplicate card row. Blocked bouts (ambiguous, invalid,
     placeholder `TBD`/`TBA`/`TBC`, duplicate fighter ID, invalid payload/provenance, or
     identical repeated card row) remain visible with explicit explanations and are never
     recorded.
   - **Prospectively eligible:** Valid pre-cutoff forecasts with leakage-safe data/model
     chronology. Valid late or excluded snapshots may still be recorded with their
     `excluded` status after clear warning and confirmation.
   - **Unknown-external cohort:** Fighters absent from UFCStats are segregated in the
     `unknown_external` cohort and explicitly separated from the primary evaluation cohort
     (`known_with_history` / `known_zero_history`).
3. **Stable selection keys and two-step preview/confirmation:**
   - Selection checkboxes are keyed by order-independent, event-scoped bout slot keys
     (never DataFrame row indices) and support single-bout, multi-bout, and **Select all
     recordable** selection.
   - Clicking **Preview forecast recording** positively verifies on-disk model artifacts
     and the processed dataset `SOURCE_COMMIT` marker via `verify_predictor_for_recording()`,
     checks current ledger heads for the selected matchups, and displays event metadata,
     fighter resolution statuses, probabilities, context, cutoff UTC/source, expected
     eligibility, exclusion warnings, cohort segregation, model fingerprint/dataset
     attribution, and expected ledger action (`New`, `Revision`, or `Duplicate`).
   - **Duplicate eligibility semantics:** When a selected bout matches the current head
     revision's `dedup_fingerprint`, the preview displays the **existing persisted**
     eligibility status, original UTC recording timestamp, and original exclusion reasons,
     counts it accurately in preview summary totals, and states clearly that no new
     revision will be created. Retrying a previously eligible duplicate after the cutoff
     does not trigger a misleading exclusion warning or a bogus eligibility-change warning
     on commit.
   - **Provisional vs. authoritative eligibility for new/revised forecasts:** For genuinely
     new forecasts and revisions, preview eligibility is explicitly labelled as provisional.
     Authoritative `recorded_at_utc` and final eligibility are always determined inside the
     SQLite write transaction at commit time. If eligibility changes between preview and
     commit (for example, crossing the eligibility cutoff), the persisted result summary
     highlights the exact change.
4. **Snapshot & strict recording-time dataset/model provenance safety:**
   - Each pending preview is bound to a deterministic SHA-256 card snapshot digest,
     selected submission digest, ledger configuration key, and load-time `ModelProvenance`.
   - Streamlit `on_click` callbacks never commit forecasts. Pending previews are
     automatically invalidated (writing zero rows) if the event, card content, opponent,
     manual fighter resolution, bout context, probabilities, selection, or ledger
     configuration changes, or if card loading fails or returns empty.
   - During preview and again immediately before committing, `verify_predictor_for_recording()`
     requires **positive dataset source verification**: a readable, regular, valid UTF-8,
     non-empty, well-formed `SOURCE_COMMIT` file in the loaded predictor's `data_dir`
     matching its bound `data_source_commit`, alongside verified on-disk model artifacts via
     `collect_model_provenance()`. Missing, empty, whitespace-only, invalid UTF-8,
     unreadable, malformed, or mismatched markers raise controlled `ModelProvenanceError` /
     `ModelProvenanceMismatchError` errors, clear any pending confirmation, display an
     actionable message, and leave the existing database completely untouched.

### Atomic Batch Recording, Deduplication, and Optimistic Concurrency
- `ForecastLedger.record_forecasts_batch(submissions, expected_head_forecast_ids=...)`
  reuses the same internal transaction-aware insertion helper as `record_forecast()`,
  validating all submissions before acquiring a single `BEGIN IMMEDIATE` write
  transaction and stamping one authoritative transaction-time UTC timestamp across all
  newly created rows in the batch.
- **All-or-nothing atomicity:** Any validation failure, stale-revision conflict,
  integrity error, or unexpected storage failure rolls back every newly inserted row in
  the batch while preserving all previously committed rows.
- **Duplicate matchups:** Conflicting submissions for the same `matchup_id` within one
  batch are rejected pre-lock. Identical repeated card rows are suppressed in the UI and
  deduplicated safely in the ledger without creating duplicate rows or revisions.
- **Optimistic concurrency protection:** Previews capture each selected matchup's head
  `forecast_id` (or `None`). If another session writes a materially different revision
  before confirmation, `record_forecasts_batch()` raises `StaleRevisionConflictError` and
  rolls back the batch rather than silently creating an unintended superseding revision.
  Existing identical submissions still deduplicate cleanly, and intentional A → B → A
  reversions succeed once confirmed from a fresh preview.
- **Safe reruns:** Pending confirmation state is cleared immediately after a successful
  commit, and the persisted result summary renders directly from committed ledger records,
  preventing repeated writes on double clicks, ordinary Streamlit reruns, or tab switches.

### Read-Only Forecast History
- Accessible via the **Forecast History** tab only when local ledger functionality is
  explicitly enabled.
- Handles an empty ledger gracefully, preserves historical snapshots verbatim, and uses
  deterministic ordering (`recorded_at_utc DESC, scheduled_date DESC, event_id ASC,
  matchup_id ASC, revision_number DESC, forecast_id ASC`) with bounded pagination (25 / 50 /
  100 rows per page).
- Supports filtering by event, fighter name/ID, eligibility status, matchup cohort, and
  revision scope (`All revisions`, `Current only`, `Superseded only`), accurately
  computing current-vs-superseded status against each matchup's true head revision even
  when filtered.
- **Bounded matchup revision navigation:** Inspecting a multi-revision matchup queries its
  revision history at the SQLite level via `query_forecast_history(matchup_id=..., limit=...,
  offset=...)` in deterministic newest-revision-first order (`revision_number DESC,
  forecast_id ASC`) with selectable page sizes (10 / 25 / 50 revisions per page). The full
  revision chain is never loaded into memory merely to render one page, true current vs.
  superseded status is computed independently of the visible page, and invalid or previous
  page selections reset automatically when the inspected matchup changes.
- Exposes no direct SQL input, no editable database path, no destructive controls, and no
  prospective performance analytics (deferred to M5B).

---

## 12. Local Outcome Settlement and Corrections (M5A.2b)

Outcome settlement and corrections are implemented in [`src/outcome_settlement.py`](../src/outcome_settlement.py)
(UI-independent business rules, preview binding, and commit orchestration),
[`src/outcome_settlement_ui.py`](../src/outcome_settlement_ui.py) (Streamlit interface),
and backwards-compatible concurrency, temporal, validation, and bounded-query extensions
in [`src/forecast_ledger.py`](../src/forecast_ledger.py) on **schema version 2** (no
schema migration required).

### Local-Only Workflow and Activation
- **Disabled by default:** The **Outcome Settlement** tab appears only when
  `GIDIGBO_ENABLE_LOCAL_LEDGER` is explicitly enabled (`1`, `true`, `yes`, `on`). When
  disabled, the app runs in its standard five-tab mode with zero SQLite access.
- **Requires an initialized, valid schema v2 ledger:** Opening or navigating the
  **Outcome Settlement** tab never creates, initializes, or migrates a database file. If
  the configured ledger is missing, empty, at schema v1, corrupt, unsupported, or
  inaccessible, the tab displays an actionable message without altering any file.
- **No external network calls:** Outcome settlement is strictly manual and local; Gidigbo
  never scrapes live results, runs background polling jobs, or fetches external data to
  settle outcomes.
- **Matchup-scoped, orientation-independent settlement:** Outcomes attach to `matchup_id`
  across **all** forecast revisions for that matchup, independent of fighter corner
  orientation (`canonical` vs `reversed`). Winners are resolved exclusively by stable
  `fighter_id` and displayed alongside human-readable fighter names. The UI never
  preselects an outcome status or winner, and never creates one outcome per forecast
  revision.

### Pending vs. Completed, Cancelled, and Replaced Matchups
The settlement workflow explicitly separates four operational states for every recorded
matchup:

| Category | Meaning | Current `outcome_status` |
|---|---|---|
| **Pending** | Recorded matchup with no outcome row yet. Eligible for initial settlement. | None |
| **Completed** | The scheduled bout took place and produced a competitive outcome. | `win`, `draw`, `no_contest` |
| **Cancelled** | The bout was called off and did not take place. | `cancelled` |
| **Opponent replaced** | One participant was replaced, creating a different matchup. | `opponent_replaced` |

Event summaries and filters distinguish pending matchups from settled matchups (`All
matchups`, `Pending only`, `Settled only`) and separate completed bouts from cancelled
and opponent-replaced bouts so downstream evaluation never conflates non-occurring fights
with competitive outcomes.

### Supported Outcomes, Methods, Rounds, and Validation Rules
Validation is enforced in both `OutcomeSettlementService` and `ForecastLedger.record_outcome()`,
never solely through disabled UI controls:

- **`win`:** Requires `winner_fighter_id` matching one of the two canonical participants
  in `matchups`. Optional `outcome_method` in `{KO/TKO, SUB, DEC, DQ, OTHER}` and optional
  `end_round` within `1..scheduled_rounds` (from the matchup's latest forecast revision:
  `3` or `5`). Supplying `end_round` on a `win` requires selecting `outcome_method`.
  For `outcome_method = 'DEC'`, `end_round` must be at least `(scheduled_rounds // 2) + 1`
  (round `2` or `3` for 3-round bouts; round `3`, `4`, or `5` for 5-round bouts), allowing
  both full-distance decisions and rare MMA technical decisions while rejecting impossible
  round-1 decisions or rounds exceeding `scheduled_rounds`.
- **`draw`:** `winner_fighter_id` and `replacement_matchup_id` must be `None`. Optional
  `outcome_method` must be `DEC`, `OTHER`, or `None` (`KO/TKO`, `SUB`, and `DQ` are
  rejected). `end_round` obeys the same `scheduled_rounds` and `DEC` bounds and requires a
  method when provided.
- **`no_contest`:** `winner_fighter_id` and `replacement_matchup_id` must be `None`.
  Optional `outcome_method` must be `OTHER` or `None` (`KO/TKO`, `SUB`, `DEC`, and `DQ`
  are rejected). Optional `end_round` within `1..scheduled_rounds` is permitted even when
  `outcome_method` is omitted (e.g., an accidental foul stopping the bout in round 1).
- **`cancelled`:** `winner_fighter_id`, `outcome_method`, `end_round`, and
  `replacement_matchup_id` must all be `None`.
- **`opponent_replaced`:** `winner_fighter_id`, `outcome_method`, and `end_round` must all
  be `None`. `replacement_matchup_id` is optional (`None` when the replacement matchup has
  not yet been recorded) and, when supplied, must reference an existing **distinct**
  matchup in the **same `event_id`** sharing **exactly one** canonical fighter identity
  (enforced in Python and by the schema v2 SQLite trigger).
- **Source reference and optional notes:** Every initial settlement and every correction
  requires a meaningful nonblank `source_ref` (at least 2 characters with alphanumeric
  content, such as a UFCStats fight ID, athletic commission order, or official event URL).
  `notes` are optional.
- **Explicit operator verification (bound to current substantive inputs):** Every
  submission requires explicit operator confirmation (`verified_occurred=True`) confirming
  that a competitive bout actually occurred and its official result was verified (or that a
  cancellation/replacement was verified from the cited source). In the UI, verification is
  bound to a deterministic SHA-256 digest of all substantive settlement inputs (`event_id`,
  `matchup_id`, correction mode, status, winner, method, end round, replacement matchup,
  source reference, notes, and correction reason). Changing any substantive input
  immediately clears verification and invalidates any pending preview—requiring fresh
  explicit verification before previewing—without silently restoring verification if the
  operator switches back to an earlier value, while preserving verification across harmless
  unchanged reruns.

### Temporal Safeguards
To prevent premature settlement of competitive results (`win`, `draw`, `no_contest`),
Gidigbo evaluates temporal eligibility provisionally during preview and **authoritatively
inside the SQLite `BEGIN IMMEDIATE` write transaction** using the ledger's UTC clock
(injectable for deterministic tests):

1. **Trustworthy explicit `event_start_utc` (`explicit_event_start_utc`):** When the event
   has a valid timezone-aware `event_start_utc` within ±1 calendar day of `scheduled_date`
   and no forecast revision for the matchup contradicts it, competitive results are
   rejected strictly before `event_start_utc` (`now_utc < event_start_utc`).
2. **Date-only events (`date_only_utc_elapsed`):** When no explicit start time is recorded
   (the standard case for Wikipedia-sourced fight cards), competitive settlement is blocked
   until the scheduled calendar date has **completely elapsed in UTC**:
   `earliest_allowed_utc = (scheduled_date + 1 day) 00:00:00+00:00`. Any attempt on or
   before `scheduled_date` in UTC (including `23:59:59+00:00`) is rejected.
3. **Ambiguous, untrustworthy, or missing temporal metadata
   (`conservative_fallback_ambiguous_time`):** If `scheduled_date` is missing or
   unparseable, competitive settlement is rejected. If `event_start_utc` is malformed,
   timezone-naive, out of range (>1 day from `scheduled_date`), or contradicted across
   forecast revisions, Gidigbo falls back to the **strictest** bound:
   `max((scheduled_date + 1 day) 00:00:00+00:00, all valid explicit start timestamps)`.
4. **Forecast eligibility cutoffs are never completion timestamps:** The pre-event
   eligibility cutoff (`scheduled_date - 1 day 00:00:00+00:00`) governs forecast timing
   only and is never treated as proof that an event has started or finished.
5. **Pre-event cancellations and opponent replacements (`pre_event_non_competitive`):**
   Sourced `cancelled` and `opponent_replaced` outcomes are explicitly permitted before the
   scheduled event date or start time.

### Preview, Optimistic Concurrency, and Concurrent-Session Behavior
- **Two-step preview and confirmation:** Every settlement or correction must be previewed
  before persistence. The preview displays event/date/timing policy, matchup and stable
  fighter identities, current outcome (if any), proposed outcome (winner, method, round,
  replacement matchup, source, notes, correction reason), and expected ledger action, then
  requires explicit **Confirm** or **Cancel**.
- **Snapshot & head binding:** Creating a preview captures a consistent single-transaction
  read snapshot binding:
  - `expected_head_outcome_id` (`None` when expecting an unsettled matchup, or the exact
    prior `outcome_id` when recording a correction),
  - `expected_head_forecast_id` (the matchup's latest forecast revision),
  - when `replacement_matchup_id` is linked on an `opponent_replaced` submission, the
    linked replacement matchup's `expected_replacement_head_forecast_id` and
    `expected_replacement_head_outcome_id` (`None` when expecting a pending replacement
    matchup, or its exact current `outcome_id` when already settled/cancelled), and
  - a deterministic SHA-256 digest of all operator form inputs and ledger configuration.
- **Explicit absent expectation vs. unspecified expectation:** `ForecastLedger.record_outcome()`
  distinguishes `expected_head_outcome_id=None` and
  `expected_replacement_head_outcome_id=None` (explicitly asserting no outcome exists yet on
  the target or linked replacement matchup) from omitting the parameter (`_UNSET`,
  preserving backwards-compatible direct ledger API calls and unlinked replacement
  submissions).
- **In-transaction revalidation:** Inside `BEGIN IMMEDIATE`, `record_outcome()` rechecks
  `expected_head_outcome_id`, `expected_head_forecast_id`, and (when linked)
  `expected_replacement_head_forecast_id` and `expected_replacement_head_outcome_id`. If
  another session has settled or corrected the matchup or its linked replacement matchup—or
  appended a newer forecast revision on either—between preview and confirmation, the write
  fails cleanly with `StaleOutcomeConflictError` (or `StaleSettlementPreviewError`
  pre-lock) without writing any row or committing an outdated replacement summary. Refreshing
  the preview displays the current linked replacement status and permits legitimate
  historical replacement relationships even after the replacement bout has been cancelled or
  settled.
- **Automatic preview invalidation, fail-closed revalidation, and rerun safety:** Changing
  the selected event, matchup, filter, mode, any form input, ledger configuration, or
  underlying target/linked-replacement ledger heads automatically invalidates a pending
  preview with an actionable notice. If revalidating a pending preview encounters a ledger,
  SQLite (e.g. transient `database is locked`), or filesystem error, the UI fails closed—
  invalidating the pending preview, blocking confirmation, preserving all existing rows, and
  displaying a concise operator error without raw tracebacks so the operator can recover via
  a fresh preview once the database is available. On a successful commit, pending preview
  state is cleared before `st.rerun()`, preventing duplicate writes from double-clicks or
  ordinary Streamlit reruns.

### Append-Only Corrections and Paginated Audit History
- **Explicit initiation:** Already-settled matchups never open an editable form by default.
  The operator must click **Start outcome correction** explicitly.
- **Mandatory meaningful correction reason:** Superseding an existing outcome requires a
  meaningful nonblank `correction_reason` (at least 3 characters containing alphanumeric
  content) alongside a nonblank `source_ref`. Supplying a `correction_reason` on an initial
  outcome (rev 1) is rejected.
- **No-op correction prevention:** Corrections must change at least one substantive field
  (`outcome_status`, `winner_fighter_id`, `outcome_method`, `end_round`,
  `replacement_matchup_id`, `source_ref`, or `notes`). Varying only `correction_reason` (or
  whitespace) is rejected in both preview and the ledger write transaction so empty
  correction revisions cannot pollute the audit log.
- **Permanent preservation:** Corrections append a new revision row (`revision_number + 1`,
  `supersedes_outcome_id = previous.outcome_id`) while leaving every earlier outcome row
  and every forecast field (probabilities, timestamps, eligibility, provenance) completely
  untouched.
- **Bounded audit history:** Outcome and correction history is queried at the SQLite level
  via `ForecastLedger.query_outcome_history(matchup_id, limit=..., offset=...)` in
  newest-revision-first order (`revision_number DESC, outcome_id ASC`), displaying revision
  number, current/superseded state, recorded UTC timestamp, result, winner, source,
  correction reason, and superseded outcome reference without loading unbounded chains.

### Post-Settlement Backup Recommendation
After recording or correcting outcomes, create a consistent online backup of the local
SQLite ledger before closing or upgrading the workstation—using `sqlite3.Connection.backup()`
or `VACUUM INTO '<backup_path>'` (see [Section 7](#7-backup-and-recovery-considerations)).
Never back up a live WAL-mode ledger by copying only the `.sqlite3` file while connections
may be active.

### Operational Limitations
- **UTC date-elapsed boundary vs. event completion time:** For date-only events in western
  timezones (such as Saturday-evening US UFC cards that conclude early Sunday morning UTC),
  `00:00:00 UTC` on `scheduled_date + 1 day` can occur while the event is still underway.
  Likewise, an explicit `event_start_utc` marks card start rather than bout completion. The
  temporal guard is therefore a conservative floor complemented by—not a replacement for—
  explicit operator verification and authoritative source citation.
- **Local host clock and single-user trust model:** Just as with forecast timestamps
  (Section 9), settlement timestamps and in-transaction temporal checks rely on the local
  system clock.
- **Manual data entry accuracy:** Gidigbo validates structural invariants (participant
  membership, round limits, method compatibility, replacement relationships, and temporal
  bounds) but cannot externally verify whether the cited fight outcome is factually true;
  factual mistakes must be rectified via the explicit append-only correction workflow.
