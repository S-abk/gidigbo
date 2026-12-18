# Prospective Forecast Evaluation & Dashboard (M5B.1 through M5B.3c.2)

This document specifies Gidigbo's standalone, read-only prospective forecast evaluation engine
implemented in [`src/prospective_evaluation.py`](../src/prospective_evaluation.py) (verified in
[`tests/test_prospective_evaluation.py`](../tests/test_prospective_evaluation.py)) and its
read-only local Streamlit **Forecast Performance** dashboard implemented in
[`src/prospective_evaluation_view.py`](../src/prospective_evaluation_view.py) and
[`src/prospective_evaluation_ui.py`](../src/prospective_evaluation_ui.py) (verified in
[`tests/test_prospective_evaluation_view.py`](../tests/test_prospective_evaluation_view.py) and
[`tests/test_prospective_evaluation_ui.py`](../tests/test_prospective_evaluation_ui.py)).

The evaluation engine scores immutable pre-event forecasts recorded in Gidigbo's schema v2
SQLite forecast ledger (see [`docs/forecast-ledger.md`](forecast-ledger.md)) against
authoritative settled outcomes without initializing, migrating, or writing to any database
file, and without depending on Streamlit, `Predictor` initialization, model loading, dataset
loading, or network access.

> **Scope note (M5B.1 + M5B.2):** M5B.1 establishes UI-independent evaluation correctness,
> read-only snapshot isolation, deterministic selection, cohort segregation, exclusion accounting,
> mathematical scoring rules, and audit metadata. M5B.2 exposes that approved evaluation engine
> through the opt-in local **Forecast Performance** Streamlit dashboard tab. Statistical
> significance testing, combined winner+method
> metrics, round/goes-the-distance analytics, betting or financial return calculations, and
> model promotion remain intentionally out of scope.

---

## 1. Evaluation Population and Primary Benchmark Definition

- **Unit of analysis:** One unique recorded `matchup_id` (an order-independent pair of stable
  fighter identities on a specific `event_id`). Each matchup contributes **at most one**
  observation per evaluation policy, regardless of how many forecast revisions or outcome
  corrections exist in the ledger.
- **Immutable stored predictions only:** Evaluation always uses the selected forecast's
  original full-precision IEEE-754 probabilities, cohort, model fingerprint/version, dataset
  provenance, and bout context. Historical probabilities are never recomputed with the
  currently installed model.
- **Primary benchmark cohort:** `MatchupCohort.KNOWN_WITH_HISTORY` (`known_with_history`) is
  the default primary benchmark cohort (matchups where both fighters resolved to known
  UFCStats profiles with at least one prior UFC fight). Non-primary cohorts are never
  silently pooled into primary metrics.

---

## 2. Forecast Selection Policies (`FIRST_ELIGIBLE` vs. `LATEST_ELIGIBLE`)

The engine supports exactly two explicit policies via `ForecastSelectionPolicy`:

1. **`FIRST_ELIGIBLE` (default):** Selects the earliest qualifying forecast revision for each
   `matchup_id` using deterministic revision order (`revision_number ASC, forecast_id ASC`).
   This is the primary anti-cherry-picking benchmark: once a valid pre-event forecast is
   committed, later pre-cutoff revisions cannot overwrite the initial pre-event commitment.
2. **`LATEST_ELIGIBLE`:** Selects the latest qualifying forecast revision for each `matchup_id`
   using deterministic revision order (`revision_number DESC, forecast_id DESC`). Useful for
   measuring the final pre-cutoff forecast available before the event (for example, after an
   upstream fighter-identity or bout-context correction prior to cutoff).

### Deterministic Selection Guarantees
- Selection depends exclusively on stored eligibility, temporal cutoffs, first-outcome
  timestamps, and revision order—**never** on prediction accuracy, winner identity, or
  realized outcome.
- Identical timestamps across revisions break deterministically on `revision_number` (and
  `forecast_id`).
- Results are deterministic under arbitrary database insertion or scan orders; matchups are
  ordered canonically by `(scheduled_date ASC, event_id ASC, matchup_id ASC)`.
- **No fallback to ineligible forecasts:** If a matchup has zero qualifying revisions, it is
  classified as `excluded_no_qualifying_forecast` and never falls back to a late, replay, or
  post-outcome revision.
- **Post-selection reporting filters:** Optional reporting filters (`event_ids`,
  `model_artifact_fingerprints`, `model_versions`, `data_source_commits`) are applied strictly
  **after** per-matchup forecast selection. The engine never switches a matchup to a different
  revision to satisfy a reporting or cohort filter.

---

## 3. Eligibility and Temporal Safeguards

A forecast revision qualifies for selection **only** when **all** of the following hold:

1. Stored `eligibility_status == 'prospective_eligible'`.
2. `is_historical_replay == 0` (historical replays—explicit or implied by
   `latest_historical_fight_date >= scheduled_date`—are never included).
3. Authoritative timestamps `recorded_at_utc` and `eligibility_cutoff_utc` parse cleanly as
   timezone-aware UTC timestamps and satisfy strict pre-cutoff timing:
   `recorded_at_utc < eligibility_cutoff_utc` (compared at exact integer UTC microsecond
   resolution, independent of ISO-8601 timezone offset formatting).
4. If the matchup has any recorded outcomes, all outcome `recorded_at_utc` timestamps parse
   cleanly and the forecast satisfies strict pre-outcome timing against the **earliest**
   recorded outcome timestamp for that matchup (including when earlier outcomes were
   subsequently corrected): `recorded_at_utc < first_outcome_recorded_at_utc`.
5. Defense-in-depth validation on the selected row confirms non-replay dates
   (`latest_historical_fight_date < scheduled_date`, `predictor_as_of_date <= scheduled_date`),
   valid participant membership matching `matchups`, finite probabilities in `[0, 1]`, and
   complementary consistency `|(prob_a + prob_b) - 1.0| <= 1e-9` (`PROBABILITY_TOLERANCE`).

---

## 4. Revision, Outcome Correction, Orientation, and Replacement Handling

- **Forecast revisions:** Multiple revisions for one `matchup_id` are never counted as
  multiple independent fights.
- **Outcome corrections:** Only the **latest** outcome revision (`MAX(revision_number)`)
  determines the matchup's realized result, while the **earliest** outcome timestamp across
  all revisions bounds forecast temporal qualification. Corrections preserve all original
  forecasts untouched and never create duplicate evaluated results.
- **Orientation invariance:** Stable winner identity is resolved via the existing
  `OutcomeRecord.winner_side_for(selected_forecast)` contract. Reversed corner orientations
  (`original_orientation = 'reversed'`) map cleanly to `'A'` or `'B'` relative to the
  selected forecast's stored `fighter_a_id` / `fighter_b_id`. Paired scoring reads the
  actual winner's probability directly from the recorded corner (`prob_a` when Fighter A wins,
  `prob_b` when Fighter B wins) rather than reconstructing `1.0 - prob_a`, producing
  bit-for-bit identical Brier score, log loss, favorite confidence, and calibration
  assignments as canonical orientation—even near 0/1 or with tolerated complementary residuals.
- **Opponent replacements:** Each replacement bout is a distinct `matchup_id`. An original
  bout settled as `opponent_replaced` is excluded (`excluded_opponent_replaced`), and the
  replacement bout is evaluated independently using only its own qualifying forecast and
  outcome. Forecasts and outcomes are never transferred across `matchup_id` values.

---

## 5. Cohort Segregation

The engine reuses `MatchupCohort` from [`src/forecast_ledger.py`](../src/forecast_ledger.py):

| Cohort | Meaning | Role |
|---|---|---|
| `known_with_history` | Both fighters known in UFCStats with `prior_fights >= 1`. | Default primary benchmark (`primary_benchmark`). |
| `known_zero_history` | Known UFCStats fighter(s) with `0` prior UFC fights (no `unknown_external`). | Reported separately in `cohort_summary(MatchupCohort.KNOWN_ZERO_HISTORY)`. |
| `unknown_external` | One or both fighters absent from UFCStats (`new_*`, neutral debutant profile). | Reported separately in `cohort_summary(MatchupCohort.UNKNOWN_EXTERNAL)`. |

- Each matchup keeps the immutable `matchup_cohort` stored on its **selected** forecast.
- Non-primary cohorts are excluded from `primary_benchmark` (accounted under
  `excluded_cohort` with per-cohort breakdown) while receiving full, independent metrics,
  calibration bands, method metrics, provenance summaries, and sample sizes in
  `cohort_summaries`.
- Combined all-cohort metrics are omitted by default (`combined_summary = None`) and computed
  **only** when explicitly requested via `EvaluationConfig(include_combined_summary=True)`.
  When enabled, `combined_summary` is explicitly flagged (`is_combined_all_cohorts=True`) with
  a clear warning and never replaces `primary_benchmark`.

---

## 6. Coverage and Exclusion Accounting Invariants

`CoverageAndExclusionAccounting` separates **mutually exclusive final classification counts**
(`classification_counts`) from **overlapping ledger-wide diagnostic counts**
(`diagnostic_counts`).

### Mutually Exclusive Primary Classification Precedence
Every unique matchup in `matchups` is assigned exactly one `EvaluationClassification`:

1. `excluded_invalid_record`: Orphaned matchup without forecasts, corrupted/naive forecast
   or outcome timestamps, invalid selected-forecast probabilities/participants/cohorts, or
   invalid winner metadata on a primary-cohort outcome.
2. `excluded_no_qualifying_forecast`: Zero forecast revisions passed eligibility, cutoff, and
   pre-first-outcome rules.
3. `excluded_reporting_filter`: Selected forecast did not satisfy an explicit post-selection
   reporting filter.
4. `excluded_cohort`: Selected forecast belongs to a cohort other than `primary_cohort`.
5. `pending_outcome`: No outcome has been recorded yet for this matchup.
6. Outcome status classification:
   - `win` (with valid participant `winner_fighter_id`): `evaluated`
   - `draw`: `excluded_draw`
   - `no_contest`: `excluded_no_contest`
   - `cancelled`: `excluded_cancelled`
   - `opponent_replaced`: `excluded_opponent_replaced`

### Documented Count Reconciliation Invariants

1. **Primary classification reconciliation:**
   ```text
   evaluated_winner_observations
   + pending_outcomes
   + excluded_no_qualifying_forecast
   + excluded_cohort
   + excluded_reporting_filter
   + excluded_draw
   + excluded_no_contest
   + excluded_cancelled
   + excluded_opponent_replaced
   + excluded_invalid_record
   == total_unique_matchups
   ```
2. **Method-vs-winner reconciliation:**
   ```text
   method_eligible_observations + method_excluded_from_evaluated_winners
   == evaluated_winner_observations
   ```
3. **Ledger-wide diagnostic reconciliations:**
   - `matchups_with_qualifying_forecast + matchups_without_qualifying_forecast == total_unique_matchups`
   - `all_completed_competitive_outcomes == all_win_outcomes + all_draw_outcomes + all_no_contest_outcomes`
   - `all_pending_outcomes + all_completed_competitive_outcomes + all_cancelled_outcomes + all_opponent_replaced_outcomes + all_invalid_outcome_statuses == total_unique_matchups`
   - `qualifying_known_with_history + qualifying_known_zero_history + qualifying_unknown_external + qualifying_invalid_cohort == matchups_with_qualifying_forecast`
4. **Per-cohort reconciliation:** For every cohort `c`,
   `evaluated + pending + draw + no_contest + cancelled + opponent_replaced + invalid == cohort_matchups`.
5. **Directional and method accuracy denominators:**
   - `correct_directional_count + incorrect_directional_count == accuracy_denominator`
   - `accuracy_denominator + directional_tie_count == observation_count`
   - `correct_method_count + incorrect_method_count == method_accuracy_denominator`
   - `method_accuracy_denominator + method_tie_count == method_observation_count`
6. **Runtime structural integrity and snapshot population reconciliation:**
   - All reconciliation invariants above—plus equality between database matchup counts,
     snapshot matchup row counts, classification totals, diagnostic totals, and summed
     per-matchup forecast/outcome revision counts against ledger-wide table totals—are
     enforced unconditionally at runtime (never relying on Python `assert` statements, which
     are stripped under `python -O`).
   - Any violation fails closed with `CorruptLedgerError`.

Problematic or inconsistent row-level metadata (where ledger foreign-key relationships remain
structurally valid) is explicitly classified as `excluded_invalid_record` or
`invalid_method_probabilities` and never silently dropped or replaced with fabricated
probabilities. Structural relational corruption (orphaned forecasts/outcomes, missing parent
events, broken revision chains, invalid replacement links, or snapshot count mismatches) fails
closed with `CorruptLedgerError`.

---

## 7. Mathematical Metric Definitions

All calculations use full IEEE-754 double precision (`float` + `math.fsum`) without rounding
before aggregation. When an applicable denominator is zero, the corresponding metric is
returned explicitly as `None` (never misleading `0.0`).

### Binary Winner Probability Metrics (`WinnerMetrics`)
For each evaluated matchup $i \in \{1, \dots, N\}$ with recorded paired probabilities
$(p_{i,A}, p_{i,B})$ validated within `PROBABILITY_TOLERANCE = 1e-9`
($|(p_{i,A} + p_{i,B}) - 1| \le 10^{-9}$) and stable winner side resolved via
`OutcomeRecord.winner_side_for(selected_forecast)`, let the recorded winner probability be:
$$p_{i,\text{win}} = \begin{cases} p_{i,A} & \text{if Fighter A won (`winner\_side == 'A'`, } y_i = 1\text{)}, \\ p_{i,B} & \text{if Fighter B won (`winner\_side == 'B'`, } y_i = 0\text{)}. \end{cases}$$

1. **Binary Brier score** (single contribution per matchup; **not** doubled two-class):
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (1 - p_{i,\text{win}})^2$$
   Never clipped; exact 0 and 1 probabilities are scored directly.

2. **Binary logarithmic loss** (natural logarithm):
   $$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,\text{win}}, \epsilon)\right)$$
   where $\epsilon = \text{LOG\_LOSS\_CLIP\_EPS} = 10^{-15}$.

3. **Why winner-oriented paired scoring is used:**
   - **Exact mathematical equivalence for complementary distributions:** Whenever
     $p_{i,A} + p_{i,B} = 1$, if $y_i = 1$ then $(1 - p_{i,\text{win}})^2 = (1 - p_{i,A})^2 = (p_{i,A} - 1)^2$
     and $-\ln(p_{i,\text{win}}) = -\ln(p_{i,A})$; if $y_i = 0$ then
     $p_{i,\text{win}} = p_{i,B} = 1 - p_{i,A}$, so
     $(1 - p_{i,\text{win}})^2 = p_{i,A}^2 = (p_{i,A} - 0)^2$ and
     $-\ln(p_{i,\text{win}}) = -\ln(1 - p_{i,A})$.
   - **Numerical stability and bit-for-bit orientation invariance:** Reconstructing Fighter B's
     probability as $1 - p_{i,A}$ loses information in two important cases:
     1. *Tolerated complementary residuals:* The ledger accepts pairs satisfying
        $|(p_A + p_B) - 1| \le 10^{-9}$ (for example, $p_A = 1.0, p_B = 5\times 10^{-10}$).
        Reconstructing $1 - p_A = 0.0$ discards $p_B$ and triggers clipping at $10^{-15}$
        ($\approx 34.54$), whereas reversing corners evaluates $-\ln(5\times 10^{-10}) \approx 21.42$.
     2. *IEEE-754 cancellation near 1.0:* For extreme complements such as
        $p_{\text{high}} = 1 - 1.5\times 10^{-15}$ and $p_{\text{low}} = 1.5\times 10^{-15}$,
        floating-point spacing near $1.0$ ($\approx 1.11\times 10^{-16}$) causes
        $1.0 - p_{\text{high}} \ne p_{\text{low}}$, making log loss depend on corner order.
     Reading $p_{i,\text{win}}$ directly from the recorded winning corner without rounding,
     renormalizing, or altering stored forecasts guarantees identical per-observation and
     aggregate Brier score and log loss under fighter reversal.
   - Public single-probability helper functions (`binary_brier_contribution(prob_a, y_a)` and
     `binary_log_loss_contribution(prob_a, y_a, eps=...)`) remain available with their standard
     single-probability contracts.

4. **Probability clipping policy:**
   - Applied **only** inside log loss (never to Brier score, calibration, or stored values).
   - Clamps $p_{\text{win}}$ from below at $\epsilon = 10^{-15}$ so exact certainty errors
     ($p_{\text{win}} = 0$) evaluate finitely to $-\ln(10^{-15}) \approx 34.5388$ while exact
     certainty hits ($p_{\text{win}} = 1$) evaluate to $-\ln(1.0) = 0.0$ with bit-for-bit
     fighter reversal symmetry.

5. **Directional winner accuracy and exact 50/50 ties:**
   - When `prob_a > prob_b`, predicted winner is Fighter A (favorite confidence `prob_a`).
   - When `prob_b > prob_a`, predicted winner is Fighter B (favorite confidence `prob_b`).
   - When `prob_a == prob_b` (exact 50/50 tie), no favorite exists: the observation is
     **excluded** from `directional_accuracy`, `accuracy_denominator`,
     `mean_predicted_favorite_confidence`, and favorite calibration, reported in
     `directional_tie_count`, and **retained** in Brier score, Brier skill score, and log loss.
   - $\text{DirectionalAccuracy} = \frac{\text{correct\_directional\_count}}{\text{accuracy\_denominator}}$ (`None` when `accuracy_denominator == 0`).

6. **Mean predicted favorite confidence:**
   Mean of $\max(\text{prob\_a}, \text{prob\_b})$ across directional (non-tie) observations
   (denominator = `accuracy_denominator`, matching favorite calibration bins; `None` when 0).

7. **Neutral reference baselines (`NeutralWinnerBaselines`):**
   - Neutral Brier baseline: $0.25$
   - Neutral log loss baseline: $\ln(2) \approx 0.6931471805599453$
   - Random directional accuracy expectation: $0.5$

8. **Brier skill score (BSS):**
   $$\text{BSS} = 1 - \frac{\text{Brier}}{0.25}$$
   Negative values are explicitly allowed and indicate worse-than-neutral probabilistic error.

---

## 8. Favorite-Confidence Calibration Conventions (`FavoriteCalibrationSummary`)

Calibration evaluates **favorite confidence** ($\max(\text{prob\_a}, \text{prob\_b})$ for
non-tie predictions), which is explicitly distinct from Fighter-A orientation calibration.

- **Explicit fixed boundaries** (no floating-point division drift):
  `[0.50, 0.55)`, `[0.55, 0.60)`, `[0.60, 0.65)`, `[0.65, 0.70)`, `[0.70, 0.75)`,
  `[0.75, 0.80)`, `[0.80, 0.85)`, `[0.85, 0.90)`, `[0.90, 0.95)`, `[0.95, 1.00]`.
  Exact `1.0` is included in the final bin `[0.95, 1.00]`.
- Exact 50/50 directional ties are excluded and counted in `excluded_directional_tie_count`.
- Empty bins are always explicitly represented (`observation_count = 0`, rate/mean/gap `None`).
- **Calibration gap sign convention** (`CALIBRATION_GAP_CONVENTION`):
  $$\text{calibration\_gap}_b = \text{observed\_favorite\_win\_rate}_b - \text{mean\_favorite\_probability}_b$$
  - Positive (`> 0`): underconfident (favorites won more often than predicted).
  - Negative (`< 0`): overconfident (favorites won less often than predicted).
- **Sample-weighted ECE:**
  $$\text{ECE} = \sum_{b:\, n_b > 0} \frac{n_b}{N_{\text{dir}}} \left| \text{calibration\_gap}_b \right|$$
  Returned as `None` when $N_{\text{dir}} = 0$.

---

## 9. Method-of-Victory Evaluation (`MethodMetrics`)

- Evaluates **only** stored `method_overall` probabilities (`KO/TKO`, `SUB`, `DEC`, matching
  `src.method_model.METHODS`)—never conflated with joint fighter-method (`joint_a`/`joint_b`)
  or conditional winner-specific (`given_a_wins`/`given_b_wins`) probabilities.
- **Eligibility:** Competitive `win` outcomes whose actual `outcome_method` is in
  `{KO/TKO, SUB, DEC}` and whose selected forecast contains a valid `method_overall`
  distribution.
- **Explicit exclusions:** Missing method forecasts, invalid method distributions, missing
  actual methods, `DQ`, `OTHER`, draws, no contests, cancellations, and opponent replacements.
  Unavailable method data **never** excludes an otherwise valid winner observation.
- **Method tie handling:** If two or three classes share the exact maximum predicted method
  probability, the observation is counted in `method_tie_count`, excluded from
  `top_method_accuracy` and its denominator, and retained in multiclass log loss and
  multiclass Brier score.
- **Multiclass logarithmic loss:**
  $$\text{LogLoss}_{\text{method}} = -\frac{1}{M} \sum_{i=1}^{M} \ln\!\left(\max(p_{i, c_i}, \epsilon)\right)$$
  with $\epsilon = 10^{-15}$.
- **Multiclass Brier score** (`MULTICLASS_BRIER_CONVENTION = "mean_sum_of_squared_class_errors"`):
  $$\text{Brier}_{\text{method}} = \frac{1}{M} \sum_{i=1}^{M} \sum_{k \in \{\text{KO/TKO}, \text{SUB}, \text{DEC}\}} \left(p_{i,k} - \mathbb{I}[c_i = k]\right)^2$$
  Range is $[0, 2]$; uniform 3-class reference baseline is $2/3 \approx 0.6667$ (with uniform
  log loss $\ln(3) \approx 1.0986$ and uniform accuracy $1/3$).

---

## 10. Auditability, Mixed-Model Limitations, and Small-Sample Interpretation

- **Full audit trace:** Every `ProspectiveEvaluationReport` records `policy`,
  `generated_at_utc`, `cohort_scope`, `schema_version`, included/evaluated event and matchup
  IDs, selected forecast IDs and revision numbers, latest outcome IDs and revision numbers,
  per-matchup evaluations, exclusion reasons, metric denominators, and model/dataset
  provenance breakdowns.
- **Deterministic comparison:** Reports are deeply immutable; `report.content_equals(other)`
  and `report.without_timestamp()` compare unchanged ledger evaluations deterministically
  while excluding `generated_at_utc`.
- **Mixed-model warning:** Whenever more than one `model_artifact_fingerprint` or
  `model_version` contributes to a report or cohort summary, `ProvenanceAuditSummary` sets
  `has_mixed_models = True` and attaches an explicit `mixed_model_warning`. Mixed-model
  prospective aggregates reflect the deployed system over time rather than any single model
  release; use post-selection `model_artifact_fingerprints` filters to inspect one release
  strictly.
- **Small-sample interpretation:** Early prospective ledgers contain few or zero settled
  outcomes (for example, 13 pending forecasts and 0 outcomes produce unavailable `None`
  metrics). Even with dozens of settled fights, binary accuracy, Brier skill score, and
  individual 5%-wide calibration bins exhibit substantial sampling variance; sparse bins and
  small samples must not be interpreted as reliable proof of model superiority or degradation.

---

## 11. Read-Only Operational Guarantees and Known Limitations

### Read-Only, Structural Integrity, and Concurrency Guarantees
- Opens existing SQLite files strictly via `file:<path>?mode=ro` with `PRAGMA query_only = ON`.
- Never creates missing directories or database files, never initializes empty files, never
  migrates v1 databases, and never repairs or mutates corrupt/unsupported databases.
- Executes schema metadata validation, relational foreign-key validation
  (`PRAGMA foreign_key_check` with bounded O(1) violation sampling), global table count queries,
  and non-dropping per-matchup selection (`LEFT JOIN events`, `ROW_NUMBER()` selection) inside
  a **single** consistent `BEGIN ... ROLLBACK` read snapshot transaction, preventing mixed-state
  reports under concurrent forecast or outcome writes.
- Enforces full runtime reconciliation between database table counts, snapshot rows,
  classification counts, diagnostic populations, outcome distributions, forecast/outcome
  revision totals, and cohort summaries without relying on Python `assert` statements.
- Uses constant O(1) SQL statements per report (9 traced statements inside the snapshot
  transaction, independent of matchup population—no N+1 per-matchup queries) and skips loading
  full `model_artifact_manifest_json`, `round_probs_json`, joint/conditional columns, and
  superseded revisions.

### Typed Error Guarantees
All operational, schema, validation, and integrity failures raise typed domain exceptions
inheriting from `LedgerError` (never raw `ValueError` or `TypeError` from unvalidated metadata):
- `LedgerNotInitializedError`: Database file does not exist or is an uninitialized empty file.
- `UnsupportedSchemaVersionError` (subclass of `SchemaVersionError`): Valid integer schema
  version newer than supported schema v2 (`> 2`).
- `SchemaVersionError`: Missing, malformed, non-integral, or fractional `schema_meta.schema_version`
  or `PRAGMA user_version` (e.g., `'bad'`, `2.5`, `NULL`, `BLOB`, missing `schema_version`
  column, invalid row count), mismatched versions, unsupported older/v1 schema versions, or
  missing required tables/triggers. Fractional versions are never silently truncated.
- `CorruptLedgerError` (subclass of `EvaluationError`): Unreadable/non-SQLite files, SQLite
  foreign-key integrity violations (with bounded violation details), or snapshot/report
  population reconciliation failures.
- `EvaluationValidationError` (subclass of `EvaluationError`): Invalid `EvaluationConfig` or
  direct pure-metric function inputs (including probabilities outside `PROBABILITY_TOLERANCE`).

### Known Limitations
- **Local clock trust boundary:** Temporal qualification (`recorded_at_utc < cutoff` and
  `recorded_at_utc < first_outcome_recorded_at_utc`) relies on timestamps recorded by the
  local ledger host clock (see [`docs/forecast-ledger.md`](forecast-ledger.md#9-local-clock-and-tampering-limitations)).
- **Deferred analytics:** Combined winner-and-method scoring, round-of-finish accuracy,
  goes-the-distance metrics, bootstrap comparisons, significance tests,
  and model promotion remain intentionally out of scope.
- **WAL mode on read-only parent directories:** Standard `mode=ro` supports concurrent WAL
  readers and read-only (`0444`) database files when WAL shared-memory (`-shm`) is accessible;
  an uncheckpointed WAL database in a strictly read-only directory without an existing `-shm`
  cannot be opened without mutating locking semantics and fails cleanly as unreadable.

---

## 12. Local Prospective Forecast Performance Dashboard (M5B.2)

The **Forecast Performance** dashboard exposes M5B.1's read-only evaluation engine directly in
Streamlit via [`src/prospective_evaluation_view.py`](../src/prospective_evaluation_view.py)
(pure presentation helpers, report-derived breakdowns, and responsive Plotly chart builders)
and [`src/prospective_evaluation_ui.py`](../src/prospective_evaluation_ui.py) (Streamlit
controls, layout, and session-state coordination).

### Dashboard Activation and Navigation
- **Opt-in local activation only:** The **Forecast Performance** tab appears alongside
  **Forecast History** and **Outcome Settlement** only when `GIDIGBO_ENABLE_LOCAL_LEDGER` is
  explicitly enabled (`1`, `true`, `yes`, or `on`). Leaving the flag unset preserves the exact
  standard five-tab application (`Predict`, `Upcoming Card`, `Fighter Comparison`,
  `Model Performance`, `Model Insights`) with zero SQLite access.
- **Distinct from historical `Model Performance`:** **Model Performance** reports historical
  held-out backtest metrics stored in `models/evaluation.json`. **Forecast Performance**
  exclusively evaluates immutable pre-event prospective forecasts recorded in the local SQLite
  ledger against manually settled real-world outcomes.
- **Lazy evaluation:** Consistent with **Outcome Settlement**, the tab renders lazily inside
  `if tab_forecast_perf.open:`. Navigating other tabs never queries or evaluates the ledger,
  and dashboard code never triggers `Predictor` inference, model loading, training, dataset
  rebuilding, or outbound network requests.
- **Configuration changes and disabled mode:** Switching `GIDIGBO_LOCAL_LEDGER_PATH` or
  disabling `GIDIGBO_ENABLE_LOCAL_LEDGER` automatically clears all dashboard session-state keys
  and resets stale filter or matchup selections.

### Evaluation Policies, Cohort Defaults, and Post-Selection Filters
- **Forecast selection policy:**
  - **First eligible (default):** Primary anti-cherry-picking benchmark selecting each
    matchup's earliest qualifying pre-cutoff, pre-outcome forecast revision.
  - **Latest eligible:** Selects each matchup's final qualifying pre-cutoff, pre-outcome
    forecast revision (useful after legitimate pre-event bout-context or identity updates).
- **Evaluation cohort defaults:**
  - **Known with history (`known_with_history`)** is selected by default as the primary
    benchmark.
  - **Known zero history (`known_zero_history`)** and **Unknown external (`unknown_external`)**
    remain segregated and can be selected individually or compared side by side in the
    fighter-history cohort breakdown.
  - **Combined all cohorts** is never pooled silently; selecting it explicitly displays a
    prominent warning and keeps the segregated cohort table distinct from the pooled total.
- **Post-selection filters (Recorded event, Model version, Model fingerprint):**
  - Filter options are extracted from the same single-snapshot `ProspectiveEvaluationReport`
    (`report.matchups` and `report.ledger_selected_provenance`) so dropdowns and metrics never
    mix snapshots.
  - Filters apply strictly **after** per-matchup revision selection; the dashboard never switches
    a matchup to another revision to satisfy a filter.
  - Invalid or stale filter selections (for example after changing policy or ledger path) reset
    cleanly to `All` and re-evaluate once from a single consistent snapshot.

### Coverage vs. Evaluated Populations and Unavailable Metrics
- **Two distinct overview areas:**
  1. **Ledger-wide operational coverage** reports unfiltered totals from
     `report.coverage.diagnostic_counts` (unique recorded matchups, forecast revisions,
     pending outcomes, completed competitive outcomes, and cancelled/replaced matchups).
  2. **Active evaluation scope** reports qualifying matchups, evaluated competitive win
     observations, directional accuracy (with explicit `correct/denominator`), Brier score,
     log loss, Brier skill score, mean favorite confidence, exact 50/50 tie counts, and
     structured non-error exclusion accounting for the selected policy, cohort, and filters.
- **Metric interpretation and neutral reference baselines:**
  - Random directional expectation: **50%**; binary Brier baseline: **0.25**; binary log-loss
    baseline: **ln(2) ≈ 0.6931**; Brier skill score baseline: **0.000**.
  - **Lower Brier score and log loss are better**; higher Brier skill score is better
    (negative values indicate worse probabilistic error than always predicting 50/50).
  - Method-of-victory metrics evaluate fight-level `method_overall` probabilities (`KO/TKO`,
    `SUB`, `DEC`) only—distinct from fighter-specific conditional or six-way joint
    probabilities—against uniform 3-class baselines (accuracy **33.3%**, multiclass Brier
    **0.6667** on `[0, 2]`, multiclass log loss **ln(3) ≈ 1.0986**). Multiclass Brier must not
    be compared directly against the binary `0.25` winner Brier baseline.
  - Metrics describe observed calibration and probabilistic error only; they do not imply
    betting profitability, financial returns, or statistically established predictive
    superiority.
- **Unavailable (`—`) vs. genuine numerical zero (`0.0000` / `0.0%`):**
  - Whenever an evaluation denominator is zero (empty initialized ledger, awaiting settled
    outcomes such as 13 pending forecasts with 0 outcomes, filters/cohorts yielding 0
    matchups, non-win outcomes only, or directional metrics when all wins are exact 50/50
    ties), unavailable metrics display explicitly as **`—`** alongside an explanatory banner
    and preserved operational coverage counts—never as `0` or `0.0`.
  - Genuine numerical zero values (such as `0.0000` Brier/log loss on a perfect prediction or
    `0.0% (0/N)` accuracy when zero picks won) render numerically as zero, distinct from `—`.

### Statistical uncertainty (M5B.3c.1)

In **Forecast Performance**, the **Statistical uncertainty** table follows the active
overview and precedes calibration. Each render passes the final overview snapshot to
the [winner uncertainty engine](../src/prospective_uncertainty.py) once. The first or
latest eligible policy, recorded event, version and exact fingerprint filters carry
through unchanged. The selected cohort stays separate unless you explicitly choose
combined mode. Audit search, status, pagination and matchup inspection leave the
population unchanged.

Each row shows the estimate, contributing observations, distinct contributing events
and an event-clustered confidence interval or the reason it is unavailable.

- Directional accuracy measures the percentage of correct picks. Exact 50/50 ties
  drop out, so a card consisting entirely of ties contributes no accuracy event.
- Binary Brier score and natural log loss include ties and reward lower values.
  Brier skill uses the same fights and events. Positive skill indicates lower Brier
  loss than constant 50/50 forecasts, negative skill indicates higher loss.
- A pending card contributes zero observations and zero events. Dashes indicate
  unavailable estimates. A genuine zero remains visible.

The separate Wilson interval uses only directional picks and assumes independent
matchups. It can appear after one event. Fights on a card may be dependent, so Wilson
cannot substitute for the bootstrap that resamples whole events while weighting
matchups equally. Recurring fighters can also link events.

Coverage warnings apply per metric. Coverage is very limited at 1–9 events and
limited at 10–29. The bootstrap skips fewer than 20 events, distinguishing a single
event from multiple events. Invalid replicates or coincident percentile limits
suppress the interval. Missing limits imply neither poor performance nor certainty.
Mixed releases and pooled cohorts describe a blend of populations. Small samples
can yield unstable intervals even above the minimum.

Expand **How to read these intervals** for the confidence level, requested repetitions,
seed, event minimum and per-metric replicate counts or skipped status. Section 13
details the statistical assumptions. Refresh and reset use fresh results. A rejected
snapshot shows a local warning and clears the intervals. This section retains no
cached reports and adds no ledger reads, writes, schema changes, inference or network
requests. Historical evaluation and paired comparisons remain separate.

### Confidence Bands, Calibration, and Small-Sample Limitations
- The **Calibration** section renders a responsive Plotly reliability diagram and compact
  10-band confidence table directly from `FavoriteCalibrationSummary`.
- Each populated band is plotted at its **actual mean predicted favorite probability** (never
  bin midpoints). Empty bands are omitted from the scatter plot and are never bridged by
  connecting lines so uninterrupted coverage is never implied across empty confidence ranges.
- Calibration gap follows the engine sign convention
  `observed_favorite_win_rate - mean_favorite_probability` (positive = underconfident,
  negative = overconfident), alongside sample-weighted Expected Calibration Error (ECE) and
  explicit 50/50 tie exclusion counts.
- When zero directional observations exist, an explanatory empty state replaces the chart.
- Descriptive warnings highlight limited sample sizes (`< 30` directional observations) and
  sparse bins (`< 5` observations in a populated band). Confidence intervals and statistical
  significance claims are intentionally omitted in this milestone.

### Breakdowns, Forecast Audit, and Mixed-Model Provenance
- **Breakdowns:** Displays segregated fighter-history cohorts, a paginated event-level table
  computed via `compute_winner_metrics` over the active snapshot (no per-event queries; pending
  events remain visible), and method-of-victory performance with per-class (`KO/TKO`, `SUB`,
  `DEC`) and actual-vs-predicted summaries plus explicit method exclusion counts.
- **Forecast Audit:** Provides a paginated table with presentation-only search and status
  filtering (explicitly scoped to the audit table without changing aggregate metrics) and
  stable `matchup_id`-keyed detail inspection. Reversed fighter corner orientations, outcome
  corrections, metric contributions, and excluded matchups without selected forecasts are
  displayed faithfully from report contracts without fabricating missing values or recomputing
  predictions. Long hashes, IDs, and raw metadata remain neatly tucked in expandable details.
- **Mixed-model provenance:** The expandable **Provenance & methodology** section separates
  **selected** forecast provenance from **evaluated** forecast provenance, uses shortened
  identifiers in primary tables with full SHA-256 hashes and commits available on demand, and
  prominently warns whenever multiple model fingerprints or versions contribute to evaluated
  observations (so mixed-model aggregates are never presented as a single model release).

### Refresh Behavior, SQLite WAL Freshness, and Read-Only Guarantees
- Every active overview rerun—including clicking **Refresh evaluation** or returning from
  **Outcome Settlement**—executes a fresh single-snapshot read via
  `evaluate_prospective_ledger()`. Evaluation reports are intentionally not cached across
  reruns, guaranteeing immediate visibility of newly recorded forecasts, outcomes, corrections,
  and uncheckpointed SQLite WAL frames without relying on file modification timestamps.
- A failed refresh (missing/uninitialized ledger, schema v1 needing migration, unsupported
  schema `> v2`, corrupt file, foreign-key violation, database lock, or storage error) fails
  closed with a sanitized, actionable operator message—never displaying a stale prior report
  as current, never printing raw tracebacks, and never creating, initializing, migrating,
  repairing, or modifying any database file.

## 13. Read-only winner uncertainty (M5B.3a)

[`src.prospective_uncertainty`](../src/prospective_uncertainty.py) consumes an immutable
`ProspectiveEvaluationReport`. It performs no database, model, predictor or UI work.
The report already resolves eligible pre-event revisions, corrections, orientation,
filters and exclusions. Historical replay and historical test performance remain separate.
For example, given a report from a synthetic ledger evaluated with
`EvaluationConfig(include_combined_summary=True)`:

```python
from src.forecast_ledger import MatchupCohort
from src.prospective_uncertainty import UncertaintyConfig, evaluate_uncertainty

primary = evaluate_uncertainty(synthetic_report)
secondary = evaluate_uncertainty(synthetic_report, cohort=MatchupCohort.KNOWN_ZERO_HISTORY)
pooled = evaluate_uncertainty(synthetic_report, combined=True,
                              config=UncertaintyConfig(confidence=0.90, seed=7))
print(primary.brier_score.estimate, primary.brier_score.bootstrap.reason)
```

Each call uses the chosen summary's own `evaluated_matchup_ids`. Requesting pooling
without a combined summary, mixing scope arguments or supplying inconsistent IDs,
classifications, contributions or winner totals fails with `ValueError`.
The frozen `UncertaintyReport` retains evaluation policy and filters in
`evaluation_config`, statistical `config`, cohorts, evaluated IDs, evaluated model
and dataset provenance, and authoritative winner metrics. Report warnings flag
mixed releases and explicit pooling. Each `MetricUncertainty` carries its point
estimate, contributing matchup and event counts, coverage warnings and a
`BootstrapInterval`. Interval reasons and warnings use the string enum `Evidence`.

**Zero evaluated forecasts produce unavailable performance and uncertainty estimates**
(`None`), even with pending forecasts. When all observations are exact directional
ties, only accuracy is unavailable. Ties retain both loss contributions. A missing
interval leaves a valid estimate intact, including zero and negative skill.

### Matchup-level Wilson interval

For `k` authoritative correct directions among `n` non-ties, let `p=k/n` and
`z` be the standard normal quantile at `(1+confidence)/2`. The two endpoints are

```text
(k + z²/2 ± z sqrt(k(1-p) + z²/4)) / (n + z²)
```

`accuracy_wilson` stays within [0, 1] and is unavailable at n=0. This score
interval assumes independent matchups with a common success probability.
It carries an independence warning and provides no event-cluster adjustment.

### Whole-event percentile intervals

Defaults are 95% confidence, 2,000 repetitions, seed 42 and 20 contributing events.
Confidence must be strictly between 0 and 1 with a distinguishable normal tail.
Repetitions and minimum events are integers of at least two. Each metric starts
a private Python random generator from the integer seed. Sorting matchup and event
IDs makes repeats invariant to input order on the same runtime.

For each metric, group by stable event ID and retain the sum of contributions and
number of observations. Accuracy uses correctness indicators for non-ties only.
Binary Brier and natural log loss use all evaluated contributions exactly as scored.
With E contributing events, each replicate draws E events uniformly with replacement.
Add the totals and counts once per draw, including every repeated draw, then divide
the summed total by the summed count. This preserves matchup weighting even when
card sizes differ. The sequential calculation stores grouped observations, one
event sample and one metric's replicate values at a time.

For tail probability q=(1-confidence)/2, interpolate linearly between neighboring
sorted values at zero-based positions (R-1)q and (R-1)(1-q) for R replicates.
Brier skill is 1 minus mean Brier divided by the evaluator's neutral baseline 0.25.
Transform the upper endpoint first and the lower second. Negative skill is retained.

### Reporting policy and interpretation

- A single contributing event has its own reason. Below the configurable minimum,
  resampling is skipped and valid and invalid counts are both zero. The default
  20-event threshold is a conservative reporting policy with no coverage guarantee.
  Independent descriptive warnings mark 1–9 events as very limited and 10–29 as limited.
- Requested, valid and invalid counts accompany each bootstrap. Nonfinite inputs
  fail validation. All attempted replicates must be finite. Any invalid replicate
  suppresses the interval. Coincident percentile endpoints, including relative
  rounding noise up to 1e-15, also suppress it. A constant sample cannot establish
  certainty. Small samples or few repetitions can give unstable or discrete limits.
- Nominal confidence describes long-run interval coverage under the sampling
  assumptions. Resampling preserves within-event dependence and treats events as
  independent, representative clusters. Recurring fighters can link events.
  Temporal drift, changing model releases and pooled cohorts can alter the target
  population. These intervals describe uncertainty in the selected prospective
  sample and provide no test of differences or prediction for a future card.

## 14. Paired prospective selection (M5B.3b.1)

`src.prospective_comparison` identifies matchups suitable for a future winner
comparison. **Paired selection alone establishes no statistical superiority.**
It produces no aggregate scores, intervals, method comparison or dashboard output.

For example, given an initialized temporary synthetic ledger containing two
releases with these example digests, select the default known-history cohort.

```python
from src.prospective_comparison import ComparisonConfig, select_paired_forecasts

config = ComparisonConfig(reference_fingerprint="a" * 64, candidate_fingerprint="b" * 64)
report = select_paired_forecasts(synthetic_ledger_path, config)
print(report.coverage.reference_only, report.coverage.count("pending"))
for pair in report.competitive_pairs:
    for fighter, probabilities in zip(pair.fighter_ids, pair.probabilities):
        print(fighter, probabilities, pair.outcome.winner_fighter_id)
```

Use distinct complete lowercase SHA-256 fingerprints (64 hexadecimal digits).
Versions are descriptive and may coincide. A missing release leaves its side
empty and yields zero pairs. The reader requires an existing schema-v2 ledger.
One read-only SQLite transaction covers schema and foreign-key checks, both
ordered selections and all outcome revisions, even during concurrent WAL writes.

M5B.1 ranks globally per matchup before applying reporting filters. Here each
query restricts the fingerprint **before** ranking per matchup. For A/B/A,
`FIRST_ELIGIBLE` (default) picks revisions 1 and 2 for A and B.
`LATEST_ELIGIBLE` picks 3 and 2. Both use revision number then forecast ID.
There is no substitution after validation, compatibility checks or filtering.

The shared SQL requires stored prospective eligibility, excludes replays and
compares UTC microseconds strictly before both the stored cutoff and the earliest
outcome recording. Equality fails. Any malformed prospective candidate timestamp
in either requested partition or any malformed outcome timestamp blocks pairing.
The latest outcome revision controls settlement. The audit retains its ID,
revision, source, correction reason, first recording time and revision count.
Invalid latest outcomes never restore an earlier winner.

### Reading coverage

Every ledger matchup appears once in `report.matchups`, including other releases
and filtered events. Each side records revision and qualifying counts, selected
ID and revision, parsed forecast when valid, reasons and overlapping exclusion
diagnostics. The immutable forecast retains original orientation, probabilities,
timing, model and dataset provenance. `pair.probabilities` indexes both stored
probabilities directly by canonical fighter ID, in reference then candidate order.

* Presence counts any revision of that release. The independent SQL qualification
  partition reconciles as `total_matchups = reference_only + candidate_only + neither + both`
  before validation and filters. Excluded revisions count requested revisions
  failing SQL eligibility. Replay, stored exclusion, cutoff and post-outcome
  diagnostics can overlap. Do not add these to the matchup counts.
* `sum(dict(coverage.dispositions).values()) == total_matchups`. The first
  applicable disposition wins, in the order below.
* `compatible_pairs = pending + win + draw + no_contest + cancelled + opponent_replaced`.
  Only `win` enters `competitive_pairs`, with one authoritative winner belonging
  to the stable fighter pair. Replacements remain separate matchups.

1. Apply `event_ids` (None means all, an empty sequence means none).
2. Reject inconsistent canonical order or derived matchup identity, then invalid
   outcomes, then invalid forecasts including participant, event and orientation
   inconsistencies. Inspect the side reasons for details.
3. Classify neither, reference only or candidate only when a selection is missing.
4. Reject incompatible weight contexts (below), scheduled rounds, title status
   or cutoff instant. Then reject different cohorts, then pairs outside the
   requested cohort (default `KNOWN_WITH_HISTORY`). Select `KNOWN_ZERO_HISTORY`
   or `UNKNOWN_EXTERNAL` separately.
5. Reject absolute recording gaps strictly greater than `max_gap_seconds` if
   supplied. Otherwise retain the pair and classify pending or by outcome.

The default allows different recording times. Inspect `gap_seconds` and
`provenance_differences` (dataset commit, historical horizon and predictor
as-of date). Releases may have had different information available. Differences
cannot be attributed to architecture alone. Missing releases and uneven event
coverage can make the overlap unrepresentative. Retrospectively choosing releases,
policies, cohorts, events or gap limits after observing results can bias subsequent
comparisons. Specify them in advance and report coverage alongside any later analysis.

### Weight-context equivalence

Both forecast references retain their recorded `weight_class` and
`canonical_weight_class`. For comparison only, case-fold the recorded label,
trim it and collapse whitespace runs to one space. Treat the whole words
`catchweight`, `catch-weight` and `catch weight` alike, and likewise for
`openweight`, `open-weight` and `open weight`.

* When both canonical categories belong to **Catch Weight**, **Open Weight**
  or **Other**, require the entire normalized labels to match. This allows
  `Catchweight (160 lb)` recorded as Other to match `Catch Weight (160 lb)`.
  Catchweight and openweight remain distinct. Unknown descriptions must match.
* Otherwise require the same canonical division. Accept identical normalized
  labels. Also accept two plain division labels with optional conventional
  words in this order, `[UFC] [interim] <division> [title|championship] [bout]`.
  The separate recorded title flag must still match. Any additional wording
  requires full normalized equality.
* Keep numbers, units and other punctuation. A stated limit cannot match an
  omitted or different limit, even within a standard division. No conversion,
  rounding, fuzzy matching or inference is applied. Thus `160 lb` and `160 lbs`
  can be excluded even if the parties meant the same thing. Matching unspecified
  labels establish only agreement in the recorded descriptions.

A failed check uses `incompatible_context` with reason `weight_context` for a
shared canonical category or `canonical_weight_class` for different categories.
The same check applies before pending and settled pairs enter the report.

## M5B.3b.2 — Paired statistical comparison

Pass the immutable selection snapshot to `evaluate_paired_comparison`. For
example, given an isolated synthetic ledger with fingerprints A and B and
three WIN pairs assigning their actual winners probabilities (0.80, 0.60),
(0.40, 0.70) and (0.50, 0.90), use the following code.

```python
from math import isclose
from src.prospective_comparison import ComparisonConfig, select_paired_forecasts
from src.prospective_comparison_metrics import evaluate_paired_comparison
from src.prospective_uncertainty import UncertaintyConfig

selection = select_paired_forecasts(
    synthetic_ledger, ComparisonConfig("a" * 64, "b" * 64)
)
result = evaluate_paired_comparison(selection, config=UncertaintyConfig())
assert result.directional_accuracy.observations == 2
assert result.directional_accuracy.improvement == 0.5
assert result.brier_score.observations == 3
assert isclose(result.brier_score.improvement, 0.13)
assert isclose(result.brier_skill_score.improvement, 0.52)
```

The evaluator works entirely in memory. It checks audit identities, references,
dispositions and coverage before scoring `selection.competitive_pairs` once
each in event and matchup ID order. It trusts the supplied snapshot for
selection history and authenticity. It never opens the ledger, selects another
revision or runs inference. Keep the selection for excluded and pending rows.
The frozen `PairedComparisonReport` retains `comparison_config`, `coverage`,
uncertainty `config`, warnings, agreement, observations and four metrics.
Each `PairedObservation` links the event, matchup and authoritative outcome
ID and revision to both selected forecast IDs and revisions, predictions,
ties, correctness, winner probabilities, scores and signed differences.

### Populations and signs

Read each `PairedMetric` through `reference`, `candidate`, `improvement`,
`observations`, `events`, `bootstrap`, `interpretation` and `warnings`.
No competitive paired outcomes means comparative performance is unavailable.
A zero denominator gives `None` for all three estimates. Genuine zero estimates
and negative skill or improvement remain numeric.

Both models use the same winner ID. Look up its stored probability p directly
on each forecast, including reversed corners. Predict the fighter with the
higher stored probability. Exactly equal probabilities constitute a tie.
Only pairs with two directional predictions contribute to accuracy. Every
competitive pair, including ties, contributes to the other three metrics.
Positive improvement always favors the candidate.

| Metric | Estimate for each model | Improvement |
| --- | --- | --- |
| Directional accuracy | fraction correct on shared directional pairs | candidate − reference |
| Binary Brier | mean of (1 − p)² | reference − candidate |
| Natural log loss | mean of −ln(max(p, 1e−15)) | reference − candidate |
| Brier skill | 1 − Brier / 0.25 | candidate − reference = Brier improvement / 0.25 |

Multiply an accuracy difference by 100 for percentage points. Swapping models
preserves membership, exchanges estimates and one-sided counts, preserves
both-correct and both-incorrect counts, negates improvements and maps each
available interval [L, U] to [−U, −L] up to floating-point precision.

The seven mutually exclusive counts in `agreement` reconcile as follows.

```text
competitive pairs = both_directional + reference_only_tied + candidate_only_tied + both_tied
both_directional = both_correct + both_incorrect + reference_only_correct + candidate_only_correct
directional_disagreement = reference_only_correct + candidate_only_correct
disagreement_rate = directional_disagreement / both_directional
accuracy improvement = (candidate_only_correct − reference_only_correct) / both_directional
```

Without shared directional pairs, disagreement rate and accuracy are unavailable.

### Paired event intervals and evidence

The default two-sided 95% percentile bootstrap uses 2,000 repetitions, seed 42
and a minimum of 20 contributing events per metric. Each event contributes its
sum of paired improvements and matchup count. From E contributing events, draw
E whole events with replacement using a local seeded generator. Divide the sum
of drawn totals by the sum of drawn counts, including every repeat. This keeps
predictions paired and gives each matchup equal weight within the resample.
Events with no contributions are absent. Divide **both** Brier improvement
endpoints by 0.25 in their original order for skill improvement.

Inspect `bootstrap.requested`, `valid`, `invalid` and `reason`. Empty populations,
a single event or fewer than the configured minimum skip resampling. Invalid
replicates or degenerate percentile endpoints also withhold the interval.
These cases give `unavailable`. With an interval, `interval_favors_candidate`
means L > 0, `interval_favors_reference` means U < 0, and `includes_zero`
includes either endpoint equal to zero. These descriptions provide no
significance test, profitability assessment or promotion decision.

Metric warnings flag very limited (1–9) and limited (10–29) event coverage.
Shared warning codes flag incomplete competitive overlap, ties, non-primary
cohorts, gap restrictions and differences in dataset provenance, predictor
as-of dates or recording times. Clustering allows within-event dependence.
Recurring fighters and changing conditions can still link events, and the
overlap may poorly represent future matchups. This comparison evaluates
observed model releases under recorded conditions. Different datasets,
information availability, prediction times and retrospective model or sample
selection decisions can confound causal interpretation.

## M5B.3c.2 — Compare models in Forecast Performance

Open the opt-in local **Forecast Performance** tab. **Performance overview**
opens first. Select **Compare models** to switch to paired winner evaluation.
Only the active view runs its analysis. Both views read the ledger without
initializing it, writing to it or invoking inference.

### Choose the direction and scope

Choose a **Reference model** and **Candidate model** explicitly. The release
catalog reads every forecast revision in a separate read-only snapshot,
including replays, late forecasts, pending cards and all cohorts. Each full
SHA-256 fingerprint identifies one release. A version may describe several
releases and a release may have several recorded versions. Labels extend
their digest prefixes to distinguish collisions. Expand **Recorded releases**
for full identifiers, revision counts, unique matchups and recording ranges.

For an A/B/A history, the overview can show A under both policies. Comparing
A to B selects revisions 1 and 2 under **First eligible** (default), or 3 and
2 under **Latest eligible**, assuming all qualify. **Swap reference/candidate**
reverses the sign of improvement. Pick one cohort (default known with history)
and optionally one recorded event. Leave the maximum gap in seconds blank
for unrestricted timing. Zero requires equal recording instants.

**Refresh** discovers releases again and repeats the active comparison.
**Reset** clears the direction and restores defaults. Missing choices require
reselection. A failed read or rejected report leaves no scores on display.
Catalog metadata can precede the comparison snapshot. All coverage, audit
and scoring use one fresh paired selection report, including the latest
outcome corrections. No results are cached between renders.

### Read the results

* Ledger-wide presence counts include excluded revisions. The four
  qualification counts partition all unique matchups before event and
  cohort restrictions. Two qualifying revisions can still have incompatible
  context, different cohorts or an excessive gap. Expand reconciliation for
  one final disposition per matchup. Revision exclusions have separate units.
* An empty ledger or a single fingerprint cannot support a comparison.
  Without competitive wins among compatible pairs, estimates remain blank
  (—). Inspect pending, excluded and competitive records in **Matchup audit**.
  Search and pagination affect only that display. Details preserve both
  original corners, stored probabilities by fighter ID and weight descriptions.
* Accuracy requires two directional predictions. Exact ties stay in Brier,
  log loss and skill. Positive improvement favors the candidate for all four
  metrics. Accuracy levels use percent and differences use percentage points.
  The 95% event bootstrap interval describes the paired improvement. A zero
  endpoint includes zero. Fewer than 20 contributing events for a metric or
  no bootstrap spread can leave its interval unavailable even with estimates.
  Expand interval evidence for reasons and replicate counts.
* Treat intervals as descriptive. Overlap can be selective, recurring fighters
  can connect events, and later forecasts may use additional information.
  Check recording gaps, dataset commits and predictor dates before attributing
  a difference to a release. These comparisons cannot isolate algorithm effects
  or justify automatic promotion.
