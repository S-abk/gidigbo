# Forward-only calibration selection and winner training

`src.calibration_selection.select_forward_calibration` chooses between identity
(`none`) and `sigmoid` for one frozen winner model. It runs in memory and
returns immutable evidence. M6.1c.2 integrates the M6.1c.1 selector into
winner training. M6.1c.3a validates the resulting JSON in the quality gate.
The [M6.1c.5 release decision](calibration-release-decision.md) records the
M6.1c.4 controlled run, its paired historical comparison and the reasons
for retaining the committed legacy artifacts. This forward-only procedure
remains approved for future controlled retraining.

## Caller contract

Pass one development feature row per eligible fight, before mirroring.
Use the original unmirrored training rows to identify the population on
which the caller fitted the base estimator. The example assumes the caller
already has those rows, a development slice of `build_training_table`, an
eligibility manifest and the corresponding source fights in memory.

```python
from src.calibration_selection import select_forward_calibration
from src.chronological_benchmark import BenchmarkConfig, plan_benchmark

config = BenchmarkConfig()
keys = ["fight_id", "event", "event_date"]
plan = plan_benchmark(eligibility, config)
metadata = eligibility[keys + ["is_binary"]].merge(
    development_fights[["fight_id", "fighter_1_id", "fighter_2_id", "winner_side"]],
    on="fight_id", how="left", validate="one_to_one",
)
result = select_forward_calibration(
    uncalibrated_model, development_table,
    metadata=metadata, base_training=training_table[keys],
    config=config, expected_plan=plan,
)
method = result.method
scores = {"none": result.pooled.none, "sigmoid": result.pooled.sigmoid}
```

* **Model** — Supply a fitted `FightModel` with an empty identity calibrator.
  The estimator must support deep copying and deterministic binary
  `predict_proba` in class order `[0, 1]`. The selector checks feature names
  and width when available. It uses a private copy for prediction, setting
  `n_jobs` to one when available to serialize tree reductions. Copying costs
  memory proportional to the estimator. Use the original uncalibrated base
  model before attaching any evaluated or deployed calibration.
* **Metadata** — Supply the [M6.1a planner](chronological-benchmark.md)
  columns for the entire claimed base and development population. Include
  before-base, nonbinary or protected metadata if desired for exclusion
  accounting. Only development fights need source fighter IDs and numeric
  winner side 1 or 2. Leave these fields missing elsewhere. A protected
  winner direction is never required. Use the same manifest for an optional
  `expected_plan`, including any exclusions.
* **Base training** — Exactly the base population with the three key columns.
  Supply each original fight once even if the estimator saw both orientations.
  The validated claim is recorded in `result.plan.base`.
* **Features** — Exactly the initial calibration history plus the pooled
  scoring population. Include the three keys, `fighter_a_id`, `fighter_b_id`,
  numeric binary `label` for an A win and all finite real `MODEL_FEATURES`.
  The two source fighters must be distinct. The selector checks both IDs and
  the label with `orientation_flip`. Supply unique column names and unique,
  trimmed, printable fight IDs. Any `is_binary` flag in the base or feature
  rows must be true. Extra feature columns never reach the estimator.
* **Protocol** — The default is `BenchmarkConfig()`. Pass an explicit valid
  config for a different supported schedule. The selector revalidates the
  config and rebuilds the plan from metadata. It compares the entire optional
  plan, independently checks the two input ID sets and re-plans their combined
  key rows to verify actual dates and events. Row order and index values are
  immaterial. No inner join can silently discard a fight.

This checks the caller's claim against the supplied history. It cannot
recover the actual fit history of arbitrary weights, establish completeness
of a source manifest, identify duplicate bouts given fresh IDs, or prove
that supplied numerical features were available before a fight. Callers
remain responsible for fit provenance, convergence and point-in-time feature
construction. Retrospective attributes and source corrections remain risks.

## Selection and evidence

The planner owns all boundaries. By default the base covers 2001 through
2021, 2022 H1 provides initial history, and the next three half-years are
scored in order. Protection starts on 2024-01-01. Within each fold, the
last base date precedes the first calibration date and the last calibration
date precedes the first score date. One date per event and unique IDs keep
dates, events and fights together. A scored fight joins later fit histories.

Each fold mirrors the earlier features and labels with `mirror`, checks
the reverse features against `swap` and requires complementary targets
with both classes present. A fresh `Calibrator("sigmoid")` fits the raw
oriented probabilities. Identity needs no fit. Both use
`FightModel.predict_proba_symmetric` on the same ordered fights. For
calibration function g the A probability is
`(g(p_AB) + 1 - g(p_BA)) / 2`.

Validation preserves the estimator's probability dtype. Mirrored fitting
and both oriented transformations receive the native values, including
float32. The calibrator keeps its existing clipped logit transform.
Symmetric averaging uses the dtype returned by each transformation.
Promoting float32 before the logit can change the fitted sigmoid enough
to reverse the decision, even for probabilities near 0.5.

All raw, transformed and symmetric values must have the expected shapes
and lie in [0, 1]. Both binary row sums and forward plus reverse predictions
are checked against one using float64 addition and zero relative tolerance.
The absolute limit is 1e-12 for float64 and one float32 epsilon (2⁻²³) for
a pair of float32 values. Each direction has two operations on values up to
two, each with rounding error at most 2⁻²⁴, before halving. One epsilon
covers both directions and also bounds the rounding of complementary raw
values. These checks never alter a probability or set a selection margin.

A missing candidate, invalid sigmoid classes or parameters, convergence
warning, exhausted sigmoid iteration budget, failed fit or invalid prediction
aborts selection. A solver can converge at its starting point with zero
iterations. The selector checks iteration limits on linear base solvers
that expose them. A boosting iteration count can be a fixed tree budget.

`CalibrationSelection` contains the family, canonical plan, one
`LogLosses` pair per fold in plan order, pooled losses and one paired
`Prediction` per scored fight in date then ID order. Each prediction
contains its one-based fold, fight, label and unclipped probabilities.
Each plan population exposes fights, fight and event counts, observed
minimum and maximum dates and the M6.1a ID digest. Keep the dates and
events alongside the digest since it covers IDs alone.

Store the final symmetric probabilities as Python floats, which represent
float32 and float64 results exactly. For each candidate, use float64 for
historical clipping to [1e-6, 1 − 1e-6] and log-loss accumulation. This
matches the M6.1b replay. Calling the historical metric directly on a
float32 array can round a small loss difference to zero.
Take the mean negative natural log probability of the winning side over
the unique pooled fights. Each fight has equal weight. Only a strictly
lower full-precision pooled loss selects sigmoid. Exact ties select
identity. `improvement` subtracts sigmoid loss from identity loss in nats
per fight. Subtracting the two means can differ in the last bits from
averaging paired differences. There is no calibration margin. No fitted
fold object is returned.

## Historical cross-check

The isolated check used the [M6.1b pins and preparation](calibration-experiment.md)
and the evaluated logistic regression after SHA-256 verification. The
M6.1b replay ran with its ancillary unpenalized diagnostic fits omitted.
All 754 pairs matched the replay exactly in this environment. Shuffling
all three frames reproduced the selection evidence.

| Fold | Fit fights / events | Scored fights / events | Identity loss | Sigmoid loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 256 / 21 | 250 / 21 | 0.6466709783037167 | 0.64664965791781 |
| 2 | 506 / 42 | 248 / 21 | 0.6412397603104866 | 0.6411214717301418 |
| 3 | 754 / 63 | 256 / 22 | 0.6512508758519014 | 0.6515578340932173 |
| Pooled | — | 754 / 64 | 0.6464395614734969 | 0.6464978050350018 |

The pooled ID SHA-256 was
`7a545acf5c3b3e97ddf1843190b1bc8b55f3d2a7ccc77f33e4add3a9fa185638`.
Independently applying the clip, taking `-math.log` of the winning side
and dividing each `math.fsum` total by 754 gave 0.6464395614734968 and
0.6464978050350016. The mean paired difference was
−0.00005824356150489926. Identity won this comparison. The result makes
no claim of practical superiority.

Absolute tolerances with zero relative tolerance were 1e-14 for in-process
loss comparisons (summation order), 1e-12 for published full-precision
values and paired probabilities (platform arithmetic), and 5.1e-11 for the
ten-decimal fold references (rounding plus arithmetic). These tolerances
apply to verification only.

## Training integration

`src.train.development_split` plans from source fight IDs, events, dates
and binary eligibility (`result_type == "win"`). It checks eligibility
against winner sides in the training and validation periods. Only binary
validation rows contribute source identities and winner directions to the
selector manifest. Feature construction retains earlier appearances,
including pre-2001 and nonbinary history. It excludes protected fights
and appearances until after selection. The static fighter snapshot remains
retrospective. A change in configured split dates requires review of the
benchmark schedule.

The trainer checks the unmirrored feature rows against the source plan
before tuning and orders them by date and ID. `select_winner` retains
training-only walk-forward tuning. Each fitted family passes the actual
training keys, complete validation rows and the same manifest, configuration
and expected plan to the selector. A failure aborts training.

Family selection minimizes each family's selected pooled loss in grid
order. Logistic regression wins if its loss minus the minimum is strictly
below 0.002. At exactly 0.002 the lowest-loss family wins. This preference
never applies to calibration. With all choices fixed, each evaluated
model receives a new `Calibrator` fitted via `mirrored_raw` on the entire
validation period. For the pinned data this includes 256 initial fights
and 754 scored fights. Only then does training build and score the test
matchups. The production refit uses the selected family, parameters and
method on all eligible data. Sigmoid still learns from separate yearly
out-of-time predictions. No fold calibrator is reused.

## Evaluation JSON

New runs write `evaluation.json` with `calibration_protocol.version` set
to `forward_pooled_v1`. The shared object records the metric, pooling,
probability clip, optimization direction, calibration tie rule, family
order and simplicity margin. Scheduled dates are inclusive starts and
exclusive ends. The base ends at `calibration_start`. Each expanding
fit starts there and ends at that fold's `scoring_start`. Protection
starts at the final `scoring_end_exclusive`.

`base`, each fold's `calibration` and `scoring`, and `pooled` record observed
inclusive start and end dates, fight and event counts, and the
[planner's fight ID digest](chronological-benchmark.md#auditing-membership).
`initial_history` references the first fold's calibration population.
`periods.validation` still describes all validation fights.

Each `validation[family]` entry contains the following fields.

| Field | Meaning |
| --- | --- |
| `walk_forward_cv_log_loss` | Training-only tuning score |
| `calibration_method` | Selected method |
| `calibration_crossfit_log_loss` | Pooled losses keyed by `none` and `sigmoid` |
| `validation_log_loss_crossfit` | Exact selected entry in that mapping |
| `calibration_fold_log_loss` | Candidate loss pairs in shared fold order |
| `pooled_fight_ids_sha256` | Family membership cross-check against the shared pool |
| `estimator_backend` | Fitted classifier class, including XGBoost or its histogram fallback |

The selected method also appears in `model_metadata.json` as
`calibration_method` and `production_fit.calibration`. The existing
`estimator_class` there may name a pipeline wrapper.

## M6.1c.3a quality gate

`src.quality_gate.check` calls the standard-library validator in
`src.calibration_protocol`. The same checks apply to candidate reports
through `check_release` and the CLI. No model loading or dataset access
is needed. Existing release checks, including the selected validation
loss ceiling of 0.68, still apply.

The shipped artifacts have no protocol. Their legacy scores equally
weight two halves of the complete validation period and include a
reverse fit. They remain subject to the existing checks. Do not compare
these losses directly with pooled forward losses.

An explicit protocol must be a complete `forward_pooled_v1` object.
Nulls, unsupported versions and mixtures of legacy and forward evidence
fail. Without a protocol, a forward selection rule or even one family
backend, fold loss list or pooled digest signals incomplete evidence.
If **every** forward marker is removed, JSON alone cannot distinguish
the remaining fields from a legacy report.

The validator fixes the v1 schedule, metric, clip, tie rule, grid order,
margin and allowed classifier backends independently of the submitted
values. Observed populations must fit their scheduled half-open windows.
Each new fit includes the entire previous fit and scoring window. Event
counts add across those windows because the planner requires one date
per event. Multiple events may share a date. The pool covers all scoring
folds and the full validation split includes the initial history. Both
reports must agree with the resulting splits and protected test boundary.

The base, three expanding histories, three scoring windows and pool must
have eight distinct membership digests. Each history adds nonempty windows
and includes initial fights absent from the pool. The pool contains all
three disjoint scoring windows. The initial-history pointer and the family
pool digests deliberately refer back to these populations.

Clipping fixes the range of every per-fight loss and therefore every
fold and pooled mean for both candidates. With `a = 1e-6` and `b = 1 - a`,
the lower bound is `min(-log(b), -log1p(-a))` and the upper bound is
`-log(min(a, 1 - b))`, approximately 0.0000010000005 and 13.815510558
nats. Evaluating both winning sides accounts for binary64 subtraction
rounding. For bounds alone the gate allows 64 units in the last place
at each endpoint (about 1.4e-20 and 1.1e-13 nats respectively). This
covers rounding in the logarithm, successive levels of pairwise float64
summation and division without applying the larger pooling tolerance
to the lower limit.

For each family and candidate the gate recomputes the pooled mean as
`math.fsum(fold_loss * scoring_fights) / total_scoring_fights`. Regrouping
float64 operations can change the last bits relative to the trainer's
single mean across fights. The gate uses the historical full-precision
verification tolerance of 1e-12 nats per fight, absolute only, for this
reconciliation. All decisions use stored full-precision pooled scores
without tolerance. The selected loss must equal the chosen score exactly.
Sigmoid must strictly improve on identity. The lowest family score wins
in grid order unless logistic regression is less than 0.002 above it.
An excess of exactly 0.002 leaves the minimum in place.

The selected method must match metadata and production calibration in
both refit modes. Logistic regression has a `Pipeline` estimator and a
`LogisticRegression` backend. For the other families the estimator names
the classifier directly, including `HistGradientBoostingClassifier` when
used as the XGBoost fallback.

## M6.1c.3b.1 independent membership verification

Run the standalone verifier alongside the JSON quality gate for a forward
candidate. It is **always strict**. A missing protocol fails even when every
forward marker has been stripped. The shipped legacy release continues to
use the JSON gate and cannot pass forward verification.

```sh
python -m src.calibration_membership \
  --models-dir "$candidate" --processed-dir "$processed" \
  --expected-commit "$trusted_commit" \
  --raw-dir "$raw" --fights-sha256 "$trusted_fights_sha256"
```

Supply the first three options explicitly. Each directory names the exact
local directory containing its files. The raw directory, when supplied,
must contain its own `SOURCE_COMMIT`. The last two options are independently
optional. Exit status 0 means forward membership agrees, 1 indicates failed
verification and 2 indicates invalid CLI usage. No files are written or
downloaded. The verifier reads only `model_metadata.json`, `evaluation.json`,
the specified markers and `fights.parquet`. It never loads an estimator.

### Trust boundary

Obtain the expected full 40-character lowercase Git commit from a trusted
source outside the candidate. It must match the processed marker,
`meta.data_source.commit` and any requested raw marker exactly. Matching
markers establish agreement about provenance. They cannot establish that
the supplied bytes came from that commit. Use a trusted build or supply
an independently recorded lowercase SHA-256 for the complete parquet file.
Hashing reads the file as bytes before projecting the four metadata columns
from the same open file. Re-encoding or reordering the file can change this
byte digest even when membership is identical. Use stable inputs throughout
verification. The [historical pins](calibration-experiment.md#reproduction)
are rehearsal inputs only.

### Python API

All four functions are in `src.calibration_membership`.

* `verify_forward_release(models_dir, *, processed_dir, expected_commit, raw_dir=None, fights_sha256=None)`
  returns field-specific failures. An empty list means agreement.
* `load_membership(processed_dir, *, expected_commit, raw_dir=None, fights_sha256=None)`
  verifies the dataset inputs and returns immutable `Membership` evidence.
  Invalid data or access failures raise `ValueError` or `OSError`.
* `reconstruct_membership(fights, *, source_commit)` accepts a DataFrame
  whose provenance the caller has already checked. It returns the same
  evidence without file access.
* `compare_membership(meta, evaluation, evidence)` takes trusted reconstructed
  evidence and returns failures without I/O. It first applies the M6.1c.3a
  protocol validator. The standard quality gate still owns release inventory,
  general metric checks, thresholds and comparisons with a previous release.

The [canonical planner](chronological-benchmark.md) receives `fight_id`,
`event`, `event_date` and binary eligibility derived solely from `result_type`.
Only `win` qualifies. Both `draw` and `no_contest` contribute to dated history.
Any other classification fails. The planner validates even excluded rows.
Its default schedule fixes all boundaries independently of the reports.
The verifier compares the observed dates, fight and event counts and ID
digests of the base, every expanding history and scoring window, and the
pool. Each family's pooled digest must also match the reconstructed pool.

Full validation combines initial history and pooled scoring once each.
Both reports supply observed dates and counts for training, validation
and protected test. The verifier also checks training and mirrored counts,
winner test sample sizes and any reported histogram and confusion matrix
totals. The binary dataset count includes pre-base wins. The eligible
count excludes those wins and all nonbinary rows. The latest dated fight
can be later than the latest win. A production refit covers all eligible
fights through the last win. Without refitting, the count covers base
training and the end date includes validation calibration.

### Historical rehearsal and limits

For the historical pin, 9,048 dated fights comprised 8,890 wins, 67 draws
and 91 no contests. Removing 269 pre-base wins left 8,621 eligible fights.
The [published membership audit](chronological-benchmark.md#pinned-membership-audit)
gives the base, folds, pool and exclusions. Full validation contained 1,010
fights at 85 events from 2022-01-15 through 2023-12-16. Its reconstructed
ID digest was `420f3c0c05734d0f0c2c7fb645c9813bdbe0864749ce31e0dacd224959e75c53`.
The protected test contained 1,565 fights at 127 events from 2024-01-13
through 2026-12-12. Temporary synthetic forward reports exercised these
checks. The shipped release retains its original legacy scores.

An ID digest omits event assignments and dates. A reassignment preserving
window membership, date extrema and event counts can go undetected.
The periods themselves publish neither ID digests nor event counts.
Full validation has separate initial and pooled evidence, while protected
ID substitutions can preserve all reported fields. This check cannot prove
actual training or scoring coverage, labels, fitted weights, predictions or
losses. A permutation of fold losses preserving the weighted means may also
be invisible.

## M6.1c.3b.2 release verification

Both [CI jobs](../.github/workflows/tests.yml) read the committed dataset
pin with `python -m src.fetch_data --print-pinned-commit` before training
can replace metadata. [Refresh](../.github/workflows/refresh.yml) instead
resolves upstream once with `--print-latest-commit`. Both commands require
a nonzero, lowercase 40-character Git SHA. The jobs pass that value to
`src.fetch_data --commit` and retain it independently for verification.
Explicit fetch requires a download directory, four CSVs and the matching
raw marker. It refuses user-managed checkouts. Normal application fetching
retains its existing checkout behavior.

For the documented manual raw checkout, the local integration test verifies
Git HEAD against the model pin. If the checkout has no download marker, the
test writes the verified HEAD to a temporary marker outside the checkout.
Downloaded layouts still need their original marker. CI and the release
verifier always require both raw and processed markers.

`src.release_verification` runs `quality_gate.check_release` in both modes.
The shipped path alone recognizes the seven SHA-256 hashes of the approved
legacy release at `1e0eac1189ee75d4293a99b5f44483f445591c40`. It checks
the metadata pin and reconstructs membership from the pinned dataset
without requiring forward reports. Changing even one file removes that
exception. Shipped CI also runs pytest, Streamlit startup and the
post-checkout inventory and hash comparison.

Every other shipped release and **every candidate** must pass
`calibration_membership.verify_forward_release` with both marker directories
and the original pin. The release layer additionally requires one result
each for logistic regression, random forest and XGBoost, plus the three
trainer baselines. Only the three trained families supply diagnostics.
Each needs a calibration curve, reversal gap, 20-bin histogram and labelled
2×2 confusion matrix. The membership check reconciles integer counts and
sample sizes against protected fights. The release layer also checks common
outcome totals across families, predicted counts at the 0.5 boundary and
accuracy against the matrix diagonal using the existing rounding tolerance.
The constant 0.5 baseline predicts Fighter A on every tie. Its accuracy
must match the share of actual A wins in the reconciled matrices within
that same tolerance.
These checks cannot recover per-fight predictions.

Both training paths move the entire committed model directory aside before
one training run. Refresh passes that snapshot as `--previous-dir` to retain
the existing dataset and test-loss regression checks. An inventory digest
binds the seven named release files immediately after training, across
pytest and verification, and again at staging. The three specific ignored
`candidate_<family>.joblib` outputs may remain beside the release. They are
never staged. Missing, empty, linked or unexpected artifacts fail verification.

### Publication authorization

The refresh workflow is disabled. If independently enabled, its scheduled
and manual runs are restricted to `refs/heads/main`. Only the repository
Actions variable `GIDIGBO_ALLOW_MODEL_PUBLICATION` set to the literal
`true` permits publication. Leave it unset to keep publication off.
Manual `force` requests training on an unchanged pin and grants no other
permission. A skipped, cancelled or failed check or verification step
cannot authorize publication.

The read-only refresh job checks the exact ref and opt-in in Bash before
checkout because Actions string equality ignores case. Its upstream API
token has read access only. Only successful checks and exact authorization
permit transfer of the seven verified files as a one-day workflow artifact.

Only a successful transfer can start the separate publication job with
repository write access. Neither checkout persists credentials. Publication
uses the triggering commit and requires a clean index. It checks the exact
downloaded inventory and compares its digest with the independent refresh
job output before copying files. The staging helper adds only the seven
allowlisted paths and checks each indexed blob against the verified bytes.
No staged changes means no commit or push. The push step alone receives
the write token in its shell environment and supplies it to Git through a
process-local helper. A normal push fails if main has advanced independently.
This assumes trusted main-branch code, Actions configuration, runner and
dataset build. The digest binds bytes within the run and provides no proof
of estimator fit history or upstream authenticity.
