# M6.1c.1 • Forward-only calibration selection

`src.calibration_selection.select_forward_calibration` chooses between identity
(`none`) and `sigmoid` for one frozen winner model. It runs in memory and
returns immutable evidence. Training, inference, artifact formats, quality
checks and deployment still use the shipped code.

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

## Future integration review

1. **Training inputs.** Replace the two directions in
   `src.train.choose_calibration` when authorized. Its current model and
   validation arguments lack independent training membership and source
   sides. Have `main` retain them after `split`, reconcile the split with
   the planner and pass the same protocol and membership to every family
   after training-only walk-forward tuning and base fitting. Keep the
   protected test out of every choice. Verify the actual estimator backend,
   especially the histogram fallback under the `xgboost` family name.
2. **Evaluated fit and family choice.** Use the chosen method for a fresh
   evaluated fit on the entire validation period with `mirrored_raw`,
   including the initial history. Compare families on their selected
   pooled scores over identical IDs. The existing logistic preference
   applies only if another family's advantage is strictly below
   `SIMPLICITY_MARGIN = 0.002`. Keep that decision separate. Evaluate
   on the protected test only after selection. A changed winner can also
   affect joint, round, importance and agreement reports.
3. **JSON compatibility.** Preserve the existing per-family
   `evaluation.json` validation keys. `calibration_crossfit_log_loss`
   would become the two pooled scores and `validation_log_loss_crossfit`
   the selected entry. Legacy scores average two half losses equally,
   including a reverse fit, and cover the full validation population.
   New scores exclude the warm-up fights. Keep `periods.validation` for
   the full period and `walk_forward_cv_log_loss` for tuning. Update
   `selection_rule`. Keep `calibration_method` consistent across validation,
   `model_metadata.json` and `production_fit.calibration`. Add a shared
   protocol version such as `forward_pooled_v1`, boundaries, observed
   dates, population counts and digests, fold scores and tie rule. Treat
   absent versions on shipped artifacts as legacy. Avoid comparing the
   two protocols as if they measured the same population.
4. **Gate and refit.** The current quality gate reconciles the chosen score
   within 1e-9, applies a 0.68 selected validation ceiling and checks
   metadata, split counts, test results, refit agreement and release
   regressions. It cannot establish chronology. Add version-aware checks
   for common membership, fold accounting and selection while retaining
   legacy artifact acceptance. Review the ceiling on the changed population.
   Keep `refit_for_production` separate. It refits the chosen configuration
   on all available eligible fights and, for sigmoid, learns from yearly
   out-of-time predictions. Never reuse a selection fold's weights.
5. **Publication risk.** The build workflow imports modules. The tests
   workflow checks shipped artifacts and independently retrains. Exercise
   both paths before migration. The scheduled or manually forced refresh
   retrains, tests, compares with the previous release and can commit and
   push models automatically. A passing legacy gate could publish changed
   choices without checking the new protocol. Review migration and
   publication controls before enabling integration. No workflow or
   refresh setting changes here.
