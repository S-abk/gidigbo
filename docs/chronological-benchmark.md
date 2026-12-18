# M6.1a historical calibration benchmark

`src.chronological_benchmark` plans a historical replay. It produces no predictive
performance estimates and establishes no superior calibration method.

## Why the direction matters

`src.train.choose_calibration` divides the validation period into two halves.
One pass fits on the earlier half and scores the later half. The reverse pass
fits on later outcomes before scoring earlier fights. Holding out those fights
does not make those later outcomes available at the earlier scoring date.
Production training and selection remain unchanged.

## Fixed development protocol

Every interval includes its start and excludes its end. Only binary outcomes
are eligible. The base estimator's training window is [2001-01-01, 2022-01-01).
Earlier fights may contribute to upstream feature histories. The first six months
of 2022 provide initial calibration history and are never scored.

| Fold | Calibration history | Scoring period |
| --- | --- | --- |
| 1 | [2022-01-01, 2022-07-01) | [2022-07-01, 2023-01-01) |
| 2 | [2022-01-01, 2023-01-01) | [2023-01-01, 2023-07-01) |
| 3 | [2022-01-01, 2023-07-01) | [2023-07-01, 2024-01-01) |

A scored fight enters all subsequent calibration histories. The last training
date must precede the first calibration date, and the last calibration date
must precede the first scoring date in each fold. Fights from 2024-01-01
onward remain a protected historical benchmark. Keep them out of fitting,
scoring, candidate selection and tuning decisions in this development protocol.

## Planning from caller-supplied rows

Given the processed fights DataFrame `fights`, use the same binary inclusion rule
as the dataset builder. Draws and no contests have a missing winner side.

```python
from src.chronological_benchmark import BenchmarkConfig, plan_benchmark

rows = fights[["fight_id", "event", "event_date"]].assign(
    is_binary=fights["winner_side"].notna()
)
plan = plan_benchmark(rows, BenchmarkConfig())
for fold in plan.folds:
    print(fold.calibration.max_date, fold.scoring.min_date, fold.scoring.fight_count)
print(plan.pooled.digest)
```

The planner needs only those four columns. It ignores the DataFrame index,
fighter orientation, winner direction and any extra columns. Supply one row
per canonical fight ID before mirroring. A repeated ID fails even across events.
The processed `event` name is the event key used in the dataset join. Each
key must have one date, while multiple keys may share a date. Grouping by
calendar boundaries keeps an entire eligible event and all other events on
its date together within each fold. The caller must resolve aliases and
provide stable IDs. Metadata alone cannot identify copies assigned fresh IDs.

IDs and event keys must be trimmed, nonempty printable strings. Dates may be
calendar dates, strict YYYY-MM-DD strings or timezone-free midnight timestamps.
`is_binary` must be boolean. Validation covers the entire input, including
excluded rows. Invalid future metadata fails the request. Appending valid
protected rows changes only exclusion accounting.

`BenchmarkConfig` accepts explicit `date` values for `base_start`,
`calibration_start` and a tuple of `scoring_edges`. Adjacent edges define
contiguous scoring windows. The final edge starts protection. Synthetic
protocols can narrow the 2001–2023 range. All boundaries must strictly increase.
Base and scoring windows must be nonempty. The default minimum calibration
history is one fight, a structural check only. Set `min_calibration_fights`
to require a larger history.

## Auditing membership

The frozen `BenchmarkPlan` includes the configuration, base population, folds,
pooled scoring population and three exclusions. Count each row once by combining
`non_binary` (all dates), `before_base` (binary), `base`, `folds[0].calibration`,
`pooled` and `protected` (binary). An event may contain both binary and
non-binary fights, so reconcile event keys by union. The pooled window must
exactly equal the concatenated scoring folds.

Each `Population` exposes `fights` ordered by date then ID, `fight_ids`,
`fight_count`, `event_count`, `min_date`, `max_date` and `digest`. Empty
exclusions have no observed dates. The digest covers IDs alone, sorted
lexicographically, joined by a single newline without a trailing newline,
encoded as UTF-8 and hashed with SHA-256. Record boundaries and event metadata
alongside it to audit date changes.

### Pinned membership audit

For source commit `32a944381ee622963a979cc40fa6a9c12d401f4e`, independent
date filters and binary outcome codes give the following reference values.
The planner uses no dataset-specific counts or digests.

| Population | Fights | Events | Fight ID SHA-256 |
| --- | ---: | ---: | --- |
| Before base | 269 | 33 | `e3d2c9e5c849831478a89706e65a42dc43ffcdcad1e311740b51eddba018525b` |
| Base | 6,046 | 556 | `308c6ac200eb1ac594f26a9424b93efe2b5adf09dd5becf2f75656c91a5db49c` |
| Calibration 1 | 256 | 21 | `b9d4296c2d355f87947dab8badcce91087fda4c464867c50184ba6405991b92d` |
| Scoring 1 | 250 | 21 | `222ccad8efde9e52f01e9ded8d7cfe32bec0dba5efa3f1ecf74fe409c31a489d` |
| Calibration 2 | 506 | 42 | `36d8b83f564f9336295197baa9088a165dbc7684201e581b624e8dc212a4c12c` |
| Scoring 2 | 248 | 21 | `49ac249bf241b2b4215af15ab90210646429f5bf34fecbcde2e2ea213787e2bc` |
| Calibration 3 | 754 | 63 | `8c38a6b84c4bf88ffcc9ee545072067541ecb4572c315b3ed3b41e091cb85d48` |
| Scoring 3 | 256 | 22 | `f5ad2afed91168d028cbf2bbec32a8434bf258aa6f9b415687dc58c334fe12f1` |
| Pooled | 754 | 64 | `7a545acf5c3b3e97ddf1843190b1bc8b55f3d2a7ccc77f33e4add3a9fa185638` |
| Protected | 1,565 | 127 | `781214ca4da59e6e44b9c10390e9954d0717cc9f6113e8e8c7055f04297140f1` |
| Non-binary | 158 | 145 | `d4b6b44da43f3074d082b97fb89f5e8cab4655b7ad00fd31c372deb367566df9` |

## Limits and future use

A later experiment can join by fight ID, verify the frozen evaluated estimator
(`models/evaluated_model.joblib`) and its base training provenance, and compare
calibration candidates with an uncalibrated reference on identical scoring
rows. Fit each candidate only on that fold's earlier calibration history.
No estimator or calibrator is loaded or run by this planner.

Structural chronology cannot establish that retrospectively reconstructed
features, fighter attributes, corrected outcomes or source revisions were
available at prediction time. Event dates give no publication timestamps.
This replay remains separate from [M5 prospective evaluation](prospective-evaluation.md),
which uses recorded pre-event forecasts and their settled outcomes.
