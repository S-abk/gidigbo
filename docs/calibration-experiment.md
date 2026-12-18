# M6.1b • Forward-only historical calibration

## Question and design

Does the repository's sigmoid improve out-of-time winner probabilities over
identity on the same frozen logistic regression? This is a historical
development comparison. The candidate, windows, primary loss and uncertainty
settings were fixed before scoring. No configuration is selected by this run.

The [M6.1a planner](chronological-benchmark.md) supplies the half-open windows,
binary eligibility and date-then-ID ordering. The following are **observed**
first and last dates. SHA-256 covers sorted fight IDs joined with one LF and no
trailing newline in UTF-8.

| Population | First | Last | Fights | Events | Membership SHA-256 |
|---|---|---|---:|---:|---|
| Base | 2001-02-23 | 2021-12-18 | 6046 | 556 | `308c6ac200eb1ac594f26a9424b93efe2b5adf09dd5becf2f75656c91a5db49c` |
| Fit 1 | 2022-01-15 | 2022-06-25 | 256 | 21 | `b9d4296c2d355f87947dab8badcce91087fda4c464867c50184ba6405991b92d` |
| Score 1 | 2022-07-02 | 2022-12-17 | 250 | 21 | `222ccad8efde9e52f01e9ded8d7cfe32bec0dba5efa3f1ecf74fe409c31a489d` |
| Fit 2 | 2022-01-15 | 2022-12-17 | 506 | 42 | `36d8b83f564f9336295197baa9088a165dbc7684201e581b624e8dc212a4c12c` |
| Score 2 | 2023-01-14 | 2023-06-24 | 248 | 21 | `49ac249bf241b2b4215af15ab90210646429f5bf34fecbcde2e2ea213787e2bc` |
| Fit 3 | 2022-01-15 | 2023-06-24 | 754 | 63 | `8c38a6b84c4bf88ffcc9ee545072067541ecb4572c315b3ed3b41e091cb85d48` |
| Score 3 | 2023-07-01 | 2023-12-16 | 256 | 22 | `f5ad2afed91168d028cbf2bbec32a8434bf258aa6f9b415687dc58c334fe12f1` |
| Pooled | 2022-07-02 | 2023-12-16 | 754 | 64 | `7a545acf5c3b3e97ddf1843190b1bc8b55f3d2a7ccc77f33e4add3a9fa185638` |

The audit also checks all M6.1a exclusion counts and digests. Only eligibility
metadata is needed to count protected rows. Both fights and appearances are
restricted to dates before 2024-01-01 before feature construction. Pre-2001
appearances and earlier nonbinary outcomes still contribute to history.
The existing training table provides strictly earlier-date profiles and stable
fighter A assignment. Fight IDs, events, dates, fighter orientation and binary
labels must agree across the join. Static fighter attributes come from a
retrospective snapshot.

## Reproduction

Run in an isolated copy with the pinned processed files and shipped models.
The command prints aggregate JSON to stdout. Imports have no experiment side
effects. No training, download, ledger or model write is needed.

```sh
env -i PATH=/usr/bin:/bin OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2 \
  /home/epsilon/prac/gidigbo-local/.venv/bin/python -m src.calibration_experiment
```

`src.calibration_experiment.run_experiment()` returns an immutable `Experiment`
with the plan, ordered observations, digest, fitted parameters, fold summaries
and pooled summary. Each observation exposes both probabilities, reversal
errors and paired metric contributions. `prediction_digest(observations)`
sorts by ascending event date then fight ID. It hashes the UTF-8 encoding of
one compact JSON array of arrays with Python `json.dumps`, `ensure_ascii=True`,
`separators=(",", ":")` and no final newline. Each inner array holds fight ID,
event, ISO calendar date, one-based fold integer, integer A-win label and
the two unclipped binary64 probabilities as Python `float.hex()` strings in
identity then sigmoid order. Runtime and timestamps are excluded.

| Input | Pin |
|---|---|
| Git baseline | `b39534bcff0f76bb0785172955ee5b3482d5c0b2` |
| Baseline tree | `6822a9f9795359fc9f9e2f8c6215f77474e37d65` |
| Dataset commit | `32a944381ee622963a979cc40fa6a9c12d401f4e` |
| Evaluated model SHA-256 | `618f38913e81a275fce50aabdc43d4bf1b94798c4d61283c170f2bd7d63708c1` |
| Fights SHA-256 | `dcb8918ae2b9a2dc06847f514ec72522310392780033a183cf32cc2a77d45bc0` |
| Appearances SHA-256 | `077190a35252f9a5e9c8fc0e01cdc07788e78743ffb508589bbb10cf9665769f` |
| Fighters SHA-256 | `152200ec1c7c1d6738fb3fa160c49949f627e0d9f7fc9fdffb5a8934a1cbe67b` |

The verified bytes of `evaluated_model.joblib` contain a StandardScaler and
40-feature logistic regression (L2, C = 0.01, intercept, lbfgs, tolerance
0.0001, seed 42, 22 of 2000 iterations), with 12,092 mirrored training rows
and identity calibration. Metadata records a separate production refit on
8,621 fights through 2026-12-12. Its weights are excluded.

For each fold, `src.train.mirrored_raw` creates two orientations per earlier
fight with complementary targets. A fresh `Calibrator("sigmoid")` fits
logistic regression on clipped raw logits (L2, C = 1e6, intercept, lbfgs,
tolerance 0.0001, maximum 1000 iterations). Both wrappers share the frozen
estimator. Each calls `predict_proba_symmetric` to average the oriented
probability with one minus its reverse **after** applying its own calibration.
A scored fight contributes exactly once. Its label becomes eligible for fitting
only in subsequent folds.

## Estimands and diagnostics

Historical `src.evaluate.metrics` clips probabilities to [0.000001, 0.999999].
Accuracy predicts A for p ≥ 0.5, including exact ties. M5 prospective paired
directional accuracy requires both forecasts to choose a side. Disagreement
here counts strictly opposing sides, with ties counted separately. Reversal
error is the absolute deviation of the two symmetric probabilities' sum from
one, checked to 1e-12. Favorite confidence averages max(p, 1 − p).

Primary improvement is identity minus sigmoid natural log loss in nats per
fight. Secondary improvement uses the same sign for binary Brier loss.
Accuracy and Brier skill (1 − Brier / 0.25) use sigmoid minus identity.
Positive values favor sigmoid. Pooled results score the union directly.
Mean signed contributions must agree with arm differences within 1e-12.

The diagnostic jointly estimates intercept and slope by unpenalized logistic
regression of A's outcome on logit(p) after the same clipping (lbfgs,
tolerance 1e-10, maximum 1000 iterations). The intercept allows a free slope.
No separate calibration-in-the-large estimate with slope fixed at one is
reported. One class, constant predictions, complete or quasi separation and
failed fits give unavailable estimates. Reliability groups oriented A-win
probabilities into ten fixed equal-width bins, left-inclusive with the final
bin closed. ECE averages absolute gaps weighted by fight count. These bins
do not evaluate favorite confidence.

Each 95% interval uses the M5 event bootstrap with 2,000 replicates, minimum
20 events, and a fresh local `Random(42)` per metric and population. Draw as
many events as observed with replacement from lexicographically sorted event
names. Sum paired contributions over whole events, including repeated draws,
and divide by all drawn fights. Skill differences scale Brier improvements
by four. Linearly interpolate sorted replicates at (n − 1)q for the 2.5th
and 97.5th percentiles. Insufficient coverage, any invalid replicate or
degenerate endpoints leave an interval unavailable. Strictly positive bounds
favor sigmoid, strictly negative bounds favor identity and either endpoint
equal to zero or bounds spanning zero are inconclusive.

## Observed results

**The comparison is inconclusive.** Identity had slightly lower pooled loss
on both measures. None of the available intervals excludes zero.

### Sigmoid fits

| Fold | Mirrored rows | Logit coefficient | Intercept |
|---|---:|---:|---:|
| 1 | 512 | 1.0147067991951222 | -9.087319195084805e-17 |
| 2 | 1012 | 1.0204636317608797 | -4.343515364345738e-17 |
| 3 | 1508 | 1.0422117313432675 | 7.397102240827287e-17 |

### Historical performance

| Scope | Arm | Log loss | Brier | Accuracy | ROC AUC | Brier skill |
|---|---|---:|---:|---:|---:|---:|
| 1 | Identity | 0.6466709783 | 0.2283599481 | 0.5840000000 | 0.6645007720 | 0.0865602075 |
| 1 | Sigmoid | 0.6466496579 | 0.2283744699 | 0.5840000000 | 0.6645007720 | 0.0865021204 |
| 2 | Identity | 0.6412397603 | 0.2260304472 | 0.6008064516 | 0.6701822917 | 0.0958782113 |
| 2 | Sigmoid | 0.6411214717 | 0.2260158291 | 0.6008064516 | 0.6701822917 | 0.0959366834 |
| 3 | Identity | 0.6512508759 | 0.2295840966 | 0.6406250000 | 0.6659942539 | 0.0816636136 |
| 3 | Sigmoid | 0.6515578341 | 0.2296849590 | 0.6406250000 | 0.6659942539 | 0.0812601640 |
| Pooled | Identity | 0.6464395615 | 0.2280093722 | 0.6087533156 | 0.6666760693 | 0.0879625111 |
| Pooled | Sigmoid | 0.6464978050 | 0.2280436241 | 0.6087533156 | 0.6667254328 | 0.0878255034 |

### Paired improvements

| Scope | Metric | Improvement | Lower 95% | Upper 95% | Interpretation |
|---|---|---:|---:|---:|---|
| 1 | Log loss | 0.000021320386 | -0.000609734635 | 0.000558419204 | Inconclusive |
| 1 | Brier | -0.000014521784 | -0.000277249630 | 0.000210214398 | Inconclusive |
| 1 | Brier skill | -0.000058087138 | -0.001108998519 | 0.000840857590 | Inconclusive |
| 1 | Accuracy | 0 | — | — | Unavailable (degenerate) |
| 2 | Log loss | 0.000118288580 | -0.000437939537 | 0.000614033601 | Inconclusive |
| 2 | Brier | 0.000014618047 | -0.000227226362 | 0.000232988836 | Inconclusive |
| 2 | Brier skill | 0.000058472190 | -0.000908905447 | 0.000931955343 | Inconclusive |
| 2 | Accuracy | 0 | — | — | Unavailable (degenerate) |
| 3 | Log loss | -0.000306958241 | -0.001466260798 | 0.000921349887 | Inconclusive |
| 3 | Brier | -0.000100862403 | -0.000560496260 | 0.000394728623 | Inconclusive |
| 3 | Brier skill | -0.000403449613 | -0.002241985041 | 0.001578914493 | Inconclusive |
| 3 | Accuracy | 0 | — | — | Unavailable (degenerate) |
| Pooled | Log loss | -0.000058243562 | -0.000553297114 | 0.000450699862 | Inconclusive |
| Pooled | Brier | -0.000034251917 | -0.000235712289 | 0.000169508035 | Inconclusive |
| Pooled | Brier skill | -0.000137007669 | -0.000942849156 | 0.000678032138 | Inconclusive |
| Pooled | Accuracy | 0 | — | — | Unavailable (degenerate) |

Every metric in every scope had 2,000 valid and zero invalid replicates.
In all three folds and pooled, there were zero directional disagreements
and zero exact ties in either arm. Every accuracy replicate was exactly
zero on the improvement scale. The maximum reversal error was
1.1102230246251565e-16 for each arm in each scope.

### Oriented calibration

| Scope | Arm | Mean p(A) | Mean favorite confidence | Joint intercept | Joint slope | ECE |
|---|---|---:|---:|---:|---:|---:|
| 1 | Identity | 0.5033406194 | 0.6187367503 | -0.1740349805 | 1.0414496872 | 0.0476255786 |
| 1 | Sigmoid | 0.5033932656 | 0.6202830432 | -0.1740349806 | 1.0263552862 | 0.0496016108 |
| 2 | Identity | 0.4976813563 | 0.6172247905 | -0.0608614725 | 1.0868813654 | 0.0525110570 |
| 2 | Sigmoid | 0.4976555002 | 0.6193234051 | -0.0608614710 | 1.0650858414 | 0.0603544112 |
| 3 | Identity | 0.4988468556 | 0.6251056477 | -0.0808448450 | 0.9340852840 | 0.0549923702 |
| 3 | Sigmoid | 0.4987238317 | 0.6297677108 | -0.0808448447 | 0.8962528972 | 0.0458122992 |
| Pooled | Identity | 0.4999534831 | 0.6204018321 | -0.1047668244 | 1.0143417431 | 0.0290374920 |
| Pooled | Sigmoid | 0.4999206649 | 0.6231876648 | -0.1046381614 | 0.9875113927 | 0.0335375625 |

### Reliability by fighter A probability

Each row shows count, mean prediction, observed A-win frequency and absolute
gap for each arm. Empty bins have no estimates. Counts sum to the
population size separately for each arm.

#### Fold 1 (250 fights)

| Bin | Identity n | Mean | Observed | Gap | Sigmoid n | Mean | Observed | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1) | 0 | — | — | — | 0 | — | — | — |
| [0.1, 0.2) | 6 | 0.17441846 | 0.00000000 | 0.17441846 | 8 | 0.17811308 | 0.00000000 | 0.17811308 |
| [0.2, 0.3) | 13 | 0.25270285 | 0.23076923 | 0.02193362 | 12 | 0.26220067 | 0.33333333 | 0.07113267 |
| [0.3, 0.4) | 43 | 0.34800884 | 0.37209302 | 0.02408418 | 42 | 0.34708450 | 0.35714286 | 0.01005836 |
| [0.4, 0.5) | 58 | 0.45309406 | 0.44827586 | 0.00481820 | 58 | 0.45241235 | 0.44827586 | 0.00413649 |
| [0.5, 0.6) | 59 | 0.54617137 | 0.40677966 | 0.13939171 | 57 | 0.54494686 | 0.42105263 | 0.12389423 |
| [0.6, 0.7) | 51 | 0.64060811 | 0.62745098 | 0.01315713 | 53 | 0.64097587 | 0.60377358 | 0.03720229 |
| [0.7, 0.8) | 15 | 0.75141994 | 0.73333333 | 0.01808661 | 15 | 0.75442540 | 0.73333333 | 0.02109207 |
| [0.8, 0.9) | 5 | 0.81864953 | 0.80000000 | 0.01864953 | 5 | 0.82189301 | 0.80000000 | 0.02189301 |
| [0.9, 1.0] | 0 | — | — | — | 0 | — | — | — |

#### Fold 2 (248 fights)

| Bin | Identity n | Mean | Observed | Gap | Sigmoid n | Mean | Observed | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1) | 1 | 0.09144905 | 0.00000000 | 0.09144905 | 1 | 0.08761939 | 0.00000000 | 0.08761939 |
| [0.1, 0.2) | 5 | 0.16107373 | 0.00000000 | 0.16107373 | 5 | 0.15658990 | 0.00000000 | 0.15658990 |
| [0.2, 0.3) | 17 | 0.25780953 | 0.23529412 | 0.02251541 | 18 | 0.25621481 | 0.22222222 | 0.03399259 |
| [0.3, 0.4) | 41 | 0.35615096 | 0.41463415 | 0.05848318 | 40 | 0.35476361 | 0.42500000 | 0.07023639 |
| [0.4, 0.5) | 61 | 0.45565319 | 0.44262295 | 0.01303024 | 61 | 0.45475737 | 0.44262295 | 0.01213442 |
| [0.5, 0.6) | 58 | 0.54433818 | 0.44827586 | 0.09606232 | 58 | 0.54523347 | 0.44827586 | 0.09695761 |
| [0.6, 0.7) | 44 | 0.64105134 | 0.68181818 | 0.04076684 | 43 | 0.64244659 | 0.69767442 | 0.05522783 |
| [0.7, 0.8) | 17 | 0.73987178 | 0.70588235 | 0.03398942 | 18 | 0.74150293 | 0.66666667 | 0.07483626 |
| [0.8, 0.9) | 3 | 0.82062352 | 1.00000000 | 0.17937648 | 3 | 0.82514690 | 1.00000000 | 0.17485310 |
| [0.9, 1.0] | 1 | 0.93079800 | 1.00000000 | 0.06920200 | 1 | 0.93414632 | 1.00000000 | 0.06585368 |

#### Fold 3 (256 fights)

| Bin | Identity n | Mean | Observed | Gap | Sigmoid n | Mean | Observed | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1) | 0 | — | — | — | 0 | — | — | — |
| [0.1, 0.2) | 1 | 0.19649481 | 0.00000000 | 0.19649481 | 1 | 0.18727778 | 0.00000000 | 0.18727778 |
| [0.2, 0.3) | 23 | 0.25862665 | 0.30434783 | 0.04572117 | 27 | 0.25709775 | 0.25925926 | 0.00216151 |
| [0.3, 0.4) | 46 | 0.34548103 | 0.28260870 | 0.06287233 | 45 | 0.34722009 | 0.33333333 | 0.01388676 |
| [0.4, 0.5) | 65 | 0.45079753 | 0.41538462 | 0.03541291 | 62 | 0.45117036 | 0.40322581 | 0.04794455 |
| [0.5, 0.6) | 49 | 0.54538539 | 0.61224490 | 0.06685951 | 49 | 0.54727696 | 0.61224490 | 0.06496794 |
| [0.6, 0.7) | 49 | 0.65216436 | 0.63265306 | 0.01951130 | 43 | 0.65174124 | 0.60465116 | 0.04709007 |
| [0.7, 0.8) | 15 | 0.73632703 | 0.53333333 | 0.20299370 | 21 | 0.73290511 | 0.61904762 | 0.11385749 |
| [0.8, 0.9) | 8 | 0.83013463 | 0.87500000 | 0.04486537 | 8 | 0.83930827 | 0.87500000 | 0.03569173 |
| [0.9, 1.0] | 0 | — | — | — | 0 | — | — | — |

#### Pooled (754 fights)

| Bin | Identity n | Mean | Observed | Gap | Sigmoid n | Mean | Observed | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0.0, 0.1) | 1 | 0.09144905 | 0.00000000 | 0.09144905 | 1 | 0.08761939 | 0.00000000 | 0.08761939 |
| [0.1, 0.2) | 12 | 0.17069785 | 0.00000000 | 0.17069785 | 14 | 0.17108085 | 0.00000000 | 0.17108085 |
| [0.2, 0.3) | 53 | 0.25691155 | 0.26415094 | 0.00723939 | 57 | 0.25789322 | 0.26315789 | 0.00526467 |
| [0.3, 0.4) | 130 | 0.34968228 | 0.35384615 | 0.00416387 | 127 | 0.34955116 | 0.37007874 | 0.02052758 |
| [0.4, 0.5) | 184 | 0.45313120 | 0.43478261 | 0.01834859 | 181 | 0.45277723 | 0.43093923 | 0.02183800 |
| [0.5, 0.6) | 166 | 0.54529885 | 0.48192771 | 0.06337114 | 164 | 0.54574441 | 0.48780488 | 0.05793953 |
| [0.6, 0.7) | 144 | 0.64467588 | 0.64583333 | 0.00115746 | 139 | 0.64476113 | 0.63309353 | 0.01166761 |
| [0.7, 0.8) | 47 | 0.74242606 | 0.65957447 | 0.08285159 | 54 | 0.74174891 | 0.66666667 | 0.07508224 |
| [0.8, 0.9) | 16 | 0.82476220 | 0.87500000 | 0.05023780 | 16 | 0.83121075 | 0.87500000 | 0.04378925 |
| [0.9, 1.0] | 1 | 0.93079800 | 1.00000000 | 0.06920200 | 1 | 0.93414632 | 1.00000000 | 0.06585368 |

## Reproduction evidence

Two independent CLI processes produced byte-identical aggregate JSON.
A separate calculation from the in-memory observations and another run
with each input DataFrame shuffled (pandas random state 77) reproduced the
same JSON, membership and prediction digest. Both Python and NumPy global
RNG states were unchanged. The prediction manifest SHA-256 was
`ce16761d14c58fd7423d37d850581b0da5c5e81fe4b8436d09ea50453e59d575`.
The aggregate stdout SHA-256, including the final newline, was
`1653a531902ff504d7b63b09888946551720d916316ea579005d679ced35bddb`.

The independent calculation decoded each manifest probability, applied
the historical clip, computed −ln(p for the winning side) and (p − y)²,
and divided each `math.fsum` total by 754. The last column uses the sum
of within-fight differences. All six values agreed within absolute 1e-14
with zero relative tolerance.

| Metric | Identity | Sigmoid | Paired improvement |
|---|---:|---:|---:|
| Log loss | 0.6464395614734968 | 0.6464978050350016 | -0.00005824356150489926 |
| Brier | 0.22800937222507692 | 0.22804362414227244 | -0.00003425191719552279 |

Python 3.12.3, pandas 3.0.6, NumPy 2.5.3, SciPy 1.18.1, scikit-learn
1.9.1, joblib 1.6.0, PyArrow 25.0.1, XGBoost 3.4.1 and threadpoolctl
3.8.0 were installed. The six environment limits above were set to two.
Both OpenBLAS pools and OpenMP reported two threads each. The runs were
sequential with single-threaded parquet reads. Different CPU instructions,
BLAS implementations or library versions can change final bits and hence
the exact digest. The tolerances above apply to numerical cross-checks
within this environment.

GNU `/usr/bin/time -f '%e %M'` measured elapsed wall seconds and process
peak resident memory in KiB, including interpreter startup, imports and
aggregate JSON output. The two CLI runs measured 5.70 s / 398,032 KiB and
5.70 s / 418,236 KiB.

## Interpretation and limits

Sigmoid raised mean favorite confidence by about 0.28 percentage points
without changing any pick. Small log-loss gains in the first two folds
were outweighed by the loss in the third. Pooled Brier loss and ECE also
rose. Bin membership can shift with small probability changes, and the
two extreme pooled bins have just one fight each. The tiny observed
differences establish neither practical benefit nor equivalence.

The intervals condition on the realized out-of-fold forecasts, frozen
weights and observed expanding histories. They preserve within-event
clustering. They omit calibration refitting uncertainty and do not fully
capture recurring fighters or shared histories. Each fold has only 21–22
events. The historical validation period was previously used in model
selection. Chronological calibration cannot establish contemporaneous
availability of source revisions, results or retrospective fighter
metadata. M6.2 should investigate the latter limitation.

Retain identity as the reference and leave production unchanged. A
prespecified prospective comparison with paired forecasts recorded before
events, subsequently settled outcomes and sufficient event coverage would
be needed to support a deployment claim.
