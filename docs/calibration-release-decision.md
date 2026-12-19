# M6.1c.5 | Calibration experiment and release decision

**2026-12-19 — Retain the incumbent.** The existing committed legacy artifacts
remain the active release. The M6.1c.4 candidate passed the release safeguards
and selected the same winner configuration. Both evaluated models picked
1,019 of 1,565 winners correctly and agreed on every pick. Probability
differences were at floating-point scale. Neither practical nor statistical
improvement was demonstrated.

No production release, publication or deployment took place. Automatic
refresh remained disabled at the decision date. The merged
[forward-only pipeline](calibration-selection.md) remains the approved
method for future controlled retraining. Publication requires separate
authorization.

## Question and controls

Would forward-only calibration selection on the same data justify replacing
the incumbent? M6.1c.4 ran training once in an isolated checkout of source
commit `04f688974d9113850fb75831ed5c842c927e021e` (tree
`9fc4ea2af3df2185716edaefa3d7f5fef203f425`). The run used independent raw
inputs, a read-only incumbent snapshot, empty output locations and two
CPU threads. It used no downloads or live ledger. The original checkout
and its artifacts were preserved.

The raw and processed markers and model metadata agreed on dataset commit
`32a944381ee622963a979cc40fa6a9c12d401f4e`. The fights, appearances and
fighters tables matched the [historical hashes](calibration-experiment.md#reproduction).
Their ordered data frames also matched across the two copies.
All 7,056 development rows built without protected fights or appearances
matched their full-history counterparts. The method tables also matched.

Of 9,048 dated fights, 8,890 had binary outcomes, 67 were draws and 91 were
no contests. Excluding 269 pre-2001 wins left 8,621 eligible fights. Earlier
appearances and nonbinary outcomes could still inform fighter histories.

| Population | Observed dates, inclusive | Fights | Events |
| --- | --- | ---: | ---: |
| Base training | 2001-02-23 to 2021-12-18 | 6,046 | 556 |
| Initial calibration history | 2022-01-15 to 2022-06-25 | 256 | 21 |
| Score 1 | 2022-07-02 to 2022-12-17 | 250 | 21 |
| Score 2 | 2023-01-14 to 2023-06-24 | 248 | 21 |
| Score 3 | 2023-07-01 to 2023-12-16 | 256 | 22 |
| Pooled scoring | 2022-07-02 to 2023-12-16 | 754 | 64 |
| Full validation | 2022-01-15 to 2023-12-16 | 1,010 | 85 |
| Protected historical test | 2024-01-13 to 2026-12-12 | 1,565 | 127 |
| Winner refit | 2001-02-23 to 2026-12-12 | 8,621 | 768 |

## Forward selection

After training-only walk-forward tuning, each family kept its base estimator
fixed. Under `forward_pooled_v1`, the [chronological folds](chronological-benchmark.md)
used expanding calibration histories of 256, 506 and 754 fights. Each fit
ended before its scoring window began. Scored fights could join later fits.
The initial history never contributed to the pooled score.

Identity (`none`) leaves raw probabilities unchanged. Sigmoid fits a logistic
mapping to clipped raw logits from both orientations of earlier fights. For
each mapping `g`, score Fighter A using `(g(p_AB) + 1 - g(p_BA)) / 2`.
Clip that probability to [0.000001, 0.999999] for log loss. Each unique fight
contributes the negative natural log of the probability assigned to its
winner. The pooled mean in nats per fight is equivalently
`(250 L1 + 248 L2 + 256 L3) / 754` for fold means L1 through L3, up to
rounding. Sigmoid must strictly reduce the stored full-precision loss.
Ties keep identity.

| Family | Identity | Sigmoid | Selected method | Excess over minimum |
| --- | ---: | ---: | --- | ---: |
| Logistic regression | 0.6464395614734979 | 0.6464978050350029 | Identity | 0 |
| Random forest | 0.6568375405564726 | 0.6558562030265501 | Sigmoid | 0.009416641553052219 |
| XGBoost | 0.6486098079017129 | 0.647747348063393 | Sigmoid | 0.0013077865898950547 |

**Logistic regression won outright** with `C=0.01` and no extra calibration.
It had the lowest pooled loss, so the preference for logistic regression
when its excess is strictly below 0.002 had no effect. The protected period
beginning 2024-01-01 played no role in this selection.

The incumbent originally used bidirectional validation with equally
weighted halves of all 1,010 fights. Those legacy losses are incomparable
with forward pooled scores. A separate [frozen estimator replay](calibration-selection.md#historical-cross-check)
on the same 754 forward fights gave identity loss 0.6464395614734969.
The candidate's largest absolute probability difference from that replay
was 2.842170943040401e-14.

## Paired historical evaluation

Only the two `evaluated_model.joblib` estimators supplied these scores.
Each learned from 12,092 mirrored base rows. After selection the pipeline
uses full validation for the chosen calibration step, which requires no
fit for identity. The experiment paired the same fights, fighter orientations,
dates, features and labels. A probability of 0.5 would select A. There
were no ties, opposing picks or changes at the threshold.

| Recorded metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Accuracy | 0.6511182108626198 | 0.6511182108626198 |
| Log loss | 0.6313874147684898 | 0.6313874147684895 |
| Brier score | 0.22026998941289003 | 0.2202699894128898 |
| ROC AUC | 0.7013465434680859 | 0.7013465434680859 |

Positive paired improvements favor the candidate. For accuracy subtract
incumbent from candidate. For log loss and binary squared error subtract
candidate from incumbent. Average the per-fight differences before rounding.
Subtracting separately accumulated scores can change the last bits. For
example, independent summation gave candidate Brier 0.22026998941288986.

| Metric | Mean paired improvement | Descriptive 95% event-bootstrap interval |
| --- | ---: | --- |
| Accuracy | 0 | [0, 0] |
| Log loss | 3.6717168177020156e-16 | [-3.7623512609961256e-16, 1.1090266631977157e-15] |
| Brier score | 1.957000855297976e-16 | [-1.4697316279986895e-16, 5.427977498012865e-16] |

Using one NumPy `default_rng(42)` stream, the experiment drew 2,000 samples
of 127 whole events each, uniformly with replacement from sorted event
groups. Each draw counted repeated events in both the sum of improvements
and the fight count used to divide that sum. The 2.5th and 97.5th percentiles
used linear interpolation. Both loss intervals include zero. Identical
picks explain the zero-width accuracy interval.

## Refit behavior, methods and rounds

Both production-style winner refits (`model.joblib`) used `C=0.01`, identity
and 17,242 mirrored rows from all 8,621 eligible fights. These fits include
the protected period, so their comparison measures behavior only. The
candidate refit was never deployed.

| Winner comparison | Exactly equal probabilities | Maximum absolute difference |
| --- | ---: | ---: |
| Evaluated, original orientation | 18 / 1,565 | 3.397282455352979e-14 |
| Evaluated, reversed | 17 / 1,565 | 3.3861802251067274e-14 |
| Refit, original orientation | 48 / 8,621 | 8.654188476953095e-14 |
| Refit, reversed | 42 / 8,621 | 8.659739592076221e-14 |

No winner changed in either orientation. The experiment found small
coefficient differences in all four estimator pairs. The observed behavior
was practically equivalent on these rows despite unequal probabilities
and distinct fitted artifacts.

The evaluated method models each trained on 5,043 fights. Given the actual
winner on 1,562 held-out KO/TKO, submission or decision fights, both had
accuracy 0.5512163892445583 and log loss 0.9247715907636705. Joint six-way
winner and method log loss was 1.5555612100369034 for the incumbent and
1.5555612100369032 for the candidate. Round log loss matched on validation
(1.2088794527098647 over 1,000 fights) and test (1.189317597032088 over
1,550 fights).

Both method refits used `C=0.001` on 7,613 fights. The production round
split file was byte-identical. The corrected reversal comparison aligned
each winner probability with that fighter's conditional method vector,
superseding an initial analysis that mismatched the slots. No top choice
changed in any comparison below. Round comparisons exclude 46 fights
outside the two supported schedules.

| Refit output | Rows | Maximum absolute component difference |
| --- | ---: | ---: |
| Conditional method, both orientations | 17,242 | 4.440892098500626e-16 |
| Joint winner and method | 8,621 | 6.394884621840902e-14 |
| Three rounds plus decision | 7,789 | 2.3203661214665772e-14 |
| Five rounds plus decision | 786 | 1.7430501486614958e-14 |

## Release identities and verification

The [release digest](../src/release_verification.py) binds the seven named
file hashes, excluding scratch family files. The [prediction fingerprint](../src/model_provenance.py)
covers the framed bytes of `model.joblib`, `method_model.joblib`,
`round_split.json` and `model_metadata.json`. The frozen evaluated winner
has its own file hash.

| SHA-256 identity | Active legacy incumbent | Experimental candidate only |
| --- | --- | --- |
| Evaluated winner | `618f38913e81a275fce50aabdc43d4bf1b94798c4d61283c170f2bd7d63708c1` | `f8f08dc18ae910b2a1fec37221f476230fce77233faf11b3216eeebc88091a05` |
| Seven-file release | `6d53a2cd0167f8595f8d546715cfd3d9300c591a77d78796e24b384405273b00` | `9193aaa7ef9689337419f479b8286c679b600955b2cd7504431a365d1ad20bab` |
| Prediction fingerprint | `48e2d843216aa34cda07fabe5d875083d597d03fd7e7bb4ad1be2fa20a82aa7b` | `38a66207d0ec0def5496c64017a04067b2f8241c155bbd2676bdf9623c427129` |

During M6.1c.4 the incumbent passed the JSON gate and shipped verifier.
Strict candidate verification correctly rejected its missing forward protocol.
The experimental candidate passed the gate, comparison with the previous
release, membership and completeness checks. Strict release verification
passed before and after regression. The isolated suite passed 1,541 tests
in 1,792.35 seconds with zero failures or skips. Streamlit AppTest passed
with the ledger disabled. Release and scratch hashes remained unchanged
across verification.

The retained M6.1c.4 reports include `population.json`, `selection.json`,
`historical.json`, `production-winner.json`, `methods.json` and `artifacts.json`.
`paired.csv` and `bootstrap.csv` preserve the paired observations and draws.
These reports remain outside the repository.

The independently reviewed evidence bundle had SHA-256
`650ccc39fbba4d729de463622cd96eff3107f4b4532ec03d7aba32ae90a1a374`.
All 17 supplied files matched their checksums. Independent candidate JSON
quality and membership checks passed. Review reconciled all six pooled
losses, matched all 1,565 protected fight IDs, participants, dates and
labels to the pin, and reproduced all 2,000 event-bootstrap replicates
exactly. The shared bundle excluded candidate binaries, preventing
independent binary-level replay of that candidate.

### Protected feature checksum

The reviewer's direct NumPy serialization of independently reconstructed
features gave a different checksum. The retained comparison script
`scripts/paired.py` used the following expression on the protected frame.

```python
hashlib.sha256(frame[MODEL_FEATURES].to_numpy().tobytes()).hexdigest()
```

Keep the order in `protected-features.parquet` (observed ascending event
date then fight ID). Select only the 40 columns in the order recorded in
`historical.json` under `features`. The script does no sorting or explicit
casting here. The resulting 1,565 × 40 array has little-endian float64
values. NumPy's default `tobytes()` emits 500,800 bytes in C order, one
fight at a time, regardless of the array's memory layout. The hash excludes
IDs, dates, labels, index, column names, shape and file headers.

A separate read-only M6.1c.5 check on those retained values reproduced
`5953348dcdf422a651fabd3281cf6e8dd97146991cb77adfdcd3960062ce48c7`
exactly. This resolves the checksum for the retained matrix. The cause of
the earlier mismatch and byte equality of the independently reconstructed
matrix remain unverified.

## Prospective continuity and reassessment

Retention preserves the incumbent fingerprint for continuing forecasts.
Switching artifacts would introduce a distinct fingerprint even with the
same picks. Prior forecasts keep their recorded provenance. The
[prospective policy](prospective-evaluation.md) continues to use immutable
pre-event forecasts, the first eligible revision per matchup by default,
the known-with-history primary cohort and authoritative settled outcomes.
Historical replays stay excluded. No forecasts are relabelled or rescored
with replacement weights, and this experiment adds no prospective evidence.

The intervals condition on fixed predictions and preserve within-event
dependence. Recurring fighters, overlapping histories, retrospective
fighter attributes, prior use of the historical benchmark and uncertainty
from refitting limit inference. One run cannot establish generalization,
prospective superiority or population-wide equivalence.

Reconsider retention when meaningful new training data become available,
model degradation is identified, a methodological improvement is
substantiated or sufficient prospective evidence accumulates. These are
reasons for review. They create no automatic threshold, retraining schedule
or permission to publish.
