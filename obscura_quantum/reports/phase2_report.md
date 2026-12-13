# OBSCURA Phase 2 — executed quantum/classical experiment

## Status and scope

The independent Phase 2 implementation and measured experiment completed
inside `obscura_quantum/`. The supplied RF V2 archive and existing website were
not changed. The experiment used simulator execution only; it did not use
quantum hardware and does not establish quantum advantage.

The supplied RF V2 split and results were not independently reproduced. The
validation method is unavailable, the original scorer's saved card state is a
terminal state containing the entire supplied dataset, and the RF test metrics
cover all 555,719 test rows while this QSVM experiment evaluates a contiguous
10,000-row window.

## Data, replay, and split

The Sparkov files contain 1,296,675 training rows (7,506 fraud; 0.5789%) and
555,719 test rows (2,145 fraud; 0.3860%). Required-column streaming validation
found no nulls or invalid timestamps. The training CSV was sorted by timestamp;
the supplied later test file starts 48 seconds after the last training row.

Training rows were split chronologically at **2020-03-06 07:16:43**, the
timestamp at the 80% row boundary. Equal-timestamp transactions stay in one
partition. The replay starts from empty per-card history, computes before
commit, carries state forward through fit, validation, and test, and excludes
fraud labels from the feature builder. Same-second transactions share only
history from earlier seconds. The final RF V2 `card_state.pkl` was not loaded.

| Period | Rows | Fraud | Prevalence | Range |
|---|---:|---:|---:|---|
| Fit | 1,037,340 | 5,968 | 0.5753% | 2019-01-01 00:00:18 – 2020-03-06 07:15:17 |
| Validation | 259,335 | 1,538 | 0.5931% | 2020-03-06 07:16:43 – 2020-06-21 12:13:37 |
| Supplied test | 555,719 | 2,145 | 0.3860% | 2020-06-21 12:14:25 – 2020-12-31 23:59:34 |

The initial model sample uses 100 fraud and 100 legitimate transactions,
selected deterministically and evenly over the fit period, then restored to
chronological order. Its 50% fraud prevalence is a deliberately balanced
training sample, not natural prevalence. Validation uses the latest contiguous
10,000 rows of the validation period (132 fraud; 1.32%). Test uses the earliest
contiguous 10,000 rows of the supplied test period (22 fraud; 0.22%). Validation
and test were not resampled. Exact row IDs are saved in
`artifacts/experiment_samples.npz`; the windows and hashes are in
`artifacts/sampling_manifest.json`.

## Features and transformation

The four actual RF V2 numeric features are `log_amount`, `amount_deviation`,
`avg_amount_24h`, and `txn_count_1h`. The feature replay matched the archived
RF V2 scorer within `1.71e-13` maximum absolute difference over 5,000 sorted
transactions. No same-card same-second tie in that check changed the result.
Unit checks also cover first-row defaults, same-second batching, no self-history,
future isolation, label exclusion, and period carryover.

The imputer, 1st/99th percentile clipping bounds, and MinMax angle mapping were
fitted on the 1,037,340-row fit partition only. The resulting four angles are in
`[0, π]`; validation and test use the saved transform. No PCA is used. The
fitted transformer and its values are in `artifacts/feature_preprocessor.joblib`
and `artifacts/feature_mapping.json`.

## Quantum circuit and kernel

The circuit uses Qiskit's current `zz_feature_map` function, four features /
qubits, one repetition, full pairwise ZZ entanglement, and Aer statevector
simulation. Each input angle becomes a phase rotation; pairwise ZZ terms encode
feature interactions. In the basis diagram these terms expand into CX and
phase operations. The overlap diagnostic applies `U(y)† U(x)` and measures all
qubits; the probability of `0000` is the fidelity. The saved example's exact
Aer statevector fidelity was 0.0004512; its 4,096-shot measurement produced
6/4,096 all-zero outcomes, illustrating finite-shot noise.

The feature map before transpilation and the transpiled circuit are saved as
QPY and high-resolution PNG. The source/decomposed circuit has 4 qubits, depth
17, 26 gates excluding a barrier (`u`: 14, `cx`: 12). The transpiled circuit
also has depth 17 and 26 gates (`h`: 4, `p`: 10, `cx`: 12). The simulator,
feature map, gate counts, and overlap check are recorded in
`artifacts/quantum_diagnostics.json`.

The code includes Qiskit Machine Learning's `FidelityQuantumKernel`, using a
4,096-shot Aer `SamplerV2`. It was benchmarked at 24 and 50 training examples.
At 50 rows it took 33.57 seconds, reached a measured peak working set of about
733 MB, and produced a raw matrix with minimum eigenvalue −0.00397 (one
eigenvalue below zero), consistent with sampling noise.
That path was not used to quietly project the matrix to PSD; the benchmark
keeps `enforce_psd=False` and records the deviation.

For the executed QSVC, exact statevectors for the actual feature-map circuit
were generated in batches on Aer and fidelity overlaps were calculated as
`|<φ(x)|φ(y)>|²`. This cached `AerStatevectorKernel` implements Qiskit's
`BaseKernel` interface and supplies the exact validated matrix to Qiskit
`QSVC`. It avoids the per-pair primitive submission cost while retaining the
same feature map and fidelity definition. This choice and the slower
`FidelityQuantumKernel` reference measurements are both explicit in the code
and outputs.

| Train rows | Fraud / legitimate | Unique statevector circuits | Matrix elements | Encoding + matrix time |
|---:|---:|---:|---:|---:|
| 24 | 12 / 12 | 24 | 576 | 0.0528 s |
| 50 | 25 / 25 | 50 | 2,500 | 0.1076 s |
| 100 | 50 / 50 | 100 | 10,000 | 0.1861 s |
| 150 | 75 / 75 | 150 | 22,500 | 0.3179 s |
| 200 | 100 / 100 | 200 | 40,000 | 0.4001 s |

The 200-row training Gram matrix was finite and symmetric (maximum error
`4.44e-16`), with diagonal error `1.78e-15`. Its minimum eigenvalue was
`−2.42e-15`, numerical roundoff within the `1e-8` tolerance; no material PSD
deviation was observed. It is saved as `artifacts/training_kernel.npy`, with a
genuine heatmap and eigenvalue plot. The complete statevector encoding for the
train/validation/test sample arrays took 50.15 seconds. These are simulator
benchmarks on this environment, not hardware performance claims.

## Model comparison

QSVC and classical RBF SVM use the same four mapped features and exact same
transaction IDs: 200 balanced fit examples, 10,000 validation rows, and 10,000
test rows. Both use class weights balanced and `C=1`. Their decision margins
are not calibrated fraud probabilities. Thresholds are chosen from validation
scores only, using highest recall at precision ≥ 0.85 when attainable; QSVC
could not reach that precision floor, so its declared fallback was maximum
validation F1.

| Model | Validation threshold policy | Accuracy | Test precision | Test recall | Test F1 | ROC-AUC | Avg precision | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| QSVC, Aer exact fidelity | max validation F1 fallback; threshold 0.98240 | 0.9891 | 0.1217 | 0.6364 | 0.2044 | 0.9470 | 0.1482 | 0.01012 |
| Classical RBF SVM | highest recall with validation precision ≥ 0.85; threshold 1.31724 | 0.9979 | 0.5455 | 0.2727 | 0.3636 | 0.9780 | 0.2871 | 0.000501 |

The test window contains 22 fraud cases. QSVC detected 14, missed 8, and raised
101 false alerts. RBF SVM detected 6, missed 16, and raised 5 false alerts.
This small-window outcome favors RBF SVM on precision, F1, ROC-AUC, and average
precision; QSVC has higher recall at its selected threshold but many more false
alerts. The small sample and 22 test fraud cases make these results preliminary.
On validation, the selected QSVC threshold achieved 0.463 precision / 0.523
recall, so its precision-floor fallback was necessary; the RBF threshold
achieved 0.865 precision / 0.242 recall.

The 200-row Aer statevector encoding of train, validation, and test inputs took
50.15 seconds; training-matrix overlap calculation took 0.0011 seconds. QSVC
fit after state encoding took 0.0068 seconds, with 0.125 seconds validation
decision time and 0.101 seconds test decision time. The RBF SVM fit took
0.0046 seconds and used 0.071 / 0.068 seconds for validation / test decisions.

The supplied RF V2 benchmark is kept separate: its full-test PR-AUC is 0.9457,
precision 0.8212, recall 0.9100, FPR 0.000768, and confusion matrix
`[[553149,425],[193,1952]]` at threshold 0.44617. It uses 27 numerical plus two
categorical source features (43 transformed columns) and all 555,719 test rows.
It was not independently reproduced and is not a same-population comparison
with the QSVC 10,000-row window.

## Executed checks and limits

- `python -m pytest`: 11 passed. Warnings come from Qiskit/Aer internals using
  deprecated internal DAG/instruction properties; project code uses the
  current `zz_feature_map` function.
- Full data preparation, feature replay, chronological manifest creation,
  preprocessing fit, sample selection, kernel benchmarks, circuit exports,
  QSVC and RBF training/evaluation all executed.
- RF scorer parity check: 5,000 rows; maximum selected-feature difference
  `1.71e-13`.
- Saved model reload reproduced the test metrics for both models exactly.
- No final RF V2 predictions were run; no RF V2 source/artifact or HTML file was
  modified.
- No hardware execution, probability calibration, confidence interval, or
  quantum advantage claim is included. The selected test window is only 10,000
  of 555,719 supplied test rows.

## Next steps

Use the current pipeline as a reproducible prototype, then review the noisy
primitive-kernel PSD issue and experiment design before increasing sample size.
For a stronger benchmark, expand chronological validation/test windows and
compare a predeclared operating-point policy across larger fraud counts. Keep
the full RF V2 test results labeled as an external benchmark until a compatible
environment and its original split/state replay can be reproduced independently.
