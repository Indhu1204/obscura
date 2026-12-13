# Phase 4 completion report

## Executive summary

Phase 4 implemented and executed validation-only Stages A–C. The fresh n=200 RBF SVM and QSVC validation score arrays exactly matched saved Phase 3 arrays (maximum absolute difference 0). Stage A tested all requested sizes; Stage B tested feasible representations; Stage C tested five unique circuits. No Phase 4 test evaluation was run: no combined Stage D candidate was validated and frozen, so the test loader remained locked. The report therefore does not claim final improvement or success.

## Method and boundaries

The protocol uses chronological Phase 2.5 features and the existing fit/validation partitions. Validation is the latest 10,000 rows (132 fraud). The frozen test window is the exact first 100,000 test rows (402 fraud), but it was not opened by Phase 4. Feature preprocessing was loaded from its existing training-fitted artifact. Supervised encoders used only labels within the selected 200-row training subset and an inner stratified holdout; no validation labels trained encoders. Both classifier families used identical training IDs. Test access is gated on a frozen-selection marker. Pre-execution protected-file hashes cover 187 files.

Historical Phase 3 test APs are reference values only: RBF .32275, QSVC .14162, AE-RBF .29411, AE-QSVC .06155, fraud-aware AE-RBF .10662, fraud-aware AE-QSVC .12267. They are not fresh Phase 4 tests.

## Stage A — training size

Validation-only comparison (AP):

| Training rows | Fraud rows | RBF SVM | QSVC |
|---:|---:|---:|---:|
| 200 | 100 | .51561 | .38064 |
| 500 | 250 | .65009 | .29990 |
| 1,000 | 500 | .35268 | .23309 |
| 2,000 | 1,000 | .57391 | .25969 |

The 200-row sets reuse the exact Phase 3 IDs. Larger sets are deterministic nested balanced samples. The best QSVC validation AP was at 200; larger samples did not help. RBF best was 500. These are noisy one-seed validation results, not test estimates. Runtime and memory are in the CSV; observed peak process memory was about 827 MB.

## Stage B — representations

| Representation | RBF AP | QSVC AP |
|---|---:|---:|
| Original | .51561 | .38064 |
| PCA-4 | .50036 | .19895 |
| PCA-8 | skipped | skipped |
| Supervised d4 | .26627 | .24627 |
| Supervised d8 | .36678 | .43005 |
| Hybrid d4 | .29623 | .12667 |
| Hybrid d8 | .49090 | .25025 |

PCA-8 was not feasible: only four source features exist. Eight-dimensional neural latent outputs were explicitly pooled as adjacent-pair means into four angles; matched SVM and QSVC received the same pooled vector. Supervised d8 was the strongest validation QSVC representation but remained below the matched original RBF score. Results are single-seed, with only 200 classifier rows.

## Stage C — feature maps

| Map | Depth | Validation QSVC AP | Same-feature RBF AP | Kernel min eigenvalue |
|---|---:|---:|---:|---:|
| ZZ full, reps 1 | 17 | .38064 | .51561 | -2.42e-15 |
| ZZ linear, reps 1 | 11 | .26342 | .51561 | -2.78e-15 |
| ZZ full, reps 2 | 34 | .33621 | .51561 | -1.06e-15 |
| RY/RZ + CZ ring | 6 | .38682 | .51561 | -7.09e-15 |
| Two-block re-upload | 12 | .42331 | .51561 | -1.15e-15 |

Matrices were symmetric and PSD within numerical tolerance; eigenvalue diagnostics were recorded without kernel repair. C3 is an exact duplicate of C1 and was marked skipped/alias. Circuit diagrams or text and QPY circuits are in `results/stage_c/circuits` and `plots`. Every tested QSVC map trailed the original RBF validation AP.

## Stage D and final test

Stage D combined candidate selection, model fitting, freeze, test evaluation and paired block bootstrap were not executed. The required comparison cannot be inferred from separate Stage B and C sweeps because the representation/map interaction was not tested. No test labels or scores were read by Phase 4. Therefore the success target AP >= .34275, paired confidence intervals, operating-point fraud recall, combined quantum-versus-matched-classical outcome, and final outcome category remain unverified. The correct status is **inconclusive / final evaluation not executed**, not success or failure on test.

## Engineering, status and limitations

Implemented reusable data/leakage gates, metrics, kernel diagnostics/cache, encoders, feature maps, experiments, common registry exports, baseline references, and 12 passing Phase 4 tests. PCA-8 was skipped as unsupported; C3 was skipped as duplicate. A first Stage A QSVC reporting attempt failed after score computation because of a timing-key mismatch; it remains in the registry, and the corrected retry completed. The corrected run reproduced the saved n=200 scores. One-seed results and a small classifier sample are substantial limitations. Existing test suites and dependency consistency checks still need a final run. Protected post-run hash verification is pending in this report.

## Recommended next step

Complete Stage D with an explicitly bounded set of validation candidates, freeze their configurations and thresholds, then run the gated 100,000-row test evaluation exactly once. Use paired day-block bootstrap comparisons and report all model and operating-point metrics. Keep test results out of all subsequent selection.

## Verification update

Executed suites: Phase 4 12 passed; Phase 2.5 17 passed; Phase 3 8 passed (37 total). `pip check` reported no broken requirements. Qiskit/Aer emitted deprecation warnings during quantum tests. Registry export contains 36 records: 30 completed (including historical aliases/comparators), 4 failed, and 2 skipped; failed attempts are retained, and C3 is an explicit duplicate skip. No Phase 4 registry record claims test completion. Protected-file verification compared all 187 pre-execution files: 187 matched, zero mismatches. The exact pre/post manifests and integrity result are in `protection/`.
