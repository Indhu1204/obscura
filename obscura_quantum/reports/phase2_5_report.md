# OBSCURA Phase 2.5 — Scientific validation

## Scope and conclusion

This report extends the executed Phase 2 experiment in this isolated project. The RF V2 archive and existing frontend were not edited. No QSVM training or prediction was run on quantum hardware; the QSVC used exact Aer statevector overlaps. No quantum advantage is demonstrated. Current results are not ready for product integration: the best thresholded results vary sharply with sample size, the training sample is deliberately 50% fraud, and full-holdout scoring is expensive and memory intensive.

## Checks actually executed

- `scripts/audit_reproducibility.py` matched training, validation and test transaction IDs to the deterministic selection rules; verified chronology, shared QSVC/RBF IDs, matching hashes, validation-only thresholds, and exact reproduction of saved validation and test metrics from saved scores.
- Expanded `scripts/training_size_sweep.py` executed at 200, 400, 600 and 1,000 training rows, scoring the same 259,335 validation rows and the first 100,000 chronological test rows. Both models shared feature order, fitted preprocessing, ordered IDs, validation and test windows.
- `scripts/benchmark_test_windows.py` measured progressively larger prefixes at 1k, 5k, 10k and 25k rows using the saved 200-row model.
- `scripts/plot_phase2_5.py` created figures from saved scores, metrics, and the saved 1,000-row fidelity matrix.
- Test suite: **17 passed**. `pip check`: no broken requirements.

The test-window selection rule is label and model independent (earliest contiguous test prefix), and reproducibility of that rule is verified from code and outputs. The workspace contains no versioned pre-run registration proving when the rule was chosen; historical prespecification timing is therefore **not verified**. RF V2's original validation split and full run remain independently unreproduced.

## Data and sample protocol

The supplied test period begins `2020-06-21 12:14:25`. Validation ends before test begins. The largest swept test prefix covers `2020-06-21 12:14:25` through `2020-07-26 12:58:34`, 100,000 transactions and 402 frauds (0.402%). The 50,000-row prefix contains 199 frauds; 10,000 contains 22. All are contiguous chronological prefixes with natural prevalence. Training subsets are nested: preserve the original 100-per-class seed and deterministically add evenly spaced members from each remaining class in the chronological fit period, then restore transaction order. Consequently training prevalence is 50%, while validation/test retain their naturally observed prevalence.

| Training rows | Fraud | Legitimate | Time span (fit partition) |
|---:|---:|---:|---|
| 200 | 100 | 100 | 2019-01-01 00:00:18 – 2020-03-06 07:15:17 |
| 400 | 200 | 200 | Same fit-period sampling frame |
| 600 | 300 | 300 | Same fit-period sampling frame |
| 1,000 | 500 | 500 | Same fit-period sampling frame |

All models use four features in this order: `log_amount`, `amount_deviation`, `avg_amount_24h`, `txn_count_1h`. The preprocessing object was fit only on the chronological fit partition and is reused unchanged. Thresholds below are QSVC decision margins, not calibrated probabilities. Each model and sample size selects its threshold on validation only, targeting precision >=0.85 and choosing highest recall; if unavailable, it falls back to maximum validation F1.

## Frozen thresholds and validation behavior

| Rows | QSVC threshold | Validation precision / recall | RBF threshold | Validation precision / recall |
|---:|---:|---:|---:|---:|
| 200 | 1.612814 | 1.000 / 0.0026 | 1.555187 | 0.867 / 0.0085 |
| 400 | 0.993289* | 0.269 / 0.5494 | 1.386296 | 0.853 / 0.2484 |
| 600 | 1.856612 | 0.865 / 0.0208 | 1.846644 | 1.000 / 0.0020 |
| 1,000 | 1.073428* | 0.200 / 0.5832 | 1.657524 | 0.889 / 0.0104 |

`*` The requested validation precision floor was unattainable, so the documented maximum-validation-F1 fallback was used. This shows that the operating-point rule does not produce a consistent operating point across samples.

The saved full threshold tables contain precision, recall, F1, false-positive rate, false alert count, and missed fraud count for validation score quantiles plus the selected operating threshold. They are in `artifacts/training_size_sweep.json`.

## Larger chronological test windows

The table gives average precision (AP), recall and precision at each model's frozen validation threshold; window results are held out and do not feed threshold selection.

| Train rows | Test rows / fraud | QSVC AP | QSVC recall / precision | RBF AP | RBF recall / precision |
|---:|---:|---:|---:|---:|---:|
| 200 | 10k / 22 | 0.1482 | 0.000 / 0.000 | 0.2871 | 0.000 / 0.000 |
| 200 | 50k / 199 | 0.1456 | 0.005 / 1.000 | 0.3305 | 0.005 / 1.000 |
| 200 | 100k / 402 | 0.1416 | 0.002 / 1.000 | 0.3227 | 0.002 / 0.333 |
| 400 | 10k / 22 | 0.1723 | 0.591 / 0.119 | 0.2911 | 0.136 / 0.429 |
| 400 | 50k / 199 | 0.1673 | 0.477 / 0.178 | 0.3864 | 0.191 / 0.691 |
| 400 | 100k / 402 | 0.1690 | 0.488 / 0.187 | 0.4017 | 0.214 / 0.754 |
| 600 | 10k / 22 | 0.0746 | 0.000 / 0.000 | 0.1435 | 0.000 / 0.000 |
| 600 | 50k / 199 | 0.1660 | 0.030 / 1.000 | 0.2329 | 0.000 / — |
| 600 | 100k / 402 | 0.1719 | 0.032 / 0.929 | 0.2418 | 0.000 / — |
| 1,000 | 10k / 22 | 0.0667 | 0.682 / 0.108 | 0.0909 | 0.000 / — |
| 1,000 | 50k / 199 | 0.1066 | 0.553 / 0.139 | 0.1871 | 0.005 / 1.000 |
| 1,000 | 100k / 402 | 0.1058 | 0.560 / 0.144 | 0.1895 | 0.010 / 1.000 |

An undefined precision (`—`) means there were no positive predictions. The 200-row threshold was particularly insensitive to drift: at 10k it detected no fraud, and at 100k it detected one. At 400 rows the RBF model has the highest AP and the better operating-point precision across the expanded windows. Results are not monotonic with training size and should not be read as evidence that more rows reliably improve either method.

The independent 200-row inference benchmark also evaluated 1k/5k/10k/25k prefixes. The 1,000-row prefix happened to contain zero fraud, so its ROC/AP and recall cannot be meaningfully computed. On 25k (83 fraud), QSVC AP was 0.1349 (40 TP, 43 FN, 238 FP); RBF AP was 0.3315 (21 TP, 62 FN, 12 FP). That benchmark's threshold/configuration is from the original 200-row saved model and its own saved outputs.

## Runtime, kernel and memory

The 100,000-row Aer statevector encoding took **957.8 seconds** (~16 minutes). Linear extrapolation gives about **88.7 minutes** of encoding for all 555,719 test rows, plus about 14.5 seconds of QSVC decisions at 1,000 training rows. This is only a linear estimate from a prefix, not a full-test measurement; the full test prediction was not attempted. The run peaked at approximately **9.34 GB working set** across the process, which is a material operational constraint.

For 1,000 training rows: Aer statevector encoding 1.81s; exact fidelity matrix 0.016s; QSVC fit after encoding 0.029s; RBF fit 0.012s. QSVC decision scoring over all 259,335 validation rows took 6.63s and over 100k test rows 2.61s. These durations are from the saved run, on its current machine and software stack; they are not hardware-independent guarantees. Training kernel dimensions were 1,000 x 1,000, with one million elements and 8 MB storage. The measured minimum eigenvalue was -1.70e-14, within numerical roundoff of PSD.

The method pre-encodes feature-map statevectors in Aer and computes exact statevector overlaps with vectorized linear algebra. The Qiskit Machine Learning `FidelityQuantumKernel` sampler benchmark is separately recorded from Phase 2; it was not substituted silently for the final QSVC implementation.

The executed feature map is a four-qubit `ZZFeatureMap`, one input per qubit in the feature order above, one repetition, with full pairwise ZZ entanglement. The source circuit has depth 17 and 26 gates excluding the barrier (12 CX, 10 phase rotations, 4 Hadamards); the transpiled diagnostic has the same counts/depth. The overlap diagnostic implements `U(y)†U(x)` and interprets the all-zero measurement probability as fidelity; the final kernel path uses exact statevector overlaps. Hadamards create superposition, feature-dependent phase rotations encode each value, and pairwise entangling operations encode interactions between features. Aer ran with `method=statevector`; the QML reference sampler benchmark used 4,096 shots. Circuit exports and exact counts are saved in `artifacts/quantum_diagnostics.json` and the actual-circuit PNG/QPY files.

## Leakage and limitations

- Behavioral history is replayed chronologically and computed before committing the current transaction. Tied timestamps share history from strictly earlier timestamps. The supplied terminal RF V2 card state is not used.
- Split boundaries are chronological and disjoint; the test prefix is an earliest contiguous segment of the supplied test period. No random transaction split is used.
- Preprocessing is fit on the fit partition only. QSVC and RBF use matching samples, ordered IDs, features, preprocessing, and evaluation rows.
- The selected training samples are balanced by construction and thus do not represent deployment prevalence. Validation and test are not resampled.
- The 100k test prefix reaches only July 26, 2020; it does not cover the full six-month test period. Temporal drift and seasonal behavior remain unmeasured for the remainder.
- The chosen validation precision floor is frequently unattainable, and thresholds produce unstable test counts. Score ranking (AP/ROC) and thresholded alert utility are different views; both are reported.
- The all-test estimate is extrapolated. The original RF V2 full-period results are a separate, non-identical benchmark and are not used to claim parity.
- The workspace does not prove historical preregistration timing for the earliest-prefix selection rule.

## Visual artifacts

- `artifacts/phase2_5_pr_roc_100k.png` — PR and ROC curves across all sample sizes/models.
- `artifacts/phase2_5_confusion_matrices_100k.png` — frozen-threshold confusion matrices, cell counts shown.
- `artifacts/phase2_5_training_size.png` — fit time and AP versus training size.
- `artifacts/phase2_5_validation_pr.png` — 1,000-row validation PR curves and selected operating points.
- `artifacts/phase2_5_kernel_heatmap_1000.png` — measured 1,000-row exact Aer fidelity kernel.
- Actual logical, decomposed, transpiled and overlap circuits remain in `artifacts/zz_feature_map_*.png` and `artifacts/zz_overlap_example.png`, with gate/depth configuration in `artifacts/quantum_diagnostics.json`.

## Product recommendation

Keep this as a research workbench. Before integration, establish a pre-registered full-period evaluation, test the complete 555,719-row holdout with bounded memory, repeat multiple deterministic sample seeds, compare on a consistent operating cost or alert budget, and assess drift across time slices. The present experiment does not demonstrate QSVC superiority: the RBF SVM leads AP at 100k for every listed sample size, while QSVC can have higher recall at its selected threshold for 400 and 1,000 rows at substantial false-alert cost. Neither is validated as a product decision rule.
