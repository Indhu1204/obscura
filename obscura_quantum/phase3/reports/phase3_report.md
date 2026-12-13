# OBSCURA Phase 3 — Autoencoder representations with QSVC

## Research question and result

This experiment tested whether a reconstruction autoencoder or a fraud-aware autoencoder can improve the existing four-qubit QSVC, and whether the quantum kernel adds value beyond an RBF SVM on the same learned representation. Phase 3 was implemented separately under `obscura_quantum/phase3/`; Phase 2.5 files and outputs were read-only inputs.

The original RBF SVM remained the best overall model by test average precision (AP **0.32275**). Plain autoencoder + QSVC scored AP **0.06155**, far below both the original RBF and an RBF SVM using the same autoencoder latent features (AP **0.29411**). The fraud-aware QSVC achieved AP **0.12267**; on that same fraud-aware latent representation it exceeded its RBF counterpart's AP **0.10662** by **0.01604** (paired stratified bootstrap 95% interval **[0.00377, 0.03018]**). That single comparison was not adjusted for the three representation comparisons, used one seed and one holdout, and the QSVC threshold predicted zero fraud. It is not reliable evidence of a product benefit or general quantum advantage.

## Existing Phase 2.5 baseline and leakage review

The existing data pipeline has four continuous behavioral features: `log_amount`, `amount_deviation`, `avg_amount_24h`, `txn_count_1h`. Its median imputation, 1st/99th percentile clipping and [0, pi] mapping were fit on the chronological fit partition only (1,037,340 transactions); the later validation and test partitions did not fit those transformations. Behavioral features are calculated before the current transaction is committed, equal-time rows share only earlier state, and no terminal RF V2 card-state pickle is loaded. No future-data leakage was identified in the reviewed feature/preprocessing path. Historical RF V2 split provenance and pre-registration timing remain unverified as stated by Phase 2.5.

For the fair baseline, Phase 3 reuses the exact saved Phase 2.5 classifier sample (200 rows, 100 fraud/100 genuine), the original latest contiguous 10,000-row validation window (132 fraud), and the exact earliest contiguous 100,000-row test holdout (402 fraud). The validation period is chronologically before test. This preserves the original Phase 2.5 threshold protocol; the separate Phase 2.5 expanded size sweep also reported full-validation thresholds, which are a different sensitivity analysis. Original QSVC/RBF validation and test scores were reused byte-for-byte from Phase 2.5 artifacts. Phase 2.5 artifacts were not changed.

The unsupervised representation learner used 20,000 evenly spaced chronological rows from the fit partition (108 fraud, 19,892 genuine). The same rows trained the fraud-aware reconstruction/classification objective, with labels from the fit partition only. The supervised classifiers still used the same 200 Phase 2.5 IDs. Representation training rows were disjoint from validation and test. All latent and anomaly scalers were fit on representation-training rows only. The test labels were not used until all model scores and validation thresholds were frozen.

## Model architecture and training

The input consists of the four Phase 2.5 continuous behavioral features, passed through the unchanged Phase 2.5 imputer, clipping and [0, pi] scaler, then divided by pi to yield continuous values in [0,1]. MSE is appropriate here because the four inputs are continuous bounded values; binary cross-entropy was not used for reconstruction.

The NumPy autoencoder is **4–16–4–16–4**: ReLU hidden layers, tanh four-dimensional bottleneck, and sigmoid reconstruction. Adam used learning rate 0.003, batch size 256, seed 20261212, at most 40 epochs, and patience 6. The plain AE stopped at epoch 39; the fraud-aware AE selected epoch 18 of 24. It adds a latent logistic fraud head with weighted binary cross-entropy (supervised loss coefficient 0.1; positive weight 100, capped). Reconstruction and supervised labels in this objective came only from fit-partition rows. Validation reconstruction/objective loss selected the checkpoint; the latest 10,000 validation rows were the monitor window.

Four-dimensional latent vectors are clipped to the training representation's 1st/99th percentiles, scaled to [0, pi], and sent one-per-qubit to the unchanged four-qubit ZZFeatureMap. This reuses one input parameter per qubit. For latent dimensions 8 or 16, the configured strategy is contiguous group means to four angles; those dimensions were **not run**. The anomaly ablation scales reconstruction MSE from training-only error bounds. Its quantum form averages the anomaly angle with each of the four latent angles, so all five values affect the four existing qubit angles. This is an explicit lossy projection, not an extra qubit.

The circuit remains four qubits, one repetition, full pairwise ZZ entanglement, depth 17 and 26 gates (12 CX, 10 phase rotations, 4 Hadamards, barrier excluded). Aer statevectors produced exact fidelity overlaps; the training QSVC kernel is not a classical substitute. The QSVC fit matrix for each variant was 200x200, finite and symmetric; diagonal errors were below 2.3e-15 and minimum eigenvalues were between -3.1e-15 and -6.1e-16 (floating-point roundoff).

Classifier settings were predeclared rather than searched: RBF `C=1`, `gamma=scale`, `class_weight=balanced`; QSVC `C=1`. Threshold selection targeted highest validation recall at precision >=0.85, falling back to maximum validation F1 if the target was unavailable. Thus hyperparameters were not tuned against test labels; AE checkpoints and operating thresholds used validation only. Scores are decision margins, not calibrated probabilities.

## Test results

All rows below are from the same natural-prevalence 100,000-row chronological test window. Threshold metrics use thresholds selected from the same 10,000 validation IDs. AP intervals use 200 stratified bootstrap replicates; they describe sampling uncertainty within this one holdout.

| Model | Test AP (95% bootstrap CI) | Precision | Recall | F1 | ROC-AUC | TP / FN / false alerts |
|---|---:|---:|---:|---:|---:|---:|
| Original RBF SVM | **0.32275** (0.28171–0.35976) | 0.608 | 0.274 | 0.377 | 0.9544 | 110 / 292 / 71 |
| Original QSVC | 0.14162 (0.12025–0.16944) | 0.170 | 0.458 | 0.248 | 0.9234 | 184 / 218 / 896 |
| Autoencoder + RBF SVM | 0.29411 (0.25882–0.33526) | 0.763 | 0.072 | 0.132 | 0.9461 | 29 / 373 / 9 |
| Latent + error + RBF SVM | 0.27748 (0.24616–0.31702) | 0.757 | 0.070 | 0.128 | 0.9461 | 28 / 374 / 9 |
| Fraud-aware AE + RBF SVM | 0.10662 (0.09692–0.11775) | 0.159 | 0.662 | 0.256 | 0.9490 | 266 / 136 / 1,410 |
| Autoencoder + QSVC | 0.06155 (0.05430–0.07151) | 0.108 | 0.443 | 0.174 | 0.9187 | 178 / 224 / 1,468 |
| Latent + error + QSVC | 0.10703 (0.09216–0.13210) | 0.286 | 0.015 | 0.028 | 0.9321 | 6 / 396 / 15 |
| Fraud-aware AE + QSVC | 0.12267 (0.11045–0.13746) | 0.000 | 0.000 | 0.000 | 0.9258 | 0 / 402 / 1 |

False positive rates ranged from 0.00009 (AE + RBF) to 0.01474 (AE + QSVC). High recall for some QSVC/RBF configurations came with many false alerts; the operating point matters alongside AP.

### Paired quantum-versus-RBF comparison

| Representation | AP difference (QSVC minus RBF) | Paired stratified bootstrap 95% interval (500 replicates) |
|---|---:|---:|
| Plain AE latent | -0.23256 | [-0.27762, -0.19484] |
| AE latent + anomaly score | -0.17045 | [-0.20722, -0.13387] |
| Fraud-aware AE latent | +0.01604 | [+0.00377, +0.03018] |

The fraud-aware representation is the only one where the QSVC's observed AP exceeded the RBF counterpart, but it predicted zero fraud at its validation-selected threshold. Its positive interval is unadjusted for three comparisons and does not establish a repeatable quantum-specific benefit. For the two plain AE representations, the QSVC scored materially below RBF.

## Runtime and memory

The 256-row Aer preflight took 0.265 seconds. It projected 3,166 seconds conservatively for three representations based on Phase 2.5's slower 100k throughput. The executed Phase 3 quantum encoding took **355.6 seconds total** (~119 seconds per representation: 200 train + 10k validation + 100k test). The three 100k Aer encoding runs took about 107 seconds each. The three 200x200 kernel matrices took 8 MB each. Total autoencoder fit time was 1.71 seconds; each latent RBF fit took 0.001–0.005 seconds. Quantum model fit after encoding took ~0.002–0.003 seconds. QSVC test scoring took 0.53–0.61 seconds per model. The observed process peak working set was **1.03 GB**. Measurements apply to this machine and pinned environment.

Statevectors were cached by an SHA-256 of exact angle data and circuit configuration. The full holdout run completed; it was not estimated from a prefix. One preliminary attempt stopped before classifier evaluation after an anomaly-scaler shape error; that incomplete output remains under `artifacts/initial/` and is marked failed. The canonical `artifacts/phase3_final/` run was resumed after a state-cache return bug, then completed with test statevectors encoded only after fitting and validation threshold selection. A prior corrected run (`artifacts/initial_retry1/`) produced the same metrics. No metrics from either incomplete attempt were used.

## Ablations, uncertainty and limitations

The anomaly-score ablation lowered AP for both classifiers relative to plain latent features. Fraud-aware training raised QSVC AP versus plain AE QSVC (0.12267 vs 0.06155), but reduced RBF AP versus plain AE RBF (0.10662 vs 0.29411) and caused zero fraud detections at the selected threshold. The representation therefore changes rankings/operating behavior substantially; the supervised loss did not reliably preserve generalizable minority patterns.

The bootstrap intervals use only one fixed 100k time segment (402 frauds) and one training/autoencoder seed. They do not measure temporal variability or seed-to-seed variance. The 500-replicate paired comparison is unadjusted for multiple comparisons. No repeated-seed experiment was run. Latent dimensions 8 and 16 were configured and tested at the mapping-unit level, but no model with those dimensions was trained. Classifier-size sweeps beyond 200 were not repeated for the autoencoders. No full six-month test-period run, probability calibration, RF V2 re-evaluation, hardware execution, or quantum-advantage test was performed.

## Decision and next phase

The plain autoencoder QSVC did not improve over either original RBF or RBF on the same latent representation. The anomaly score did not help. Fraud-aware QSVC had a modest AP edge over its same-representation RBF counterpart in this one holdout, but no threshold-level detection and no multiplicity correction. **No general quantum-specific improvement or advantage has been established.** Keep Phase 3 as an isolated research experiment; do not integrate it into a product workflow. Next, repeat seeds and temporal test slices, predefine alert-cost operating points, tune AE loss weights only on validation, and confirm the fraud-aware QSVC/RBF difference on a fresh untouched period before considering larger latent dimensions or deployment evaluation.

## Outputs and reproduction

The machine-readable record is `artifacts/phase3_final/results.json`; predictions and exact IDs are in `artifacts/phase3_final/predictions.npz`; ID/threshold/metric checks are in `artifacts/phase3_final/reproducibility_audit.json`. Phase 3 plots and `model_comparison.csv` live in the same run folder. Autoencoder best checkpoints are under `models/phase3_final/`. The preservation checker verified SHA-256 hashes for 75 protected Phase 2.5 files. See `README.md` for exact commands.
