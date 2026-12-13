# Phase 5 — Hybrid Feature Preservation and Quantum-Classical Optimization

## Executive summary

Phase 5 used only a new chronological subdivision of the existing historical fit partition; it did not read Phase 4.1 test scores, labels, or arrays for selection. Core training ended 2019-12-10, development audit followed, and the latest Phase 5 validation block ended 2020-03-06. Seven representations were paired with QSVC and matched RBF, and a controlled four-map sweep ran on two leading representations. A compact top-two-original plus supervised-latent-two representation with the RY/RZ + CZ-ring map achieved the highest Phase 5 validation AP (0.40579) versus matched RBF AP 0.10608. This is a single-seed validation finding on 57 frauds and is not evidence of future performance.

Three validation finalists are frozen. **Final evaluation is blocked** because there is no new untouched future evaluation period: all supplied later data, including the Phase 4.1 test window, has already been used in prior phases. No Phase 5 test metrics are reported.

## Objectives and hypotheses

Phase 5 tested whether aggressive d8 compression suppresses useful signal, whether combining selected original features with a small learned code helps, and whether kernel map choice changes results. H1–H4 remain hypotheses; permutation importance and validation scores do not establish causal relevance or generalization.

## Data and split audit

The source contains a chronological fit period (1,037,340 rows; 5,968 fraud), later validation, and a supplied test period ending 2020-12-31. Phase 4.1 already used a 100k segment from that test period. Phase 5 therefore opened only the old fit arrays. Split and labels: core training 829,872 (4,797 fraud), development audit 103,734 (478 fraud), outer validation 103,734 (693 fraud). Evaluation uses the final contiguous 10,000 validation rows (57 fraud). See `phase5_methodology.md` and `results/data_split_audit.json` for boundaries and hashes. Training, audit and validation IDs are disjoint and chronological. The preprocessor was refit on core training only.

## Stage A — information audit

On a separate 10k development-audit block, original-feature RBF AP was 0.21525. Permutation AP decrease: `avg_amount_24h` +0.0845, `log_amount` +0.0405, `txn_count_1h` +0.0210, `amount_deviation` -0.0439. The negative amount-deviation result may indicate redundancy or instability for this fitted model. Latent-dimension RBF AP was 0.11968; dimensions 2 and 4 showed the strongest positive permutation drops, while dimensions 3 and 6 were negative. Many latent coordinates had absolute pairwise correlation above .90. This suggests d8 redundancy and possible compression loss, but permutation is model/window dependent and not causal. Full mutual information/correlation/permutation artifacts and plots are in `results/` and `plots/`.

The exact Phase 4.1 encoder was not evaluated as a Phase 5 holdout model because its training IDs overlap the newly defined audit/validation period. Phase 5 retrained the same compact architecture only on core training.

## Stage B — matched representation results

Each pair used identical 500 classifier IDs (250 fraud), labels, validation IDs, transformed arrays and threshold procedure. Validation is natural prevalence (57/10,000 fraud). Values are AP:

| Representation | RBF | QSVC |
|---|---:|---:|
| Original four | .2477 | .1373 |
| Supervised d8 pooled to four | .1805 | .1092 |
| Original + d8, PCA4 | .1660 | .2545 |
| Top two original + supervised d2 | .1061 | .3798 |
| Top two original + PCA2 of remaining combined features | .1403 | .1390 |
| Fraud-aware hybrid d4 | .1125 | .1349 |
| Top two original only (2 qubits) | .1723 | .1030 |

The selected raw-plus-latent candidate performed much better for QSVC than either d8 pooled alone or its matched RBF on this validation window. Original-feature QSVC trailed original-feature RBF. No feature dimensions were silently removed: 12D concatenations use train-fitted PCA4; partial compression retains two selected raw features and PCA2 over the other two raw plus all eight latent coordinates; top-two selection uses an explicitly documented two-qubit circuit.

## Stage C — controlled quantum kernel sweep

| Representation | Map | QSVC AP | Matched RBF AP |
|---|---|---:|---:|
| Selected2 + latent2 | Two-block re-upload | .3798 | .1061 |
| Selected2 + latent2 | ZZ full reps1 | .1641 | .1061 |
| Selected2 + latent2 | ZZ linear reps1 | .1361 | .1061 |
| Selected2 + latent2 | RY/RZ + CZ ring | .4058 | .1061 |
| Original four | Two-block re-upload | .1373 | .2477 |
| Original four | ZZ full reps1 | .2775 | .2477 |
| Original four | ZZ linear reps1 | .2102 | .2477 |
| Original four | RY/RZ + CZ ring | .1360 | .2477 |

The RY/RZ circuit has four RY(x_i), four RZ(2x_i), and a CZ ring (depth 6). Re-upload has two RY/RZ blocks and a CX ring after each. Kernel matrices were checked for finite entries, symmetry, diagonal, and PSD diagnostics; no repair was applied. Details are in each result JSON. The learned representation is strongly map-sensitive, while the best map depends on representation.

## Stage D — imbalance and operating points

The training classifier sample uses controlled undersampling to 250/250; audit and validation retain natural prevalence. No synthetic oversampling is used. Separate class-weight versus unweighted fitting on this balanced set is mathematically redundant because balanced weights are equal; the registry records this arm as skipped with reason. Each model selects its operating threshold on Phase 5 validation with a minimum precision target of .85 and a documented max-F1 fallback. Ranking AP and threshold metrics answer different questions. The selected map had validation precision .508 and recall .561 at fallback, detecting 32/57 fraud with 31 false alerts; high-precision recall targets were not necessarily estimable.

## Stage E — finalists

Selection considered full-window AP, standard deviation of AP over four consecutive 2,500-row validation slices, and validation-threshold recall using a rank-sum rule; no more than three finalists were retained. The frozen configs and SHA-256 fingerprints are in `finalists/` and `final_model_lock.json`:

| Candidate | Validation AP | Matched RBF AP | Precision | Recall | Block AP SD |
|---|---:|---:|---:|---:|---:|
| Selected2 + supervised latent2, RY/RZ ring | .4058 | .1061 | .508 | .561 | .0379 |
| Selected2 + supervised latent2, ZZ full reps1 | .1641 | .1061 | .243 | .895 | .0604 |
| Selected2 + PCA2 partial compression | .1390 | .1403 | .182 | .877 | .0574 |

The lower-AP finalists remain visible because the multi-criterion rank included block variability and operating recall; they are not represented as strong ranking models. This one split and four blocks provide only a weak stability check.

## Stage F — final evaluation gate

**Blocked.** No new future chronological window is available. The existing later validation/test period was consumed by earlier research and cannot be relabeled as untouched. No test labels, scores or Phase 4.1 test results were used for Phase 5 selection. A confirmatory run requires later transactions, a locked feature-state replay, and then a one-time evaluation with paired block bootstrap (2,000 or more replicates where feasible).

## Registry, integrity and next work

Phase 5 registry has unique records for completed, skipped and blocked experiments with null test metrics. It has JSON and CSV exports; no website code was changed. Protected hashes cover 505 files (about 550 MB) outside Phase 5 and are rechecked at completion. Automated Phase 5 tests verify split chronology, leakage boundaries, exact matched inputs, kernel validity, saved score consistency, lock fingerprints, and registry uniqueness/status. Existing Phase 2.5, Phase 3 and Phase 4 suites plus `pip check` are also run.

The most useful next experiment is an independent chronological replication with more fraud examples, repeated representation/quantum seeds, and feature-selection fitted only on core training (not development audit). Preserve a new later period for final evaluation. No hardware or computational quantum advantage is claimed.

## Verification results

Phase 5 tests: 9 passed. Existing Phase 4, Phase 2.5 and Phase 3 suites: 12, 17 and 8 passed respectively; **46 total passed**. `pip check` found no broken requirements. Qiskit/Aer deprecation warnings remain visible. Registry exports validate with 28 unique IDs (23 completed, 4 blocked, 1 skipped); all Phase 5 test metrics are null. Protected workspace verification checked 505 files (549,528,697 bytes), with zero mismatches. The manifest excludes VCS metadata and runtime caches; it includes prior-phase source, outputs, frontend/workspace files, and data artifacts. No Phase 2.5/3/4/4.1 source or historical output was changed.

The original RBF historical test AP .32275 is contextual only and was not used for Phase 5 selection; Phase 5 validation APs are on a different, earlier window and must not be compared as paired outcomes. No bootstrap was run because Phase 5 has no permitted test evaluation.
