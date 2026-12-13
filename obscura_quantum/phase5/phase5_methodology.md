# Phase 5 methodology

## Isolation and prior-work audit

All new files are under `obscura_quantum/phase5/`. Phase 2, Phase 3 and Phase 4/4.1 implementations and historical results were read-only. A protected-file SHA-256 manifest was captured before Phase 5 edits (`protection/pre_execution_sha256.json`). Phase 4.1's 100k test scores and labels were not loaded for any Phase 5 model selection.

The original chronological feature artifact contains fit (1,037,340 rows, 5,968 fraud), validation (259,335 rows), and supplied test (555,719 rows) through 2020-12-31. Earlier partitions have already been used by Phase 4.1, so the supplied test is not new/untouched for Phase 5 confirmatory use. Phase 5 reads only `x_fit`, `y_fit`, `ids_fit`, `time_fit`, and feature names. It does not load the old validation or test arrays.

## Phase 5 split

The old fit partition is subdivided chronologically: core training = first 80% (829,872; 4,797 fraud; 2019-01-01 00:00:18–2019-12-10 17:40:09); development audit = next 10% (103,734; 478 fraud; through 2020-01-06 02:51:53); outer validation = final 10% (103,734; 693 fraud; ending 2020-03-06 07:15:17). The fixed evaluation window is the final contiguous 10,000 rows of that outer validation block (57 fraud; 2020-03-01 22:25:13–2020-03-06 07:15:17). Four consecutive 2,500-row slices are used to summarize chronological stability (fraud counts 22, 15, 10, 10).

The Phase 5 preprocessor was refit on core training only: median imputation, 1st/99th percentile clipping, then [0, pi]. The 500 classifier rows are a deterministic balanced sample from core training (250 fraud/250 genuine). The 20,000-row representation sample is deterministic and spread across core training (125 fraud/19,875 genuine). Encoders use a stratified 20% inner holdout from those 20,000 rows; no audit or outer-validation rows train representations. Exact IDs and hashes are in `results/data_split_audit.json` and `results/phase5_split_ids.npz`.

The Phase 4.1 encoder cannot be scored on a new Phase 5 holdout without leakage: its 200 classifier IDs span the old full fit partition, overlapping the new audit and validation blocks. Phase 5 therefore refits the same compact supervised architecture on core-train-only data. This tests the compression hypothesis with a valid temporal boundary but is not a reproduction of Phase 4.1 weights.

## Models and controlled comparisons

RBF SVM is C=1, balanced class weights, gamma=scale. QSVC is C=1, balanced class weights, exact Aer statevector fidelity. Default four-angle comparisons use four qubits; top-two feature selection uses a two-qubit linear ZZ map and is clearly identified as a dimensional exception. Both classifiers in each pair share the exact train IDs, validation IDs, labels, transformed feature arrays and validation threshold procedure. Each representation's angle scaler, where needed, is fit on the 500 classifier-training features only. Thresholds use validation with a 0.85 precision target; when unavailable the helper selects maximum F1 and marks the fallback.

Candidates include original four features; supervised d8 pooled by adjacent-pair means; original+latent12 PCA4; selected two originals + supervised latent2; selected two originals + PCA2 of the remaining original and latent features; hybrid reconstruction/classification latent4; and top-two original feature selection. PCA and angle scalers are fit on training-only data. No feature is silently discarded.

Quantum map controls on the two strongest Stage B representations are the existing two-block re-upload map, full ZZ reps1, linear ZZ reps1, and RY/RZ encoding with CZ ring. The latter encodes RY(x_i), RZ(2x_i), then CZ ring; re-upload uses two RY/RZ blocks with CX ring after each. Kernel matrices record symmetry, diagonal, eigenvalue and timing diagnostics without repair.

## Class imbalance and candidate selection

The classifier fit sample is deliberately balanced (controlled undersampling from the chronological core pool), while audit and validation retain natural prevalence. No synthetic oversampling is used. With a balanced classifier sample, `class_weight=balanced` has equal class weights and comparing it with unweighted fit would be algebraically redundant; this separate arm is skipped and recorded. Operating points and recall at precision targets are measured on the natural-prevalence validation window.

Finalist ranking uses validation AP (higher), standard deviation of AP over four consecutive validation slices (lower), and selected-threshold recall (higher), summed as ranks; ties prefer AP. At most three are frozen. This stability summary uses just four short slices and is descriptive, not a significance test. Full candidates/ranks are in `results/chronological_validation_stability.json`.

## Final test gate

There is no new future data after the original Phase 4.1 test period. Phase 4.1's test segment has already influenced a prior published project conclusion and is prohibited for Phase 5 selection. Phase 5 therefore freezes validation finalists but does not open any old test arrays or compute Phase 5 test metrics. Final evaluation remains blocked until new future transactions are provided.
