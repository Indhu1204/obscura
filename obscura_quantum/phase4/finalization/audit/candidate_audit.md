# Candidate verification

The audit CSV recalculates AP from saved continuous scores and checks canonical validation IDs/labels plus training membership. Eleven QSVC candidates had saved predictions. Their validation arrays match the chronological window; training IDs lie in the fit pool. Six Stage B/C candidates have matched RBF counterparts; Stage C uses the same original representation and exact Stage A comparator. Full details, thresholds, runtime and memory are in `candidate_audit.csv`.

The original Stage A n=200 QSVC record remains `failed` because its first logging attempt failed; its scores match Phase 3, and Stage C C1 independently reproduces the model as completed. No historical registry status was rewritten.

One combined candidate was selected: audited supervised d8 plus a two-block re-upload map. Saved encoder weights and scaler reproduced train and validation transforms with maximum absolute errors below 9e-16. Validation QSVC AP was 0.43194 versus matched RBF AP 0.36678. The frozen validation threshold yielded precision 0.875 and recall 0.265, detecting 35/132 validation frauds. This is one seed and one combined candidate. Other candidates were not selected because they had weaker matched results or were circuit-only controls.
