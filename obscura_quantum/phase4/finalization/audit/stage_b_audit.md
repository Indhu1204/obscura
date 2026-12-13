# Stage B d8 audit

## Finding

The Phase 4 consolidated report's prose conclusion was incorrect: the saved Stage B metrics show that supervised d8 QSVC **did outperform** the matched RBF SVM on validation AP (0.430053 versus 0.366776). Both are from the exact same completed experiment pair, validation window, 200 training IDs, labels and transformed feature arrays. The result is a valid matched comparison for ranking (AP/ROC-AUC); operating thresholds differ because they were selected independently using the same 0.85 minimum precision rule and fallback.

## Verification

- QSVC: `B_SUPERVISED_D8_N200_QSVC`; RBF: `B_SUPERVISED_D8_N200_RBF`; registry status completed for both.
- Both use 200 training rows (100 fraud), 10,000 validation rows (132 fraud), same train ID SHA-256 `2e4a4ba69abce0be2b228abbbecb99f3e69db155dcdaab6cba50479a0590b7e9`, and validation ID SHA-256 `8279866edf1a1647e171f88fdb33211ee8bedf991f8f723b8362a2f22ffec513`. IDs are present in saved predictions and match the loaded chronological fit/validation partitions.
- Same encoder representation: supervised MLP 4-16-8 fraud head, seed 20261212, 20% stratified inner holdout from the 200 training IDs, max 80 epochs/patience 8, weighted binary cross entropy, learning rate .005, L2 .0001. Eight latents are adjacent-pair averaged and mapped to four angles; transform arrays match exactly in both prediction files.
- QSVC map: four-qubit full ZZFeatureMap reps=1; C=1, balanced class weights; Aer statevector fidelity kernel. RBF: sklearn RBF SVC C=1, balanced, gamma=scale.
- AP independently recomputed from saved continuous scores: QSVC 0.4300532435400985; RBF 0.36677556658899046. Saved validation IDs and labels match exactly. Confusion/operating-point outputs also recalculate from scores.
- At the saved thresholds: QSVC precision .4924, recall .4924, F1 .4924 (65/132 fraud detected); RBF precision 1.0, recall .0076, F1 .0150 (1/132). QSVC threshold used max F1 fallback because precision>=.85 was not attainable; RBF rule reached .85 precision and selected max recall at threshold. Compare threshold-independent AP separately from these different operating points.
- The transformed arrays, prediction archive and config hashes are captured in adjacent recalculation JSON files. Encoder weights/transform files are available under `../models/`; QPY/circuit parameters and cached training kernel are available.

## Root cause and disposition

The discrepancy is in the Phase 4 report prose, which generalized from the original-feature Stage C comparison and incorrectly said the Stage B supervised d8 QSVC trailed the matched RBF. The paired Stage B records and saved predictions resolve it. This is reproducible as saved score arrays, but a fresh end-to-end retraining was not conducted in this audit. Eligible for candidate consideration with explicit caveats: one seed, 200 training rows, and distinct operating thresholds. The high-precision RBF threshold has very low fraud recall; the QSVC threshold has moderate recall but sub-0.5 precision.
