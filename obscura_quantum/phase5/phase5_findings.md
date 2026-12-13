# Phase 5 findings

## Feature information audit

On the development-only audit block, an RBF model on original features had AP 0.21525. Three-repeat permutation AP decreases were: `avg_amount_24h` +0.0845, `log_amount` +0.0405, `txn_count_1h` +0.0210, and `amount_deviation` -0.0439. The negative drop suggests the last feature was not useful to this particular fitted model/audit window, or was redundant/noisy; it is not evidence of causal irrelevance. On the same audit design, a classifier on Phase 5 retrained d8 latent coordinates had AP 0.11968. Latent dimensions 2, 4 and 0 had positive permutation drops (+.0287, +.0263, +.0144); dimensions 3 and 6 had negative drops (-.0474, -.0358). Latents were highly correlated (many absolute correlations >.90), showing redundancy in this learned code. MI and correlation tables are in `results/feature_information_audit.json`. Importance is model- and sample-specific, not causal.

## Representation comparison (outer validation only)

Validation contains 10,000 rows and 57 frauds (0.57%). AP values are therefore noisy and window-specific.

| Representation | RBF AP | QSVC AP |
|---|---:|---:|
| Original four | .2477 | .1373 |
| Supervised d8 pooled to four | .1805 | .1092 |
| Original + latent d8, PCA4 | .1660 | .2545 |
| Top two original + supervised d2 | .1061 | .3798 |
| Top two original + PCA2 of remaining combined features | .1403 | .1390 |
| Fraud-aware hybrid d4 | .1125 | .1349 |
| Top two original only | .1723 | .1030 |

The best representation for QSVC was selected two raw features plus two learned latent features. The RBF did not share this ranking. The d8 pooled representation alone performed below original four features for both models, consistent with possible predictive information loss, but the Stage A comparison is not causal and differs in encoder training and feature mapping.

## Quantum map comparison

| Representation | Map | QSVC AP | Matched RBF AP |
|---|---|---:|---:|
| Selected2 + supervised latent2 | Re-upload two blocks | .3798 | .1061 |
| Selected2 + supervised latent2 | ZZ full reps1 | .1641 | .1061 |
| Selected2 + supervised latent2 | ZZ linear reps1 | .1361 | .1061 |
| Selected2 + supervised latent2 | RY/RZ + CZ ring | .4058 | .1061 |
| Original four | Re-upload two blocks | .1373 | .2477 |
| Original four | ZZ full reps1 | .2775 | .2477 |
| Original four | ZZ linear reps1 | .2102 | .2477 |
| Original four | RY/RZ + CZ ring | .1360 | .2477 |

The selected learned representation was highly map-sensitive on this validation segment. RY/RZ was best, while the original representation was best with full ZZ among tested alternatives. This is not evidence of test generalization. Kernel diagnostics are in the per-run Stage C JSON outputs.

## Imbalance, selection and test status

Classifier training uses a 250/250 controlled class-balanced sample; evaluation is at natural prevalence. No synthetic samples were generated. The selection helper reports precision/recall/F1/confusion matrices and recall at 0.80/0.85/0.90 precision where estimable. Three validation finalists are frozen with their matched RBFs and thresholds. The independent chronological future evaluation gate is **blocked** because no new later window exists; Phase 4.1 test results were not used for selection and were not reread.

## Interpretation

These runs support the hypotheses only provisionally: selected raw features plus a compact latent component can rank better than d8 alone; the chosen map changes QSVC ranking materially; and matched RBF performance varies across representations. The result is a validation signal from one seed, 500 balanced classifier labels, 125 frauds in the representation-training sample, and only 57 frauds in the evaluation window. No positive claim about future performance or quantum advantage is warranted.
