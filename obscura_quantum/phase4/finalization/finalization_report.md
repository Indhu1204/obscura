ï»¿# Phase 4.1 finalization report

## Executive summary

The prior Phase 4 report contained a prose error: saved Stage B supervised d8 predictions show QSVC validation AP 0.43005 versus matched RBF AP 0.36678. Both used identical IDs, labels and transformed arrays. A controlled combined run used that audited representation with a two-block re-upload circuit: validation AP 0.43194 versus matched RBF 0.36678, with precision 0.875 and recall 0.265 at the validation-selected threshold.

The exact original 100,000-row test was evaluated once after freezing the candidate. Optimized QSVC AP was 0.24745, below historical original RBF AP 0.32275, though it exceeded matched representation RBF AP 0.16218. The paired 2,000-replicate chronological block bootstrap indicates it was worse than original RBF and better than the matched RBF. Classification: **No improvement** under the predefined primary benchmark. This simulator study does not establish quantum advantage.

## Stage B discrepancy

See `audit/stage_b_audit.md` and the two recalculation JSONs. Root cause was incorrect prose in the previous consolidated report, which generalized from Stage C to Stage B. Exact experiments: `B_SUPERVISED_D8_N200_QSVC` and `B_SUPERVISED_D8_N200_RBF`. Both have 200 training rows (100 fraud), the same training ID hash `2e4a4ba69abce0be2b228abbbecb99f3e69db155dcdaab6cba50479a0590b7e9`, and validation hash `8279866edf1a1647e171f88fdb33211ee8bedf991f8f723b8362a2f22ffec513`. The saved training/validation feature arrays are byte-identical between the pair; validation labels and IDs match. AP was recomputed from saved continuous scores. Stored encoder weights/scaler reproduce transforms to <9e-16 max absolute error. This is a valid matched ranking comparison, but only one seed and 200 rows.

## Candidate audit and selection

Eleven saved QSVC candidates were audited; exact per-candidate values and eligibility are in `audit/candidate_audit.csv`. The Stage A n=200 QSVC registry ID retains its historical failed status from a logging failure; score arrays match Phase 3, and Stage C C1 independently reproduces it completed. PCA-8 was unsupported; C3 was a duplicate skip. One candidate was chosen by validation only: supervised d8 plus two-block re-upload. No factorial sweep was run.

Combined validation QSVC: AP .43194, ROC-AUC (see result), precision .875, recall .265, F1 (see result); matched RBF AP .36678. It detected 35/132 validation frauds. Full confusion matrices, precision-target thresholds, timings, memory and kernel diagnostics are in `results/combined/CANDIDATE_SUPERVISED_D8_REUPLOAD2/result.json`.

## Frozen model

`final_model_lock.json` freezes config `frozen_candidates/candidate_1.json`, SHA-256 `8c43558cf953826b99c0e67df805542b809d4a070c8c8aaabddff38352e6b737`. Choices: exact original 200 training IDs (100 fraud); Phase 2.5 four-feature preprocessing; supervised 4-16-8 encoder with saved weights/scaler; adjacent pair means to four angles; four-qubit two-block RY(x), RZ(2x), CX ring; exact Aer statevector fidelity QSVC, C=1, balanced; matched RBF C=1, balanced, gamma=scale; seed 20261212; validation threshold 1.7842961929981787. Recomputed frozen QSVC validation scores exactly match saved scores (max error 0).

## Final test results

The test gate passed only after candidate freeze, candidate-config hash check, protected-file comparison and exact original test ID match. Test: 100,000 chronological transactions, 402 fraud, ID SHA-256 `022db186d8bb9cab7a31712d86e764ea506af8cd53b62a2dcdc613d91f0c1186`. Original models use saved Phase 3 test scores; optimized QSVC and matched RBF were freshly evaluated. All thresholds came from validation.

| Model | Test AP | ROC-AUC | Precision | Recall | F1 | Fraud detected |
|---|---:|---:|---:|---:|---:|---:|
| Original RBF SVM | .32275 | .95440 | .6077 | .2736 | .3774 | 110/402 |
| Original QSVC | .14162 | .92341 | .1704 | .4577 | .2483 | 184/402 |
| Optimized QSVC | .24745 | .93474 | .5287 | .2289 | .3194 | 92/402 |
| Matched RBF SVM | .16218 | .93709 | 0 | 0 | 0 | 0/402 |

The optimized QSVC missed the historical AP benchmark by .07530 and exceeded its matched RBF AP by .08526. It produced 82 false alerts at its frozen threshold; matched RBF's frozen threshold detected zero fraud and thus failed its operating point.

## Paired bootstrap

`results/bootstrap/paired_block_bootstrap.json` records 2,000 paired moving-block replicates, three contiguous calendar days per circular block, seed 20261213, identical test IDs, no skipped replicates. Three days were chosen to retain short-range dependence while remaining computationally feasible.

- QSVC minus original RBF AP: mean -.07466; 95% percentile CI [-.11225, -.03495]; QSVC better in 0.05% of replicates.
- QSVC minus matched RBF AP: mean +.08444; 95% CI [.03406, .13608]; QSVC better in 100% of replicates.

The intervals are conditional on this test period and one seed; they omit training variability, selection uncertainty and distribution shift. The matched comparison supports better ranking for this QSVC than this learned-feature RBF model, not quantum advantage: the kernel was simulated classically.

## Runtime, integrity and limitations

Optimized QSVC test prediction took 104.45 seconds for 100,000 rows; validation state encoding took 11.24 seconds. Validation peak memory was about 804â€“827 MB; the 200x200 Gram matrix is 320 KB. Test scores were processed in batches. The protected manifest check confirmed all 187 files unchanged and exact test IDs. New plots are in `plots/`; results/predictions are in `results/`.

Four historical failed registry records remain, including the initial Stage A QSVC reporting attempt; no previous records were rewritten. PCA-8 and C3 retain their skipped statuses. Fresh multi-seed encoder reproducibility was not assessed. Qiskit/Aer deprecation warnings remain visible.

## Conclusion

**No improvement**: optimized QSVC failed the original RBF AP criterion and the bootstrap supports that it was worse on that benchmark. It improved AP over the weak matched classical model and produced nonzero fraud recall, but that does not satisfy the overall target. Next investigate representation transfer for both kernels, run multiple training seeds, and reserve a new untouched period for any confirmatory study.
