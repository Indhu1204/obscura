# OBSCURA Quantum Experiment

This is the independent quantum/ML workbench. It reads the supplied Sparkov
archives in place. RF V2 artifacts and the existing frontend are not modified.

## Environment

Use Python 3.11 and the pinned isolated environment:

```powershell
cd obscura_quantum
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Verified package set: Qiskit 1.4.2, Qiskit Aer 0.17.0, Qiskit Machine Learning
0.8.2, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.2.3, and SciPy 1.15.2.

## Reproduce the experiment

```powershell
.venv\Scripts\python.exe scripts\prepare_dataset.py --train C:\path\fraudTrain.csv.zip --test C:\path\fraudTest.csv.zip
.venv\Scripts\python.exe scripts\verify_rf_feature_parity.py --rf-zip C:\path\OBSCURA_RF_V2.zip --train C:\path\fraudTrain.csv.zip
.venv\Scripts\python.exe scripts\fit_preprocessing.py
.venv\Scripts\python.exe scripts\plan_samples.py
.venv\Scripts\python.exe scripts\audit_reproducibility.py
.venv\Scripts\python.exe scripts\benchmark_test_windows.py
.venv\Scripts\python.exe scripts\training_size_sweep.py
.venv\Scripts\python.exe scripts\plot_phase2_5.py
.venv\Scripts\python.exe scripts\benchmark_kernel.py
.venv\Scripts\python.exe scripts\benchmark_aer_statevector.py
.venv\Scripts\python.exe scripts\generate_diagnostics.py
.venv\Scripts\python.exe scripts\run_experiment.py
.venv\Scripts\python.exe -m pytest
```

The training CSV is sorted by timestamp. Validation is the latest chronological
20% of that period, split at `2020-03-06 07:16:43`. The supplied later test
period remains untouched for the final holdout. Behavioral features are
computed before committing each transaction; transactions tied at the same
second share the history from strictly earlier seconds. No terminal RF V2 card
state is loaded.

The initial classifier sample is 100 fraud and 100 legitimate transactions,
chosen deterministically and evenly over the chronological fit period. This
changes training prevalence to 50%; validation and test retain their observed
natural prevalence in the selected contiguous windows. The exact transaction
IDs are saved in `artifacts/experiment_samples.npz`, and hashes/window details
are in `artifacts/sampling_manifest.json`.

## Kernel implementation

The project includes Qiskit Machine Learning's `FidelityQuantumKernel` with a
4096-shot Aer `SamplerV2`. Its observed runtime and sampling-noise PSD result
are saved in `artifacts/kernel_benchmarks.json`. The final QSVC uses a cached
exact kernel implementation backed by batched `AerSimulator(method="statevector")`
feature-map executions and vectorized fidelity overlaps. This keeps the
executed QSVC on the same genuine ZZ-map fidelity while avoiding thousands of
separate primitive submissions. The exact training matrix and numerical
diagnostics are saved in `artifacts/training_kernel.npy` and
`artifacts/experiment_results.json`.

SVM scores are decision margins, not calibrated probabilities. Thresholds are
selected from validation scores only. The final report distinguishes the
10,000-row contiguous test window from the supplied RF V2 results on the full
555,719-row test period.

## Outputs

- `reports/phase1_5_audit.md` — data/split/history audit
- `reports/phase2_report.md` — measured configuration, comparisons, and limits
- `reports/phase2_5_report.md` — expanded validation, sample-size sweep, thresholds, runtime, and limitations
- `reports/reproducibility_audit.json` — transaction-ID, threshold, and saved metric checks for both experiments
- `artifacts/experiment_results.json` — metrics and timings
- `artifacts/training_size_sweep.json` — measured 200/400/600/1,000-row comparisons and validation threshold tables
- `artifacts/training_size_predictions.npz` — saved shared IDs, labels and scores for the size sweep
- `artifacts/test_window_benchmarks.json` — progressively larger 200-row inference windows and full-test estimate
- `artifacts/phase2_5_*.png` — expanded PR/ROC, confusion matrices, runtime/performance, validation PR and kernel plots
- `artifacts/quantum_diagnostics.json` — circuit and overlap diagnostics
- `artifacts/zz_feature_map_*.png` — actual source/decomposed/transpiled map
- `artifacts/zz_overlap_example.png` — actual compute-uncompute circuit
- `artifacts/training_kernel_heatmap.png` — measured fidelity matrix
- `artifacts/training_kernel_eigenvalues.png` — PSD diagnostic
- `artifacts/aer_kernel_runtime.png` — measured exact-kernel benchmark
- `artifacts/test_precision_recall.png` — held-out test-window comparison

Generated arrays, models, logs, and plots live under `artifacts/` and are
ignored by Git except for the directory README.
