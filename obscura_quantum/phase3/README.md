# OBSCURA Quantum — Phase 3

This is an isolated, additive research module. It reads Phase 2.5 artifacts and writes only inside `obscura_quantum/phase3/`. It adds no package dependencies and never changes Phase 2.5 inputs/outputs.

## Environment and exact reproduction

Use the existing pinned environment from the `obscura/` workspace root. Phase 3 needs Python packages already installed there (NumPy, scikit-learn, Qiskit, Qiskit Aer, PyYAML, psutil, matplotlib, pandas).

```powershell
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = 'C:\Users\Admin\Downloads\obscura\obscura\obscura_quantum\.matplotlib'
obscura_quantum\.venv\Scripts\python.exe -m pip check
obscura_quantum\.venv\Scripts\python.exe -m pytest obscura_quantum\phase3\tests -q
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\benchmark_quantum.py
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\run_experiment.py --run-id phase3_reproduction
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\analyze_pairs.py phase3_reproduction
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\plot_results.py phase3_reproduction
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\audit_run.py --run-id phase3_reproduction
obscura_quantum\.venv\Scripts\python.exe obscura_quantum\phase3\scripts\audit_preservation.py
```

The run refuses to overwrite an existing run folder. Use a fresh `--run-id` for another seed/configuration. To continue a deliberately interrupted run and reuse complete or partial statevector caches, append `--resume` to `run_experiment.py`. Model samples, thresholds, cache keys, selected checkpoints, test metrics and IDs are saved per run. Ctrl+C leaves the run incomplete and does not mark it complete.

## Design

- Input: the same four Phase 2.5 continuous behavioral features and the already fit Phase 2.5 training-only preprocessing.
- Autoencoder: NumPy/Adam 4–16–4–16–4 with ReLU/tanh/sigmoid and MSE over continuous inputs scaled to [0,1]. The fraud-aware version adds a weighted supervised BCE head from the latent vector. Both train on deterministic fit-period rows only; validation drives early stopping.
- Classifiers: Phase 2.5 original RBF/QSVC saved scores, autoencoder latent RBF/QSVC, latent plus reconstruction error RBF/QSVC, and fraud-aware latent RBF/QSVC. All classifiers share the original 200 training IDs, latest 10k validation IDs, and exact earliest 100k test IDs.
- Quantum path: existing four-qubit, one-repetition, full-entanglement ZZ feature map and Aer statevector exact fidelity. Four latents map one-to-one to four qubit angles. The five-input anomaly ablation averages the scaled anomaly angle with every latent angle. No qubits or gates were added.
- Latent dimensions 8/16 are in configuration; the implemented mapping groups contiguous latent dimensions by mean into four angles. The initial run uses 4 only.

See `reports/implementation_plan.md` for the pre-implementation design and `reports/phase3_report.md` for measured results, limits, and interpretation.
