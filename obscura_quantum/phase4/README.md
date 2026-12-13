# Obscura Quantum — Phase 4

Isolated validation-only research workspace for controlled QSVC comparisons. Start with `implementation_plan.md`; results and stage reports are under `results/`, and the consolidated status is in `phase4_report.md`. No frontend integration is performed. The registry exports are under `results/`.

Run scripts with the existing isolated `obscura_quantum/.venv` and `PYTHONPATH` including `phase4` and `src`. Stage scripts use saved data and caches and refuse overwrites for result artifacts. Do not run final evaluation until a validation freeze marker exists and the selected candidate/result has been reviewed.
