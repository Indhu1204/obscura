# Phase 5 website integration

Use `phase5_experiment_registry.json` as a standalone Phase 5 dataset. Each experiment has a stable unique ID, stage, UTC timestamp, status (`completed`, `failed`, `skipped`, `blocked`), split and dataset identifiers, representation/model/circuit fields, validation/test metrics, runtime, memory, reproducibility hashes, artifact paths, failure reason, interpretation, and `website_eligible`.

Validation results are under `metrics_validation`; `metrics_test` is JSON null because Phase 5 has no legitimate untouched test evaluation. A blocked final test record means required future data is unavailable. A skipped class-weight record includes its mathematical reason. Do not render missing metrics as zero. Paths are relative to `obscura_quantum/phase5/`. The Phase 4 registry remains unchanged and is a separate history.
