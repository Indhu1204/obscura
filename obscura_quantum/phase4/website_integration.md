# Website integration

Use `results/experiment_registry.json` as the canonical record list. Records have stable unique `experiment_id` keys and separate `metrics.validation` and `metrics.test` objects. Unavailable values are JSON `null`; do not coerce null to zero. `status` is one of completed, failed, incomplete, skipped, or not_yet_executed. A completed validation result can still have `test_evaluation_status: not_evaluated`.

`experiment_summary.json` provides counts and completed IDs; `experiment_catalog.json` is a compact listing with validation/test AP and relative result/plot paths. `experiment_registry.csv` is a flat export with nested fields JSON-encoded. Individual `result.json` and configuration files are linked by relative paths from `phase4/`. Paths are data references; the current frontend was not modified.

Show validation and final test metrics in distinct sections. Display test metrics only when test evaluation status is complete. Show failed/incomplete/skipped records with their conclusion and limitations; do not present them as model results. Registry exports contain historical Phase 3 references explicitly labeled in their descriptions.

Phase 4.1 adds append-only audit, candidate selection, frozen-model, combined validation, final test, and bootstrap records. The additional registry entry `F41_FINAL_TEST_EVALUATION` has `test_evaluation_status: complete` only because the exact frozen test gate was passed. Validation and test metrics remain separate; nested model comparisons are stored in their respective stage result JSONs. New plots and detailed reports use relative paths under `finalization/`.
