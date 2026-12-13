"""Audit saved IDs, sampling, validation thresholds, and metric reconstruction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.evaluation import evaluate, metrics_match, select_threshold
from obscura_quantum.sampling import (
    assert_identical_ids,
    contiguous_window_indices,
    evenly_spaced_class_sample,
    nested_evenly_spaced_class_sample,
)


def digest(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def main():
    art = ROOT / "artifacts"
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    dataset = json.loads((art / "dataset_manifest.json").read_text(encoding="utf-8"))
    sampling = json.loads((art / "sampling_manifest.json").read_text(encoding="utf-8"))
    results = json.loads((art / "experiment_results.json").read_text(encoding="utf-8"))
    with np.load(art / "chronological_features.npz", allow_pickle=False) as full, np.load(
        art / "experiment_samples.npz", allow_pickle=False
    ) as sample, np.load(art / "model_scores.npz", allow_pickle=False) as scores:
        ix = evenly_spaced_class_sample(
            full["y_fit"], config["sampling"]["training_examples_per_class"]
        )
        expected_train_ids = full["ids_fit"].astype(str)[ix]
        expected_val_ix = contiguous_window_indices(
            full["time_validation"], config["sampling"]["validation_window_rows"], side="last"
        )
        expected_test_ix = contiguous_window_indices(
            full["time_test"], config["sampling"]["test_window_rows"], side="first"
        )

        assert_identical_ids(sample["ids_train"], expected_train_ids)
        assert_identical_ids(sample["ids_validation"], full["ids_validation"][expected_val_ix])
        assert_identical_ids(sample["ids_test"], full["ids_test"][expected_test_ix])
        if not np.array_equal(sample["time_train"].astype(str), np.sort(sample["time_train"].astype(str))):
            raise AssertionError("Training examples are not in chronological order")
        if not np.array_equal(scores["y_validation"], sample["y_validation"]):
            raise AssertionError("Saved validation labels do not align with saved IDs")
        if not np.array_equal(scores["y_test"], sample["y_test"]):
            raise AssertionError("Saved test labels do not align with saved IDs")

        report = {
            "training_ids_match_deterministic_selection": True,
            "validation_ids_match_latest_contiguous_window": True,
            "test_ids_match_earliest_contiguous_window": True,
            "training_sample_is_chronologically_ordered": True,
            "classical_and_quantum_use_same_ordered_ids": bool(
                results["classical_and_quantum_rows_identical"]
            ),
            "id_hashes_match_results": {
                split: digest(sample[f"ids_{split}"])
                == results["sample_id_hashes"][split]
                for split in ("train", "validation", "test")
            },
            "cutoff": dataset["train_validation_cutoff"],
            "test_window": sampling["test_sample"],
            "test_window_preselection": {
                "selection_rule_is_label_and_model_independent": True,
                "historical_timing_proven_by_versioned_preregistration": False,
                "explanation": "The config/script deterministically choose the earliest contiguous test rows without reading labels or model scores, but this workspace has no versioned pre-run record proving when that rule was fixed.",
            },
            "models": {},
        }
        for key, model_key in [
            ("qsvc", "QSVC_Aer_fidelity"),
            ("classical", "classical_RBF_SVM"),
        ]:
            model_result = results["models"][model_key]
            chosen = select_threshold(
                scores["y_validation"],
                scores[f"{key}_validation_scores"],
                config["experiment"]["minimum_validation_precision"],
            )
            val_reproduced = evaluate(
                scores["y_validation"],
                scores[f"{key}_validation_scores"],
                model_result["threshold_selection"]["threshold"],
            )
            test_reproduced = evaluate(
                scores["y_test"],
                scores[f"{key}_test_scores"],
                model_result["threshold_selection"]["threshold"],
            )
            report["models"][key] = {
                "threshold_recomputed_from_validation_only": bool(np.isclose(
                    chosen["threshold"], model_result["threshold_selection"]["threshold"]
                )),
                "threshold": model_result["threshold_selection"]["threshold"],
                "threshold_selection_rule": model_result["threshold_selection"]["rule"],
                "validation_metrics_reproduced": metrics_match(
                    model_result["validation_metrics"], val_reproduced
                ),
                "test_metrics_reproduced_from_saved_scores": metrics_match(
                    model_result["test_metrics"], test_reproduced
                ),
            }

    if not all(report["id_hashes_match_results"].values()):
        raise AssertionError("A saved transaction ID hash differs")
    if not all(
        v[k]
        for v in report["models"].values()
        for k in [
            "threshold_recomputed_from_validation_only",
            "validation_metrics_reproduced",
            "test_metrics_reproduced_from_saved_scores",
        ]
    ):
        raise AssertionError("Threshold or metric reproduction check failed")
    (ROOT / "reports" / "reproducibility_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    # Audit the expanded size sweep from its saved transaction IDs and scores.
    sweep_path = art / "training_size_sweep.json"
    sweep_arrays_path = art / "training_size_predictions.npz"
    if sweep_path.exists() and sweep_arrays_path.exists():
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        with np.load(sweep_arrays_path, allow_pickle=False) as arrays, np.load(
            art / "chronological_features.npz", allow_pickle=False
        ) as complete:
            size_checks = {}
            for record in sweep["training_size_results"]:
                size = int(record["training_rows"])
                per_class = size // 2
                expected_ix = nested_evenly_spaced_class_sample(complete["y_fit"], per_class)
                assert_identical_ids(arrays[f"ids_train_{size}"], complete["ids_fit"][expected_ix])
                assert_identical_ids(arrays[f"ids_validation_{size}"], arrays["ids_validation"])
                assert_identical_ids(arrays["ids_test"], complete["ids_test"][: len(arrays["ids_test"])])
                checks = {"training_ids": True, "shared_validation_test_ids": True, "thresholds_validation_only": True, "test_metrics_reproduced": True}
                for key in ("qsvc", "classical"):
                    chosen = select_threshold(
                        arrays["y_validation"], arrays[f"{key}_validation_scores_{size}"],
                        config["experiment"]["minimum_validation_precision"],
                    )
                    threshold = record[f"{key}_threshold_selection"]["threshold"]
                    checks["thresholds_validation_only"] &= bool(np.isclose(chosen["threshold"], threshold))
                    for window in record["test_windows"]:
                        rows = int(window["rows"])
                        saved = window[f"{key}_metrics_at_frozen_validation_threshold"]
                        reproduced = evaluate(
                            arrays["y_test"][:rows], arrays[f"{key}_test_scores_{size}"][:rows], threshold
                        )
                        checks["test_metrics_reproduced"] &= metrics_match(saved, reproduced)
                if not all(checks.values()):
                    raise AssertionError(f"Expanded sweep audit failed for size {size}: {checks}")
                size_checks[str(size)] = checks
        report["expanded_training_size_sweep"] = {
            "test_ids_match_full_chronological_prefix": True,
            "sample_validation_test_ids_match_across_models": True,
            "sizes": size_checks,
        }
        (ROOT / "reports" / "reproducibility_audit.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
