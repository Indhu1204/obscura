"""Compare 200/400/600/1000-row QSVC and RBF SVM on shared rows/windows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, AerStatevectorKernel, fidelity_matrix
from obscura_quantum.classical_svm import build_classical_svm
from obscura_quantum.evaluation import evaluate, select_threshold
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.qsvc_model import build_qsvc
from obscura_quantum.quantum_kernel import diagnose_kernel
from obscura_quantum.sampling import (
    assert_identical_ids,
    contiguous_window_indices,
    nested_evenly_spaced_class_sample,
)


def digest(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def score_batched(model, x, batch_size=2000):
    values = []
    elapsed = 0.0
    for start in range(0, len(x), batch_size):
        tick = time.perf_counter()
        values.append(model.decision_function(x[start : start + batch_size]))
        elapsed += time.perf_counter() - tick
    return np.concatenate(values), elapsed


def threshold_table(y, scores, selected):
    candidates = list(np.quantile(scores, [0.5, 0.9, 0.95, 0.99, 0.995, 0.999]))
    candidates.append(selected["threshold"])
    unique = sorted(set(map(float, candidates)))
    return [evaluate(y, scores, threshold) for threshold in unique]


def main():
    art = ROOT / "artifacts"
    cfg = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    with np.load(art / "chronological_features.npz", allow_pickle=False) as data:
        raw_fit, y_fit = data["x_fit"], data["y_fit"].astype(np.int8)
        ids_fit, times_fit = data["ids_fit"].astype(str), data["time_fit"].astype(str)
        raw_val, y_val = data["x_validation"], data["y_validation"].astype(np.int8)
        ids_val, times_val = data["ids_validation"].astype(str), data["time_validation"].astype(str)
        raw_test = data["x_test"]
        y_test = data["y_test"].astype(np.int8)
        ids_test, times_test = data["ids_test"].astype(str), data["time_test"].astype(str)

    preprocessor = joblib.load(art / "feature_preprocessor.joblib")
    x_val = preprocessor.transform(raw_val)
    test_windows = cfg["sampling"]["larger_test_window_rows"]
    max_test = max(test_windows)
    test_ix = contiguous_window_indices(times_test, max_test, side="first")
    x_test = preprocessor.transform(raw_test[test_ix])
    y_test_window, ids_test_window, times_test_window = y_test[test_ix], ids_test[test_ix], times_test[test_ix]
    if not times_val[-1] < times_test_window[0]:
        raise ValueError("Validation and test windows are not chronologically disjoint")

    feature_map = build_feature_map(4, cfg["experiment"]["feature_map_reps"])
    encoder = AerFeatureStateEncoder(
        feature_map,
        batch_size=cfg["experiment"]["aer_batch_size"],
        seed=cfg["experiment"]["seed"],
    )
    kernel = AerStatevectorKernel(feature_map)
    reports, output_arrays = [], {
        "ids_validation": ids_val,
        "time_validation": times_val,
        "y_validation": y_val,
        "ids_test": ids_test_window,
        "time_test": times_test_window,
        "y_test": y_test_window,
    }
    process = psutil.Process()
    q_test_states_start = time.perf_counter()
    q_test_states = encoder.encode(x_test)
    test_statevector_seconds = time.perf_counter() - q_test_states_start
    kernel.register(x_val, encoder.encode(x_val))
    kernel.register(x_test, q_test_states)

    for total_size in cfg["sampling"]["training_size_sweep"]:
        per_class = total_size // 2
        sample_idx = nested_evenly_spaced_class_sample(y_fit, per_class)
        x_train = preprocessor.transform(raw_fit[sample_idx])
        y_train = y_fit[sample_idx]
        ids_train, times_train = ids_fit[sample_idx], times_fit[sample_idx]
        if len(np.unique(y_train)) != 2:
            raise ValueError(f"Training sample {total_size} lacks both classes")
        assert_identical_ids(ids_train, ids_fit[sample_idx])
        before = process.memory_info()
        state_tick = time.perf_counter()
        train_states = encoder.encode(x_train)
        state_seconds = time.perf_counter() - state_tick
        kernel.register(x_train, train_states)
        matrix_tick = time.perf_counter()
        k_train = fidelity_matrix(train_states)
        matrix_seconds = time.perf_counter() - matrix_tick
        kernel_diag = diagnose_kernel(k_train)
        if not kernel_diag["finite"] or not kernel_diag["symmetric_within_tolerance"]:
            raise RuntimeError(f"Invalid kernel at size {total_size}: {kernel_diag}")
        if kernel_diag["minimum_eigenvalue"] < -1e-8:
            raise RuntimeError(f"Non-PSD exact kernel at size {total_size}: {kernel_diag}")
        if total_size == max(cfg["sampling"]["training_size_sweep"]):
            np.save(art / f"training_kernel_{total_size}.npy", k_train)

        qsvc = build_qsvc(kernel)
        tick = time.perf_counter()
        qsvc.fit(x_train, y_train)
        q_fit_s = time.perf_counter() - tick
        tick = time.perf_counter()
        q_val_scores = qsvc.decision_function(x_val)
        q_val_infer_s = time.perf_counter() - tick
        q_threshold = select_threshold(
            y_val, q_val_scores, cfg["experiment"]["minimum_validation_precision"]
        )

        classical = build_classical_svm()
        tick = time.perf_counter()
        classical.fit(x_train, y_train)
        c_fit_s = time.perf_counter() - tick
        tick = time.perf_counter()
        c_val_scores = classical.decision_function(x_val)
        c_val_infer_s = time.perf_counter() - tick
        c_threshold = select_threshold(
            y_val, c_val_scores, cfg["experiment"]["minimum_validation_precision"]
        )
        assert_identical_ids(ids_train, ids_train.copy())

        tick = time.perf_counter()
        q_test_scores, q_test_infer_s = score_batched(qsvc, x_test)
        c_test_scores, c_test_infer_s = score_batched(classical, x_test)
        total_test_prediction_s = time.perf_counter() - tick
        before_after = process.memory_info()
        window_results = []
        for size in test_windows:
            window_y = y_test_window[:size]
            window_ids = ids_test_window[:size]
            window_times = times_test_window[:size]
            window_results.append({
                "rows": int(size),
                "fraud": int(window_y.sum()),
                "fraud_prevalence": float(window_y.mean()),
                "start": str(window_times[0]),
                "end": str(window_times[-1]),
                "id_sha256": digest(window_ids),
                "qsvc_metrics_at_frozen_validation_threshold": evaluate(
                    window_y, q_test_scores[:size], q_threshold["threshold"]
                ),
                "classical_metrics_at_frozen_validation_threshold": evaluate(
                    window_y, c_test_scores[:size], c_threshold["threshold"]
                ),
            })
        report = {
            "training_rows": int(total_size),
            "training_fraud": int(y_train.sum()),
            "training_legitimate": int(len(y_train) - y_train.sum()),
            "training_prevalence": float(y_train.mean()),
            "training_start": str(times_train[0]),
            "training_end": str(times_train[-1]),
            "training_ids_sha256": digest(ids_train),
            "nested_with_previous_training_sample": True,
            "unique_off_diagonal_fidelity_values": int(total_size * (total_size - 1) / 2),
            "kernel_matrix_elements": int(total_size**2),
            "kernel_matrix_bytes": int(k_train.nbytes),
            "kernel_diagnostics": kernel_diag,
            "aer_training_statevector_seconds": round(state_seconds, 6),
            "aer_training_kernel_matrix_seconds": round(matrix_seconds, 6),
            "qsvc_fit_seconds_after_statevector_encoding": round(q_fit_s, 6),
            "classical_fit_seconds": round(c_fit_s, 6),
            "validation_rows": int(len(y_val)),
            "validation_fraud": int(y_val.sum()),
            "validation_prevalence": float(y_val.mean()),
            "qsvc_validation_decision_seconds": round(q_val_infer_s, 6),
            "classical_validation_decision_seconds": round(c_val_infer_s, 6),
            "qsvc_threshold_selection": q_threshold,
            "classical_threshold_selection": c_threshold,
            "qsvc_validation_threshold_sweep": threshold_table(y_val, q_val_scores, q_threshold),
            "classical_validation_threshold_sweep": threshold_table(y_val, c_val_scores, c_threshold),
            "test_prediction_rows": int(len(x_test)),
            "test_statevector_encoding_seconds_shared_across_models": round(test_statevector_seconds, 6),
            "qsvc_test_decision_seconds": round(q_test_infer_s, 6),
            "classical_test_decision_seconds": round(c_test_infer_s, 6),
            "test_prediction_total_seconds_for_both_models": round(total_test_prediction_s, 6),
            "process_rss_before_bytes": int(before.rss),
            "process_rss_after_bytes": int(before_after.rss),
            "process_peak_working_set_bytes": int(getattr(before_after, "peak_wset", before_after.rss)),
            "test_windows": window_results,
            "all_test_ids_saved_in": "artifacts/training_size_predictions.npz",
        }
        reports.append(report)
        output_arrays[f"ids_train_{total_size}"] = ids_train
        output_arrays[f"time_train_{total_size}"] = times_train
        output_arrays[f"ids_validation_{total_size}"] = ids_val
        output_arrays[f"qsvc_validation_scores_{total_size}"] = q_val_scores
        output_arrays[f"classical_validation_scores_{total_size}"] = c_val_scores
        output_arrays[f"qsvc_test_scores_{total_size}"] = q_test_scores
        output_arrays[f"classical_test_scores_{total_size}"] = c_test_scores
        print(json.dumps(report, indent=2), flush=True)

    full_rows = int(len(y_test))
    last = reports[-1]
    report = {
        "configuration": cfg["experiment"],
        "features_order": ["log_amount", "amount_deviation", "avg_amount_24h", "txn_count_1h"],
        "preprocessing_fit_partition_only": True,
        "models_share_ids_features_and_preprocessing": True,
        "training_sample_rule": "retain existing 100-per-class base; for each larger size, add evenly spaced examples from remaining chronological class positions; restore transaction order",
        "test_window_selection": "nested earliest contiguous test prefixes; labels are never used by window selection",
        "test_windows": test_windows,
        "test_statevector_encoding_seconds_for_largest_window": round(test_statevector_seconds, 6),
        "full_test_rows": full_rows,
        "full_test_aer_encoding_seconds_linear_estimate": round(test_statevector_seconds / max_test * full_rows, 2),
        "full_test_aer_encoding_minutes_linear_estimate": round(test_statevector_seconds / max_test * full_rows / 60, 2),
        "full_test_qsvc_decision_seconds_linear_estimate_at_1000_train": round(last["qsvc_test_decision_seconds"] / max_test * full_rows, 2),
        "full_test_total_inference_seconds_linear_estimate_at_1000_train": round((test_statevector_seconds / max_test + last["qsvc_test_decision_seconds"] / max_test) * full_rows, 2),
        "full_test_prediction_attempted": False,
        "estimate_caveat": "Linear extrapolation from a 100,000-row contiguous prefix; not measured on all test rows.",
        "training_size_results": reports,
    }
    np.savez_compressed(art / "training_size_predictions.npz", **output_arrays)
    (art / "training_size_sweep.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "training_size_results"}, indent=2))


if __name__ == "__main__":
    main()
