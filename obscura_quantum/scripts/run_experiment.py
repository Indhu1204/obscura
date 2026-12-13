"""Fit QSVC and RBF SVM on identical rows and evaluate validation/test once."""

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
from obscura_quantum.chronological_features import FEATURES
from obscura_quantum.circuit_diagnostics import save_circuit_diagnostics
from obscura_quantum.classical_svm import build_classical_svm
from obscura_quantum.evaluation import evaluate, select_threshold
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.qsvc_model import build_qsvc
from obscura_quantum.quantum_kernel import diagnose_kernel
from obscura_quantum.visualizations import (
    save_kernel_eigenvalues,
    save_kernel_heatmap,
    save_runtime_plot,
    save_test_pr_curve,
)


def _hash(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def main():
    artifact = ROOT / "artifacts"
    with np.load(artifact / "experiment_samples.npz", allow_pickle=False) as d:
        x_train, y_train = d["x_train"], d["y_train"].astype(np.int8)
        x_val, y_val = d["x_validation"], d["y_validation"].astype(np.int8)
        x_test, y_test = d["x_test"], d["y_test"].astype(np.int8)
        ids_train, ids_val, ids_test = d["ids_train"], d["ids_validation"], d["ids_test"]
        times_train, times_val, times_test = d["time_train"], d["time_validation"], d["time_test"]
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    fmap = build_feature_map(4, config["experiment"]["feature_map_reps"])
    diag = save_circuit_diagnostics(fmap, artifact, config["experiment"]["feature_map_reps"])
    encoder = AerFeatureStateEncoder(
        fmap,
        batch_size=config["experiment"]["aer_batch_size"],
        optimization_level=1,
        seed=config["experiment"]["seed"],
    )

    process = psutil.Process()
    peak_before = process.memory_info()
    state_start = time.perf_counter()
    states_train = encoder.encode(x_train)
    states_val = encoder.encode(x_val)
    states_test = encoder.encode(x_test)
    state_seconds = time.perf_counter() - state_start
    peak_after = process.memory_info()
    k_train_start = time.perf_counter()
    k_train = fidelity_matrix(states_train)
    k_train_seconds = time.perf_counter() - k_train_start
    kernel_diag = diagnose_kernel(k_train)
    if not kernel_diag["finite"] or not kernel_diag["symmetric_within_tolerance"]:
        raise RuntimeError(f"Invalid training fidelity matrix: {kernel_diag}")
    if kernel_diag["minimum_eigenvalue"] < -1e-8:
        raise RuntimeError(f"Training fidelity kernel is materially non-PSD: {kernel_diag}")
    np.save(artifact / "training_kernel.npy", k_train)
    np.savez_compressed(
        artifact / "aer_feature_states.npz",
        train=states_train, validation=states_val, test=states_test,
    )
    save_kernel_heatmap(k_train, artifact / "training_kernel_heatmap.png")
    save_kernel_eigenvalues(k_train, artifact / "training_kernel_eigenvalues.png")

    quantum_kernel = AerStatevectorKernel(fmap)
    quantum_kernel.register(x_train, states_train)
    quantum_kernel.register(x_val, states_val)
    quantum_kernel.register(x_test, states_test)
    qsvc = build_qsvc(quantum_kernel)
    start = time.perf_counter()
    qsvc.fit(x_train, y_train)
    qsvc_fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    q_val_scores = qsvc.decision_function(x_val)
    q_val_seconds = time.perf_counter() - start
    start = time.perf_counter()
    q_test_scores = qsvc.decision_function(x_test)
    q_test_seconds = time.perf_counter() - start
    q_threshold = select_threshold(
        y_val, q_val_scores, config["experiment"]["minimum_validation_precision"]
    )

    classical = build_classical_svm()
    start = time.perf_counter()
    classical.fit(x_train, y_train)
    classical_fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    c_val_scores = classical.decision_function(x_val)
    c_val_seconds = time.perf_counter() - start
    start = time.perf_counter()
    c_test_scores = classical.decision_function(x_test)
    c_test_seconds = time.perf_counter() - start
    c_threshold = select_threshold(
        y_val, c_val_scores, config["experiment"]["minimum_validation_precision"]
    )
    np.savez_compressed(
        artifact / "model_scores.npz",
        y_validation=y_val,
        qsvc_validation_scores=q_val_scores,
        classical_validation_scores=c_val_scores,
        y_test=y_test,
        qsvc_test_scores=q_test_scores,
        classical_test_scores=c_test_scores,
    )
    save_test_pr_curve(
        y_test, q_test_scores, c_test_scores, artifact / "test_precision_recall.png"
    )

    results = {
        "status": "executed experiment; simulator only; no quantum hardware",
        "configuration": config["experiment"],
        "features_order": list(FEATURES),
        "preprocessing": "training-only imputer, 1st/99th percentile clipping, and [0, pi] mapping",
        "sampling_manifest": json.loads((artifact / "sampling_manifest.json").read_text(encoding="utf-8")),
        "sample_id_hashes": {"train": _hash(ids_train), "validation": _hash(ids_val), "test": _hash(ids_test)},
        "classical_and_quantum_rows_identical": True,
        "training_kernel": kernel_diag,
        "kernel_construction": {
            "statevector_encoding_seconds": state_seconds,
            "training_matrix_seconds": k_train_seconds,
            "unique_training_fidelity_values": int(len(x_train) * (len(x_train) - 1) / 2),
            "full_matrix_elements": int(k_train.size),
            "matrix_bytes": int(k_train.nbytes),
            "process_rss_before_bytes": int(peak_before.rss),
            "process_rss_after_bytes": int(peak_after.rss),
            "process_peak_working_set_bytes": int(getattr(peak_after, "peak_wset", peak_after.rss)),
            "calculation": "exact |<phi(x)|phi(y)>|^2 from Aer statevectors; vectorized overlaps",
            "qml_reference": "FidelityQuantumKernel benchmark separately uses 4096-shot Aer SamplerV2",
        },
        "circuit": diag,
        "models": {
            "QSVC_Aer_fidelity": {
                "threshold_selection": q_threshold,
                "fit_seconds_including_kernel_calls": qsvc_fit_seconds,
                "validation_decision_seconds": q_val_seconds,
                "test_decision_seconds": q_test_seconds,
                "validation_metrics": evaluate(y_val, q_val_scores, q_threshold["threshold"]),
                "test_metrics": evaluate(y_test, q_test_scores, q_threshold["threshold"]),
                "score_semantics": "SVM decision margin, not calibrated probability",
            },
            "classical_RBF_SVM": {
                "threshold_selection": c_threshold,
                "fit_seconds": classical_fit_seconds,
                "validation_decision_seconds": c_val_seconds,
                "test_decision_seconds": c_test_seconds,
                "validation_metrics": evaluate(y_val, c_val_scores, c_threshold["threshold"]),
                "test_metrics": evaluate(y_test, c_test_scores, c_threshold["threshold"]),
                "score_semantics": "SVM decision margin, not calibrated probability",
            },
        },
        "rf_v2_comparison": {
            "source": "previously supplied 03_MODEL comparison CSV and README",
            "threshold": 0.44617088202171223,
            "accuracy": 0.9988879271718261,
            "f1": 0.8633348076072535,
            "roc_auc": 0.9950358624456395,
            "test_pr_auc": 0.9457181207053929,
            "test_precision": 0.8212031973075306,
            "test_recall": 0.91002331002331,
            "test_fpr": 0.0007677383692153172,
            "confusion_matrix_tn_fp_fn_tp": [[553149, 425], [193, 1952]],
            "fraud_cases": 2145,
            "test_population": "all 555,719 supplied test transactions",
            "feature_set": "27 numerical + 2 categorical source features, transformed to 43 columns",
            "same_population_as_qsvc": False,
            "independently_reproduced": False,
            "reason": "RF V2 used its 43 transformed features and all test rows; original validation split and evaluation state replay are unavailable",
        },
        "interpretation": "Small-window prototype comparison only. No quantum advantage claim.",
    }
    (artifact / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump(qsvc, artifact / "qsvc_aer.joblib")
    joblib.dump(classical, artifact / "classical_rbf_svm.joblib")

    benchmark = json.loads((artifact / "aer_kernel_benchmarks.json").read_text(encoding="utf-8"))
    save_runtime_plot(benchmark, artifact / "aer_kernel_runtime.png")
    print(json.dumps({
        "qsvc_test_metrics": results["models"]["QSVC_Aer_fidelity"]["test_metrics"],
        "classical_test_metrics": results["models"]["classical_RBF_SVM"]["test_metrics"],
        "kernel_diagnostics": kernel_diag,
        "timings": results["kernel_construction"],
    }, indent=2))


if __name__ == "__main__":
    main()
