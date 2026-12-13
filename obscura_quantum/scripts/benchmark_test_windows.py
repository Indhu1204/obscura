"""Benchmark frozen-model inference on nested chronological test prefixes."""

from __future__ import annotations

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

from obscura_quantum.aer_statevectors import AerFeatureStateEncoder
from obscura_quantum.evaluation import evaluate
from obscura_quantum.feature_map import build_feature_map


def score_in_batches(model, x, batch_size=2000):
    outputs = []
    elapsed = 0.0
    for start in range(0, len(x), batch_size):
        begin = time.perf_counter()
        outputs.append(model.decision_function(x[start : start + batch_size]))
        elapsed += time.perf_counter() - begin
    return np.concatenate(outputs), elapsed


def main():
    art = ROOT / "artifacts"
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    sizes = [1000, 5000, 10000, 25000]
    threshold = json.loads((art / "experiment_results.json").read_text(encoding="utf-8"))["models"]["QSVC_Aer_fidelity"]["threshold_selection"]["threshold"]
    with np.load(art / "chronological_features.npz", allow_pickle=False) as full:
        raw_x = full["x_test"][: max(sizes)]
        y = full["y_test"][: max(sizes)]
        ids = full["ids_test"][: max(sizes)].astype(str)
        times = full["time_test"][: max(sizes)].astype(str)
    preprocessor = joblib.load(art / "feature_preprocessor.joblib")
    x = preprocessor.transform(raw_x)
    qsvc = joblib.load(art / "qsvc_aer.joblib")
    classical = joblib.load(art / "classical_rbf_svm.joblib")
    classical_threshold = json.loads((art / "experiment_results.json").read_text(encoding="utf-8"))["models"]["classical_RBF_SVM"]["threshold_selection"]["threshold"]
    kernel = qsvc._quantum_kernel
    encoder = AerFeatureStateEncoder(
        build_feature_map(),
        batch_size=config["experiment"]["aer_batch_size"],
        seed=config["experiment"]["seed"],
    )
    process = psutil.Process()
    states_parts = []
    rows = []
    outputs = {"y_test": y, "ids_test_25000": ids, "time_test_25000": times}
    previous = 0
    cumulative_encode = 0.0
    for size in sizes:
        before = process.memory_info()
        start = time.perf_counter()
        states_part = encoder.encode(x[previous:size])
        encode_s = time.perf_counter() - start
        cumulative_encode += encode_s
        states_parts.append(states_part)
        state_prefix = np.concatenate(states_parts, axis=0)
        kernel.register(x[:size], state_prefix)
        q_scores, q_infer_s = score_in_batches(qsvc, x[:size])
        c_scores, c_infer_s = score_in_batches(classical, x[:size])
        after = process.memory_info()
        rows.append({
            "rows": size,
            "fraud": int(y[:size].sum()),
            "fraud_prevalence": float(y[:size].mean()),
            "start": str(times[0]),
            "end": str(times[size - 1]),
            "id_sha256": __import__("hashlib").sha256("\n".join(ids[:size]).encode()).hexdigest(),
            "new_statevector_circuits": size - previous,
            "aer_encoding_seconds_this_extension": round(encode_s, 6),
            "aer_encoding_seconds_cumulative": round(cumulative_encode, 6),
            "qsvc_decision_seconds_for_window": round(q_infer_s, 6),
            "classical_decision_seconds_for_window": round(c_infer_s, 6),
            "process_rss_before_bytes": int(before.rss),
            "process_rss_after_bytes": int(after.rss),
            "process_peak_working_set_bytes": int(getattr(after, "peak_wset", after.rss)),
            "qsvc_metrics_at_frozen_validation_threshold": evaluate(y[:size], q_scores, threshold),
            "classical_metrics_at_frozen_threshold": evaluate(y[:size], c_scores, classical_threshold),
        })
        outputs[f"qsvc_scores_{size}"] = q_scores
        outputs[f"classical_scores_{size}"] = c_scores
        previous = size
        print(json.dumps(rows[-1], indent=2), flush=True)

    np.savez_compressed(art / "inference_benchmark.npz", **outputs)
    full_test_rows = 555719
    measured_rate = cumulative_encode / sizes[-1]
    report = {
        "model": "saved 200-example QSVC; validation-selected threshold frozen",
        "windows": rows,
        "full_test_rows": full_test_rows,
        "full_test_aer_encoding_seconds_linear_estimate": round(measured_rate * full_test_rows, 2),
        "full_test_aer_encoding_minutes_linear_estimate": round(measured_rate * full_test_rows / 60, 2),
        "full_test_qsvc_kernel_decision_seconds_linear_estimate": round(rows[-1]["qsvc_decision_seconds_for_window"] / sizes[-1] * full_test_rows, 2),
        "full_test_qsvc_total_seconds_linear_estimate": round((measured_rate + rows[-1]["qsvc_decision_seconds_for_window"] / sizes[-1]) * full_test_rows, 2),
        "estimate_basis": f"measured {cumulative_encode:.3f}s for the first {sizes[-1]} test statevectors; linear projection only, not a full-test run",
        "full_test_prediction_attempted": False,
    }
    (ROOT / "artifacts" / "test_window_benchmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "windows"}, indent=2))


if __name__ == "__main__":
    main()
