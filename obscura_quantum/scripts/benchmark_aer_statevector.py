"""Benchmark exact batched Aer statevector kernel construction by size."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, fidelity_matrix
from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.quantum_kernel import diagnose_kernel


def main():
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    with np.load(ROOT / "artifacts" / "experiment_samples.npz", allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    encoder = AerFeatureStateEncoder(
        build_feature_map(),
        batch_size=config["experiment"]["aer_batch_size"],
        seed=config["experiment"]["seed"],
    )
    process = psutil.Process()
    reports, matrices = [], {}
    for requested in config["sampling"]["aer_statevector_benchmark_sizes"]:
        per_class = requested // 2
        selected = np.sort(np.concatenate([pos[:per_class], neg[:per_class]]))
        before = process.memory_info()
        start = time.perf_counter()
        states = encoder.encode(x[selected])
        matrix = fidelity_matrix(states)
        elapsed = time.perf_counter() - start
        after = process.memory_info()
        report = {
            "requested_examples": requested,
            "actual_examples": len(selected),
            "fraud_examples": int(y[selected].sum()),
            "legitimate_examples": int(len(selected) - y[selected].sum()),
            "unique_statevector_circuits": len(selected),
            "kernel_matrix_elements": int(len(selected) ** 2),
            "unique_off_diagonal_fidelity_values": int(len(selected) * (len(selected) - 1) / 2),
            "statevector_and_kernel_seconds": round(elapsed, 6),
            "matrix_bytes": int(matrix.nbytes),
            "process_rss_before_bytes": int(before.rss),
            "process_rss_after_bytes": int(after.rss),
            "process_peak_working_set_bytes": int(getattr(after, "peak_wset", after.rss)),
            "simulator": "AerSimulator(method=statevector); exact state overlap probabilities",
            "kernel_diagnostics": diagnose_kernel(matrix),
        }
        reports.append(report)
        matrices[str(len(selected))] = matrix
        np.savez_compressed(ROOT / "artifacts" / "aer_kernel_benchmarks.npz", **{f"kernel_{n}": m for n, m in matrices.items()})
        (ROOT / "artifacts" / "aer_kernel_benchmarks.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
