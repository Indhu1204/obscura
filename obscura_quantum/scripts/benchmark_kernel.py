"""Benchmark exact Aer fidelity-kernel construction before model fitting."""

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

from obscura_quantum.feature_map import build_feature_map
from obscura_quantum.quantum_kernel import build_kernel, diagnose_kernel


def main():
    sample_path = ROOT / "artifacts" / "experiment_samples.npz"
    if not sample_path.exists():
        raise SystemExit("Run scripts/plan_samples.py first")
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    settings = config["sampling"]
    with np.load(sample_path, allow_pickle=False) as sample:
        x = sample["x_train"]
        y = sample["y_train"]
    # The sample contains equal class counts and is ordered chronologically.
    # Construct nested benchmarks with equal numbers from each class.
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    process = psutil.Process()
    records = []
    matrices = {}
    limit_seconds = settings["max_seconds_per_qml_kernel_benchmark"]
    for requested in settings["qml_fidelity_kernel_benchmark_sizes"]:
        per_class = requested // 2
        selected = np.sort(np.concatenate([pos[:per_class], neg[:per_class]]))
        xx = x[selected]
        before = process.memory_info()
        start = time.perf_counter()
        kernel = build_kernel(
            build_feature_map(4, config["experiment"]["feature_map_reps"]),
            shots=config["experiment"]["shots"],
            seed=config["experiment"]["seed"],
        )
        matrix = kernel.evaluate(xx)
        elapsed = time.perf_counter() - start
        after = process.memory_info()
        report = {
            "requested_examples": requested,
            "actual_examples": len(selected),
            "fraud_examples": int(y[selected].sum()),
            "legitimate_examples": int(len(selected) - y[selected].sum()),
            "matrix_elements": int(len(selected) ** 2),
            "unique_off_diagonal_fidelity_evaluations": int(len(selected) * (len(selected) - 1) / 2),
            "kernel_construction_seconds": round(elapsed, 6),
            "matrix_bytes": int(matrix.nbytes),
            "process_rss_before_bytes": int(before.rss),
            "process_rss_after_bytes": int(after.rss),
            "process_peak_working_set_bytes": int(getattr(after, "peak_wset", after.rss)),
            "simulator": "Qiskit Aer SamplerV2, statevector method",
            "shots_per_fidelity": config["experiment"]["shots"],
            "kernel_diagnostics": diagnose_kernel(matrix),
        }
        records.append(report)
        print(json.dumps(report, indent=2), flush=True)
        matrices[str(len(selected))] = matrix
        # Persist after each completed size so a long or interrupted run still
        # leaves the genuine measurements already collected.
        np.savez_compressed(
            ROOT / "artifacts" / "kernel_benchmarks.npz",
            **{f"kernel_{n}": value for n, value in matrices.items()},
        )
        (ROOT / "artifacts" / "kernel_benchmarks.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        if elapsed > limit_seconds:
            print(f"Stopping: {elapsed:.2f}s exceeded configured {limit_seconds}s per-size limit", flush=True)
            break


if __name__ == "__main__":
    main()
