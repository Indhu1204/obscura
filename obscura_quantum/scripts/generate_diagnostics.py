"""Export actual Qiskit feature-map and overlap-circuit diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import yaml
from qiskit_aer import AerSimulator
from qiskit.qpy import dump as qpy_dump

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.aer_statevectors import AerFeatureStateEncoder, fidelity_matrix
from obscura_quantum.circuit_diagnostics import overlap_circuit, save_circuit_diagnostics
from obscura_quantum.feature_map import build_feature_map


def main():
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    with np.load(ROOT / "artifacts" / "experiment_samples.npz", allow_pickle=False) as data:
        x = data["x_train"]
    fmap = build_feature_map(4, config["experiment"]["feature_map_reps"])
    report = save_circuit_diagnostics(fmap, ROOT / "artifacts", config["experiment"]["feature_map_reps"])
    a, b = x[0], x[-1]
    circuit = overlap_circuit(fmap, a, b)
    fig = circuit.draw(output="mpl", fold=-1, idle_wires=False, style="bw")
    fig.savefig(ROOT / "artifacts" / "zz_overlap_example.png", dpi=240, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    with (ROOT / "artifacts" / "zz_overlap_example.qpy").open("wb") as stream:
        qpy_dump(circuit, stream)
    simulator = AerSimulator(method="statevector")
    measured = simulator.run(
        circuit,
        shots=config["experiment"]["shots"],
        seed_simulator=config["experiment"]["seed"],
    ).result().get_counts()
    states = AerFeatureStateEncoder(
        fmap,
        batch_size=config["experiment"]["aer_batch_size"],
        seed=config["experiment"]["seed"],
    ).encode(np.stack([a, b]))
    exact = float(fidelity_matrix(states[:1], states[1:])[0, 0])
    report["overlap_diagnostic"] = {
        "operation": "measure all qubits after U(y)^dagger U(x)",
        "all_zero_probability_is_fidelity": True,
        "exact_aer_statevector_fidelity": exact,
        "sampled_aer_counts": {str(k): int(v) for k, v in measured.items()},
        "sampled_shots": config["experiment"]["shots"],
    }
    (ROOT / "artifacts" / "quantum_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
