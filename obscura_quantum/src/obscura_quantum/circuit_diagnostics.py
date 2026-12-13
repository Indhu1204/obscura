"""Measurements and circuit exports from the feature map used by Aer."""

from __future__ import annotations

import os
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.qpy import dump as qpy_dump

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")


def _stats(circuit: QuantumCircuit) -> dict:
    counts = {str(name): int(value) for name, value in circuit.count_ops().items()}
    return {
        "qubit_count": int(circuit.num_qubits),
        "circuit_depth": int(circuit.depth()),
        "total_gate_count_excluding_barriers": int(sum(v for k, v in counts.items() if k != "barrier")),
        "gate_counts_by_type": counts,
    }


def save_circuit_diagnostics(feature_map: QuantumCircuit, folder: str | Path, reps: int = 1) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Retain the source feature-map object exactly as supplied to the encoder.
    with (folder / "zz_feature_map.qpy").open("wb") as f:
        qpy_dump(feature_map, f)
    decomposed = feature_map.decompose(reps=5)
    backend = AerSimulator(method="statevector")
    transpiled = transpile(
        feature_map, backend, optimization_level=1, seed_transpiler=20261212
    )
    with (folder / "zz_feature_map_transpiled.qpy").open("wb") as f:
        qpy_dump(transpiled, f)
    for circuit, name in [
        (feature_map, "zz_feature_map_source.png"),
        (decomposed, "zz_feature_map_decomposed.png"),
        (transpiled, "zz_feature_map_transpiled.png"),
    ]:
        figure = circuit.draw(output="mpl", fold=-1, idle_wires=False, style="bw")
        figure.savefig(folder / name, dpi=240, bbox_inches="tight", facecolor="white")
        import matplotlib.pyplot as plt

        plt.close(figure)
    return {
        "source_high_level_instruction": _stats(feature_map),
        "source_feature_map_before_transpilation_decomposed": _stats(decomposed),
        "transpiled_feature_map": _stats(transpiled),
        "feature_map_reps": int(reps),
        "entanglement": "full pairwise ZZ interactions",
        "simulator": "AerSimulator(method=statevector)",
        "source_object": "zz_feature_map.qpy; diagrams show this circuit decomposed to executable operations",
    }


def overlap_circuit(feature_map: QuantumCircuit, x, y) -> QuantumCircuit:
    """Build U(y)^dagger U(x); its all-zero probability is the fidelity."""
    executable_map = feature_map.decompose(reps=5)
    parameters = list(feature_map.parameters)
    left = executable_map.assign_parameters(dict(zip(parameters, x)), inplace=False)
    right = executable_map.assign_parameters(dict(zip(parameters, y)), inplace=False)
    circuit = QuantumCircuit(feature_map.num_qubits)
    circuit.compose(left, inplace=True)
    circuit.compose(right.inverse(), inplace=True)
    circuit.measure_all()
    return circuit
