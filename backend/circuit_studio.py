"""Circuit previews and ideal CPU statevector simulation for supported maps.

Only the four-qubit maps implemented by phase4/models/quantum_feature_maps.py
are offered as presets. The simulator does not access quantum hardware.
"""
from __future__ import annotations

import math
from typing import Any
from .statevector import simulate_statevector

PI = math.pi
_MAPS = {
    "ry_rz_ring": {"name": "RY-RZ ring", "family": "rotation encoding", "reps": 1,
                   "entanglement": "CZ ring", "research_source": "Phase 5 finalist 1; Phase 4 feature map builder",
                   "qubits": 4, "depth": 6},
    "reupload_2": {"name": "Two-block data re-uploading", "family": "data re-uploading", "reps": 2,
                   "entanglement": "CX ring after each block", "research_source": "Phase 4/5 feature map builder",
                   "qubits": 4, "depth": 12},
    "zz_full_r1": {"name": "ZZFeatureMap, full, reps 1", "family": "ZZFeatureMap", "reps": 1,
                   "entanglement": "full pairwise ZZ", "research_source": "Phase 4/5 feature map builder",
                   "qubits": 4, "depth": 17},
    "zz_linear_r1": {"name": "ZZFeatureMap, linear, reps 1", "family": "ZZFeatureMap", "reps": 1,
                     "entanglement": "linear chain ZZ", "research_source": "Phase 4/5 feature map builder",
                     "qubits": 4, "depth": 11},
    "zz_full_r2": {"name": "ZZFeatureMap, full, reps 2", "family": "ZZFeatureMap", "reps": 2,
                   "entanglement": "full pairwise ZZ", "research_source": "Phase 4/5 feature map builder",
                   "qubits": 4, "depth": 34},
}


def configurations() -> list[dict[str, Any]]:
    return [{"id": key, **value, "feature_dimension": 4,
             "feature_range": [0.0, PI], "execution": "ideal CPU statevector simulation"}
            for key, value in _MAPS.items()]


def _gate(gate: str, qubits: tuple[int, ...], label: str, layer: str,
          angle: float | None = None) -> dict[str, Any]:
    return {"gate": gate, "qubits": list(qubits), "label": label, "layer": layer, "angle": angle}


def preview(feature_map: Any, features: Any = None) -> dict[str, Any]:
    if not isinstance(feature_map, str) or feature_map not in _MAPS:
        raise ValueError("Unsupported circuit. Choose one of the verified Phase 4 feature maps.")
    if features is None:
        values = [0.0, 0.0, 0.0, 0.0]
    elif not isinstance(features, list) or len(features) != 4:
        raise ValueError("Exactly four feature angles are required for these four-qubit maps.")
    else:
        try:
            values = [float(value) for value in features]
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Feature angles must be finite numbers between 0 and pi.")
        if any(not math.isfinite(value) or not 0 <= value <= PI for value in values):
            raise ValueError("Feature angles must be finite numbers between 0 and pi.")

    gates: list[dict[str, Any]] = []
    if feature_map in ("ry_rz_ring", "reupload_2"):
        blocks = _MAPS[feature_map]["reps"]
        for block in range(blocks):
            suffix = f" block {block + 1}" if blocks > 1 else ""
            for q in range(4):
                gates.append(_gate("RY", (q,), f"{values[q]:.3f}", f"RY encoding{suffix}", values[q]))
            for q in range(4):
                gates.append(_gate("RZ", (q,), f"{2 * values[q]:.3f}", f"RZ encoding{suffix}", 2 * values[q]))
            entangler = "CZ" if feature_map == "ry_rz_ring" else "CX"
            for q in range(4):
                gates.append(_gate(entangler, (q, (q + 1) % 4), "", f"{entangler} ring{suffix}"))
    else:
        reps = _MAPS[feature_map]["reps"]
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] if feature_map == "zz_full_r1" or feature_map == "zz_full_r2" else [(0, 1), (1, 2), (2, 3)]
        for block in range(reps):
            suffix = f" rep {block + 1}"
            for q in range(4):
                gates.append(_gate("H", (q,), "", f"Hadamard{suffix}"))
            gates.append(_gate("BARRIER", (0, 1, 2, 3), "", f"Barrier{suffix}"))
            for q in range(4):
                gates.append(_gate("P", (q,), f"{2 * values[q]:.3f}", f"Single-feature phase{suffix}", 2 * values[q]))
            for a, b in pairs:
                phase = 2 * (values[a] - PI) * (values[b] - PI)
                gates.extend((_gate("CX", (a, b), "", f"ZZ pair q{a} to q{b}{suffix}"),
                              _gate("P", (b,), f"{phase:.3f}", f"ZZ phase q{a} to q{b}{suffix}", phase),
                              _gate("CX", (a, b), "", f"ZZ pair q{a} to q{b}{suffix}")))
            if block < reps - 1:
                gates.append(_gate("BARRIER", (0, 1, 2, 3), "", f"Barrier after rep {block + 1}"))

    counts: dict[str, int] = {}
    for item in gates:
        counts[item["gate"]] = counts.get(item["gate"], 0) + 1
    return {
        "configuration": {"id": feature_map, **_MAPS[feature_map], "qubits": 4,
                          "feature_dimension": 4, "features": values, "feature_range": [0.0, PI],
                          "gate_counts": counts, "depth": _MAPS[feature_map]["depth"],
                          "source": "Audited Phase 4 Qiskit feature map implementation"},
        "gates": gates,
        "execution": simulate_statevector(gates, 4),
        "research_warning": "This independent preview configuration is not a trained model configuration and does not change frozen experiments or model locks.",
    }


def custom_preview(payload: Any, *, minimum_qubits: int = 2) -> dict[str, Any]:
    """Build a bounded, deterministic custom circuit specification.

    This returns a gate list for visualization and, when Qiskit is importable,
    checks an in-memory QuantumCircuit against that list. It never executes it.
    """
    required = {"mode", "qubits", "depth", "rotation_gate", "rotation_qubits",
                "entanglement", "entangler_gate", "angles"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Custom circuit input must contain exactly the supported configuration fields.")
    if payload["mode"] != "custom":
        raise ValueError("Custom circuit mode is required.")

    qubits = payload["qubits"]
    if isinstance(qubits, bool) or not isinstance(qubits, int) or not minimum_qubits <= qubits <= 8:
        raise ValueError(f"Qubit count must be an integer from {minimum_qubits} through 8.")
    layers = payload["depth"]
    if isinstance(layers, bool) or not isinstance(layers, int) or not 1 <= layers <= 6:
        raise ValueError("Circuit depth must be an integer from 1 through 6 logical layers.")

    rotation = payload["rotation_gate"]
    if not isinstance(rotation, str) or rotation not in {"RX", "RY", "RZ"}:
        raise ValueError("Rotation gate must be RX, RY, or RZ.")
    entanglement = payload["entanglement"]
    if not isinstance(entanglement, str) or entanglement not in {"none", "linear", "ring"}:
        raise ValueError("Entanglement must be none, linear, or ring.")
    entangler = payload["entangler_gate"]
    if not isinstance(entangler, str) or entangler not in {"CZ", "CX"}:
        raise ValueError("Entangler gate must be CZ or CX.")

    positions = payload["rotation_qubits"]
    if (not isinstance(positions, list) or not positions or
            any(isinstance(q, bool) or not isinstance(q, int) for q in positions) or
            len(set(positions)) != len(positions) or any(q < 0 or q >= qubits for q in positions)):
        raise ValueError("Rotation positions must be unique qubit indices within the selected circuit.")
    positions = sorted(positions)

    angles = payload["angles"]
    if not isinstance(angles, list) or len(angles) != qubits:
        raise ValueError("Provide exactly one rotation angle for every selected qubit.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in angles):
        raise ValueError("Rotation angles must be numeric values between -2pi and 2pi.")
    try:
        values = [float(value) for value in angles]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Rotation angles must be finite numbers between -2pi and 2pi.")
    if any(isinstance(value, bool) for value in angles) or any(
            not math.isfinite(value) or not -2 * PI <= value <= 2 * PI for value in values):
        raise ValueError("Rotation angles must be finite numbers between -2pi and 2pi.")

    pairs: list[tuple[int, int]] = []
    if entanglement in {"linear", "ring"}:
        pairs = [(q, q + 1) for q in range(qubits - 1)]
        if entanglement == "ring" and qubits > 2:
            pairs.append((qubits - 1, 0))

    gates: list[dict[str, Any]] = []
    wire_depth = [0] * qubits
    for layer in range(layers):
        for q in positions:
            moment = wire_depth[q]
            gates.append({"gate": rotation, "qubits": [q], "angle": values[q],
                          "label": f"{values[q]:.2f} rad", "moment": moment,
                          "layer": f"Layer {layer + 1} rotation"})
            wire_depth[q] += 1
        for a, b in pairs:
            moment = max(wire_depth[a], wire_depth[b])
            gates.append({"gate": entangler, "qubits": [a, b], "angle": None,
                          "label": "", "moment": moment,
                          "layer": f"Layer {layer + 1} entanglement"})
            wire_depth[a] = wire_depth[b] = moment + 1

    if len(gates) > 128:
        raise ValueError("Circuit exceeds the 128-gate preview limit.")
    actual_depth = max(wire_depth)
    counts: dict[str, int] = {}
    for gate in gates:
        counts[gate["gate"]] = counts.get(gate["gate"], 0) + 1

    qiskit_check: dict[str, Any] = {"available": False, "constructed": False,
                                    "note": "Qiskit is not installed; validated gate specification only."}
    try:
        from qiskit import QuantumCircuit
    except Exception as error:
        qiskit_check["note"] = f"Qiskit is unavailable in this runtime ({type(error).__name__}); validated gate specification only."
    else:
        try:
            circuit = QuantumCircuit(qubits)
            for gate in gates:
                name = gate["gate"].lower()
                if name in {"rx", "ry", "rz"}:
                    getattr(circuit, name)(gate["angle"], gate["qubits"][0])
                elif name == "cz":
                    circuit.cz(*gate["qubits"])
                elif name == "cx":
                    circuit.cx(*gate["qubits"])
            actual_counts = {str(name).upper(): int(count) for name, count in circuit.count_ops().items()}
            if circuit.num_qubits != qubits or circuit.size() != len(gates) or actual_counts != counts:
                raise ValueError("Qiskit circuit did not match the validated custom gate specification.")
            actual_depth = circuit.depth()
            qiskit_check = {"available": True, "constructed": True,
                            "num_qubits": circuit.num_qubits, "gate_count": circuit.size(),
                            "depth": actual_depth, "gate_counts": actual_counts,
                            "version": __import__("qiskit").__version__}
        except Exception as error:
            raise ValueError(f"Qiskit custom circuit validation failed: {type(error).__name__}.") from error

    configuration = {
        "id": "custom", "name": "Custom Circuit Playground", "custom": True,
        "qubits": qubits, "feature_dimension": qubits, "features": values,
        "rotation_gate": rotation, "rotation_qubits": positions,
        "logical_layers": layers, "depth": actual_depth,
        "entanglement": entanglement, "entangler_gate": entangler,
        "gate_counts": counts, "gate_count": len(gates), "feature_range": [-2 * PI, 2 * PI],
        "source": "Deterministic custom preview specification",
        "provenance": "Custom experimental configuration, not a frozen research result",
        "qiskit_validation": qiskit_check,
    }
    return {
        "configuration": configuration, "gates": gates,
        "execution": simulate_statevector(gates, qubits),
        "research_warning": configuration["provenance"],
    }


def dataset_preview(payload: Any, allowed_features: set[str]) -> dict[str, Any]:
    """Build the experimental, dataset-angle driven custom circuit preview."""
    if not isinstance(payload, dict) or payload.get("mode") != "dataset":
        raise ValueError("Dataset circuit mode is required.")
    fields = {"mode", "dataset_id", "sample_index", "features", "feature_names", "qubits",
              "depth", "rotation_gate", "rotation_qubits", "entanglement", "entangler_gate"}
    if set(payload) != fields:
        raise ValueError("Dataset circuit request has unsupported or missing fields.")
    names = payload["feature_names"]
    if not isinstance(names, list) or len(names) != payload.get("qubits") or len(set(names)) != len(names):
        raise ValueError("Select one distinct encoded feature for each qubit.")
    if any(not isinstance(name, str) or name not in allowed_features for name in names):
        raise ValueError("A selected feature is not allowed for this dataset session. Reopen the dataset.")
    spec = {"mode": "custom", "qubits": payload["qubits"], "depth": payload["depth"],
            "rotation_gate": payload["rotation_gate"], "rotation_qubits": payload["rotation_qubits"],
            "entanglement": payload["entanglement"], "entangler_gate": payload["entangler_gate"],
            "angles": payload["features"]}
    result = custom_preview(spec, minimum_qubits=1)
    config = result["configuration"]
    config.update({"id": "dataset_experimental", "name": "Dataset-driven experimental circuit",
                   "feature_map": "Dataset rotation encoding", "feature_names": names,
                   "sample_index": payload["sample_index"],
                   "provenance": "Experimental circuit configuration, not a validated research result."})
    result["research_warning"] = config["provenance"]
    result["execution"]["status"] = "Dataset-driven ideal CPU statevector simulation completed. No quantum hardware or fraud model was used."
    for gate in result["gates"]:
        if gate["gate"] in {"RX", "RY", "RZ"}:
            gate["feature_name"] = names[gate["qubits"][0]]
    return result
