"""Small exact ideal-statevector simulator for the circuit studio's gate set."""
from __future__ import annotations

import math
from typing import Any


def simulate_statevector(gates: list[dict[str, Any]], qubits: int) -> dict[str, Any]:
    """Execute a bounded circuit from |0...0> and return exact basis probabilities."""
    if isinstance(qubits, bool) or not isinstance(qubits, int) or not 1 <= qubits <= 8:
        raise ValueError("CPU simulation supports one through eight qubits.")
    if not isinstance(gates, list) or len(gates) > 128:
        raise ValueError("CPU simulation supports circuits of at most 128 gates.")
    dimension = 1 << qubits
    state = [0j] * dimension
    state[0] = 1 + 0j
    for item in gates:
        name, wires = item["gate"], item["qubits"]
        if name == "BARRIER":
            continue
        if name in {"RX", "RY", "RZ", "P", "H"}:
            mask = 1 << wires[0]
            if name == "H":
                scale = 1 / math.sqrt(2)
                for low in range(dimension):
                    if not low & mask:
                        high = low | mask
                        a, b = state[low], state[high]
                        state[low], state[high] = (a + b) * scale, (a - b) * scale
            elif name == "P":
                phase = complex(math.cos(item["angle"]), math.sin(item["angle"]))
                for index in range(dimension):
                    if index & mask:
                        state[index] *= phase
            else:
                theta = item["angle"]
                c, s = math.cos(theta / 2), math.sin(theta / 2)
                for low in range(dimension):
                    if not low & mask:
                        high = low | mask
                        a, b = state[low], state[high]
                        if name == "RX":
                            state[low], state[high] = c*a - 1j*s*b, -1j*s*a + c*b
                        elif name == "RY":
                            state[low], state[high] = c*a - s*b, s*a + c*b
                        else:
                            state[low] = complex(math.cos(-theta/2), math.sin(-theta/2)) * a
                            state[high] = complex(math.cos(theta/2), math.sin(theta/2)) * b
        elif name == "CX":
            control, target = 1 << wires[0], 1 << wires[1]
            for index in range(dimension):
                if index & control and not index & target:
                    other = index | target
                    state[index], state[other] = state[other], state[index]
        elif name == "CZ":
            first, second = 1 << wires[0], 1 << wires[1]
            for index in range(dimension):
                if index & first and index & second:
                    state[index] = -state[index]
        else:
            raise ValueError(f"CPU simulator does not support the {name} gate.")

    probabilities = [amp.real*amp.real + amp.imag*amp.imag for amp in state]
    norm = sum(probabilities)
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-9:
        raise ValueError("CPU simulation produced a non-normalized statevector.")
    probabilities = [0.0 if p < 1e-15 else p / norm for p in probabilities]
    outcomes = [{"state": format(i, f"0{qubits}b"), "probability": p}
                for i, p in enumerate(probabilities)]
    exp_z = [sum(p * (1.0 if not i & (1 << q) else -1.0)
                 for i, p in enumerate(probabilities)) for q in range(qubits)]
    return {"available": True, "backend": "ideal_cpu_statevector",
            "method": "Exact statevector; full computational-basis probabilities",
            "qubits": qubits, "shots": None, "probabilities": outcomes,
            "expectation_z": exp_z, "normalization": sum(probabilities),
            "status": "Ideal CPU statevector simulation completed. No quantum hardware or fraud model was used."}
