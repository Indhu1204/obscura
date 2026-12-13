"""Batched Aer statevector execution with exact, vectorized fidelities."""

from __future__ import annotations

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_machine_learning.kernels import BaseKernel


class AerFeatureStateEncoder:
    """Execute the actual parameterized feature-map circuit on Aer.

    Aer returns one state vector per input. Pairwise fidelity values are then
    exact inner-product probabilities computed in vectorized NumPy, avoiding
    one separately submitted simulator job per pair.
    """

    def __init__(self, feature_map, *, batch_size: int = 512, optimization_level: int = 1, seed: int = 20261212):
        self.feature_map = feature_map
        self.batch_size = batch_size
        self.backend = AerSimulator(method="statevector")
        self.circuit = transpile(
            feature_map,
            self.backend,
            optimization_level=optimization_level,
            seed_transpiler=seed,
        )
        self.parameters = list(feature_map.parameters)
        if len(self.parameters) != feature_map.num_qubits:
            raise ValueError("Feature map parameters must match the four input features")

    def encode(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.parameters):
            raise ValueError("Input feature shape does not match the feature map")
        if not np.isfinite(x).all():
            raise ValueError("Feature angles must be finite")
        output = np.empty((len(x), 2**self.feature_map.num_qubits), dtype=np.complex128)
        for start in range(0, len(x), self.batch_size):
            batch = x[start : start + self.batch_size]
            circuits = []
            for row in batch:
                bound = self.circuit.assign_parameters(
                    dict(zip(self.parameters, row)), inplace=False
                )
                bound.save_statevector(label="statevector")
                circuits.append(bound)
            result = self.backend.run(circuits, shots=1).result()
            for offset in range(len(circuits)):
                output[start + offset] = np.asarray(
                    result.data(offset)["statevector"], dtype=np.complex128
                )
        return output


def fidelity_matrix(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    left = np.asarray(left, dtype=np.complex128)
    right = left if right is None else np.asarray(right, dtype=np.complex128)
    overlaps = left.conj() @ right.T
    return np.abs(overlaps) ** 2


class AerStatevectorKernel(BaseKernel):
    """Exact Aer fidelity kernel backed by cached feature-map statevectors."""

    def __init__(self, feature_map):
        super().__init__(feature_map=feature_map, enforce_psd=False)
        self._state_by_input: dict[tuple[float, ...], np.ndarray] = {}

    @staticmethod
    def _key(row: np.ndarray) -> tuple[float, ...]:
        return tuple(np.asarray(row, dtype=np.float64).tolist())

    def register(self, features: np.ndarray, states: np.ndarray) -> None:
        features = np.asarray(features, dtype=np.float64)
        states = np.asarray(states, dtype=np.complex128)
        if len(features) != len(states):
            raise ValueError("Each registered feature row needs one Aer statevector")
        for row, state in zip(features, states):
            self._state_by_input[self._key(row)] = state

    def _states(self, x: np.ndarray) -> np.ndarray:
        try:
            return np.stack([self._state_by_input[self._key(row)] for row in x])
        except KeyError as exc:
            raise KeyError("Kernel received an input not registered from Aer simulation") from exc

    def evaluate(self, x_vec: np.ndarray, y_vec: np.ndarray | None = None) -> np.ndarray:
        x_vec, y_vec = self._validate_input(x_vec, y_vec)
        left = self._states(x_vec)
        right = left if y_vec is None else self._states(y_vec)
        return fidelity_matrix(left, right)
