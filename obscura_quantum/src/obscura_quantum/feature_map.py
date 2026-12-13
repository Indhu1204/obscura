"""Qiskit ZZ feature map used by the fidelity kernel."""

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map


def build_feature_map(n_features: int = 4, reps: int = 1) -> QuantumCircuit:
    """Encode one scaled classical feature as each qubit's rotation angle.

    ZZFeatureMap first applies single-qubit phase rotations parameterized by
    each feature, then pairwise ZZ interactions entangle feature pairs. This
    lets the state overlap respond to combinations of the input features.
    """
    if n_features != 4:
        raise ValueError("This initial experiment is configured for four qubits")
    return zz_feature_map(
        feature_dimension=n_features,
        reps=reps,
        entanglement="full",
        insert_barriers=True,
    )
