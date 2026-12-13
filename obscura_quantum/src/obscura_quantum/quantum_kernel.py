"""Fidelity kernel factory and numerical diagnostics."""

import numpy as np
from qiskit_aer.primitives import SamplerV2
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute


def build_kernel(feature_map, *, shots: int = 4096, seed: int = 20261212) -> FidelityQuantumKernel:
    sampler = SamplerV2(
        default_shots=shots,
        seed=seed,
        options={"backend_options": {"method": "statevector"}},
    )
    fidelity = ComputeUncompute(sampler=sampler)
    return FidelityQuantumKernel(
        # Aer does not directly compile the high-level ZZFeatureMap custom
        # instruction. Decompose the actual map to Qiskit basis operations;
        # this preserves the feature-map unitary used in the kernel.
        feature_map=feature_map.decompose(reps=5),
        fidelity=fidelity,
        enforce_psd=False,
        evaluate_duplicates="off_diagonal",
    )


def diagnose_kernel(matrix: np.ndarray, *, symmetry_tol: float = 1e-8) -> dict:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Kernel matrix must be square")
    sym_err = float(np.max(np.abs(matrix - matrix.T))) if matrix.size else 0.0
    diag_err = float(np.max(np.abs(np.diag(matrix) - 1.0))) if matrix.size else 0.0
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    return {
        "shape": list(matrix.shape),
        "finite": bool(np.isfinite(matrix).all()),
        "symmetric_within_tolerance": sym_err <= symmetry_tol,
        "symmetry_max_abs_error": sym_err,
        "diagonal_max_abs_error_from_one": diag_err,
        "minimum_eigenvalue": float(eigenvalues.min()) if len(eigenvalues) else None,
        "negative_eigenvalue_count": int(np.sum(eigenvalues < -symmetry_tol)),
        "psd_tolerance": symmetry_tol,
    }
