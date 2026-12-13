"""QSVC wrapper; decision scores are margins, not calibrated probabilities."""

from qiskit_machine_learning.algorithms import QSVC


def build_qsvc(kernel):
    return QSVC(quantum_kernel=kernel, class_weight="balanced", C=1.0)
