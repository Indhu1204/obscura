"""Plots generated directly from saved experiment arrays and timings."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve


def save_kernel_heatmap(matrix: np.ndarray, path: str | Path) -> None:
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    image = ax.imshow(matrix, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax.set(title="Aer statevector fidelity kernel (training sample)", xlabel="Transaction index", ylabel="Transaction index")
    fig.colorbar(image, ax=ax, label="Fidelity |⟨φ(x)|φ(y)⟩|²")
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_kernel_eigenvalues(matrix: np.ndarray, path: str | Path) -> None:
    values = np.linalg.eigvalsh((matrix + matrix.T) / 2)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(np.arange(1, len(values) + 1), values, marker=".", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Training kernel eigenvalues", xlabel="Eigenvalue index", ylabel="Eigenvalue")
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_runtime_plot(rows: list[dict], path: str | Path) -> None:
    n = [r["actual_examples"] for r in rows]
    sec = [r["statevector_and_kernel_seconds"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(n, sec, marker="o")
    ax.set(title="Aer statevector kernel construction", xlabel="Training examples", ylabel="Seconds")
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_test_pr_curve(y_true, qsvc_scores, classical_scores, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for name, scores in [
        ("QSVC, Aer statevector", qsvc_scores),
        ("Classical RBF SVM", classical_scores),
    ]:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax.plot(recall, precision, label=name)
    ax.axhline(float(np.mean(y_true)), color="gray", linestyle="--", label="Test prevalence")
    ax.set(title="Precision–recall on the held-out contiguous test window", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
