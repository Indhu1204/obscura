"""Create Phase 2.5 visualizations only from saved experiment outputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
sys.path.insert(0, str(ROOT / "src"))
from obscura_quantum.evaluation import evaluate


def main():
    summary = json.loads((ART / "training_size_sweep.json").read_text(encoding="utf-8"))
    arr = np.load(ART / "training_size_predictions.npz", allow_pickle=False)
    sizes = [int(x["training_rows"]) for x in summary["training_size_results"]]
    colors = {"qsvc": "#4c78a8", "classical": "#f58518"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for size in sizes:
        for model, label in (("qsvc", "QSVC"), ("classical", "RBF SVM")):
            scores = arr[f"{model}_test_scores_{size}"]
            precision, recall, _ = precision_recall_curve(arr["y_test"], scores)
            axes[0].plot(recall, precision, color=colors[model], alpha=0.45 + 0.12 * sizes.index(size),
                         label=f"{label}, n={size}")
            fpr, tpr, _ = roc_curve(arr["y_test"], scores)
            axes[1].plot(fpr, tpr, color=colors[model], alpha=0.45 + 0.12 * sizes.index(size),
                         label=f"{label}, n={size}")
    axes[0].set(title="100,000-row chronological holdout: PR", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="100,000-row chronological holdout: ROC", xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(ART / "phase2_5_pr_roc_100k.png", dpi=180)
    plt.close(fig)

    # Frozen validation thresholds, one confusion matrix for every model/size.
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    for col, (size, report) in enumerate(zip(sizes, summary["training_size_results"])):
        for row, (model, title) in enumerate((("qsvc", "QSVC"), ("classical", "RBF SVM"))):
            metric = report["test_windows"][-1][f"{model}_metrics_at_frozen_validation_threshold"]
            tn, fp = metric["confusion_matrix_tn_fp_fn_tp"][0]
            fn, tp = metric["confusion_matrix_tn_fp_fn_tp"][1]
            mat = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
            # Normalize each true class for readability while labeling raw counts.
            norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
            axes[row, col].imshow(norm, vmin=0, vmax=1, cmap="Blues")
            axes[row, col].set(title=f"{title} n={size}", xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual")
            for (i, j), value in np.ndenumerate(mat):
                axes[row, col].text(j, i, f"{value:,}", ha="center", va="center", color="black")
    fig.suptitle("100,000-row test confusion matrices (cell counts; color row-normalized)")
    fig.savefig(ART / "phase2_5_confusion_matrices_100k.png", dpi=180)
    plt.close(fig)

    # Training size runtime and frozen-threshold performance.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for model, label in (("qsvc", "QSVC"), ("classical", "RBF SVM")):
        fits = [x["qsvc_fit_seconds_after_statevector_encoding"] if model == "qsvc" else x["classical_fit_seconds"] for x in summary["training_size_results"]]
        aps = [x["test_windows"][-1][f"{model}_metrics_at_frozen_validation_threshold"]["average_precision"] for x in summary["training_size_results"]]
        axes[0].plot(sizes, fits, marker="o", label=label)
        axes[1].plot(sizes, aps, marker="o", label=label)
    axes[0].set(title="Fit time (encoding excluded)", xlabel="Training transactions", ylabel="Seconds")
    axes[1].set(title="100k test average precision", xlabel="Training transactions", ylabel="Average precision")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(ART / "phase2_5_training_size.png", dpi=180)
    plt.close(fig)

    # Validation precision-recall curves for the largest sample, with selected threshold marker.
    size = sizes[-1]
    y = arr["y_validation"]
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    report = summary["training_size_results"][-1]
    for model, label in (("qsvc", "QSVC"), ("classical", "RBF SVM")):
        scores = arr[f"{model}_validation_scores_{size}"]
        p, r, thresholds = precision_recall_curve(y, scores)
        ax.plot(r, p, label=label, color=colors[model])
        chosen = report[f"{model}_threshold_selection"]["threshold"]
        ix = np.argmin(np.abs(thresholds - chosen)) if len(thresholds) else 0
        ax.scatter([r[ix]], [p[ix]], color=colors[model], marker="x", s=70)
    ax.set(title="Validation precision-recall, n=1,000 (× marks frozen threshold)", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(ART / "phase2_5_validation_pr.png", dpi=180)
    plt.close(fig)

    # Use saved actual 1,000-row fidelity matrix.
    kernel = np.load(ART / "training_kernel_1000.npy")
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    im = ax.imshow(kernel, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set(title="Measured exact Aer fidelity kernel (1,000 training rows)", xlabel="Training sample index", ylabel="Training sample index")
    fig.colorbar(im, ax=ax, label="Fidelity")
    fig.savefig(ART / "phase2_5_kernel_heatmap_1000.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
