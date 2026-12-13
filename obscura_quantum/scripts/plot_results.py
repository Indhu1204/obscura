"""Re-create result plots from saved measured score arrays."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.visualizations import save_test_pr_curve


def main():
    path = ROOT / "artifacts" / "model_scores.npz"
    with np.load(path, allow_pickle=False) as scores:
        save_test_pr_curve(
            scores["y_test"],
            scores["qsvc_test_scores"],
            scores["classical_test_scores"],
            ROOT / "artifacts" / "test_precision_recall.png",
        )


if __name__ == "__main__":
    main()
