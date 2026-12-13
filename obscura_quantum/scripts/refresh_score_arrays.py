"""Reload saved classifiers and reproduce validation/test decision scores."""

from pathlib import Path
import json
import sys

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.evaluation import evaluate


def main():
    with np.load(ROOT / "artifacts" / "experiment_samples.npz", allow_pickle=False) as d:
        x_val, y_val = d["x_validation"], d["y_validation"]
        x_test, y_test = d["x_test"], d["y_test"]
    qsvc = joblib.load(ROOT / "artifacts" / "qsvc_aer.joblib")
    classical = joblib.load(ROOT / "artifacts" / "classical_rbf_svm.joblib")
    scores = {
        "y_validation": y_val,
        "qsvc_validation_scores": qsvc.decision_function(x_val),
        "classical_validation_scores": classical.decision_function(x_val),
        "y_test": y_test,
        "qsvc_test_scores": qsvc.decision_function(x_test),
        "classical_test_scores": classical.decision_function(x_test),
    }
    np.savez_compressed(ROOT / "artifacts" / "model_scores.npz", **scores)
    previous = json.loads((ROOT / "artifacts" / "experiment_results.json").read_text(encoding="utf-8"))
    checks = {}
    for key, model_key, score_key, y in [
        ("qsvc", "QSVC_Aer_fidelity", "qsvc_test_scores", y_test),
        ("classical", "classical_RBF_SVM", "classical_test_scores", y_test),
    ]:
        threshold = previous["models"][model_key]["threshold_selection"]["threshold"]
        reproduced = evaluate(y, scores[score_key], threshold)
        checks[key] = reproduced == previous["models"][model_key]["test_metrics"]
    print(json.dumps({"reloaded_models": True, "test_metrics_match_saved_results": checks}, indent=2))


if __name__ == "__main__":
    main()
