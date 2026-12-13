"""Small exact statevector fidelity kernel for user supplied numeric experiments."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import SVC

MAX_SAMPLES = 1200
MAX_FEATURES = 6


def statevector(angles: list[float], feature_map: str) -> np.ndarray:
    """Build a normalized ideal statevector for the selected feature map."""
    if not 1 <= len(angles) <= MAX_FEATURES:
        raise ValueError("Select between one and six encoded features.")
    theta = np.asarray(angles, dtype=np.float64)
    if not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta > math.pi):
        raise ValueError("Encoded angles must be finite and between zero and pi.")
    qubits = len(theta)
    dim = 1 << qubits
    basis = np.arange(dim, dtype=np.uint32)
    bits = np.stack([((basis >> q) & 1).astype(np.float64) for q in range(qubits)], axis=1)
    z = 1.0 - 2.0 * bits
    if feature_map == "zz":
        # H layer followed by single-Z and nearest-neighbor ZZ phase terms.
        phase = z @ theta
        for q in range(qubits - 1):
            phase += ((math.pi - theta[q]) * (math.pi - theta[q + 1])) * z[:, q] * z[:, q + 1]
        psi = np.exp(1j * phase) / math.sqrt(dim)
    elif feature_map in {"ang", "angcz"}:
        psi = np.ones(dim, dtype=np.complex128)
        for q, angle in enumerate(theta):
            psi *= np.where(bits[:, q] == 0, math.cos(angle / 2), math.sin(angle / 2))
        if feature_map == "angcz":
            # Linear CZ layer; each CZ contributes a minus sign to |11>.
            parity = np.zeros(dim, dtype=np.int8)
            for q in range(qubits - 1):
                parity ^= ((bits[:, q] * bits[:, q + 1]).astype(np.int8))
            psi *= np.where(parity == 0, 1.0, -1.0)
    else:
        raise ValueError("Unknown feature map. Choose zz, ang, or angcz.")
    norm = np.linalg.norm(psi)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Feature map produced an invalid statevector.")
    return psi / norm


def _kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.square(np.abs(left.conj() @ right.T), dtype=np.float64)


def _select_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, float | int] | None]:
    """Choose a decision-margin threshold on validation rows only, maximizing F1.

    Ties prefer precision and then fewer false positives. A default zero threshold is
    used when validation cannot support a binary threshold comparison.
    """
    if len(scores) == 0 or len(np.unique(labels)) != 2:
        return 0.0, None
    candidates = np.unique(np.concatenate((scores, [np.nextafter(float(np.max(scores)), math.inf)])))
    best: tuple[tuple[float, float, float, int, float], float, dict[str, float | int]] | None = None
    for threshold in candidates:
        predicted = (scores >= threshold).astype(np.int8)
        tp = int(np.sum((labels == 1) & (predicted == 1)))
        tn = int(np.sum((labels == 0) & (predicted == 0)))
        fp = int(np.sum((labels == 0) & (predicted == 1)))
        fn = int(np.sum((labels == 1) & (predicted == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics: dict[str, float | int] = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }
        key = (f1, precision, recall, -fp, float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    assert best is not None
    return best[1], best[2]


def fit_quantum_kernel(payload: dict[str, Any]) -> dict[str, Any]:
    """Fit, tune a margin threshold on a training-prefix validation tail, and score holdout rows."""
    expected = {"train_angles", "train_labels", "test_angles", "test_labels", "feature_map", "class_weight"}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("Request must contain train/test angles and labels, feature map, and class weight only.")
    feature_map, class_weight = payload["feature_map"], payload["class_weight"]
    if not isinstance(feature_map, str) or feature_map not in {"zz", "ang", "angcz"}:
        raise ValueError("Unknown feature map. Choose zz, ang, or angcz.")
    if not isinstance(class_weight, str) or class_weight not in {"balanced", "none", "undersample"}:
        raise ValueError("class_weight must be balanced, none, or undersample.")
    train_x, test_x = payload["train_angles"], payload["test_angles"]
    train_y, test_y = payload["train_labels"], payload["test_labels"]
    if not isinstance(train_x, list) or not isinstance(test_x, list) or not 2 <= len(train_x) <= MAX_SAMPLES or not 1 <= len(test_x) <= MAX_SAMPLES or len(train_x) + len(test_x) > MAX_SAMPLES:
        raise ValueError(f"Provide between 3 and {MAX_SAMPLES} total training and test samples.")
    if not isinstance(train_y, list) or not isinstance(test_y, list) or len(train_y) != len(train_x) or len(test_y) != len(test_x):
        raise ValueError("Every encoded sample must have one binary label.")
    labels = train_y + test_y
    if any(type(v) is not int or v not in (0, 1) for v in labels):
        raise ValueError("Labels must be encoded as binary 0 or 1 values.")
    dimensions = len(train_x[0]) if isinstance(train_x[0], list) else 0
    if not 1 <= dimensions <= MAX_FEATURES:
        raise ValueError("Select between one and six encoded features.")
    if any(not isinstance(row, list) or len(row) != dimensions for row in train_x + test_x):
        raise ValueError("All train and test angle vectors must have the same feature count.")
    if len(set(train_y)) != 2:
        raise ValueError("The ordered training prefix must contain both fraud and legitimate labels.")
    input_train_rows = len(train_x)
    validation_rows = max(1, int(math.ceil(input_train_rows * 0.2)))
    fit_rows = input_train_rows - validation_rows
    if fit_rows < 2:
        fit_rows = input_train_rows
        validation_rows = 0
    fit_x = train_x[:fit_rows]
    fit_y = train_y[:fit_rows]
    validation_x = train_x[fit_rows:]
    validation_y = train_y[fit_rows:]
    use_validation = (
        validation_rows > 0
        and len(set(fit_y)) == 2
        and len(set(validation_y)) == 2
    )
    if not use_validation:
        # Preserve all available training rows when a chronological inner split
        # cannot represent both classes on each side. Do not inspect holdout scores.
        fit_x, fit_y = train_x, train_y
        validation_x, validation_y = [], []
        validation_rows = 0
    if class_weight == "undersample":
        labels_array = np.asarray(fit_y, dtype=np.int8)
        groups = [np.flatnonzero(labels_array == label) for label in (0, 1)]
        minority_size = min(map(len, groups))
        keep = []
        for indices in groups:
            if len(indices) == minority_size:
                keep.extend(indices.tolist())
            else:
                positions = np.floor((np.arange(minority_size) + 0.5) * len(indices) / minority_size).astype(int)
                keep.extend(indices[positions].tolist())
        keep.sort()
        fit_x = [fit_x[i] for i in keep]
        fit_y = [fit_y[i] for i in keep]

    fit_states = np.stack([statevector(row, feature_map) for row in fit_x])
    test_states = np.stack([statevector(row, feature_map) for row in test_x])
    fit_kernel = _kernel(fit_states, fit_states)
    validation_kernel = _kernel(
        np.stack([statevector(row, feature_map) for row in validation_x]), fit_states
    ) if validation_x else None
    test_kernel = _kernel(test_states, fit_states)
    model = SVC(kernel="precomputed", class_weight="balanced" if class_weight == "balanced" else None)
    model.fit(fit_kernel, np.asarray(fit_y, dtype=np.int8))
    if use_validation and validation_kernel is not None:
        validation_scores = np.asarray(model.decision_function(validation_kernel), dtype=np.float64)
        decision_threshold, validation_metrics = _select_threshold(
            validation_scores, np.asarray(validation_y, dtype=np.int8)
        )
        threshold_source = "chronological validation tail of the training prefix; F1 maximized"
    else:
        decision_threshold, validation_metrics = 0.0, None
        threshold_source = "default SVC margin 0; training prefix was too small or its ordered validation tail lacked both classes"
    scores = np.asarray(model.decision_function(test_kernel), dtype=np.float64)
    predicted = (scores >= decision_threshold).astype(np.int8)
    labels_test = np.asarray(test_y, dtype=np.int8)
    tp = int(np.sum((labels_test == 1) & (predicted == 1)))
    tn = int(np.sum((labels_test == 0) & (predicted == 0)))
    fp = int(np.sum((labels_test == 0) & (predicted == 1)))
    fn = int(np.sum((labels_test == 1) & (predicted == 0)))
    metrics = {
        "accuracy": float(accuracy_score(labels_test, predicted)),
        "precision": float(precision_score(labels_test, predicted, zero_division=0)),
        "recall": float(recall_score(labels_test, predicted, zero_division=0)),
        "f1": float(f1_score(labels_test, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(labels_test, scores)) if np.any(labels_test == 1) else None,
        "roc_auc": float(roc_auc_score(labels_test, scores)) if len(np.unique(labels_test)) == 2 else None,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
    predictions = [
        {
            "holdout_index": index,
            "actual": int(actual),
            "predicted": int(prediction),
            "score": float(score),
            "threshold": float(decision_threshold),
            "correct": bool(actual == prediction),
        }
        for index, (actual, prediction, score) in enumerate(zip(labels_test, predicted, scores))
    ]
    return {
        "provenance": "Ideal noiseless CPU statevector fidelity-kernel simulation; no QPU execution.",
        "classifier": "scikit-learn SVC with precomputed fidelity kernel",
        "feature_map": feature_map,
        "qubits": dimensions,
        "train_rows": input_train_rows,
        "fit_rows": len(fit_x),
        "validation_rows": len(validation_x),
        "test_rows": len(test_x),
        "support_vectors": int(model.n_support_.sum()),
        "kernel_matrix_shape": [len(test_x), len(train_x)],
        "training_policy": class_weight,
        "positive_label": 1,
        "positive_label_name": "Fraud",
        "score_type": "SVC decision margin; not a probability",
        "decision_threshold": float(decision_threshold),
        "threshold_source": threshold_source,
        "validation_metrics": validation_metrics,
        "metrics": metrics,
        "predictions": predictions,
    }
