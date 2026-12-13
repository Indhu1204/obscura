"""Validation threshold selection and imbalanced classification metrics."""

import numpy as np
import math
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold(y_validation, scores, minimum_precision: float = 0.85) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_validation, scores)
    eligible = np.flatnonzero(precision[:-1] >= minimum_precision)
    if len(eligible):
        best_recall = np.max(recall[eligible])
        tied = eligible[recall[eligible] == best_recall]
        chosen = tied[np.argmax(precision[tied])]
        return {
            "threshold": float(thresholds[chosen]),
            "rule": f"highest recall with validation precision >= {minimum_precision}",
            "validation_precision": float(precision[chosen]),
            "validation_recall": float(recall[chosen]),
        }
    # A declared fallback is preferable to silently using an arbitrary score.
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    chosen = int(np.argmax(f1))
    return {
        "threshold": float(thresholds[chosen]),
        "rule": "fallback: maximum validation F1; precision floor unattainable",
        "validation_precision": float(precision[chosen]),
        "validation_recall": float(recall[chosen]),
    }


def evaluate(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=np.int8)
    pred = np.asarray(scores) >= threshold
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    positives = tp + fn
    return {
        "rows": int(len(y_true)),
        "fraud_cases": int(positives),
        "fraud_prevalence": float(positives / len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "average_precision": float(average_precision_score(y_true, scores)) if positives else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "confusion_matrix_tn_fp_fn_tp": [[tn, fp], [fn, tp]],
        "fraud_detected": tp,
        "fraud_missed": fn,
        "false_alerts": fp,
        "threshold": float(threshold),
    }


def metrics_match(expected: dict, reproduced: dict, *, atol: float = 1e-12) -> bool:
    """Check a saved metric record against metrics recomputed from saved scores."""
    if expected.keys() != reproduced.keys():
        return False
    for key, value in expected.items():
        other = reproduced[key]
        if isinstance(value, float):
            if not math.isclose(value, other, rel_tol=0.0, abs_tol=atol):
                return False
        elif value != other:
            return False
    return True
