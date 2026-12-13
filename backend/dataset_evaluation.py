"""Metrics for bounded RF V2 dataset inference results."""
from __future__ import annotations

from collections import Counter
from typing import Any


def binary_label(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "fraud", "yes"}:
            return 1
        if normalized in {"0", "false", "legit", "legitimate", "no"}:
            return 0
    return None


def evaluation_response(inference: dict[str, Any], records: list[dict[str, Any]],
                       label_field: str | None, duration_ms: float) -> dict[str, Any]:
    labels = {row["row_index"]: binary_label(row.get("label")) for row in records}
    results = []
    y_true: list[int] = []
    y_score: list[float] = []
    y_pred: list[int] = []
    for prediction in inference["predictions"]:
        label = labels[prediction["row_index"]]
        predicted = 1 if prediction["prediction"] == "FRAUD" else 0
        row = {**prediction, "label": label, "label_status":
               "valid" if label is not None else ("missing" if not label_field else "invalid_or_missing")}
        results.append(row)
        if label is not None:
            y_true.append(label)
            y_score.append(prediction["fraud_probability"])
            y_pred.append(predicted)

    rejected = inference["rejected"]
    tp = sum(t == 1 and p == 1 for t, p in zip(y_true, y_pred))
    tn = sum(t == 0 and p == 0 for t, p in zip(y_true, y_pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(y_true, y_pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(y_true, y_pred))
    metric_count = len(y_true)
    metrics = None
    note = ("Ground-truth fraud labels are absent; evaluation metrics were not calculated."
            if not label_field else
            "No rows were scored; evaluation metrics could not be calculated."
            if not results else
            "No valid ground-truth labels were available for scored rows.")
    if metric_count:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        positives = sum(y_true)
        negatives = metric_count - positives
        ordered = sorted(zip(y_score, y_true), key=lambda pair: pair[0], reverse=True)
        average_precision = 0.0
        seen_positive = seen = 0
        previous_score = object()
        block_positive = block_size = 0
        for score, label in ordered:
            if score != previous_score and block_size:
                seen += block_size
                seen_positive += block_positive
                average_precision += (seen_positive / seen) * (block_positive / positives) if positives else 0.0
                block_positive = block_size = 0
            previous_score = score
            block_size += 1
            block_positive += label
        if block_size:
            seen += block_size
            seen_positive += block_positive
            average_precision += (seen_positive / seen) * (block_positive / positives) if positives else 0.0
        roc_auc = None
        if positives and negatives:
            rank_sum = 0.0
            ordered_asc = sorted(y_score)
            start = 0
            while start < len(ordered_asc):
                end = start + 1
                while end < len(ordered_asc) and ordered_asc[end] == ordered_asc[start]:
                    end += 1
                average_rank = ((start + 1) + end) / 2
                rank_sum += average_rank * sum(1 for score, label in zip(y_score, y_true)
                                               if label == 1 and score == ordered_asc[start])
                start = end
            roc_auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        metrics = {
            "accuracy": (tp + tn) / metric_count,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "average_precision": average_precision,
            "roc_auc": roc_auc,
            "metric_rows": metric_count,
            "confusion_matrix": {"true_positive": tp, "true_negative": tn,
                                 "false_positive": fp, "false_negative": fn},
        }
        note = "Metrics use scored rows with valid binary ground-truth labels and the saved RF V2 threshold; no threshold tuning was performed."
    distribution = Counter(row["prediction"] for row in results)
    inference_ms = inference["inference_duration_ms"]
    return {
        "source": "rf_v2_model", "status": "evaluated", "model": inference["model"],
        "threshold": inference["threshold"], "label_field": label_field,
        "total_records": len(records), "valid_records": len(results),
        "rejected_records": len(rejected), "predicted_fraud": distribution["FRAUD"],
        "predicted_legitimate": distribution["LEGIT"],
        "unlabeled_scored_records": len(results) - metric_count,
        "average_inference_ms": inference_ms / len(results) if results else 0.0,
        "inference_duration_ms": inference_ms, "wall_duration_ms": round(duration_ms, 3),
        "metrics": metrics, "evaluation_note": note,
        "predictions": results, "rejected": rejected,
    }
