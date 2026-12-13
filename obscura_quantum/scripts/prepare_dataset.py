"""Chronologically replay the Sparkov files and persist selected features."""

from __future__ import annotations

from collections import Counter
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.chronological_features import FEATURES, HistoricalFeatureBuilder
from obscura_quantum.data_loader import chronological_train_validation, load_transactions


def counts(labels: np.ndarray) -> dict:
    c = Counter(map(int, labels))
    total = len(labels)
    return {
        "rows": total,
        "legitimate": c.get(0, 0),
        "fraud": c.get(1, 0),
        "fraud_prevalence": c.get(1, 0) / total if total else None,
    }


def summary(frame, y: np.ndarray) -> dict:
    return {
        **counts(y),
        "start": str(frame.trans_date_trans_time.min()),
        "end": str(frame.trans_date_trans_time.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=os.environ.get("OBSCURA_TRAIN_ZIP"))
    parser.add_argument("--test", default=os.environ.get("OBSCURA_TEST_ZIP"))
    args = parser.parse_args()
    train_path, test_path = args.train, args.test
    if not train_path or not test_path:
        raise SystemExit("Set OBSCURA_TRAIN_ZIP and OBSCURA_TEST_ZIP to the provided dataset archives")
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))

    start = time.perf_counter()
    train_all = load_transactions(train_path)
    fit, validation, cutoff = chronological_train_validation(
        train_all, config["data"]["train_fraction_within_supplied_train_period"]
    )
    test = load_transactions(test_path)
    if test.trans_date_trans_time.min() <= train_all.trans_date_trans_time.max():
        raise ValueError("Supplied test period must begin after the training period")

    y_fit = fit.is_fraud.to_numpy(dtype=np.int8)
    y_val = validation.is_fraud.to_numpy(dtype=np.int8)
    y_test = test.is_fraud.to_numpy(dtype=np.int8)
    builder = HistoricalFeatureBuilder()
    x_fit = builder.replay(fit)
    x_val = builder.replay(validation)
    x_test = builder.replay(test)

    np.savez_compressed(
        out / "chronological_features.npz",
        feature_names=np.asarray(FEATURES),
        x_fit=x_fit,
        y_fit=y_fit,
        ids_fit=fit.trans_num.astype(str).to_numpy(dtype=str),
        time_fit=fit.trans_date_trans_time.astype(str).to_numpy(dtype=str),
        x_validation=x_val,
        y_validation=y_val,
        ids_validation=validation.trans_num.astype(str).to_numpy(dtype=str),
        time_validation=validation.trans_date_trans_time.astype(str).to_numpy(dtype=str),
        x_test=x_test,
        y_test=y_test,
        ids_test=test.trans_num.astype(str).to_numpy(dtype=str),
        time_test=test.trans_date_trans_time.astype(str).to_numpy(dtype=str),
    )
    meta = {
        "source_train": str(Path(train_path).resolve()),
        "source_test": str(Path(test_path).resolve()),
        "feature_names_order": list(FEATURES),
        "feature_generation": "RF V2 selected-feature history; empty initial state; compute before commit; same-timestamp groups share prior state",
        "train_validation_cutoff": str(cutoff),
        "partitions": {
            "fit": summary(fit, y_fit),
            "validation": summary(validation, y_val),
            "test": summary(test, y_test),
        },
        "total_feature_replay_seconds": round(time.perf_counter() - start, 3),
        "card_state_pickle_used": False,
        "original_rf_v2_split_reproduced": False,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
