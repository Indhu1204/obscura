"""Create deterministic train/validation/test samples after preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.chronological_features import FEATURES
from obscura_quantum.sampling import contiguous_window, evenly_spaced_class_sample


def _counts(y):
    y = np.asarray(y)
    return {
        "rows": int(len(y)),
        "fraud": int(y.sum()),
        "legitimate": int(len(y) - y.sum()),
        "fraud_prevalence": float(y.mean()) if len(y) else None,
    }


def _period(ids, timestamps):
    return {"start": str(timestamps[0]), "end": str(timestamps[-1]), "id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


def main():
    data_path = ROOT / "artifacts" / "chronological_features.npz"
    prep_path = ROOT / "artifacts" / "feature_preprocessor.joblib"
    if not data_path.exists() or not prep_path.exists():
        raise SystemExit("Prepare data and fit preprocessing before planning samples")
    prep = joblib.load(prep_path)
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    sampling = config["sampling"]
    with np.load(data_path, allow_pickle=False) as d:
        if list(d["feature_names"].astype(str)) != list(FEATURES):
            raise ValueError("Feature order mismatch")
        x_fit = prep.transform(d["x_fit"])
        x_val = prep.transform(d["x_validation"])
        x_test = prep.transform(d["x_test"])
        y_fit, y_val, y_test = d["y_fit"], d["y_validation"], d["y_test"]
        ids_fit, ids_val, ids_test = d["ids_fit"].astype(str), d["ids_validation"].astype(str), d["ids_test"].astype(str)
        time_fit, time_val, time_test = d["time_fit"].astype(str), d["time_validation"].astype(str), d["time_test"].astype(str)

        sample_idx = evenly_spaced_class_sample(
            y_fit, examples_per_class=sampling["training_examples_per_class"]
        )
        val_slice = contiguous_window(
            len(y_val), sampling["validation_window_rows"], side="last"
        )
        test_slice = contiguous_window(
            len(y_test), sampling["test_window_rows"], side="first"
        )
        parts = {
            "x_train": x_fit[sample_idx], "y_train": y_fit[sample_idx], "ids_train": ids_fit[sample_idx], "time_train": time_fit[sample_idx],
            "x_validation": x_val[val_slice], "y_validation": y_val[val_slice], "ids_validation": ids_val[val_slice], "time_validation": time_val[val_slice],
            "x_test": x_test[test_slice], "y_test": y_test[test_slice], "ids_test": ids_test[test_slice], "time_test": time_test[test_slice],
        }
        np.savez_compressed(ROOT / "artifacts" / "experiment_samples.npz", **parts)
        metadata = {
            "feature_names_order": list(FEATURES),
            "mapping": "training-only 1st/99th percentile clipping and MinMax mapping to [0, pi]",
            "training_sampling": "deterministic class-stratified even temporal spacing within fit period; chronological order restored",
            "training_population_prevalence": float(y_fit.mean()),
            "training_sample": {**_counts(parts["y_train"]), **_period(parts["ids_train"], parts["time_train"])},
            "validation_sampling": f"latest contiguous {sampling['validation_window_rows']:,} rows of the chronological validation period",
            "validation_sample": {**_counts(parts["y_validation"]), **_period(parts["ids_validation"], parts["time_validation"])},
            "test_sampling": f"earliest contiguous {sampling['test_window_rows']:,} rows of supplied later test period",
            "test_sample": {**_counts(parts["y_test"]), **_period(parts["ids_test"], parts["time_test"])},
            "transaction_ids_saved_in": "artifacts/experiment_samples.npz",
            "train_validation_test_ids_disjoint": bool(
                set(parts["ids_train"]).isdisjoint(parts["ids_validation"])
                and set(parts["ids_train"]).isdisjoint(parts["ids_test"])
                and set(parts["ids_validation"]).isdisjoint(parts["ids_test"])
            ),
        }
    (ROOT / "artifacts" / "sampling_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
