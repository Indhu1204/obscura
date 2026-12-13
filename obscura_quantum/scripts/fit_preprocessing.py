"""Fit and persist the feature mapping using fit-window rows only."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.chronological_features import FEATURES
from obscura_quantum.preprocessing import AnglePreprocessor


def main() -> None:
    data_path = ROOT / "artifacts" / "chronological_features.npz"
    if not data_path.exists():
        raise SystemExit("Run scripts/prepare_dataset.py first")
    config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
    lower, upper = config["experiment"]["preprocessor_clip_quantiles"]
    with np.load(data_path, allow_pickle=False) as data:
        x_fit = data["x_fit"]
        y_fit = data["y_fit"]
        prep = AnglePreprocessor(lower, upper).fit(x_fit)
        mapped = prep.transform(x_fit)
        metadata = prep.metadata(FEATURES)
        metadata["training_rows_used_to_fit"] = len(x_fit)
        metadata["training_fraud_rows"] = int(y_fit.sum())
        metadata["mapped_training_min"] = mapped.min(axis=0).tolist()
        metadata["mapped_training_max"] = mapped.max(axis=0).tolist()
        metadata["mapped_training_nan_count"] = int(np.isnan(mapped).sum())
    joblib.dump(prep, ROOT / "artifacts" / "feature_preprocessor.joblib")
    (ROOT / "artifacts" / "feature_mapping.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
