"""Compare selected feature formulas with the archived RF V2 scorer on a prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from obscura_quantum.chronological_features import FEATURES, HistoricalFeatureBuilder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rf-zip", required=True)
    parser.add_argument("--train", required=True)
    args = parser.parse_args()
    rf_zip = Path(args.rf_zip)
    train_zip = Path(args.train)
    with zipfile.ZipFile(rf_zip) as archive:
        source = archive.read("03_MODEL/obscura_scorer.py").decode("utf-8-sig")
        config = json.loads(archive.read("03_MODEL/feature_config.json"))
    namespace = {"__name__": "obscura_rf_reference"}
    exec(compile(source, "03_MODEL/obscura_scorer.py", "exec"), namespace)
    reference = namespace["FraudScorer"](None, None, config, state={})

    required = {
        "trans_date_trans_time", "cc_num", "amt", "merchant", "category",
        "gender", "dob", "city_pop", "lat", "long", "merch_lat", "merch_long",
    }
    with zipfile.ZipFile(train_zip) as archive:
        csv_name = next(x.filename for x in archive.infolist() if x.filename.endswith(".csv"))
        with archive.open(csv_name) as stream:
            frame = pd.read_csv(stream, nrows=5000, usecols=lambda c: c in required or c == "Unnamed: 0")
    frame["trans_date_trans_time"] = pd.to_datetime(frame["trans_date_trans_time"])
    if "Unnamed: 0" not in frame:
        frame["__source_row"] = np.arange(len(frame))
    else:
        frame = frame.rename(columns={"Unnamed: 0": "__source_row"})
    frame = frame.sort_values(["trans_date_trans_time", "__source_row"], kind="mergesort").reset_index(drop=True)

    builder = HistoricalFeatureBuilder()
    computed = builder.replay(frame)
    expected = np.empty_like(computed)
    for i, row in enumerate(frame.itertuples(index=False)):
        txn = row._asdict()
        values = reference.compute_features(txn)
        expected[i] = [values[name] for name in FEATURES]
        reference.commit(txn)
    delta = np.abs(computed - expected)
    report = {
        "rows_compared": len(frame),
        "features": list(FEATURES),
        "max_absolute_difference": float(delta.max()),
        "allclose_atol_1e-7": bool(np.allclose(computed, expected, rtol=1e-10, atol=1e-7)),
        "strict_same_timestamp_batching_differs_from_reference_sequential_tie_policy": bool(delta.max() > 1e-7),
    }
    print(json.dumps(report, indent=2))
    if not report["allclose_atol_1e-7"]:
        raise SystemExit("Feature parity check failed")


if __name__ == "__main__":
    main()
