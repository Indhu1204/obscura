"""Read Sparkov transaction rows and establish a deterministic time order."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pandas as pd

REQUIRED = {
    "trans_date_trans_time",
    "cc_num",
    "amt",
    "is_fraud",
    "trans_num",
}


def _read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or the sole CSV member of a ZIP, without extracting it."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            csvs = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".csv")]
            if len(csvs) != 1:
                raise ValueError(f"Expected exactly one CSV in {path}, found {len(csvs)}")
            with archive.open(csvs[0]) as stream:
                return pd.read_csv(stream, usecols=lambda name: name in REQUIRED or name == "")
    return pd.read_csv(path, usecols=lambda name: name in REQUIRED or name == "")


def load_transactions(path: str | Path, *, require_chronological: bool = False) -> pd.DataFrame:
    """Load and validate required fields, sorting by time and stable source row.

    ``__source_row`` is retained as a deterministic tie-breaker. Same-timestamp
    rows are later processed as one batch so they cannot contribute to one
    another's historical features.
    """
    frame = _read_table(path)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required Sparkov columns: {sorted(missing)}")
    if "" in frame.columns:
        frame = frame.rename(columns={"": "__source_row"})
    elif "Unnamed: 0" in frame.columns:
        frame = frame.rename(columns={"Unnamed: 0": "__source_row"})
    else:
        frame["__source_row"] = range(len(frame))

    frame["trans_date_trans_time"] = pd.to_datetime(
        frame["trans_date_trans_time"], errors="coerce"
    )
    if frame["trans_date_trans_time"].isna().any():
        raise ValueError("Dataset contains invalid transaction timestamps")
    if frame[list(REQUIRED)].isna().any().any():
        raise ValueError("Dataset contains missing required feature/label fields")
    if not frame["is_fraud"].isin([0, 1]).all():
        raise ValueError("is_fraud must contain only binary 0/1 labels")
    if (frame["amt"] < 0).any():
        raise ValueError("Negative transaction amount found; review before feature mapping")

    monotonic = frame["trans_date_trans_time"].is_monotonic_increasing
    if require_chronological and not monotonic:
        raise ValueError(f"Input is not chronological: {path}")
    if not monotonic:
        frame = frame.sort_values(
            ["trans_date_trans_time", "__source_row"], kind="mergesort"
        ).reset_index(drop=True)
    else:
        frame = frame.sort_values(
            ["trans_date_trans_time", "__source_row"], kind="mergesort"
        ).reset_index(drop=True)
    frame["is_fraud"] = frame["is_fraud"].astype("int8")
    return frame


def chronological_train_validation(
    training: pd.DataFrame, train_fraction: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split a sorted training period at a timestamp boundary, never by row shuffle."""
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1.0)")
    if not training["trans_date_trans_time"].is_monotonic_increasing:
        raise ValueError("Training rows must be sorted before splitting")
    cut_index = min(int(len(training) * train_fraction), len(training) - 1)
    cutoff = pd.Timestamp(training.iloc[cut_index]["trans_date_trans_time"])
    fit = training.loc[training["trans_date_trans_time"] < cutoff].copy()
    validation = training.loc[training["trans_date_trans_time"] >= cutoff].copy()
    if fit.empty or validation.empty:
        raise ValueError("Chronological split produced an empty partition")
    if fit["trans_date_trans_time"].max() >= validation["trans_date_trans_time"].min():
        raise AssertionError("Timestamp overlap across fit and validation")
    return fit.reset_index(drop=True), validation.reset_index(drop=True), cutoff
