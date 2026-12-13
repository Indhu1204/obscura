"""Deterministic chronological sampling helpers."""

from __future__ import annotations

import numpy as np


def evenly_spaced_class_sample(
    labels: np.ndarray, examples_per_class: int = 100
) -> np.ndarray:
    """Choose evenly spaced examples within each class, then restore time order.

    This is deterministic class-stratified training sampling. It changes the
    training prevalence intentionally and must not be used for evaluation.
    """
    labels = np.asarray(labels)
    selected = []
    for cls in (0, 1):
        positions = np.flatnonzero(labels == cls)
        if len(positions) < examples_per_class:
            raise ValueError(
                f"Need {examples_per_class} examples of class {cls}; found {len(positions)}"
            )
        offsets = np.linspace(0, len(positions) - 1, examples_per_class, dtype=int)
        selected.extend(positions[offsets].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def nested_evenly_spaced_class_sample(
    labels: np.ndarray, examples_per_class: int, base_per_class: int = 100
) -> np.ndarray:
    """Grow a temporal sample while retaining the existing 100-per-class base.

    New examples are selected evenly from each class's as-yet-unselected
    chronological positions. Every larger sample contains the smaller sample.
    """
    labels = np.asarray(labels)
    if examples_per_class < base_per_class:
        return evenly_spaced_class_sample(labels, examples_per_class)
    selected = []
    for cls in (0, 1):
        positions = np.flatnonzero(labels == cls)
        base_offsets = np.linspace(0, len(positions) - 1, base_per_class, dtype=int)
        base = positions[base_offsets]
        if examples_per_class == base_per_class:
            selected.extend(base.tolist())
            continue
        remaining = np.setdiff1d(positions, base, assume_unique=True)
        extra_count = examples_per_class - base_per_class
        if len(remaining) < extra_count:
            raise ValueError(f"Insufficient class {cls} examples for requested sample")
        extra_offsets = np.linspace(0, len(remaining) - 1, extra_count, dtype=int)
        selected.extend(base.tolist())
        selected.extend(remaining[extra_offsets].tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def contiguous_window(length: int, size: int, *, side: str) -> slice:
    if size <= 0 or length < size:
        raise ValueError(f"Cannot take {size} rows from a period of {length}")
    if side == "first":
        return slice(0, size)
    if side == "last":
        return slice(length - size, length)
    raise ValueError("side must be 'first' or 'last'")


def assert_identical_ids(*id_arrays: np.ndarray) -> None:
    """Fail if model comparisons do not use the same ordered transactions."""
    if len(id_arrays) < 2:
        raise ValueError("Provide at least two transaction ID arrays")
    reference = np.asarray(id_arrays[0]).astype(str)
    for values in id_arrays[1:]:
        current = np.asarray(values).astype(str)
        if current.shape != reference.shape or not np.array_equal(current, reference):
            raise ValueError("Model evaluation transaction IDs differ in order or content")


def contiguous_window_indices(timestamps: np.ndarray, size: int, *, side: str) -> np.ndarray:
    """Select a prefix/suffix only after confirming chronological input."""
    times = np.asarray(timestamps).astype(str)
    if len(times) == 0 or np.any(times[1:] < times[:-1]):
        raise ValueError("Window source timestamps must be chronological")
    sl = contiguous_window(len(times), size, side=side)
    return np.arange(len(times), dtype=np.int64)[sl]
