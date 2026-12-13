"""Phase 4 leakage guards and transaction-split integrity."""
from __future__ import annotations
import numpy as np


def assert_chronological(times, name):
    t=np.asarray(times).astype(str)
    if len(t)==0 or np.any(t[1:]<t[:-1]):
        raise ValueError(f"{name} timestamps are not chronological")


def assert_disjoint_ids(train_ids, validation_ids, test_ids=None):
    tr=set(np.asarray(train_ids).astype(str)); va=set(np.asarray(validation_ids).astype(str))
    if tr & va: raise ValueError("Training and validation IDs overlap")
    if test_ids is not None:
        te=set(np.asarray(test_ids).astype(str))
        if tr & te or va & te: raise ValueError("Test IDs overlap a prior partition")


def require_frozen_selection(marker_path):
    """Permit loading test arrays only after a validation-only freeze manifest exists."""
    from pathlib import Path
    import json
    p=Path(marker_path)
    if not p.exists(): raise RuntimeError("Test data is locked until validation candidate selection is frozen")
    marker=json.loads(p.read_text(encoding="utf-8"))
    if marker.get("status")!="frozen" or marker.get("selection_split")!="validation":
        raise RuntimeError("Freeze manifest is not a valid validation-only selection record")
    if not marker.get("candidates"):
        raise RuntimeError("Freeze manifest has no selected candidate list")
    return marker
