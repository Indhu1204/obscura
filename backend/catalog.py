"""Read-only, whitelisted view of the generated research catalogue."""
from __future__ import annotations
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent / "data" / "quantum_research.json"

PUBLIC_FIELDS = ("experiment_id", "phase_id", "phase_name", "stage", "name", "model_type",
    "representation", "feature_dimension", "feature_names", "circuit", "dataset", "evaluation",
    "metrics", "runtime", "memory_bytes", "threshold", "hyperparameters", "random_seed", "status",
    "record_kind", "single_seed", "quantum_execution", "interpretation", "limitations", "report_slug",
    "comparison_group", "comparison_role")
PRIVATE_KEY_PARTS = ("fingerprint", "sha256", "_hash", "path", "file", "source", "artifact_ref",
    "secret", "credential", "token", "private_key", "access_key")
ABSOLUTE_PATH = re.compile(r"(?i)(?:\b[A-Z]:\\[^\s,;]+|/(?:home|users|tmp|workspace|var|opt)/[^\s,;]+)")
FINGERPRINT = re.compile(r"\b[0-9a-f]{32,}\b", re.I)

def load_catalog(path: Path = DATA_FILE) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema_version") != "1.0" or not isinstance(data.get("experiments"), list):
        raise ValueError("Invalid quantum research catalogue")
    return data

def public_record(row: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy({k: row[k] for k in PUBLIC_FIELDS if k in row})
    def sanitize(value):
        if isinstance(value, dict):
            return {k:sanitize(v) for k,v in value.items() if not any(part in k.lower() for part in PRIVATE_KEY_PARTS)}
        if isinstance(value, list): return [sanitize(v) for v in value]
        if isinstance(value, str): return FINGERPRINT.sub("[withheld fingerprint]",ABSOLUTE_PATH.sub("[redacted path]",value))
        return value
    result=sanitize(result)
    group=result.get("comparison_group")
    if isinstance(group,str) and "[withheld fingerprint]" in group:
        result["comparison_group"]=f"phase-{result.get('phase_id','')}-comparison"
    # Split fingerprints remain available in the local imported snapshot for audit,
    # but are not needed by the browser or exposed through the public API.
    evaluation = result.get("evaluation")
    if isinstance(evaluation, dict):
        evaluation.pop("validation_split_id", None)
        phase = result.get("phase_id", "")
        for key in ("validation_window_id", "test_window_id"):
            value = evaluation.get(key)
            if value and re.search(r"[a-f0-9]{32,}", str(value), re.I):
                evaluation[key] = f"phase-{phase}-recorded-window"
    return result
