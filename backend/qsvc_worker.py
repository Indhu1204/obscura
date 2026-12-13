"""Read-only inference worker for the frozen Phase 2.5 QSVC artifact."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import qiskit
import qiskit_aer
import qiskit_machine_learning
import sklearn
from qiskit_machine_learning.algorithms.classifiers import QSVC

EXPECTED_MODEL_SHA256 = "9597f0f16b937f0624857f4ebc17fdcc15b2178f2bc11bfa5e8883008568c45a"
EXPECTED_PREPROCESSOR_SHA256 = "aac48ffe00aaee644507e987a2c2966e99c6bebcd5dce3338bc357e1c66fe2a8"
EXPECTED_THRESHOLD = 0.982398460839172
FEATURES = ("log_amount", "amount_deviation", "avg_amount_24h", "txn_count_1h")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_components(root: Path):
    runtime = (sklearn.__version__, qiskit.__version__, qiskit_aer.__version__, qiskit_machine_learning.__version__)
    if runtime != ("1.6.1", "1.4.2", "0.17.0", "0.8.2"):
        raise RuntimeError("QSVC inference requires its verified isolated runtime: scikit-learn 1.6.1, Qiskit 1.4.2, Aer 0.17.0 and Qiskit Machine Learning 0.8.2.")
    artifact_dir = root / "obscura_quantum" / "artifacts"
    model_path = artifact_dir / "qsvc_aer.joblib"
    prep_path = artifact_dir / "feature_preprocessor.joblib"
    metadata_path = artifact_dir / "experiment_results.json"
    mapping_path = artifact_dir / "feature_mapping.json"
    if not all(path.is_file() for path in (model_path, prep_path, metadata_path, mapping_path)):
        raise RuntimeError("The saved QSVC model or preprocessing artifacts are unavailable.")
    if sha256(model_path) != EXPECTED_MODEL_SHA256 or sha256(prep_path) != EXPECTED_PREPROCESSOR_SHA256:
        raise RuntimeError("The saved QSVC artifact integrity check failed; inference was stopped.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    threshold = float(metadata["models"]["QSVC_Aer_fidelity"]["threshold_selection"]["threshold"])
    if threshold != EXPECTED_THRESHOLD or mapping.get("feature_names_order") != list(FEATURES):
        raise RuntimeError("Saved QSVC feature order or validation threshold differs from its verified configuration.")
    sys.path.insert(0, str(root / "obscura_quantum" / "src"))
    from obscura_quantum.aer_statevectors import AerFeatureStateEncoder

    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    if not isinstance(model, QSVC) or list(model.classes_) != [0, 1]:
        raise RuntimeError("Saved artifact is not the verified binary QSVC model.")
    feature_map = model.quantum_kernel.feature_map
    if feature_map.num_qubits != 4 or len(feature_map.parameters) != 4:
        raise RuntimeError("Saved QSVC feature-map configuration is unsupported.")
    return model, preprocessor, AerFeatureStateEncoder, threshold


def infer(payload: dict, root: Path) -> dict:
    if not isinstance(payload, dict) or set(payload) != {"features"}:
        raise ValueError("QSVC inference accepts engineered historical features only.")
    values = payload["features"]
    if not isinstance(values, list) or not 1 <= len(values) <= 5000:
        raise ValueError("Provide between 1 and 5,000 transaction feature rows.")
    try:
        raw = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Feature rows must contain numeric values.") from exc
    if raw.shape != (len(values), 4) or not np.isfinite(raw).all():
        raise ValueError("Each row must contain four finite historical QSVC features.")
    if np.any(raw[:, 0] < 0) or np.any(raw[:, 2:] < 0):
        raise ValueError("Log amount, 24-hour average amount and hourly count must be nonnegative.")
    model, preprocessor, encoder_type, threshold = load_components(root)
    angles = preprocessor.transform(raw)
    if angles.shape != raw.shape or not np.isfinite(angles).all() or np.any(angles < 0) or np.any(angles > np.pi):
        raise RuntimeError("Saved preprocessing returned invalid feature-map angles.")
    encoder = encoder_type(model.quantum_kernel.feature_map, batch_size=256)
    states = encoder.encode(angles)
    model.quantum_kernel.register(angles, states)
    scores = np.asarray(model.decision_function(angles), dtype=np.float64).reshape(-1)
    if len(scores) != len(raw) or not np.isfinite(scores).all():
        raise RuntimeError("Saved QSVC returned invalid decision scores.")
    predictions = (scores >= threshold).astype(np.int8)
    return {
        "model": "Saved Phase 2.5 QSVC (200-example research model)",
        "source": "saved_qsvc_artifact",
        "feature_names": list(FEATURES),
        "feature_map": "saved ZZFeatureMap, 4 qubits, reps=1, full entanglement",
        "execution": "Aer statevector CPU simulation; no QPU execution",
        "threshold": threshold,
        "score_type": "SVC decision margin; not a calibrated probability",
        "predictions": ["FRAUD" if label else "LEGIT" for label in predictions],
        "decision_scores": scores.tolist(),
        "angles": angles.tolist(),
        "_aer_state_probabilities": np.square(np.abs(states[0])).tolist(),
        "row_count": len(raw),
        "training_scope": "Frozen 200-row research sample; not retrained for this upload",
    }


def main() -> int:
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "--status":
            model, _, _, threshold = load_components(Path(__file__).resolve().parents[1])
            json.dump({"ok": True, "status": "available", "model": "Saved Phase 2.5 QSVC",
                       "classes": model.classes_.tolist(), "threshold": threshold}, sys.stdout,
                      allow_nan=False, separators=(",", ":"))
            return 0
        request = json.load(sys.stdin)
        result = infer(request, Path(__file__).resolve().parents[1])
        json.dump({"ok": True, "result": result}, sys.stdout, allow_nan=False, separators=(",", ":"))
        return 0
    except Exception as exc:
        json.dump({"ok": False, "error": str(exc)}, sys.stdout, allow_nan=False, separators=(",", ":"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
