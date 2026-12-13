"""Isolated inference adapter for the verified RF V2 archive.

The original package stays external and untouched. Its bundled card_state.pkl is
deliberately never loaded: each demo session starts with empty per-card history.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import calendar
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
from uuid import uuid4
import zipfile

EXPECTED_ARCHIVE_SHA256 = "1150de99e356755213f05dd8a4ff28b0fcf73a5cd185fafab955aa7b3522de20"
RAW_FIELDS = (
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "gender",
    "dob", "city_pop", "lat", "long", "merch_lat", "merch_long",
)
SESSION_RE = re.compile(r"^[a-f0-9]{32}$")
RF_CATEGORIES = {"entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
                 "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
                 "shopping_net", "shopping_pos", "travel"}
IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9_-]{16,80}$")
REQUIRED_ARTIFACTS = (
    "03_MODEL/obscura_scorer.py", "03_MODEL/feature_config.json",
    "03_MODEL/rf_v2_model.pkl", "03_MODEL/preprocessing_pipeline.pkl",
)


class RFV2Error(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def validate_rf_transaction(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RFV2Error(400, "RF V2 input must be a JSON object containing all 12 raw fields.")
    missing = set(RAW_FIELDS) - set(payload)
    extra = set(payload) - set(RAW_FIELDS)
    if missing:
        raise RFV2Error(400, "RF V2 requires these raw fields: " + ", ".join(sorted(missing)))
    if extra:
        raise RFV2Error(400, "Unsupported RF V2 field(s): " + ", ".join(sorted(extra)))

    card = payload["cc_num"]
    if not isinstance(card, (str, int)) or isinstance(card, bool):
        raise RFV2Error(400, "cc_num must be a synthetic digits-only card state ID or an explicit SYNTH_CARD_ token. Never enter a real card number.")
    card_text = str(card).strip()
    if re.fullmatch(r"\d{1,20}", card_text):
        pass
    elif re.fullmatch(r"SYNTH_CARD_[A-Za-z0-9_-]{1,64}", card_text, re.IGNORECASE):
        # CSV fixtures often use readable synthetic IDs. RF V2 uses cc_num only
        # as a per-card history key, so give each explicit synthetic token a
        # stable numeric namespace without exposing the token to the scorer.
        digest = hashlib.sha256(("obscura-rf-v2-synthetic-card:" + card_text.upper()).encode("utf-8")).hexdigest()
        card_text = str(int(digest[:32], 16) % (10 ** 20))
    else:
        raise RFV2Error(400, "cc_num must be a synthetic digits-only card state ID or an explicit SYNTH_CARD_ token. Never enter a real card number.")
    if not isinstance(payload["merchant"], str) or not payload["merchant"].strip() or len(payload["merchant"].strip()) > 120:
        raise RFV2Error(400, "merchant must contain 1 to 120 characters.")
    category = payload["category"].strip().lower() if isinstance(payload["category"], str) else ""
    if category not in RF_CATEGORIES:
        raise RFV2Error(400, "category must match a known RF V2 training category.")
    gender = payload["gender"].strip().upper() if isinstance(payload["gender"], str) else ""
    if gender not in ("F", "M"):
        raise RFV2Error(400, "gender must be F or M, matching the RF V2 training categories.")

    try:
        amount = Decimal(str(payload["amt"]))
    except (InvalidOperation, ValueError):
        raise RFV2Error(400, "amt must be a finite positive number.")
    if not amount.is_finite() or amount <= 0 or amount > Decimal("1000000"):
        raise RFV2Error(400, "amt must be greater than zero and no more than 1,000,000.")
    try:
        population_value = Decimal(str(payload["city_pop"]).strip())
        if (isinstance(payload["city_pop"], bool) or not population_value.is_finite() or
                population_value < 0 or population_value != population_value.to_integral_value()):
            raise ValueError
        population = int(population_value)
    except (TypeError, ValueError, OverflowError):
        raise RFV2Error(400, "city_pop must be a non-negative integer.")

    coordinates: dict[str, float] = {}
    for name, low, high in (("lat", -90, 90), ("merch_lat", -90, 90),
                            ("long", -180, 180), ("merch_long", -180, 180)):
        try:
            value = float(payload[name])
        except (TypeError, ValueError, OverflowError):
            raise RFV2Error(400, f"{name} must be a finite coordinate.")
        if not math.isfinite(value) or not low <= value <= high:
            raise RFV2Error(400, f"{name} must be between {low} and {high}.")
        coordinates[name] = value

    try:
        transaction_time = datetime.fromisoformat(str(payload["trans_date_trans_time"]).strip().replace("Z", "+00:00"))
        birth_date = datetime.fromisoformat(str(payload["dob"]).strip())
    except (TypeError, ValueError, OverflowError):
        raise RFV2Error(400, "trans_date_trans_time and dob must be valid ISO date/time values.")
    if transaction_time.tzinfo is not None or birth_date.tzinfo is not None:
        raise RFV2Error(400, "Use timezone-free local synthetic timestamps, matching the RF V2 training data.")
    if birth_date >= transaction_time:
        raise RFV2Error(400, "dob must be earlier than trans_date_trans_time.")
    if transaction_time > datetime.now() + timedelta(minutes=5):
        raise RFV2Error(400, "Future transaction timestamps are not supported.")

    return {
        "trans_date_trans_time": transaction_time.strftime("%Y-%m-%d %H:%M:%S"),
        "cc_num": int(card_text), "merchant": payload["merchant"].strip(), "category": category,
        "amt": float(amount), "gender": gender,
        "dob": birth_date.strftime("%Y-%m-%d"), "city_pop": population,
        "lat": coordinates["lat"], "long": coordinates["long"],
        "merch_lat": coordinates["merch_lat"], "merch_long": coordinates["merch_long"],
    }


class RFV2Adapter:
    """Lazy-load the checksum-pinned archive and score with isolated history."""

    def __init__(self, archive_path: str | Path | None = None, *, max_sessions: int = 2048,
                 max_transactions: int = 25, session_ttl_seconds: int = 3600,
                 max_requests_per_minute: int = 30):
        configured = archive_path or os.environ.get("OBSCURA_RF_V2_ARCHIVE")
        self.archive_path = Path(configured) if configured else Path.home() / "Downloads" / "OBSCURA_RF_V2.zip"
        self.max_sessions, self.max_transactions = max_sessions, max_transactions
        self.session_ttl_seconds, self.max_requests_per_minute = session_ttl_seconds, max_requests_per_minute
        self.lock = threading.RLock()
        self.sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._loaded = False
        self._load_error: str | None = None
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        self._module_name: str | None = None
        self.model = self.preprocessor = self.config = self.scorer_class = None

    def _load(self) -> None:
        if self._loaded:
            return
        if self._load_error:
            raise RFV2Error(503, self._load_error)
        with self.lock:
            if self._loaded:
                return
            if self._load_error:
                raise RFV2Error(503, self._load_error)
            try:
                if not self.archive_path.is_file():
                    raise RuntimeError("RF V2 archive is not available; configure OBSCURA_RF_V2_ARCHIVE.")
                digest = hashlib.sha256(self.archive_path.read_bytes()).hexdigest()
                if digest != EXPECTED_ARCHIVE_SHA256:
                    raise RuntimeError("RF V2 archive checksum does not match the verified source package.")
                self._temp = tempfile.TemporaryDirectory(prefix="obscura_rf_v2_")
                artifact_dir = Path(self._temp.name)
                with zipfile.ZipFile(self.archive_path) as archive:
                    names = set(archive.namelist())
                    for name in REQUIRED_ARTIFACTS:
                        if name not in names:
                            raise RuntimeError(f"RF V2 archive is missing required artifact {name}.")
                    for name in REQUIRED_ARTIFACTS:
                        (artifact_dir / Path(name).name).write_bytes(archive.read(name))

                spec = importlib.util.spec_from_file_location("obscura_rf_v2_scorer", artifact_dir / "obscura_scorer.py")
                if spec is None or spec.loader is None:
                    raise RuntimeError("RF V2 scorer module could not be loaded.")
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)

                import joblib
                with open(artifact_dir / "feature_config.json", encoding="utf-8") as f:
                    self.config = json.load(f)
                self.model = joblib.load(artifact_dir / "rf_v2_model.pkl")
                self.preprocessor = joblib.load(artifact_dir / "preprocessing_pipeline.pkl")
                if not hasattr(self.model, "predict_proba"):
                    raise RuntimeError("Loaded RF V2 model does not expose predict_proba.")
                if tuple(self.config.get("num_feats", ())) + tuple(self.config.get("cat_feats", ())) == ():
                    raise RuntimeError("RF V2 feature configuration is empty.")
                if not hasattr(self.preprocessor, "transform"):
                    raise RuntimeError("RF V2 preprocessing artifact does not expose transform.")
                self.scorer_class = module.FraudScorer
                if self._temp is not None:
                    self._temp.cleanup()
                    self._temp = None
                self._loaded = True
            except Exception as exc:
                detail = str(exc)
                if isinstance(exc, RuntimeError) and detail.startswith("RF V2 archive"):
                    self._load_error = detail
                else:
                    self._load_error = (f"RF V2 is unavailable in this Python environment ({type(exc).__name__}); "
                                        "the archive or its runtime dependencies could not be loaded safely.")
                if self._temp is not None:
                    self._temp.cleanup()
                    self._temp = None
                raise RFV2Error(503, self._load_error) from exc

    def status(self) -> dict[str, Any]:
        try:
            self._load()
        except RFV2Error as exc:
            return {"id": "rf_v2", "name": "RF V2", "status": "unavailable", "error": exc.message,
                    "source": "verified RF V2 archive", "archive_sha256": EXPECTED_ARCHIVE_SHA256,
                    "required_fields": list(RAW_FIELDS)}
        return {"id": "rf_v2", "name": "RF V2", "status": "available", "error": None,
                "source": "trained RandomForest V2 package; archive checksum verified",
                "archive_sha256": EXPECTED_ARCHIVE_SHA256, "threshold": float(self.config["threshold"]),
                "required_fields": list(RAW_FIELDS), "explanations": "unavailable unless SHAP is installed"}

    def _session(self, session_id: str, now: float) -> dict[str, Any]:
        if not isinstance(session_id, str) or not SESSION_RE.fullmatch(session_id):
            raise RFV2Error(400, "A valid X-Obscura-Session UUID is required.")
        for key in list(self.sessions):
            if now - self.sessions[key]["last_seen"] > self.session_ttl_seconds:
                del self.sessions[key]
        state = self.sessions.get(session_id)
        if state is None:
            if len(self.sessions) >= self.max_sessions:
                self.sessions.popitem(last=False)
            scorer = self.scorer_class(self.model, self.preprocessor, self.config, state={})
            state = {"last_seen": now, "scorer": scorer, "requests": [], "idempotency": {}, "count": 0}
            self.sessions[session_id] = state
        state["last_seen"] = now
        self.sessions.move_to_end(session_id)
        return state

    def score(self, session_id: str, idempotency_key: str, payload: Any) -> dict[str, Any]:
        self._load()
        txn = validate_rf_transaction(payload)
        if not isinstance(idempotency_key, str) or not IDEMPOTENCY_RE.fullmatch(idempotency_key):
            raise RFV2Error(400, "A valid Idempotency-Key is required.")
        digest = hashlib.sha256(json.dumps(txn, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.lock:
            state = self._session(session_id, time.monotonic())
            now = time.monotonic()
            state["requests"] = [t for t in state["requests"] if now - t < 60]
            if len(state["requests"]) >= self.max_requests_per_minute:
                raise RFV2Error(429, "RF V2 demo session reached its request limit. Wait or reset the session.")
            state["requests"].append(now)
            previous = state["idempotency"].get(idempotency_key)
            if previous:
                if previous["digest"] != digest:
                    raise RFV2Error(409, "This Idempotency-Key was already used with different RF V2 fields.")
                response = deepcopy(previous["response"])
                response["idempotent_replay"] = True
                return response
            if state["count"] >= self.max_transactions:
                raise RFV2Error(429, "RF V2 demo session reached its transaction limit. Reset it to start again.")
            scorer = state["scorer"]
            card_state = scorer.state.get(txn["cc_num"])
            ts = calendar.timegm(datetime.fromisoformat(txn["trans_date_trans_time"]).timetuple())
            if card_state and card_state.get("last_t") is not None and ts < card_state["last_t"]:
                raise RFV2Error(400, "Transactions for this synthetic card must be sent in chronological order.")
            started = time.perf_counter()
            try:
                prediction = scorer.score(txn, explain=False, commit=True)
            except Exception as exc:
                raise RFV2Error(503, f"RF V2 inference failed ({type(exc).__name__}); no simulation fallback was run.") from exc
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            response = {
                "transaction_id": "rfv2_tx_" + uuid4().hex,
                "source": "rf_v2_model",
                "status": "evaluated",
                "model": {"name": "RandomForest V2", "version": "V2", "execution_type": "trained model predict_proba"},
                "prediction": prediction["prediction"],
                "risk_score": {"value": prediction["fraud_risk_score"], "scale_max": 1.0,
                               "semantics": "RF V2 model output from predict_proba; calibration is not asserted"},
                "threshold": prediction["threshold"],
                "risk_signals": [],
                "explanation": "SHAP explanation was not computed in this runtime. The prediction is not proof of fraud.",
                "limitations": ["Synthetic benchmark model; not production financial advice.",
                                "SHAP contributions are not available in this runtime."],
                "processing_time_ms": elapsed,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "idempotent_replay": False,
            }
            state["count"] += 1
            state["idempotency"][idempotency_key] = {"digest": digest, "response": deepcopy(response)}
            return response

    def score_dataset(self, records: Any) -> dict[str, Any]:
        """Infer a bounded upload in isolated, temporary card history.

        Input order is preserved. An out-of-order row for one card is rejected;
        it does not advance that card's history. All scorer state is local to
        this call, so failures and repeated evaluations cannot leak state.
        """
        self._load()
        if not isinstance(records, list) or not 1 <= len(records) <= 5000:
            raise RFV2Error(400, "A dataset evaluation must contain between 1 and 5,000 records.")
        accepted: list[tuple[int, dict[str, Any], str]] = []
        rejected: list[dict[str, Any]] = []
        last_by_card: dict[int, int] = {}
        seen: set[int] = set()
        for position, record in enumerate(records):
            if not isinstance(record, dict) or set(record) not in (
                    {"row_index", "features"}, {"row_index", "features", "source_error"}):
                raise RFV2Error(400, "Each dataset row must contain only row_index, mapped features, and optional source_error.")
            row_index = record["row_index"]
            if isinstance(row_index, bool) or not isinstance(row_index, int) or row_index < 0 or row_index in seen:
                raise RFV2Error(400, "Dataset row indexes must be unique non-negative integers.")
            seen.add(row_index)
            source_error = record.get("source_error")
            if source_error is not None:
                if not isinstance(source_error, str) or not source_error or len(source_error) > 200:
                    raise RFV2Error(400, "source_error must be a short row validation reason.")
                rejected.append({"row_index": row_index, "reason": source_error})
                continue
            try:
                txn = validate_rf_transaction(record["features"])
            except RFV2Error as exc:
                rejected.append({"row_index": row_index, "reason": exc.message})
                continue
            card = txn["cc_num"]
            timestamp = calendar.timegm(datetime.fromisoformat(txn["trans_date_trans_time"]).timetuple())
            if card in last_by_card and timestamp < last_by_card[card]:
                rejected.append({"row_index": row_index,
                                 "reason": "Transaction is earlier than the previous valid row for this card; rows must be chronological."})
                continue
            last_by_card[card] = timestamp
            accepted.append((position, txn, str(record["row_index"])))

        scorer = self.scorer_class(self.model, self.preprocessor, self.config, state={})
        predictions = []
        inference_ms = 0.0
        try:
            with self.lock:
                for _, txn, row_index in accepted:
                    started = time.perf_counter()
                    output = scorer.score(txn, explain=False, commit=True)
                    elapsed = round((time.perf_counter() - started) * 1000, 3)
                    inference_ms += elapsed
                    predictions.append({
                        "row_index": int(row_index),
                        "prediction": output["prediction"],
                        "fraud_probability": float(output["fraud_risk_score"]),
                        "threshold": float(output["threshold"]),
                        "masked_identifier": "••••" + str(txn["cc_num"])[-4:],
                        "inference_ms": elapsed,
                    })
        except Exception as exc:
            raise RFV2Error(503, f"RF V2 dataset inference failed ({type(exc).__name__}); temporary state was discarded.") from exc
        return {"predictions": predictions, "rejected": rejected,
                "inference_duration_ms": round(inference_ms, 3),
                "threshold": float(self.config["threshold"]),
                "model": "RandomForest V2 trained predict_proba scorer"}

    def reset(self, session_id: str) -> None:
        with self.lock:
            if isinstance(session_id, str) and SESSION_RE.fullmatch(session_id):
                self.sessions.pop(session_id, None)
