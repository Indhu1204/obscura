"""Bounded, session-scoped educational transaction simulation.

This service is deliberately independent of RF V2 and any trained model. Its
integer risk score is a rule tally for demonstration, not a probability.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import re
import threading
import time
from typing import Any
from uuid import uuid4

MODEL_NAME = "Educational Fraud Simulation"
SOURCE = "educational_simulation"
SCENARIOS = {"normal", "unusual_location", "high_value", "high_velocity", "suspicious_device", "custom"}
CURRENCIES = {"INR", "USD", "EUR", "GBP"}
DEVICES = {"Recognised mobile device", "New mobile device", "Unrecognised browser"}
CATEGORIES = {"groceries", "electronics", "travel", "dining", "health", "other"}
REQUIRED_FIELDS = {"amount", "currency", "merchant", "location", "device", "category", "scenario"}
SESSION_RE = re.compile(r"^[a-f0-9]{32}$")
IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9_-]{16,80}$")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
LONG_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){7,18}\d(?!\d)")


class SimulationError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def validate_transaction(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SimulationError(400, "Request body must be a JSON object.")
    extra = set(payload) - REQUIRED_FIELDS
    missing = REQUIRED_FIELDS - set(payload)
    if extra:
        raise SimulationError(400, "Unsupported transaction field(s): " + ", ".join(sorted(extra)))
    if missing:
        raise SimulationError(400, "Missing required field(s): " + ", ".join(sorted(missing)))
    amount = payload["amount"]
    if isinstance(amount, bool) or not isinstance(amount, (int, float, str)):
        raise SimulationError(400, "Amount must be a positive number with at most two decimal places.")
    if isinstance(amount, float) and not math.isfinite(amount):
        raise SimulationError(400, "Amount must be finite.")
    try:
        decimal_amount = Decimal(str(amount))
    except (InvalidOperation, ValueError):
        raise SimulationError(400, "Amount must be a positive number with at most two decimal places.")
    if not decimal_amount.is_finite() or decimal_amount <= 0 or decimal_amount > Decimal("1000000"):
        raise SimulationError(400, "Amount must be greater than zero and no more than 1,000,000.")
    if decimal_amount.as_tuple().exponent < -2:
        raise SimulationError(400, "Amount must have no more than two decimal places.")
    currency = payload["currency"]
    if not isinstance(currency, str) or currency not in CURRENCIES:
        raise SimulationError(400, "Currency must be one of INR, USD, EUR, or GBP.")
    normalized: dict[str, Any] = {"amount": float(decimal_amount), "currency": currency}
    limits = {"merchant": 80, "location": 80}
    for field, limit in limits.items():
        value = payload[field]
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit or not value.strip().isprintable():
            raise SimulationError(400, f"{field.title()} must contain 1 to {limit} printable characters.")
        if EMAIL_RE.search(value) or LONG_DIGITS_RE.search(value):
            raise SimulationError(400, "Do not enter card numbers, phone numbers, email addresses, or personal identifiers.")
        normalized[field] = value.strip()
    if not isinstance(payload["device"], str) or payload["device"] not in DEVICES:
        raise SimulationError(400, "Unsupported device context.")
    if not isinstance(payload["category"], str) or payload["category"] not in CATEGORIES:
        raise SimulationError(400, "Unsupported merchant category.")
    if not isinstance(payload["scenario"], str) or payload["scenario"] not in SCENARIOS:
        raise SimulationError(400, "Unknown scenario.")
    normalized.update({"device": payload["device"], "category": payload["category"], "scenario": payload["scenario"]})
    return normalized


class SimulationService:
    """In-memory simulation store with bounded sessions and deterministic rules."""

    def __init__(self, *, max_sessions: int = 2048, max_transactions: int = 25,
                 session_ttl_seconds: int = 3600, max_requests_per_minute: int = 30):
        self.max_sessions = max_sessions
        self.max_transactions = max_transactions
        self.session_ttl_seconds = session_ttl_seconds
        self.max_requests_per_minute = max_requests_per_minute
        self.sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.lock = threading.RLock()

    def _session(self, session_id: str, *, create: bool = True) -> dict[str, Any]:
        if not isinstance(session_id, str) or not SESSION_RE.fullmatch(session_id):
            raise SimulationError(400, "A valid X-Obscura-Session UUID is required.")
        now = time.monotonic()
        for key in list(self.sessions):
            if now - self.sessions[key]["last_seen"] > self.session_ttl_seconds:
                del self.sessions[key]
        state = self.sessions.get(session_id)
        if state is None:
            if not create:
                raise SimulationError(404, "No simulation session was found.")
            if len(self.sessions) >= self.max_sessions:
                self.sessions.popitem(last=False)
            state = {"last_seen": now, "transactions": OrderedDict(), "idempotency": {}, "requests": []}
            self.sessions[session_id] = state
        state["last_seen"] = now
        self.sessions.move_to_end(session_id)
        return state

    def _rate_limit(self, state: dict[str, Any]) -> None:
        now = time.monotonic()
        state["requests"] = [stamp for stamp in state["requests"] if now - stamp < 60]
        if len(state["requests"]) >= self.max_requests_per_minute:
            raise SimulationError(429, "This demo session reached its request limit. Wait a minute or reset the session.")
        state["requests"].append(now)

    @staticmethod
    def _event(stage: str, message: str) -> dict[str, str]:
        return {"stage": stage, "message": message, "timestamp": datetime.now(timezone.utc).isoformat()}

    @staticmethod
    def _currency_reference(currency: str) -> float:
        # Fixed synthetic reference tickets for the educational rules only.
        return {"INR": 5000.0, "USD": 75.0, "EUR": 70.0, "GBP": 60.0}[currency]

    def _evaluate(self, txn: dict[str, Any], state: dict[str, Any], events: list[dict[str, str]], started: float) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        signals: list[dict[str, Any]] = []
        points = 0

        ratio = txn["amount"] / self._currency_reference(txn["currency"])
        if ratio >= 10:
            value = 3; message = f"Amount is {ratio:.1f}× the fixed {txn['currency']} demo reference ticket."; code = "amount_far_above_demo_reference"
        elif ratio >= 5:
            value = 2; message = f"Amount is {ratio:.1f}× the fixed {txn['currency']} demo reference ticket."; code = "amount_above_demo_reference"
        elif ratio >= 3:
            value = 1; message = f"Amount is {ratio:.1f}× the fixed {txn['currency']} demo reference ticket."; code = "amount_elevated_vs_demo_reference"
        else:
            value = 0
        if value:
            signals.append({"code": code, "points": value, "basis": "rule_based", "explanation": message})
            points += value

        prior = list(state["transactions"].values())
        recent_count = sum(1 for row in prior if now.timestamp() - row["created_epoch"] < 3600)
        if recent_count >= 5:
            value = 3; code = "high_session_velocity"; message = f"There are {recent_count} earlier demo transactions in this session in the last hour."
        elif recent_count >= 3:
            value = 2; code = "elevated_session_velocity"; message = f"There are {recent_count} earlier demo transactions in this session in the last hour."
        else:
            value = 0
        if value:
            signals.append({"code": code, "points": value, "basis": "session_history", "explanation": message})
            points += value

        if txn["location"].casefold() != "bengaluru":
            signals.append({"code": "location_differs_from_demo_profile", "points": 2, "basis": "rule_based", "explanation": "Location differs from the synthetic demo profile location, Bengaluru."})
            points += 2
        if txn["device"] != "Recognised mobile device":
            value = 2 if txn["device"] == "Unrecognised browser" else 1
            signals.append({"code": "device_not_recognised_in_demo_profile", "points": value, "basis": "rule_based", "explanation": "Device context differs from the synthetic profile's recognised mobile device."})
            points += value
        if txn["category"] != "groceries":
            signals.append({"code": "category_differs_from_demo_profile", "points": 1, "basis": "rule_based", "explanation": "Merchant category differs from the synthetic profile's usual groceries category."})
            points += 1

        points = min(points, 10)
        outcome = "APPROVED" if points <= 1 else "REVIEW REQUIRED" if points <= 4 else "DECLINED"
        explanation = {
            "APPROVED": "The submitted fields did not cross this demo's review threshold.",
            "REVIEW REQUIRED": "The submitted fields triggered enough educational rule points to request a review.",
            "DECLINED": "The submitted fields crossed this demo's highest educational rule threshold.",
        }[outcome]
        events.append(self._event("signals_evaluated", f"Educational rules calculated {len(signals)} applicable signal(s)."))
        events.append(self._event("decision_generated", f"Demo decision: {outcome}."))
        duration = round((time.perf_counter() - started) * 1000, 3)
        return {
            "transaction_id": "demo_tx_" + uuid4().hex,
            "source": "educational_simulation",
            "status": "evaluated",
            "model": {"name": MODEL_NAME, "version": None, "execution_type": "deterministic educational rules; not a trained model"},
            "transaction": {k: txn[k] for k in ("amount", "currency", "merchant", "location", "device", "category", "scenario")},
            "risk_score": {"value": points, "scale_max": 10, "semantics": "educational rule points; not a probability or calibrated model score"},
            "rule_set": {"version": "swipe-demo-v1", "amount_reference_by_currency": {"INR": 5000, "USD": 75, "EUR": 70, "GBP": 60}, "amount_ratio_points": {"3x": 1, "5x": 2, "10x": 3}, "session_velocity_points": {"3_4_earlier_in_one_hour": 2, "5_or_more_earlier_in_one_hour": 3}, "profile_comparisons": {"home_location": "Bengaluru", "usual_category": "groceries", "recognised_device": "Recognised mobile device"}},
            "risk_signals": signals,
            "decision": {"outcome": outcome, "reason": explanation, "policy": "0–1 points: APPROVED; 2–4: REVIEW REQUIRED; 5–10: DECLINED"},
            "processing_time_ms": duration,
            "investigation": events,
            "created_at": now.isoformat(),
        }

    def simulate(self, session_id: str, idempotency_key: str, payload: Any) -> dict[str, Any]:
        started = time.perf_counter()
        events = [self._event("payment_initiated", "Synthetic payment submitted to the Obscura demo."),
                  self._event("transaction_received", "The backend received the transaction fields.")]
        txn = validate_transaction(payload)
        events.append(self._event("input_validated", "Required fields and allowed values passed server-side validation."))
        if not isinstance(idempotency_key, str) or not IDEMPOTENCY_RE.fullmatch(idempotency_key):
            raise SimulationError(400, "A valid Idempotency-Key is required.")
        digest = hashlib.sha256(json.dumps(txn, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.lock:
            state = self._session(session_id)
            self._rate_limit(state)
            existing = state["idempotency"].get(idempotency_key)
            if existing:
                if existing["digest"] != digest:
                    raise SimulationError(409, "This Idempotency-Key was already used with different transaction fields.")
                result = deepcopy(state["transactions"][existing["transaction_id"]]["response"])
                result["idempotent_replay"] = True
                return result
            if len(state["transactions"]) >= self.max_transactions:
                raise SimulationError(429, "This demo session reached its transaction history limit. Reset it to start a new session.")
            result = self._evaluate(txn, state, events, started)
            result["idempotent_replay"] = False
            state["transactions"][result["transaction_id"]] = {"created_epoch": time.time(), "input": txn, "response": deepcopy(result)}
            state["idempotency"][idempotency_key] = {"digest": digest, "transaction_id": result["transaction_id"]}
            return result

    def get_transaction(self, session_id: str, transaction_id: str) -> dict[str, Any]:
        with self.lock:
            state = self._session(session_id, create=False)
            row = state["transactions"].get(transaction_id)
            if row is None:
                raise SimulationError(404, "Transaction was not found in this demo session.")
            return deepcopy(row["response"])

    def session_transactions(self, session_id: str) -> list[dict[str, Any]]:
        with self.lock:
            state = self._session(session_id)
            return [deepcopy(row["response"]) for row in reversed(state["transactions"].values())]

    def replay(self, session_id: str, transaction_id: str) -> dict[str, Any]:
        # Return the original frozen evaluation; replay cannot manufacture a new decision.
        result = self.get_transaction(session_id, transaction_id)
        result["replayed"] = True
        result["investigation"] = result["investigation"] + [self._event("replayed", "Displayed the original stored evaluation; no new evaluation was run.")]
        return result

    def reset(self, session_id: str) -> dict[str, Any]:
        with self.lock:
            state = self._session(session_id)
            removed = len(state["transactions"])
            state["transactions"].clear()
            state["idempotency"].clear()
            state["requests"].clear()
            return {"status": "reset", "transactions_cleared": removed}
