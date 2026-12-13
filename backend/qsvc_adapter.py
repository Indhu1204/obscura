"""Bridge the dependency-free API to the isolated, compatible QSVC runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys


class QSVCUnavailable(RuntimeError):
    pass


class QSVCAdapter:
    def __init__(self, root: Path | None = None, python: str | None = None):
        self.root = Path(root or Path(__file__).resolve().parents[1])
        configured = python or os.environ.get("OBSCURA_QSVC_PYTHON")
        default = self.root / "obscura_quantum" / ".venv" / "Scripts" / "python.exe"
        self.python = str(configured or (default if default.is_file() else sys.executable))
        self.worker = Path(__file__).with_name("qsvc_worker.py")

    def status(self) -> dict:
        try:
            completed = subprocess.run(
                [self.python, str(self.worker), "--status"], input="", text=True,
                capture_output=True, check=False, timeout=60,
                cwd=self.root, env={**os.environ, "PYTHONNOUSERSITE": "1"},
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise QSVCUnavailable("The compatible isolated QSVC runtime could not be checked.") from exc
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise QSVCUnavailable("QSVC runtime check returned an unreadable response.") from exc
        if completed.returncode or not result.get("ok"):
            raise QSVCUnavailable(result.get("error", "Saved QSVC artifact is unavailable."))
        return {key: result[key] for key in ("status", "model", "classes", "threshold")}

    def infer(self, features: list[list[float]]) -> dict:
        request = json.dumps({"features": features}, allow_nan=False, separators=(",", ":"))
        if len(request.encode("utf-8")) > 2_000_000:
            raise ValueError("QSVC feature batch exceeds the 2 MB request limit.")
        try:
            completed = subprocess.run(
                [self.python, str(self.worker)], input=request, text=True,
                capture_output=True, check=False, timeout=180,
                cwd=self.root, env={**os.environ, "PYTHONNOUSERSITE": "1"},
            )
        except FileNotFoundError as exc:
            raise QSVCUnavailable("The compatible isolated QSVC Python environment is unavailable.") from exc
        except subprocess.TimeoutExpired as exc:
            raise QSVCUnavailable("QSVC statevector inference timed out. Reduce the dataset size and retry.") from exc
        try:
            result = json.loads(completed.stdout)
        except (json.JSONDecodeError, TypeError) as exc:
            detail = completed.stderr.strip()[-600:]
            raise QSVCUnavailable("QSVC worker returned an unreadable response." + (" " + detail if detail else "")) from exc
        if completed.returncode or not result.get("ok"):
            message = result.get("error", "QSVC inference failed.")
            if "integrity check" in message or "artifact" in message or "unavailable" in message:
                raise QSVCUnavailable(message)
            raise ValueError(message)
        return result["result"]
