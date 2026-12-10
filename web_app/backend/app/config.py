"""Runtime settings, read once from environment variables.

| Variable              | Default                 | Meaning                                              |
|-----------------------|-------------------------|------------------------------------------------------|
| DERMA_LOG_LEVEL       | INFO                    | log level for the app and the request log            |
| DERMA_MAX_UPLOAD_MB   | 10                      | largest accepted photo in MB                         |
| DERMA_BACKEND         | onnx                    | onnx (no torch) or torch                             |
| DERMA_WEIGHTS         | backend/weights/model.pt| model.pt path; model.onnx + head.npz sit beside it   |
| DERMA_DB              | backend/reports.db      | SQLite file for saved reports                        |
| DERMA_ALLOW_UNTRAINED | unset                   | 1 = allow random weights (tests only)                |
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

APP_VERSION = "0.2.1"
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class Settings:
    log_level: str
    max_upload_mb: float
    backend: str
    weights: str

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        value = float(raw) if raw else default
    except ValueError:
        logging.getLogger("dermascan").warning("%s=%r is not a number, using %s", name, raw, default)
        return default
    return value if value > 0 else default


def load() -> Settings:
    """Read the settings from the environment (called at import and again by tests)."""
    level = os.environ.get("DERMA_LOG_LEVEL", "INFO").upper()
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        level = "INFO"
    backend = os.environ.get("DERMA_BACKEND", "onnx").lower()
    return Settings(
        log_level=level,
        max_upload_mb=_float("DERMA_MAX_UPLOAD_MB", 10.0),
        backend=backend if backend in ("onnx", "torch") else "onnx",
        weights=os.environ.get("DERMA_WEIGHTS", os.path.join(_BACKEND_DIR, "weights", "model.pt")),
    )


def setup_logging(level: str) -> logging.Logger:
    """Configure the 'dermascan' logger once; uvicorn keeps its own handlers."""
    log = logging.getLogger("dermascan")
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
        log.propagate = False
    log.setLevel(level)
    return log
