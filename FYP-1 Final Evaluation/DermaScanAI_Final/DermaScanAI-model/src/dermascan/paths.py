"""Where the app finds its models, samples and saved reports.

One place decides this, so the source checkout, the test suite and the
packaged .exe all agree. Set DERMASCAN_HOME to point everything elsewhere
(the tests do this to write reports into a temporary folder).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    env = os.environ.get("DERMASCAN_HOME")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):          # PyInstaller build: next to the .exe
        return Path(sys.executable).parent
    return Path(__file__).resolve().parents[2]  # src/dermascan/paths.py -> repo root


def models_dir() -> Path:
    """Trained classifier head, committed to the repo (a small JSON file)."""
    return app_root() / "models"


def encoder_cache_dir() -> Path:
    """Hugging Face cache holding the pretrained image encoder (not committed)."""
    return Path(os.environ.get("DERMASCAN_ENCODER_CACHE", app_root() / "model_cache"))


def samples_dir() -> Path:
    return app_root() / "samples"


def reports_dir() -> Path:
    return app_root() / "reports"
