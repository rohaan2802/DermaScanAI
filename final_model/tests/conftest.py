"""Shared fixtures. Nothing here needs torch, model weights or the dataset,
so the whole suite runs in CI on a clean machine in seconds."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "samples"


@pytest.fixture
def sample_index():
    with open(SAMPLES / "samples_index.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def scc_photo():
    """A real, biopsy-proven SCC photo from PAD-UFES-20 (CC-BY, UFES)."""
    from dermascan.enhance import load_image
    return load_image(SAMPLES / "scc_1.jpg")


@pytest.fixture
def textured_image():
    """Synthetic 'skin' with fine texture and a darker lesion: sharp and well lit."""
    rng = np.random.default_rng(0)
    img = np.full((600, 600, 3), (150, 165, 200), np.uint8)
    noise = rng.integers(-35, 35, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.circle(img, (300, 300), 90, (70, 80, 140), -1)
    return img


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    """Point the app's data folders at a temporary directory."""
    monkeypatch.setenv("DERMASCAN_HOME", str(tmp_path))
    return tmp_path
