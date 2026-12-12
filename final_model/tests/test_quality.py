"""Quality gate (FR-02, FR-03). Each test names the requirement it verifies."""

import cv2
import numpy as np
import pytest

from dermascan import quality
from dermascan.enhance import resize_to_work


def statuses(report):
    return {c.name: c.status for c in report.checks}


def test_real_scc_photo_passes(scc_photo):
    """FR-02: a usable PAD-UFES-20 photo is accepted."""
    report = quality.assess(scc_photo)
    assert report.usable
    assert report.status == quality.PASS


def test_blurred_photo_is_rejected(scc_photo):
    """FR-03: a blurred photo is blocked before any prediction."""
    blurred = cv2.GaussianBlur(resize_to_work(scc_photo), (25, 25), 0)
    report = quality.assess(blurred)
    assert statuses(report)["Sharpness"] == quality.FAIL
    assert not report.usable


def test_dark_photo_is_rejected(textured_image):
    """FR-03: an underexposed photo is blocked with retake advice."""
    dark = (textured_image * 0.2).astype(np.uint8)
    report = quality.assess(dark)
    check = next(c for c in report.checks if c.name == "Exposure")
    assert check.status == quality.FAIL
    assert "dark" in check.advice.lower()


def test_washed_out_photo_is_rejected(textured_image):
    """FR-03: an overexposed (flash) photo is blocked."""
    bright = cv2.convertScaleAbs(textured_image, alpha=1.0, beta=150)
    assert statuses(quality.assess(bright))["Exposure"] == quality.FAIL


def test_tiny_image_is_rejected(textured_image):
    """FR-03: a thumbnail or screenshot crop is too small to analyse."""
    tiny = cv2.resize(textured_image, (150, 150))
    assert statuses(quality.assess(tiny))["Resolution"] == quality.FAIL


def test_low_resolution_only_warns(textured_image):
    """FR-02: between 224 and 350 px the user may continue, with a warning."""
    small = cv2.resize(textured_image, (300, 300))
    report = quality.assess(small)
    assert statuses(report)["Resolution"] == quality.WARN
    assert report.usable


def test_every_failure_comes_with_advice(textured_image):
    """FR-03: the user is always told how to retake the photo."""
    bad = cv2.GaussianBlur((textured_image * 0.2).astype(np.uint8), (31, 31), 0)
    report = quality.assess(bad)
    for check in report.checks:
        if check.status != quality.PASS:
            assert check.advice


@pytest.mark.parametrize("bad_input", [
    np.zeros((0, 0, 3), np.uint8),          # empty
    np.zeros((400, 400), np.uint8),         # greyscale, no colour channels
    np.zeros((400, 400, 4), np.uint8),      # RGBA
    np.zeros((400, 400, 3), np.float32),    # wrong pixel type
    "not an image",
])
def test_invalid_input_raises(bad_input):
    """Edge case: corrupt uploads fail loudly instead of being 'assessed'."""
    with pytest.raises(ValueError):
        quality.assess(bad_input)


def test_report_serialises(scc_photo):
    """FR-09: the quality result is stored with the report."""
    data = quality.assess(scc_photo).as_dict()
    assert data["status"] in {quality.PASS, quality.WARN, quality.FAIL}
    assert {c["name"] for c in data["checks"]} == {"Sharpness", "Exposure", "Resolution", "Skin content", "Face / selfie", "Lesion visible"}
