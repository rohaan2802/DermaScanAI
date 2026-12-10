import cv2, numpy as np
from app import quality


def test_sharp_photo_passes(lesion):
    assert quality.check(lesion)["checks"]["sharpness"]["status"] in ("PASS", "WARN")


def test_heavy_blur_fails(lesion):
    blurred = cv2.GaussianBlur(lesion, (0, 0), 12)
    r = quality.check(blurred)
    assert r["checks"]["sharpness"]["status"] == "FAIL" and r["overall"] == "FAIL"
    assert any("steady" in a for a in r["advice"])


def test_dark_photo_fails(lesion):
    r = quality.check((lesion * 0.1).astype(np.uint8))
    assert r["checks"]["exposure"]["status"] == "FAIL"


def test_overexposed_photo(lesion):
    r = quality.check(np.full_like(lesion, 250))
    assert r["checks"]["exposure"]["status"] == "FAIL"


def test_tiny_image_fails_resolution(lesion):
    r = quality.check(cv2.resize(lesion, (100, 100)))
    assert r["checks"]["resolution"]["status"] == "FAIL"
