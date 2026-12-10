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


def test_non_skin_object_fails_skin_content():
    # uniform vivid blue "object" — not flesh tones
    img = np.full((400, 400, 3), (220, 60, 20), dtype=np.uint8)
    r = quality.check(img)
    assert r["checks"]["skin_content"]["status"] == "FAIL"
    assert r["overall"] == "FAIL"
    assert any("skin lesion" in a.lower() or "not look like" in a.lower() for a in r["advice"])


def test_non_skin_coffee_demo_fails():
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "..", "demo_images", "21_non_skin_coffee_cup_skimage.png")
    p = os.path.normpath(p)
    if not os.path.exists(p):
        import pytest
        pytest.skip("demo coffee image missing")
    r = quality.check(cv2.imread(p))
    assert r["checks"]["skin_content"]["status"] == "FAIL"
    assert r["overall"] == "FAIL"


def test_skin_like_lesion_passes_skin_content(lesion):
    r = quality.check(lesion)
    assert r["checks"]["skin_content"]["status"] in ("PASS", "WARN")
