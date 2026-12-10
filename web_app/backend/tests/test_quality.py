import cv2, numpy as np, os, tempfile, urllib.request
from app import quality


def test_sharp_photo_passes(lesion):
    assert quality.check(lesion)["checks"]["sharpness"]["status"] in ("PASS", "WARN")


def test_heavy_blur_fails(lesion):
    blurred = cv2.GaussianBlur(lesion, (0, 0), 12)
    r = quality.check(blurred)
    assert r["checks"]["sharpness"]["status"] == "FAIL" and r["overall"] == "FAIL"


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
    img = np.full((400, 400, 3), (220, 60, 20), dtype=np.uint8)
    r = quality.check(img)
    assert r["checks"]["skin_content"]["status"] == "FAIL"
    assert r["overall"] == "FAIL"


def test_non_skin_coffee_demo_fails():
    p = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "demo_images", "21_non_skin_coffee_cup_skimage.png"))
    if not os.path.exists(p):
        import pytest
        pytest.skip("demo coffee image missing")
    r = quality.check(cv2.imread(p))
    assert r["checks"]["skin_content"]["status"] == "FAIL"
    assert r["overall"] == "FAIL"


def test_skin_like_lesion_passes_skin_content(lesion):
    r = quality.check(lesion)
    assert r["checks"]["skin_content"]["status"] in ("PASS", "WARN")


def test_clean_skin_without_lesion_fails():
    rng = np.random.RandomState(0)
    img = np.full((400, 400, 3), (160, 180, 200), dtype=np.uint8)
    img = np.clip(img.astype(np.float32) + rng.randn(400, 400, 3) * 2, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (7, 7), 0)
    r = quality.check(img)
    assert r["checks"]["lesion_visible"]["status"] == "FAIL"
    assert r["overall"] == "FAIL"
    assert any("no clear lesion" in a.lower() for a in r["advice"])


def test_real_lesion_has_visible_lesion(lesion):
    r = quality.check(lesion)
    assert r["checks"]["lesion_visible"]["status"] in ("PASS", "WARN")


def test_face_selfie_gate_with_real_detector_photo():
    url = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg"
    path = os.path.join(tempfile.gettempdir(), "dermascan_lena.jpg")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        try:
            urllib.request.urlretrieve(url, path)
        except Exception:
            import pytest
            pytest.skip("could not fetch face sample")
    img = cv2.imread(path)
    if img is None:
        import pytest
        pytest.skip("face sample unreadable")
    r = quality.check(img)
    assert r["overall"] == "FAIL"
    assert r["checks"]["face_selfie"]["status"] == "FAIL" or r["checks"]["lesion_visible"]["status"] == "FAIL"


def test_lesion_demos_not_rejected_as_face():
    root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "demo_images"))
    if not os.path.isdir(root):
        import pytest
        pytest.skip("demo_images missing")
    for i in range(1, 12):
        matches = [f for f in os.listdir(root) if f.startswith(f"{i:02d}_") and f.endswith(".png")]
        if not matches:
            continue
        r = quality.check(cv2.imread(os.path.join(root, matches[0])))
        assert r["checks"]["face_selfie"]["status"] != "FAIL", matches[0]
        assert r["checks"]["lesion_visible"]["status"] != "FAIL", matches[0]
