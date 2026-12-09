import os, sys, tempfile
import numpy as np, cv2, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("DERMA_ALLOW_UNTRAINED", "1")  # pipeline tests run with random weights
os.environ.setdefault("DERMA_DB", os.path.join(tempfile.mkdtemp(), "t.db"))
SAMPLES = os.path.join(os.path.dirname(__file__), "samples")


@pytest.fixture
def lesion():
    p = os.path.join(SAMPLES, "scc_sample.png")
    if os.path.exists(p):
        return cv2.imread(p)
    rng = np.random.RandomState(0)
    img = (rng.rand(400, 400, 3) * 60 + 150).astype(np.uint8)
    cv2.circle(img, (200, 200), 60, (60, 70, 140), -1)
    return img


def encode(img):
    return cv2.imencode(".png", img)[1].tobytes()
