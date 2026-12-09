"""Real image encoder (FR-08, NFR-01). Marked `model`: needs PyTorch and the
downloaded weights, so it is skipped in CI and runs locally and in release.yml."""

import os
import time

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from dermascan import enhance, metadata  # noqa: E402
from dermascan.encoder import ENCODER_ID, ImageEncoder  # noqa: E402
from dermascan.model import HeadModel  # noqa: E402

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def encoder():
    enc = ImageEncoder(ENCODER_ID).load()
    if not enc.ready:
        pytest.skip(f"encoder weights not available: {enc.error}")
    return enc


@pytest.fixture(scope="module")
def head():
    return HeadModel.load()


def test_embedding_shape_and_determinism(encoder, scc_photo):
    rgb = enhance.bgr_to_rgb(enhance.resize_to_work(scc_photo))
    a, b = encoder.embed([rgb]), encoder.embed([rgb])
    assert a.shape == (1, 768)
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_gradcam_on_real_photo(encoder, head, scc_photo):
    rgb = enhance.bgr_to_rgb(enhance.resize_to_work(scc_photo))
    meta = metadata.encode(metadata.empty_form())[0]
    cam = encoder.gradcam(rgb, head, meta, "SCC")
    assert cam.shape == (14, 14)
    assert 0.0 <= cam.min() and cam.max() <= 1.0


def test_screening_is_fast_enough(encoder, head, scc_photo, tmp_home):
    """NFR-01: one screening including Grad-CAM in under 3 seconds on CPU.

    The limit is for a laptop CPU. The hosted release runner has 2 cores and
    takes about twice as long with six views, so the release workflow raises
    the limit through DERMASCAN_MAX_SECONDS; the 3 s check runs locally.
    """
    limit = float(os.environ.get("DERMASCAN_MAX_SECONDS", "3.0"))
    from dermascan.service import ScreeningService
    service = ScreeningService(head, encoder)
    service.screen(scc_photo, metadata.empty_form(), save=False)   # warm-up
    t = time.perf_counter()
    service.screen(scc_photo, metadata.empty_form(), save=False)
    assert time.perf_counter() - t < limit
