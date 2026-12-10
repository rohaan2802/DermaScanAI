"""The core module end to end (FR-01..FR-09), with a fake encoder so it runs
in CI without PyTorch. tests/test_model_artifact.py checks the real model."""

import cv2
import numpy as np
import pytest

from dermascan import enhance, quality, reports, screening
from dermascan import metadata as md
from dermascan.model import CLASSES, HeadModel
from dermascan.service import PhotoRejected, ScreeningService

DIM = 8


class FakeEncoder:
    """Deterministic stand-in for the ViT: embedding = channel statistics."""

    ready = True

    def __init__(self):
        self.calls = 0

    def embed(self, rgb_images):
        self.calls += 1
        self.last_batch = len(rgb_images)
        out = []
        for rgb in rgb_images:
            f = rgb.reshape(-1, 3).astype(float) / 255.0
            out.append(np.r_[f.mean(0), f.std(0), f.min(), f.max()])
        return np.array(out, np.float32)

    def gradcam(self, rgb, head, meta_vec, class_code):
        assert class_code in head.classes
        return np.zeros((14, 14))


def head_favouring(code: str, variant="original") -> HeadModel:
    """A head whose intercept makes `code` the most likely class."""
    nf = DIM + md.N_FEATURES
    intercept = np.full(len(CLASSES), -3.0)
    intercept[CLASSES.index(code)] = 3.0
    return HeadModel(classes=list(CLASSES), image_dim=DIM, meta_names=list(md.FEATURE_NAMES),
                     mean=np.zeros(nf), scale=np.ones(nf),
                     coef=np.zeros((len(CLASSES), nf)), intercept=intercept,
                     scc_threshold=0.3, image_variant=variant, version="test")


@pytest.fixture
def form():
    f = md.empty_form()
    f.update(age=80, region="Face")
    f["symptoms"]["grew"] = md.YES
    return f


def test_scc_photo_is_screened_and_saved(tmp_home, scc_photo, form):
    service = ScreeningService(head_favouring("SCC"), FakeEncoder())
    result = service.screen(scc_photo, form)
    assert result.decision.level == screening.HIGH
    assert result.decision.rule == 1
    assert result.heatmap_class == "SCC" and result.heatmap.shape == (14, 14)
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    saved = reports.list_reports()
    assert saved[0]["id"] == result.report_id
    assert saved[0]["details"]["age"] == 80


def test_blurred_photo_is_rejected_before_the_model_runs(tmp_home, scc_photo, form):
    encoder = FakeEncoder()
    service = ScreeningService(head_favouring("SCC"), encoder)
    blurred = cv2.GaussianBlur(scc_photo, (41, 41), 0)
    with pytest.raises(PhotoRejected) as info:
        service.screen(blurred, form)
    assert info.value.quality.status == quality.FAIL
    assert encoder.calls == 0                       # the model never saw it
    assert reports.list_reports() == []             # nothing saved


def test_invalid_form_is_rejected(tmp_home, scc_photo, form):
    form["age"] = 400
    with pytest.raises(ValueError, match="Age"):
        ScreeningService(head_favouring("NEV"), FakeEncoder()).screen(scc_photo, form)


def test_benign_result_is_low_risk(tmp_home, scc_photo, form):
    result = ScreeningService(head_favouring("NEV"), FakeEncoder()).screen(scc_photo, form)
    assert result.decision.level == screening.LOW


def test_ak_result_is_referred_not_reassured(tmp_home, scc_photo, form):
    result = ScreeningService(head_favouring("ACK"), FakeEncoder()).screen(scc_photo, form)
    assert result.decision.level == screening.REVIEW


def test_enhanced_model_gets_enhanced_input(tmp_home, scc_photo, form):
    service = ScreeningService(head_favouring("NEV", "enhanced"), FakeEncoder())
    result = service.screen(scc_photo, form, save=False)
    assert not np.array_equal(result.model_image, result.work_image)
    assert result.report_id is None


def test_report_contains_no_identifiers(tmp_home, scc_photo, form):
    ScreeningService(head_favouring("SCC"), FakeEncoder()).screen(scc_photo, form)
    rec = reports.list_reports()[0]
    flat = str(rec).lower()
    for word in ("patient_id", "lesion_id", "img_id", "phone", "email"):
        assert word not in flat


def test_image_model_without_encoder_is_refused():
    with pytest.raises(ValueError):
        ScreeningService(head_favouring("NEV"), encoder=None)


def test_cli_rejects_invalid_details(tmp_home, capsys):
    from dermascan.cli import main
    assert main(["screen", "samples/scc_1.jpg", "--age", "400"]) == 2
    assert "Age" in capsys.readouterr().err


def test_model_trained_on_views_is_averaged_over_them(tmp_home, scc_photo, form):
    """Iteration 2: one encoder call with every view; probabilities are their mean."""
    rng = np.random.default_rng(0)
    nf = DIM + len(md.FILLED_FEATURE_NAMES)
    head = HeadModel(classes=list(CLASSES), image_dim=DIM,
                     meta_names=list(md.FILLED_FEATURE_NAMES), mean=np.zeros(nf),
                     scale=np.ones(nf), coef=rng.normal(size=(len(CLASSES), nf)),
                     intercept=np.zeros(len(CLASSES)), scc_threshold=0.3,
                     unknown_fill=dict.fromkeys(md.FILLED_FEATURE_NAMES, 0.2),
                     tta_views=list(enhance.VIEWS), version="test")
    enc = FakeEncoder()
    result = ScreeningService(head, enc).screen(scc_photo, form, save=False)
    assert enc.calls == 1 and enc.last_batch == len(enhance.VIEWS)
    rgb = enhance.bgr_to_rgb(enhance.resize_to_work(scc_photo))
    expected = head.predict_views(FakeEncoder().embed(enhance.views(rgb, head.tta_views)),
                                  md.encode(form)[0])
    assert result.probabilities == pytest.approx(expected)
    single = head.predict(FakeEncoder().embed([rgb])[0], md.encode(form)[0])
    assert result.probabilities != pytest.approx(single)      # the views really changed it
