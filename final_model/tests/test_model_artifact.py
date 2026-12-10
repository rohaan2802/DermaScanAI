"""The committed, trained model (FR-06, NFR-03). Runs in CI on every push.

Uses pre-computed embeddings of the bundled sample photos
(tests/fixtures/sample_embeddings.npz, made by scripts/make_test_fixtures.py),
so the real head is tested on real image features without PyTorch.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from dermascan import metadata, screening
from dermascan.model import CLASSES, HeadModel

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sample_embeddings.npz"


@pytest.fixture(scope="module")
def head():
    return HeadModel.load(ROOT / "models" / "scc_head.json")


def predict_like_the_app(head, z, i, meta):
    """Same inputs ScreeningService.screen() gives the head for sample i."""
    meta = meta if head.uses_metadata else None
    if head.tta_views:
        names = [str(v) for v in z["view_names"]]
        return head.predict_views(z["views"][i][[names.index(v) for v in head.tta_views]], meta)
    return head.predict(z[head.image_variant][i], meta)


@pytest.fixture(scope="module")
def samples(head):
    z = np.load(FIXTURE, allow_pickle=False)
    index = {r["file"]: r for r in
             json.loads((ROOT / "samples" / "samples_index.json").read_text("utf-8"))}
    out = []
    for i, name in enumerate(z["files"]):
        rec = index[str(name)]
        meta = metadata.encode(metadata.from_sample(rec))[0]
        out.append((rec, predict_like_the_app(head, z, i, meta)))
    return out


def test_model_loads_and_is_consistent(head):
    head.check()
    assert head.classes == CLASSES
    assert head.uses_image and head.uses_metadata
    # the app always encodes the form the same way; the head maps it to its inputs
    expected = metadata.FILLED_FEATURE_NAMES if head.unknown_fill else metadata.FEATURE_NAMES
    assert head.meta_names == expected


def test_fill_values_are_training_averages(head):
    if not head.unknown_fill:
        pytest.skip("model flags unknown answers")
    fill = head.unknown_fill
    metadata.check_fill(fill)
    assert 0.4 < fill["age_scaled"] < 0.8                  # mean age of a skin clinic
    regions = sum(fill[f"region={r}"] for r in metadata.REGIONS)
    assert regions == pytest.approx(1.0, abs=1e-6)         # shares of each region
    assert all(0.0 < fill[f"{k}=yes"] < 1.0 for k, _ in metadata.SYMPTOMS)


def test_a_skipped_age_no_longer_lowers_cancer_risk(head, samples):
    """Bug found in iteration 2: a blank age used to be read as age 0."""
    z = np.load(FIXTURE, allow_pickle=False)
    for i, (rec, _) in enumerate(samples):
        if rec["label"] not in ("SCC", "BCC", "MEL"):
            continue
        form = metadata.from_sample(rec)
        form["age"] = None
        blank_age = predict_like_the_app(head, z, i, metadata.encode(form)[0])
        assert screening.decide(blank_age, head.scc_threshold).level != screening.LOW, rec["file"]


def test_fixture_has_every_view_the_model_averages_over(head):
    z = np.load(FIXTURE, allow_pickle=False)
    if head.tta_views:
        assert set(head.tta_views) <= {str(v) for v in z["view_names"]}


def test_model_was_trained_on_patient_level_split(head):
    info = head.info
    assert info["dataset"].startswith("PAD-UFES-20")
    assert info["n_test_images"] > 300 and info["n_test_scc"] >= 25


def test_recorded_results_meet_acceptance_floors(head):
    """NFR-03: a retrained model that gets less safe fails CI."""
    test, floor = head.info["test"], head.info["acceptance"]
    assert test["scc_alert_recall"] >= floor["scc_alert_recall_min"]
    assert test["false_reassurance_cancer"] <= floor["false_reassurance_cancer_max"]


def test_model_beats_the_poc_stand_in_on_scc(head):
    assert head.info["test"]["scc_recall"] > head.info["stand_in_test"]["scc_recall"]


def test_fixture_matches_the_bundled_samples(samples):
    labels = [rec["label"] for rec, _ in samples]
    assert labels.count("SCC") >= 2


def test_no_cancer_sample_is_told_low_risk(head, samples):
    """Safety check on real held-out photos: cancers are never reassured."""
    for rec, probs in samples:
        if rec["label"] in ("SCC", "BCC", "MEL"):
            d = screening.decide(probs, head.scc_threshold)
            assert d.level != screening.LOW, rec["file"]


def test_metadata_changes_the_answer(head, samples):
    """The symptoms are really used: answering them moves P(SCC)."""
    z = np.load(FIXTURE, allow_pickle=False)
    blank = metadata.encode(metadata.empty_form())[0]
    form = metadata.empty_form()
    form.update(age=80, region="Face")
    form["symptoms"].update(grew="Yes", bleed="Yes", elevation="Yes", hurt="Yes")
    answered = metadata.encode(form)[0]
    assert (predict_like_the_app(head, z, 0, answered)["SCC"]
            != pytest.approx(predict_like_the_app(head, z, 0, blank)["SCC"]))
