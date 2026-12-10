"""Classifier head maths and persistence (FR-06), without torch or real weights."""

import json

import numpy as np
import pytest

from dermascan import enhance
from dermascan import metadata as md
from dermascan.model import CLASSES, HeadModel


def make_head(image_dim=4, n_meta=3, seed=0):
    rng = np.random.default_rng(seed)
    nf = image_dim + n_meta
    return HeadModel(
        classes=list(CLASSES), image_dim=image_dim,
        meta_names=[f"m{i}" for i in range(n_meta)],
        mean=rng.normal(size=nf), scale=rng.uniform(0.5, 2, size=nf),
        coef=rng.normal(size=(len(CLASSES), nf)), intercept=rng.normal(size=len(CLASSES)),
        scc_threshold=0.3)


def test_probabilities_sum_to_one():
    head = make_head()
    probs = head.predict(np.ones(4), np.zeros(3))
    assert set(probs) == set(CLASSES)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(0 <= p <= 1 for p in probs.values())


def test_matches_a_hand_computed_softmax():
    head = make_head()
    img, meta = np.arange(4.0), np.array([1.0, 0.0, 1.0])
    x = np.concatenate([img, meta])
    logits = ((x - head.mean) / head.scale) @ head.coef.T + head.intercept
    expected = np.exp(logits) / np.exp(logits).sum()
    got = np.array([head.predict(img, meta)[c] for c in CLASSES])
    np.testing.assert_allclose(got, expected, rtol=1e-9)


def test_extreme_inputs_do_not_overflow():
    head = make_head()
    probs = head.predict(np.full(4, 1e6), np.zeros(3))
    assert np.isfinite(list(probs.values())).all()


def test_save_load_round_trip(tmp_path):
    head = make_head()
    path = tmp_path / "head.json"
    head.save(path)
    again = HeadModel.load(path)
    x_img, x_meta = np.linspace(-1, 1, 4), np.array([0.5, 1.0, 0.0])
    assert again.predict(x_img, x_meta) == pytest.approx(head.predict(x_img, x_meta))
    assert json.loads(path.read_text())["scc_threshold"] == 0.3


@pytest.mark.parametrize("image,meta", [
    (np.ones(5), np.zeros(3)),     # wrong embedding size
    (np.ones(4), np.zeros(2)),     # wrong metadata size
    (None, np.zeros(3)),           # missing image
    (np.ones(4), None),            # missing metadata
])
def test_wrong_inputs_are_rejected(image, meta):
    with pytest.raises(ValueError):
        make_head().predict(image, meta)


def test_metadata_only_model_needs_no_image():
    head = make_head(image_dim=0, n_meta=3)
    assert not head.uses_image
    assert sum(head.predict(None, np.ones(3)).values()) == pytest.approx(1.0)


@pytest.mark.parametrize("breakage", ["nan", "shape", "threshold", "no_scc", "scale"])
def test_corrupt_model_files_fail_to_load(tmp_path, breakage):
    d = make_head().to_dict()
    if breakage == "nan":
        d["coef"][0][0] = float("nan")
    elif breakage == "shape":
        d["coef"] = d["coef"][:3]
    elif breakage == "threshold":
        d["scc_threshold"] = 1.5
    elif breakage == "no_scc":
        d["classes"] = [c if c != "SCC" else "XXX" for c in d["classes"]]
    elif breakage == "scale":
        d["scale"][0] = 0.0
    with pytest.raises(ValueError):
        HeadModel.from_dict(d)


# -- iteration 2: unknown fill and view averaging ------------------------------

RATES = md.fill_values(np.stack([md.encode(md.from_sample({"age": 50 + i, "region": r,
                                                            "symptoms": {"grew": "Yes"}}))[0]
                                  for i, r in enumerate(md.REGIONS)]))


def filled_head(**over):
    rng = np.random.default_rng(1)
    nf = 4 + len(md.FILLED_FEATURE_NAMES)
    kw = dict(classes=list(CLASSES), image_dim=4, meta_names=list(md.FILLED_FEATURE_NAMES),
              mean=rng.normal(size=nf), scale=rng.uniform(0.5, 2, size=nf),
              coef=rng.normal(size=(len(CLASSES), nf)), intercept=rng.normal(size=len(CLASSES)),
              scc_threshold=0.3, unknown_fill=dict(RATES), tta_views=list(enhance.VIEWS))
    kw.update(over)
    return HeadModel(**kw)


def test_filled_head_takes_the_form_encoding_directly():
    head = filled_head()
    full = md.encode(md.empty_form())[0]                     # 29 values, as the app makes
    img = np.arange(4.0)
    assert head.predict(img, full) == head.predict(img, md.fill_unknown(full, RATES))


def test_view_average_is_the_mean_of_single_view_predictions():
    head = filled_head()
    embs = np.random.default_rng(2).normal(size=(6, 4))
    meta = md.encode(md.empty_form())[0]
    avg = head.predict_views(embs, meta)
    singles = [head.predict(e, meta) for e in embs]
    for c in CLASSES:
        assert avg[c] == pytest.approx(np.mean([s[c] for s in singles]))
    assert sum(avg.values()) == pytest.approx(1.0)


def test_one_view_average_equals_predict():
    head = make_head()
    img = np.ones(4)
    assert head.predict_views(img[None, :], np.zeros(3)) == pytest.approx(head.predict(img, np.zeros(3)))


def test_view_average_needs_one_row_per_view():
    with pytest.raises(ValueError):
        filled_head().predict_views(np.ones(4), md.encode(md.empty_form())[0])


@pytest.mark.parametrize("over", [
    {"unknown_fill": {**RATES, "grew=yes": 2.0}},
    {"unknown_fill": {"grew=yes": 0.2}},
    {"meta_names": list(md.FEATURE_NAMES)[:21]},
    {"tta_views": ["original", "mirror"]},
])
def test_inconsistent_iteration2_settings_are_rejected(over):
    with pytest.raises(ValueError):
        filled_head(**over).check()


def test_iteration2_settings_survive_save_and_load(tmp_path):
    head = filled_head()
    head.save(tmp_path / "h.json")
    back = HeadModel.load(tmp_path / "h.json")
    assert back.unknown_fill == RATES and back.tta_views == list(enhance.VIEWS)


def test_model_files_from_before_iteration2_still_load(tmp_path):
    d = make_head().to_dict()
    del d["unknown_fill"], d["tta_views"]
    (tmp_path / "old.json").write_text(json.dumps(d), encoding="utf-8")
    old = HeadModel.load(tmp_path / "old.json")
    assert old.unknown_fill == {} and old.tta_views == []
