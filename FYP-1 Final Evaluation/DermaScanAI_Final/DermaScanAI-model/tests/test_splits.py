"""Patient-level splitting (NFR-06) and evaluation metrics (FR-10)."""

import numpy as np
import pytest

from training import metrics as M
from training.splits import LeakageError, check_no_leak, cv_folds, patient_holdout


@pytest.fixture
def toy():
    """300 images from 100 patients (3 photos each), 6 classes, SCC rare."""
    rng = np.random.default_rng(1)
    patients = np.repeat(np.arange(100), 3)
    per_patient = rng.choice(["ACK", "BCC", "NEV", "SEK", "SCC", "MEL"], size=100,
                             p=[0.3, 0.3, 0.15, 0.13, 0.09, 0.03])
    return per_patient[patients], patients.astype(str)


def test_holdout_has_no_shared_patients(toy):
    y, g = toy
    dev, test = patient_holdout(y, g)
    assert not set(g[dev]) & set(g[test])
    assert len(dev) + len(test) == len(y)
    assert 0.12 < len(test) / len(y) < 0.30


def test_cv_folds_have_no_shared_patients_and_cover_everything(toy):
    y, g = toy
    folds = cv_folds(y, g)
    assert len(folds) == 5
    seen = np.concatenate([val for _, val in folds])
    assert sorted(seen) == list(range(len(y)))
    for train, val in folds:
        assert not set(g[train]) & set(g[val])


def test_rare_class_reaches_the_test_set(toy):
    y, g = toy
    _, test = patient_holdout(y, g)
    assert (y[test] == "SCC").sum() > 0


def test_splits_are_reproducible(toy):
    y, g = toy
    a = patient_holdout(y, g, seed=7)[1]
    b = patient_holdout(y, g, seed=7)[1]
    assert np.array_equal(a, b)


def test_leak_check_catches_an_image_level_split():
    """What a naive random split would do with several photos per patient."""
    groups = np.array(["p1", "p1", "p2", "p3"])
    with pytest.raises(LeakageError):
        check_no_leak(groups, [0, 2], [1, 3])


def test_metrics_put_scc_first():
    y = np.array(["SCC", "SCC", "SCC", "SCC", "ACK", "NEV"])
    p = np.array(["SCC", "ACK", "ACK", "BCC", "ACK", "NEV"])
    m = M.classification_metrics(y, p, ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"])
    assert m["scc_recall"] == pytest.approx(0.25)
    assert m["scc_called_ack"] == pytest.approx(0.5)
    assert m["cancer_recall"] == pytest.approx(0.5)     # SCC->SCC and SCC->BCC count


def test_threshold_meets_recall_target():
    rng = np.random.default_rng(0)
    is_scc = np.r_[np.ones(50, bool), np.zeros(450, bool)]
    p = np.r_[rng.uniform(0.2, 0.9, 50), rng.uniform(0.0, 0.5, 450)]
    t = M.threshold_for_recall(is_scc, p, target=0.9)
    assert np.mean(p[is_scc] >= t) >= 0.9
    # and it is the highest such threshold: one step up drops below target
    higher = np.sort(p[is_scc])
    assert np.mean(p[is_scc] >= higher[higher > t][0]) < 0.9


def test_wilson_interval_is_sane():
    lo, hi = M.wilson_interval(36, 40)
    assert lo < 0.9 < hi and 0 <= lo and hi <= 1
    assert M.wilson_interval(0, 0) == (0.0, 0.0)
