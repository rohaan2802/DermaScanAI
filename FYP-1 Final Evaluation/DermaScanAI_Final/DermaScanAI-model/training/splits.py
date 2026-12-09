"""Patient-level data splits (NFR-06).

PAD-UFES-20 has 2,298 images of 1,641 lesions from 1,373 patients: the same
lesion is often photographed more than once. If images were split at random,
photos of one lesion would land in both training and test, and the test score
would partly measure recognising a lesion the model has already seen. Every
split here is grouped by patient, so no patient ever appears on both sides.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


class LeakageError(AssertionError):
    """A patient appears on both sides of a split."""


def check_no_leak(groups, idx_a, idx_b) -> None:
    groups = np.asarray(groups)
    shared = set(groups[idx_a]) & set(groups[idx_b])
    if shared:
        raise LeakageError(f"{len(shared)} patient(s) on both sides, e.g. {sorted(shared)[:3]}")


def patient_holdout(labels, groups, n_splits: int = 5, seed: int = 42):
    """Hold out roughly 1/n_splits of patients as the final test set.

    Stratified by diagnosis so the rare classes (SCC, MEL) appear in the test
    set in about their overall proportion. Returns (dev_idx, test_idx).
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    check_no_leak(groups, dev_idx, test_idx)
    return dev_idx, test_idx


def cv_folds(labels, groups, n_splits: int = 5, seed: int = 42):
    """Patient-grouped, label-stratified cross-validation folds."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    for train_idx, val_idx in folds:
        check_no_leak(groups, train_idx, val_idx)
    return folds
