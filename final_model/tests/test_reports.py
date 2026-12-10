"""Report history (FR-09) and de-identification (NFR-04)."""

from datetime import datetime

import numpy as np
import pytest

from dermascan import reports


@pytest.fixture
def image():
    return np.full((600, 400, 3), 128, np.uint8)


def test_save_and_list_round_trip(tmp_home, image):
    rid = reports.save({"level": "High risk", "confidence": 0.9}, image)
    saved = reports.list_reports()
    assert len(saved) == 1
    assert saved[0]["id"] == rid
    assert saved[0]["level"] == "High risk"
    assert reports.thumbnail_path(rid).is_file()


def test_report_id_is_derived_from_time_not_identity(tmp_home, image):
    rid = reports.save({}, image, now=datetime(2026, 10, 16, 9, 30, 5))
    assert rid == "DSA-20261016-093005"


def test_same_second_screenings_get_unique_ids(tmp_home, image):
    t = datetime(2026, 10, 16, 9, 30, 5)
    ids = {reports.save({}, image, now=t) for _ in range(3)}
    assert len(ids) == 3


@pytest.mark.parametrize("record", [
    {"name": "Ali Khan"},
    {"details": {"name": "Ali Khan"}},
    {"details": {"phone": "0300-0000000"}},
    {"source": {"patient_id": "PAT_1516"}},
    {"history": [{"email": "x@y.com"}]},
])
def test_identifying_fields_are_refused(tmp_home, image, record):
    """NFR-04: nothing that identifies a person can be written to disk."""
    with pytest.raises(reports.IdentifyingDataError):
        reports.save(record, image)
    assert reports.list_reports() == []


def test_thumbnail_is_downscaled(tmp_home):
    from dermascan.enhance import load_image
    rid = reports.save({}, np.zeros((2000, 1000, 3), np.uint8))
    thumb = load_image(reports.thumbnail_path(rid))
    assert max(thumb.shape[:2]) <= 256


def test_corrupt_report_file_is_skipped(tmp_home, image):
    reports.save({"level": "Low risk"}, image)
    (tmp_home / "reports" / "DSA-broken.json").write_text("{not json")
    assert len(reports.list_reports()) == 1


def test_newest_first(tmp_home, image):
    reports.save({"n": 1}, image, now=datetime(2026, 1, 1, 10, 0, 0))
    reports.save({"n": 2}, image, now=datetime(2026, 1, 2, 10, 0, 0))
    assert [r["n"] for r in reports.list_reports()] == [2, 1]


def test_ordinary_name_fields_are_allowed(tmp_home, image):
    """A quality check's 'name' (e.g. Sharpness) is not personal data."""
    rid = reports.save({"quality": {"checks": [{"name": "Sharpness"}]}}, image)
    assert reports.list_reports()[0]["id"] == rid
