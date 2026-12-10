"""Upload edge cases found while auditing the API (an empty upload used to return HTTP 500)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import encode

c = TestClient(app)


@pytest.mark.parametrize("path", ["/api/quality", "/api/screen", "/api/enhance"])
def test_empty_upload_is_a_client_error(path):
    r = c.post(path, files={"image": ("empty.png", b"", "image/png")})
    assert r.status_code == 400
    assert "Empty upload" in r.json()["detail"]


@pytest.mark.parametrize("patient", ["[1, 2]", '"FACE"', "42", "not json"])
def test_patient_details_must_be_a_json_object(lesion, patient):
    r = c.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")}, data={"patient": patient})
    assert r.status_code == 422
    assert r.json()["detail"].startswith("bad patient details")


def test_unknown_patient_region_is_kept_out_of_flags(lesion):
    r = c.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")},
               data={"patient": json.dumps({"age": 40, "region": "MOON"}), "save": "false"})
    assert r.status_code == 200
    assert "sun-exposed site" not in r.json()["patient_flags"]
    assert "report_id" not in r.json()
