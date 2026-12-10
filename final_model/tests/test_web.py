"""Web interface (FR-15, NFR-08). Uses the fake encoder from test_service, so
it runs in CI without PyTorch; the real model is covered by test_model_artifact."""

import base64

import cv2
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from test_service import FakeEncoder, head_favouring  # noqa: E402

from dermascan import metadata as md  # noqa: E402
from dermascan import screening  # noqa: E402
from dermascan.service import ScreeningService  # noqa: E402
from dermascan.web import MAX_IMAGE_BYTES, BadImage, create_app, decode_image  # noqa: E402


def as_data_url(path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


@pytest.fixture
def scc_url(sample_index):
    from conftest import SAMPLES
    return as_data_url(SAMPLES / "scc_1.jpg")


@pytest.fixture
def blurred_url():
    from conftest import SAMPLES
    return as_data_url(SAMPLES / "quality_test_blurred.jpg")


def make_client(tmp_path, code="SCC", factory=None):
    factory = factory or (lambda: ScreeningService(head_favouring(code), FakeEncoder(),
                                                   reports_folder=tmp_path))
    app = create_app(factory, load_in_background=False, reports_folder=tmp_path)
    return TestClient(app)


def form(**kw):
    f = md.empty_form()
    f.update(age=80, region="Face")
    f["symptoms"]["grew"] = md.YES
    f.update(kw)
    return f


def test_page_and_health(tmp_path):
    with make_client(tmp_path) as client:
        page = client.get("/")
        assert page.status_code == 200 and "DermaScanAI" in page.text
        health = client.get("/api/health").json()
        assert health["ready"] is True and health["model_version"] == "test"


def test_options_match_the_form_schema(tmp_path):
    with make_client(tmp_path) as client:
        o = client.get("/api/options").json()
    assert o["regions"] == md.REGIONS
    assert [s["key"] for s in o["symptoms"]] == [k for k, _ in md.SYMPTOMS]
    assert set(o["classes"]) == {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}


def test_quality_check_on_a_real_photo(tmp_path, scc_url):
    with make_client(tmp_path) as client:
        r = client.post("/api/quality", json={"image": scc_url}).json()
    assert r["usable"] is True
    assert r["photo"].startswith("data:image/jpeg") and r["enhanced"].startswith("data:image/jpeg")
    assert {c["name"] for c in r["quality"]["checks"]} >= {"Sharpness", "Resolution"}


def test_blurred_photo_is_flagged_by_the_quality_check(tmp_path, blurred_url):
    with make_client(tmp_path) as client:
        r = client.post("/api/quality", json={"image": blurred_url}).json()
    assert r["usable"] is False


def test_scc_screening_end_to_end(tmp_path, scc_url):
    with make_client(tmp_path) as client:
        r = client.post("/api/screen", json={"image": scc_url, "form": form()})
        assert r.status_code == 200
        res = r.json()
        assert res["level"] == screening.HIGH and res["rule"] == 1
        assert res["heatmap"].startswith("data:image/jpeg") and res["heatmap_class"] == "SCC"
        assert abs(sum(p["p"] for p in res["probabilities"]) - 1) < 1e-6
        # saved, listed in history, thumbnail served
        hist = client.get("/api/reports").json()
        assert [h["id"] for h in hist] == [res["report_id"]]
        full = client.get(f"/api/reports/{res['report_id']}").json()
        assert full["level"] == screening.HIGH
        thumb = client.get(f"/api/reports/{res['report_id']}/thumbnail")
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"


def test_web_gives_the_same_answer_as_the_service(tmp_path, scc_url, scc_photo):
    service = ScreeningService(head_favouring("NEV"), FakeEncoder(), reports_folder=tmp_path)
    direct = service.screen(scc_photo, form(), save=False)
    with make_client(tmp_path, factory=lambda: service) as client:
        res = client.post("/api/screen", json={"image": scc_url, "form": form()}).json()
    assert res["level"] == direct.decision.level and res["rule"] == direct.decision.rule
    for p in res["probabilities"]:
        assert p["p"] == pytest.approx(direct.probabilities[p["code"]], abs=1e-9)


def test_rejected_photo_is_not_screened_or_saved(tmp_path, blurred_url):
    enc = FakeEncoder()
    factory = lambda: ScreeningService(head_favouring("SCC"), enc, reports_folder=tmp_path)  # noqa: E731
    with make_client(tmp_path, factory=factory) as client:
        r = client.post("/api/screen", json={"image": blurred_url, "form": form()})
        assert r.status_code == 422 and r.json()["detail"]["kind"] == "photo"
        assert client.get("/api/reports").json() == []
    assert enc.calls == 0


@pytest.mark.parametrize("bad, problem", [
    ({"age": 150}, "Age"),
    ({"region": "Moon"}, "region"),
])
def test_invalid_form_gets_a_reason(tmp_path, scc_url, bad, problem):
    with make_client(tmp_path) as client:
        r = client.post("/api/screen", json={"image": scc_url, "form": form(**bad)})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["kind"] == "form" and any(problem in p for p in detail["problems"])


def test_unanswered_form_is_accepted(tmp_path, scc_url):
    with make_client(tmp_path) as client:
        r = client.post("/api/screen", json={"image": scc_url, "form": md.empty_form()})
    assert r.status_code == 200 and r.json()["missing_answers"] == 2 + len(md.SYMPTOMS)


@pytest.mark.parametrize("payload", [
    "data:text/plain;base64," + base64.b64encode(b"not an image").decode(),
    "this is not base64!!",
    "",
])
def test_unreadable_upload_is_a_400_not_a_crash(tmp_path, payload):
    with make_client(tmp_path) as client:
        assert client.post("/api/quality", json={"image": payload}).status_code == 400
        assert client.post("/api/screen", json={"image": payload, "form": form()}).status_code == 400


def test_oversized_upload_is_refused():
    with pytest.raises(BadImage, match="12 MB"):
        decode_image("A" * (MAX_IMAGE_BYTES * 4 // 3 + 100))


def test_decode_accepts_png_and_bare_base64():
    img = np.zeros((300, 300, 3), np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    out = decode_image(base64.b64encode(buf.tobytes()).decode())
    assert out.shape == (300, 300, 3)


def test_model_still_loading_gives_503(tmp_path, scc_url):
    app = create_app(lambda: None, load_in_background=False, reports_folder=tmp_path)
    app.state.holder.service = None        # simulate: not loaded yet
    with TestClient(app) as client:
        app.state.holder.service = None
        r = client.post("/api/screen", json={"image": scc_url, "form": form()})
    assert r.status_code == 503


def test_model_load_failure_is_reported(tmp_path, scc_url):
    def broken():
        raise RuntimeError("weights missing")
    app = create_app(broken, load_in_background=False, reports_folder=tmp_path)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["ready"] is False and "weights missing" in h["error"]
        r = client.post("/api/screen", json={"image": scc_url, "form": form()})
        assert r.status_code == 503 and "weights missing" in r.json()["detail"]


@pytest.mark.parametrize("rid", ["../secrets", "DSA-..-x", "x.json", "DSA-20260101-000000/../../a"])
def test_report_ids_are_validated(tmp_path, rid):
    with make_client(tmp_path) as client:
        assert client.get(f"/api/reports/{rid}").status_code == 404
        assert client.get(f"/api/reports/{rid}/thumbnail").status_code == 404
