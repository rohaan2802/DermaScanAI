from fastapi.testclient import TestClient
import cv2, json
from app.main import app
from tests.conftest import encode

c = TestClient(app)


def test_health():
    r = c.get("/api/health"); assert r.status_code == 200 and r.json()["status"] == "ok"


def test_screen_full_flow(lesion):
    r = c.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")},
               data={"patient": json.dumps({"age": 70, "region": "FACE"})})
    assert r.status_code == 200
    j = r.json()
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-3
    assert j["referral"]["level"] in ("LOW", "UNCERTAIN", "HIGH")
    assert j["gradcam"].startswith("data:image/jpeg")
    assert "does not diagnose" in j["disclaimer"]
    assert c.get(f"/api/reports/{j['report_id']}").status_code == 200
    assert c.delete(f"/api/reports/{j['report_id']}").status_code == 200


def test_blurred_photo_is_rejected_before_model(lesion):
    r = c.post("/api/screen", files={"image": ("a.png", encode(cv2.GaussianBlur(lesion, (0, 0), 12)), "image/png")})
    assert r.json()["referral"]["level"] == "RETAKE" and "probabilities" not in r.json()


def test_not_an_image():
    r = c.post("/api/screen", files={"image": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_bad_patient_json(lesion):
    r = c.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")}, data={"patient": json.dumps({"age": -5})})
    assert r.status_code == 422


def test_enhance_endpoint(lesion):
    r = c.post("/api/enhance", files={"image": ("a.png", encode(lesion), "image/png")}, data={"technique": "clahe"})
    assert r.status_code == 200
    assert c.post("/api/enhance", files={"image": ("a.png", encode(lesion), "image/png")}, data={"technique": "x"}).status_code == 400


def test_too_large_upload():
    r = c.post("/api/screen", files={"image": ("big.jpg", b"\0" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert r.status_code == 413


def test_report_list_and_unknown_id():
    assert c.get("/api/reports").status_code == 200
    assert c.get("/api/reports/doesnotexist").status_code == 404
    assert c.delete("/api/reports/doesnotexist").status_code == 404
