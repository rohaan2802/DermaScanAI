from fastapi.testclient import TestClient

from app.main import app, get_classifier
from conftest import encode

c = TestClient(app)


def test_demo_mode_without_weights(lesion, monkeypatch):
    monkeypatch.setenv("DERMA_ALLOW_UNTRAINED", "0")
    if get_classifier().trained:
        return
    assert c.get("/api/health").json()["model_loaded"] is False
    j = c.post("/api/screen", files={"image": ("a.png", encode(lesion), "image/png")}).json()
    assert j["referral"]["level"] == "MODEL_NOT_LOADED"
    assert "probabilities" not in j and j["enhanced_image"].startswith("data:image")
