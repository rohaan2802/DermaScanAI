"""/api/model-info, /api/health version, the request-timing header and env-based settings."""
from fastapi.testclient import TestClient

from app import config, main, quality, referral
from app.model_common import CLASSES

client = TestClient(main.app)


def test_model_info_reports_classes_and_thresholds():
    r = client.get("/api/model-info")
    assert r.status_code == 200
    d = r.json()
    assert d["app_version"] == config.APP_VERSION
    assert d["model"]["classes"] == CLASSES and d["model"]["backend"] in ("onnx", "torch", "demo")
    assert d["referral"]["scc_threshold"] == referral.SCC_THRESHOLD == 0.20
    assert d["referral"]["cancer_threshold"] == 0.40 and d["referral"]["confidence_gate"] == 0.50
    assert d["referral"]["cancer_classes"] == ["BCC", "MEL", "SCC"] and d["referral"]["precursor_class"] == "ACK"
    assert d["quality_thresholds"] == quality.THRESH
    assert d["limits"]["max_upload_mb"] == main.SETTINGS.max_upload_mb


def test_model_info_matches_health():
    h, m = client.get("/api/health").json(), client.get("/api/model-info").json()
    assert h["version"] == m["app_version"] and h["model"] == m["model"]["arch"]
    assert h["trained"] == m["model"]["trained"]


def test_api_responses_carry_processing_time():
    r = client.get("/api/health")
    assert float(r.headers["X-Process-Time-ms"]) >= 0


def test_backend_name_for_demo_classifier():
    assert main.backend_name(main.DemoClassifier()) == "demo"


def test_settings_defaults(monkeypatch):
    for k in ("DERMA_LOG_LEVEL", "DERMA_MAX_UPLOAD_MB", "DERMA_BACKEND", "DERMA_WEIGHTS"):
        monkeypatch.delenv(k, raising=False)
    s = config.load()
    assert (s.log_level, s.max_upload_mb, s.backend) == ("INFO", 10.0, "onnx")
    assert s.max_upload_bytes == 10 * 1024 * 1024 and s.weights.endswith("model.pt")


def test_settings_from_env_and_bad_values(monkeypatch):
    monkeypatch.setenv("DERMA_LOG_LEVEL", "debug")
    monkeypatch.setenv("DERMA_MAX_UPLOAD_MB", "2.5")
    monkeypatch.setenv("DERMA_BACKEND", "TORCH")
    s = config.load()
    assert (s.log_level, s.max_upload_mb, s.backend) == ("DEBUG", 2.5, "torch")
    monkeypatch.setenv("DERMA_LOG_LEVEL", "loud")
    monkeypatch.setenv("DERMA_MAX_UPLOAD_MB", "lots")
    monkeypatch.setenv("DERMA_BACKEND", "tpu")
    s = config.load()
    assert (s.log_level, s.max_upload_mb, s.backend) == ("INFO", 10.0, "onnx")
    monkeypatch.setenv("DERMA_MAX_UPLOAD_MB", "-1")
    assert config.load().max_upload_mb == 10.0


def test_upload_limit_message_uses_setting(monkeypatch, lesion):
    monkeypatch.setattr(main, "MAX_BYTES", 100)
    import cv2
    data = cv2.imencode(".png", lesion)[1].tobytes()
    r = client.post("/api/quality", files={"image": ("x.png", data, "image/png")})
    assert r.status_code == 413 and "MB" in r.json()["detail"]
