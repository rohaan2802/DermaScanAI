"""DermaScanAI API (FYP-1 Mid core module): photo -> quality -> enhancement -> classifier -> Grad-CAM -> referral -> report."""
import base64
import json
import os
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import config, enhance, quality, referral, reports
from .metadata import PatientInfo
from .model_common import CLASSES

SETTINGS = config.load()
log = config.setup_logging(SETTINGS.log_level)
app = FastAPI(title="DermaScanAI", version=config.APP_VERSION)
_clf = None
MAX_BYTES = SETTINGS.max_upload_bytes
DISCLAIMER = ("DermaScanAI is a screening-support assistant for research use. It does not diagnose and does not "
              "replace a dermatologist. Only a doctor, usually with a biopsy, can confirm skin cancer.")


def get_classifier():
    """Load the classifier once: ONNX Runtime if model.onnx exists, demo mode if no weights, else torch."""
    global _clf
    if _clf is None:
        weights = SETTINGS.weights
        onnx = os.path.join(os.path.dirname(weights), "model.onnx")
        if os.path.exists(onnx) and SETTINGS.backend == "onnx":
            from .onnx_model import OnnxClassifier  # preferred in production: no torch, ~1/4 the RAM
            _clf = OnnxClassifier(onnx)
        elif not os.path.exists(weights) and os.environ.get("DERMA_ALLOW_UNTRAINED") != "1":
            _clf = DemoClassifier()  # no torch import at all -> fits small free hosts
        else:
            from .model import Classifier  # lazy: torch/timm only loaded when real weights exist
            _clf = Classifier(weights)
        log.info("classifier ready: %s (%s, trained=%s)", _clf.arch, backend_name(_clf), _clf.trained)
    return _clf


def backend_name(clf) -> str:
    """'onnx', 'torch' or 'demo', for /api/model-info and the log."""
    if not clf.trained and clf.arch is None:
        return "demo"
    return "onnx" if type(clf).__name__ == "OnnxClassifier" else "torch"


class DemoClassifier:
    """Placeholder used when no trained weights are installed (demo mode)."""
    arch = None
    trained = False
    enhancement = "shades_of_gray"


def _decode(data: bytes) -> np.ndarray:
    """Turn uploaded bytes into a BGR image, or raise 400/413/415."""
    if not data:
        raise HTTPException(400, "Empty upload: no image data received")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image larger than {SETTINGS.max_upload_mb:g} MB")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(415, "File is not a readable image")
    return img


def _b64(img: np.ndarray) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()


@app.get("/api/health")
def health():
    c = get_classifier()
    return {"status": "ok", "model": c.arch, "trained": c.trained, "model_loaded": c.trained,
            "mode": "screening" if c.trained else "demo (model weights not loaded)", "enhancement": c.enhancement,
            "version": config.APP_VERSION}


@app.get("/api/model-info")
def model_info():
    """Everything a reviewer needs to reproduce a result: model, classes, thresholds and limits."""
    c = get_classifier()
    return {
        "app_version": config.APP_VERSION,
        "model": {"arch": c.arch, "trained": c.trained, "backend": backend_name(c),
                  "input_size": getattr(c, "size", None), "enhancement": c.enhancement, "classes": CLASSES},
        "referral": {"scc_threshold": referral.SCC_THRESHOLD, "cancer_threshold": referral.CANCER_THRESHOLD,
                     "confidence_gate": referral.CONF_GATE, "cancer_classes": sorted(referral.CANCER),
                     "precursor_class": referral.PRECURSOR,
                     "levels": ["HIGH", "UNCERTAIN", "LOW", "RETAKE"]},
        "quality_thresholds": quality.THRESH,
        "limits": {"max_upload_mb": SETTINGS.max_upload_mb},
    }


@app.post("/api/quality")
async def api_quality(image: UploadFile = File(...)):
    return quality.check(_decode(await image.read()))


@app.post("/api/enhance")
async def api_enhance(image: UploadFile = File(...), technique: str = Form("shades_of_gray")):
    img = _decode(await image.read())
    try:
        out = enhance.apply(technique, img)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"technique": technique, "image": _b64(out)}


@app.post("/api/screen")
async def api_screen(image: UploadFile = File(...), patient: Optional[str] = Form(None), save: bool = Form(True)):
    img = _decode(await image.read())
    try:
        fields = json.loads(patient) if patient else {}
        if not isinstance(fields, dict):
            raise ValueError("patient details must be a JSON object")
        info = PatientInfo(**fields)
    except Exception as e:
        raise HTTPException(422, f"bad patient details: {e}")
    q = quality.check(img)
    if q["overall"] == "FAIL":
        return {"quality": q, "referral": referral.decide({}, "FAIL"), "disclaimer": DISCLAIMER}
    clf = get_classifier()
    enh = enhance.apply(clf.enhancement, img)
    if not clf.trained and os.environ.get("DERMA_ALLOW_UNTRAINED") != "1":
        # demo mode: never show predictions from random weights
        return {
            "quality": q,
            "enhancement": clf.enhancement,
            "enhanced_image": _b64(enh),
            "model": {"arch": clf.arch, "trained": False},
            "referral": {"level": "MODEL_NOT_LOADED",
                         "message": "Demo mode: the trained model (weights/model.onnx + head.npz) is not installed, so no "
                                    "screening result is given. Quality check and enhancement still work.",
                         "reasons": ["model weights missing"]},
            "patient_flags": info.risk_flags(),
            "missing_fields": info.missing_fields(),
            "disclaimer": DISCLAIMER,
        }
    probs = clf.predict(enh)
    rep = {
        "quality": q,
        "enhancement": clf.enhancement,
        "probabilities": probs,
        "top_class": max(probs, key=probs.get),
        "referral": referral.decide(probs, q["overall"]),
        "patient_flags": info.risk_flags(),
        "missing_fields": info.missing_fields(),
        "model": {"arch": clf.arch, "trained": clf.trained},
        "disclaimer": DISCLAIMER,
    }
    rep["gradcam"] = _b64(clf.gradcam(enh, "SCC"))
    rep["enhanced_image"] = _b64(enh)  # for the original vs enhanced view; never stored
    if save:
        stored = {k: v for k, v in rep.items() if k not in ("gradcam", "enhanced_image")}
        rep["report_id"] = reports.save(stored)
    return rep


@app.get("/api/reports")
def api_reports():
    return reports.list_reports()


@app.get("/api/reports/{rid}")
def api_report(rid: str):
    r = reports.get(rid)
    if not r:
        raise HTTPException(404, "not found")
    return r


@app.delete("/api/reports/{rid}")
def api_delete(rid: str):
    if not reports.delete(rid):
        raise HTTPException(404, "not found")
    return {"deleted": rid}


WEB = os.path.join(os.path.dirname(__file__), "..", "..", "frontend")


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    # the page and its scripts must always be revalidated, so an update is never mixed with an old cached script
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    p = request.url.path
    resp.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    if p.startswith("/api/"):
        log.info("%s %s -> %s in %.0f ms", request.method, p, resp.status_code, ms)
    if p == "/" or p.startswith("/static/") or p == "/manifest.webmanifest":
        resp.headers["Cache-Control"] = "no-cache"
    return resp


if os.path.isdir(WEB):
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    # PWA files must be served from the site root: the service worker's scope is its own path
    @app.get("/manifest.webmanifest")
    def manifest():
        return FileResponse(os.path.join(WEB, "manifest.webmanifest"), media_type="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():
        return FileResponse(os.path.join(WEB, "sw.js"), media_type="text/javascript",
                            headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})
