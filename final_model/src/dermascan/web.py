"""Web interface (UI layer; FR-15, NFR-08).

A thin HTTP layer over ScreeningService, like the desktop app and the CLI:
every screening goes through the same screen() call, so the three front ends
cannot give different answers for the same photo and form.

    dermascan web                      http://127.0.0.1:8000 on this computer
    dermascan web --host 0.0.0.0       also reachable from a phone on the same Wi-Fi

Endpoints (JSON unless stated)
    GET  /                         the single-page app (static/index.html)
    GET  /api/health               {"ready": bool, "model_version", "error"}
    GET  /api/options              regions, symptoms, answers, class names
    POST /api/quality              {"image"} -> quality checks + enhanced preview
    POST /api/screen               {"image", "form"} -> result with heatmap
    GET  /api/reports              saved screenings, newest first (summary only)
    DELETE /api/reports            clear all local report files
    GET  /api/reports/{id}         one saved report
    GET  /api/reports/{id}/thumbnail   its thumbnail (JPEG)

"image" is a data URL or bare base64 string of a JPEG/PNG/BMP/WebP file.
Errors: 400 unreadable or oversized image, 404 unknown report,
422 photo rejected by the quality gate or invalid form (with reasons),
503 model still loading or failed to load.

The model loads in a background thread at start-up (about 10-20 s), so the
page opens at once and shows "loading" until /api/health reports ready.
Nothing is sent anywhere else; reports stay in the local reports folder.
"""

# No "from __future__ import annotations" here: FastAPI reads the request
# models defined inside create_app() from the real annotations.

import base64
import binascii
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np

from dermascan import __version__, enhance, metadata, quality, reports
from dermascan.model import CLASS_INFO, CLASSES

STATIC = Path(__file__).with_name("static")
MAX_IMAGE_BYTES = 12 * 1024 * 1024        # a 12 MB photo is far above any phone's JPEG
_REPORT_ID = re.compile(r"^DSA-\d{8}-\d{6}(-\d+)?$")


class BadImage(ValueError):
    """The uploaded data is not a readable image of an allowed size."""


def decode_image(data: str) -> np.ndarray:
    """Data URL or base64 string -> BGR uint8 array. Raises BadImage."""
    if not isinstance(data, str) or not data:
        raise BadImage("No image was sent.")
    if data.startswith("data:"):
        _, _, data = data.partition(",")
    if len(data) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise BadImage("The image is larger than 12 MB.")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadImage("The image data is not valid base64.") from exc
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise BadImage("The file is not an image this app can read (use JPG, PNG, BMP or WebP).")
    return img


def encode_jpeg(img_bgr: np.ndarray, quality_pct: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality_pct])
    if not ok:                                         # pragma: no cover - cv2 failure
        raise RuntimeError("Could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def result_payload(result) -> dict:
    """ScreeningResult -> what the page needs to draw the result card."""
    d = result.decision
    heat = None
    if result.heatmap is not None:
        heat = encode_jpeg(enhance.heat_overlay(result.model_image, result.heatmap))
    return {
        "level": d.level,
        "headline": d.headline,
        "advice": d.advice,
        "rule": d.rule,
        "reasons": d.reasons,
        "top_class": d.top_class,
        "scc_probability": d.scc,
        "scc_threshold": result.record.get("scc_threshold"),
        "probabilities": [{"code": c, "name": CLASS_INFO[c]["name"],
                           "group": CLASS_INFO[c]["group"],
                           "p": float(result.probabilities[c])} for c in CLASSES],
        "heatmap": heat,
        "heatmap_class": result.heatmap_class,
        "photo": encode_jpeg(result.work_image),
        "quality": result.quality.as_dict(),
        "missing_answers": result.missing_answers,
        "report_id": result.report_id,
        "seconds": round(result.seconds, 2),
    }


class ServiceHolder:
    """Loads the ScreeningService once, off the request path."""

    def __init__(self, factory):
        self._factory = factory
        self.service = None
        self.error = None
        self._lock = threading.Lock()
        self._started = False

    def start(self, background: bool = True) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        if background:
            threading.Thread(target=self._load, daemon=True).start()
        else:
            self._load()

    def _load(self) -> None:
        try:
            self.service = self._factory()
        except Exception as exc:                       # noqa: BLE001 - shown on the page
            self.error = f"{type(exc).__name__}: {exc}"

    @property
    def ready(self) -> bool:
        return self.service is not None


def create_app(service_factory=None, *, load_in_background: bool = True, reports_folder=None):
    """Build the FastAPI app. Tests pass a factory that returns a service with a fake encoder."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field

    if service_factory is None:
        from dermascan.service import ScreeningService
        service_factory = ScreeningService.load
    holder = ServiceHolder(service_factory)

    @asynccontextmanager
    async def lifespan(_app):
        holder.start(background=load_in_background)
        yield

    app = FastAPI(title="DermaScanAI", version=__version__, docs_url=None, redoc_url=None,
                  lifespan=lifespan)

    class QualityRequest(BaseModel):
        image: str

    class ScreenRequest(BaseModel):
        image: str
        form: dict = Field(default_factory=metadata.empty_form)

    def need_service():
        if holder.error:
            raise HTTPException(503, f"The model failed to load: {holder.error}")
        if not holder.ready:
            raise HTTPException(503, "The model is still loading. Try again in a few seconds.")
        return holder.service

    def image_or_400(data: str) -> np.ndarray:
        try:
            return decode_image(data)
        except BadImage as exc:
            raise HTTPException(400, str(exc)) from exc

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.get("/favicon.svg")
    def favicon():
        return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/api/health")
    def health():
        svc = holder.service
        return {"ready": holder.ready, "error": holder.error, "app_version": __version__,
                "model_version": svc.head.version if svc else None}

    @app.get("/api/options")
    def options():
        return {
            "regions": metadata.REGIONS,
            "symptoms": [{"key": k, "label": label} for k, label in metadata.SYMPTOMS],
            "answers": list(metadata.ANSWERS),
            "sexes": metadata.SEXES,
            "fitzpatrick": metadata.FITZPATRICK,
            "classes": {c: CLASS_INFO[c] for c in CLASSES},
        }

    @app.post("/api/quality")
    def check_quality(req: QualityRequest):
        photo = image_or_400(req.image)
        try:
            q = quality.assess(photo)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        work = enhance.resize_to_work(photo)
        return {"quality": q.as_dict(), "usable": q.usable,
                "photo": encode_jpeg(work), "enhanced": encode_jpeg(enhance.enhance(work))}

    @app.post("/api/screen")
    def screen(req: ScreenRequest):
        from dermascan.service import PhotoRejected
        photo = image_or_400(req.image)
        problems = metadata.validate(req.form)
        if problems:
            raise HTTPException(422, {"kind": "form", "problems": problems})
        svc = need_service()
        if reports_folder is not None:
            svc.reports_folder = reports_folder
        try:
            result = svc.screen(photo, req.form, source="web upload")
        except PhotoRejected as exc:
            raise HTTPException(422, {"kind": "photo", "message": str(exc),
                                      "quality": exc.quality.as_dict()}) from exc
        except ValueError as exc:
            raise HTTPException(422, {"kind": "form", "problems": [str(exc)]}) from exc
        return result_payload(result)

    @app.get("/api/reports")
    def list_saved():
        keep = ("id", "created", "level", "headline", "details_summary", "model_version")
        return [{k: r.get(k) for k in keep} for r in reports.list_reports(reports_folder)]

    @app.delete("/api/reports")
    def clear_saved():
        n = reports.clear_reports(reports_folder)
        return {"cleared": n}

    def report_id_or_404(report_id: str) -> str:
        if not _REPORT_ID.match(report_id):
            raise HTTPException(404, "No such report.")
        return report_id

    @app.get("/api/reports/{report_id}")
    def get_report(report_id: str):
        report_id_or_404(report_id)
        for r in reports.list_reports(reports_folder):
            if r.get("id") == report_id:
                return r
        raise HTTPException(404, "No such report.")

    @app.get("/api/reports/{report_id}/thumbnail")
    def get_thumbnail(report_id: str):
        path = reports.thumbnail_path(report_id_or_404(report_id), reports_folder)
        if not path.is_file():
            raise HTTPException(404, "No thumbnail for this report.")
        return FileResponse(path, media_type="image/jpeg")

    app.state.holder = holder
    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> int:
    import uvicorn
    app = create_app()
    where = "this computer only" if host in ("127.0.0.1", "localhost") else "your network"
    print(f"DermaScanAI web: http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port} "
          f"(reachable from {where}). Ctrl+C to stop.")
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
