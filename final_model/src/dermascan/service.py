"""The core module: one screening, end to end (FR-01 to FR-09).

    ScreeningService.screen(photo_bgr, form) -> ScreeningResult

Interface contract
------------------
Input
    photo_bgr  uint8 array (H, W, 3), BGR, any size >= 224 px on the short side
    form       dict from dermascan.metadata.empty_form(), filled in by the user
Output
    ScreeningResult with: quality report, 6 class probabilities, the referral
    decision (level, headline, advice, reasons), a 14x14 Grad-CAM heatmap and
    the saved report ID
Errors
    PhotoRejected  the quality gate failed; .quality says which check and why
    ValueError     the form is invalid; the message lists every problem
    RuntimeError   the image encoder is not loaded

The GUI (app/gui.py) and the command line (cli.py) are both thin layers over
this class, so they cannot drift apart. Tests inject a fake encoder, which is
how the whole pipeline is tested in CI without PyTorch.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from dermascan import __version__, enhance, metadata, quality, reports, screening
from dermascan.model import HeadModel


class PhotoRejected(Exception):
    def __init__(self, report: quality.QualityReport):
        failed = [c for c in report.checks if c.status == quality.FAIL]
        super().__init__("Photo rejected: " + "; ".join(f"{c.name} ({c.value})" for c in failed))
        self.quality = report


@dataclass
class ScreeningResult:
    quality: quality.QualityReport
    probabilities: dict
    decision: screening.Decision
    work_image: np.ndarray            # the 512 px photo, BGR
    model_image: np.ndarray           # what the encoder saw (original or enhanced), BGR
    heatmap: np.ndarray | None = None
    heatmap_class: str = ""
    report_id: str | None = None
    missing_answers: int = 0
    seconds: float = 0.0
    record: dict = field(default_factory=dict)


class ScreeningService:
    def __init__(self, head: HeadModel, encoder=None, reports_folder=None):
        if head.uses_image and encoder is None:
            raise ValueError("This model needs an image encoder")
        self.head = head
        self.encoder = encoder
        self.reports_folder = reports_folder

    @classmethod
    def load(cls, head_path=None) -> ScreeningService:
        """Production wiring: committed head + encoder (ONNX preferred for free hosts)."""
        from dermascan import paths
        from dermascan.encoder import ImageEncoder

        head = HeadModel.load(head_path)
        if not head.uses_image:
            return cls(head, None)
        from dermascan.onnx_encoder import OnnxImageEncoder, _pick_onnx
        onnx_path = _pick_onnx(paths.models_dir())
        prefer = os.environ.get("DERMASCAN_ENCODER", "").strip().lower()
        force_torch = prefer in {"torch", "pytorch", "pt"}
        force_onnx = prefer in {"onnx"} or os.environ.get("DERMASCAN_ONNX_ONLY", "").strip().lower() in {"1", "true", "yes"}
        if force_torch:
            encoder = ImageEncoder(head.encoder_id).load()
        elif onnx_path.is_file():
            encoder = OnnxImageEncoder(onnx_path).load()
        elif force_onnx:
            raise RuntimeError(
                f"ONNX encoder missing at {onnx_path}. "
                "Run scripts/ensure_weights.py or set MODEL_URL to Release models-v1."
            )
        else:
            encoder = ImageEncoder(head.encoder_id).load()
        if encoder is not None and not encoder.ready:
            raise RuntimeError(f"Image encoder failed to load: {encoder.error}")
        return cls(head, encoder)

    # -- steps, also used individually by the GUI ---------------------------------
    @staticmethod
    def check_photo(photo_bgr) -> quality.QualityReport:
        return quality.assess(photo_bgr)

    def model_input(self, work_bgr: np.ndarray) -> np.ndarray:
        """The photo the encoder sees. Must match how the head was trained."""
        return enhance.enhance(work_bgr) if self.head.image_variant == "enhanced" else work_bgr

    def screen(self, photo_bgr, form: dict, *, explain: bool = True, save: bool = True,
               source: str = "uploaded photo", dataset_label: str | None = None
               ) -> ScreeningResult:
        start = time.perf_counter()
        q = self.check_photo(photo_bgr)
        if not q.usable:
            raise PhotoRejected(q)
        meta_vec, _, missing = metadata.encode(form)        # raises ValueError if invalid

        work = enhance.resize_to_work(photo_bgr)
        model_img = self.model_input(work)
        rgb = enhance.bgr_to_rgb(model_img)
        meta = meta_vec if self.head.uses_metadata else None
        if not self.head.uses_image:
            probs = self.head.predict(None, meta)
        elif self.head.tta_views:
            # The head was trained on these views of each photo; averaging its
            # prediction over them is steadier than trusting one orientation.
            # Render free (~512 MB): cap TTA via DERMASCAN_TTA_MAX / DERMASCAN_LOW_MEM.
            view_names = list(self.head.tta_views)
            if os.environ.get("DERMASCAN_LOW_MEM", "").strip().lower() in {"1", "true", "yes"}:
                view_names = [v for v in view_names if v == "original"] or view_names[:1]
            try:
                cap = int(os.environ.get("DERMASCAN_TTA_MAX", "0") or "0")
            except ValueError:
                cap = 0
            if cap > 0:
                view_names = view_names[:cap]
            embs = self.encoder.embed(enhance.views(rgb, view_names))
            probs = self.head.predict_views(embs, meta)
        else:
            probs = self.head.predict(self.encoder.embed([rgb])[0], meta)
        decision = screening.decide(probs, self.head.scc_threshold)

        heatmap, heat_class = None, ""
        if explain and self.head.uses_image:
            # Explain the class that drove the decision: SCC for an SCC alert,
            # otherwise the most likely class.
            heat_class = "SCC" if decision.rule == 1 else decision.top_class
            if hasattr(self.encoder, "gradcam"):
                heatmap = self.encoder.gradcam(rgb, self.head, meta_vec, heat_class)

        seconds = time.perf_counter() - start
        record = {
            "app_version": __version__,
            "model_version": self.head.version,
            "source": source,
            "dataset_label": dataset_label,
            "quality": q.as_dict(),
            "details": form,
            "details_summary": metadata.summary(form),
            "missing_answers": missing,
            "model_input": self.head.image_variant,
            "level": decision.level,
            "headline": decision.headline,
            "rule": decision.rule,
            "reasons": decision.reasons,
            "scc_probability": round(decision.scc, 4),
            "scc_threshold": round(self.head.scc_threshold, 4),
            "confidence": round(decision.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in probs.items()},
            "seconds": round(seconds, 3),
        }
        report_id = reports.save(record, work, self.reports_folder) if save else None
        return ScreeningResult(quality=q, probabilities=probs, decision=decision,
                               work_image=work, model_image=model_img, heatmap=heatmap,
                               heatmap_class=heat_class, report_id=report_id,
                               missing_answers=missing, seconds=seconds, record=record)
