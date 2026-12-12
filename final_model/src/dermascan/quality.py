"""Photo quality gate (Contribution 1; requirements FR-02, FR-03).

Runs before any prediction. A smartphone photo that is blurred, badly exposed
or too small is rejected with retake advice, so the model is never asked to
give a confident answer about an unusable image.

Each check returns PASS, WARN or FAIL:
  * FAIL blocks the prediction and asks the user to retake the photo.
  * WARN lets the user continue, but the warning is carried into the report.

The thresholds below are proof-of-concept values, set by measuring the
PAD-UFES-20 samples in samples/ against deliberately degraded copies of the
same photos. They are one of the requirements the project still has to settle
on the full dataset: no single sharpness cut-off separates every real phone
photo from a blurred one, because smooth skin has little texture to begin with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from dermascan.enhance import resize_to_work

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"

# Sharpness = variance of the Laplacian on the 512 px working copy.
# Real PAD-UFES-20 samples measured 3.2-150; Gaussian-blurred copies 1.1-5.0.
SHARP_FAIL = 3.0
SHARP_WARN = 12.0

# Exposure = mean grey level (0-255) and share of clipped pixels.
DARK_FAIL, DARK_WARN = 45.0, 70.0
BRIGHT_FAIL, BRIGHT_WARN = 215.0, 195.0
CLIP_FAIL, CLIP_WARN = 8.0, 3.0           # percent of pixels at <10 or >245

# Resolution = shorter side of the original photo, in pixels.
RES_FAIL, RES_WARN = 224, 350

# Content gates (skin / face / lesion) are included for pilot demos. The classical Otsu
# segmentation in the POC's imaging.py was built for dermoscope images; on PAD-UFES-20
# phone photos it traced skin texture rather than the lesion, so any check
# built on it would pass or fail at random. Locating the lesion on phone
# photos needs a learned model -- a finding of this proof of concept.


@dataclass
class Check:
    name: str
    status: str
    value: str          # the measurement, formatted for display
    advice: str = ""    # what to do about it, empty on PASS
    score: float = 0.0  # the raw measurement, for tests and reports


@dataclass
class QualityReport:
    checks: list = field(default_factory=list)

    @property
    def status(self) -> str:
        states = {c.status for c in self.checks}
        if FAIL in states:
            return FAIL
        if WARN in states:
            return WARN
        return PASS

    @property
    def usable(self) -> bool:
        return self.status != FAIL

    def as_dict(self) -> dict:
        return {"status": self.status,
                "checks": [c.__dict__ for c in self.checks]}


def _sharpness(gray: np.ndarray) -> Check:
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    value = f"{score:.1f}"
    if score < SHARP_FAIL:
        return Check("Sharpness", FAIL, value,
                     "Photo is blurred. Hold the phone still, tap the lesion to "
                     "focus, and move a little further away if it will not focus.",
                     score)
    if score < SHARP_WARN:
        return Check("Sharpness", WARN, value,
                     "Photo may be slightly soft. Retake if you can.", score)
    return Check("Sharpness", PASS, value, score=score)


def _exposure(gray: np.ndarray) -> Check:
    mean = float(gray.mean())
    clipped = float(((gray < 10) | (gray > 245)).mean() * 100.0)
    value = f"{mean:.0f}/255, {clipped:.0f}% clipped"
    if mean < DARK_FAIL:
        return Check("Exposure", FAIL, value,
                     "Too dark. Move to daylight or a well-lit room; avoid your "
                     "own shadow over the skin.")
    if mean > BRIGHT_FAIL or clipped > CLIP_FAIL:
        return Check("Exposure", FAIL, value,
                     "Too bright or washed out. Turn off the flash and avoid "
                     "direct sunlight on the lesion.")
    if mean < DARK_WARN or mean > BRIGHT_WARN or clipped > CLIP_WARN:
        return Check("Exposure", WARN, value,
                     "Lighting is not ideal. Even, indirect light works best.")
    return Check("Exposure", PASS, value)


def _resolution(original: np.ndarray) -> Check:
    short = int(min(original.shape[:2]))
    value = f"{original.shape[1]}×{original.shape[0]} px"
    if short < RES_FAIL:
        return Check("Resolution", FAIL, value,
                     "Image is too small to analyse. Use the phone's main camera "
                     "rather than a screenshot or thumbnail.")
    if short < RES_WARN:
        return Check("Resolution", WARN, value,
                     "Low resolution. Move closer so the lesion fills more of "
                     "the frame.")
    return Check("Resolution", PASS, value)



# Content gates (ported from web_app for Render pilot): reject junk / selfie / clear skin
# so the 6-class head is never forced to invent a lesion label.
SKIN_RATIO_FAIL, SKIN_RATIO_WARN = 0.05, 0.15
CHROMA_COMPACT_FAIL, CHROMA_COMPACT_WARN = 0.35, 0.55
FACE_AREA_FAIL, FACE_AREA_WARN = 0.10, 0.05
LESION_PEAK_FAIL, LESION_PEAK_WARN = 8.0, 12.0

_face_cascade = None


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        clf = getattr(cv2, "CascadeClassifier", None)
        data = getattr(cv2, "data", None)
        if clf is None or data is None:
            _face_cascade = False  # opencv build without Haar
            return _face_cascade
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)
    return _face_cascade


def _face_area_ratio(bgr: np.ndarray) -> float:
    cascade = _get_face_cascade()
    if cascade is False or cascade.empty():
        return 0.0
    h, w = bgr.shape[:2]
    scale = 400.0 / max(w, 1)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=7, minSize=(80, 80))
    if len(faces) == 0:
        return 0.0
    return float(max((fw * fh) / float(small.shape[0] * small.shape[1]) for (_, _, fw, fh) in faces))


def _skin_content(bgr: np.ndarray) -> Check:
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    crop = small[32:224, 32:224]
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    classic = float((cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127)) > 0).mean())
    broad = cv2.inRange(ycrcb, (0, 120, 70), (255, 185, 140))
    hsv_skin = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 15, 30), (35, 200, 255)),
        cv2.inRange(hsv, (150, 15, 30), (180, 200, 255)),
    )
    inter = float((cv2.bitwise_and(broad, hsv_skin) > 0).mean())
    ab = lab[:, :, 1:].reshape(-1, 2).astype(np.float32)
    med = np.median(ab, axis=0)
    compact = float((np.linalg.norm(ab - med, axis=1) < 12.0).mean())
    value = f"skin={classic:.2f}, compact={compact:.2f}"
    if compact < CHROMA_COMPACT_FAIL or (classic < SKIN_RATIO_FAIL and inter < 0.05):
        return Check("Skin content", FAIL, value,
                     "Not a close-up skin lesion photo. Upload the skin area, not objects or scenery.",
                     classic)
    if classic < SKIN_RATIO_FAIL and inter < 0.20 and compact < 0.85:
        return Check("Skin content", FAIL, value,
                     "Not a close-up skin lesion photo. Upload the skin area, not objects or scenery.",
                     classic)
    if compact < CHROMA_COMPACT_WARN or (classic < SKIN_RATIO_WARN and inter < 0.30):
        return Check("Skin content", WARN, value,
                     "Little skin is visible. Move closer so the lesion fills the frame.", classic)
    return Check("Skin content", PASS, value, score=classic)


def _face_selfie(bgr: np.ndarray) -> Check:
    ratio = _face_area_ratio(bgr)
    value = f"{ratio:.0%} of frame"
    if ratio >= FACE_AREA_FAIL:
        return Check("Face / selfie", FAIL, value,
                     "Looks like a face or selfie. Crop tightly around one lesion and retake.",
                     ratio)
    if ratio >= FACE_AREA_WARN:
        return Check("Face / selfie", WARN, value,
                     "A face is visible. Move closer so only the lesion fills the photo.", ratio)
    return Check("Face / selfie", PASS, value, score=ratio)


def _lesion_visible(bgr: np.ndarray) -> Check:
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local = cv2.GaussianBlur(gray, (0, 0), 3)
    smooth = cv2.GaussianBlur(gray, (0, 0), 25)
    contrast = np.abs(local - smooth)
    yy, xx = np.ogrid[:256, :256]
    center = (xx - 128) ** 2 + (yy - 128) ** 2 <= 70 ** 2
    peak = float(np.percentile(contrast[center], 95))
    value = f"contrast={peak:.1f}"
    if peak < LESION_PEAK_FAIL:
        return Check("Lesion visible", FAIL, value,
                     "No clear lesion/spot stands out from the surrounding skin. "
                     "Photograph one spot up close, or see a doctor if worried.",
                     peak)
    if peak < LESION_PEAK_WARN:
        return Check("Lesion visible", WARN, value,
                     "Lesion contrast is weak. Center the spot and move closer.", peak)
    return Check("Lesion visible", PASS, value, score=peak)

def assess(original_bgr: np.ndarray) -> QualityReport:
    """Run every check on a BGR image and return the combined report.

    Raises ValueError for input that is not a colour image at all, so a
    corrupt upload fails loudly instead of being "assessed".
    """
    if (not isinstance(original_bgr, np.ndarray) or original_bgr.ndim != 3
            or original_bgr.shape[2] != 3 or original_bgr.size == 0):
        raise ValueError("Expected a colour (BGR) image array of shape (H, W, 3)")
    if original_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 pixels, got {original_bgr.dtype}")
    work = resize_to_work(original_bgr)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    return QualityReport(checks=[
        _sharpness(gray),
        _exposure(gray),
        _resolution(original_bgr),
        _skin_content(original_bgr),
        _face_selfie(original_bgr),
        _lesion_visible(original_bgr),
    ])
