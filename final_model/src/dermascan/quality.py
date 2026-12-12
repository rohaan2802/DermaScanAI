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



# Content gates: multi-signal skin detector + face/selfie + lesion + framing.
# Shared by ONNX and PyTorch ScreeningService paths (quality.assess before predict).
SKIN_RATIO_FAIL, SKIN_RATIO_WARN = 0.14, 0.24
SKIN_CENTER_FAIL, SKIN_CENTER_WARN = 0.18, 0.30
SKIN_BLOB_FAIL = 0.10
CHROMA_COMPACT_FAIL, CHROMA_COMPACT_WARN = 0.45, 0.65
FACE_AREA_FAIL, FACE_AREA_WARN = 0.032, 0.022
EYE_FAIL, EYE_WARN = 0.006, 0.0035
LESION_PEAK_FAIL, LESION_PEAK_WARN = 12.0, 16.0
LESION_FOCAL_FAIL = 1.16
EDGE_BUSY_FAIL, EDGE_BUSY_WARN = 0.16, 0.12
EDGE_FOCUS_FAIL = 0.90

_face_cascades = None
_eye_cascade = None


def _haar(name: str):
    clf = getattr(cv2, "CascadeClassifier", None)
    data = getattr(cv2, "data", None)
    if clf is None or data is None:
        return False
    path = cv2.data.haarcascades + name
    c = cv2.CascadeClassifier(path)
    return c if not c.empty() else False


def _get_face_cascades():
    global _face_cascades
    if _face_cascades is None:
        names = (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        )
        loaded = []
        for n in names:
            c = _haar(n)
            if c is not False:
                loaded.append(c)
        _face_cascades = loaded or False
    return _face_cascades


def _get_eye_cascade():
    global _eye_cascade
    if _eye_cascade is None:
        _eye_cascade = _haar("haarcascade_eye_tree_eyeglasses.xml")
        if _eye_cascade is False:
            _eye_cascade = _haar("haarcascade_eye.xml")
    return _eye_cascade


def _prep_gray(bgr: np.ndarray, long_side: float = 480.0):
    h, w = bgr.shape[:2]
    scale = long_side / max(w, h, 1)
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    return small, gray


def _face_area_ratio(bgr: np.ndarray) -> float:
    cascades = _get_face_cascades()
    if cascades is False:
        return 0.0
    views = [bgr]
    h, w = bgr.shape[:2]
    views.append(bgr[: max(1, int(h * 0.72)), :])
    best = 0.0
    for view in views:
        if view.size == 0:
            continue
        small, gray = _prep_gray(view)
        area = float(small.shape[0] * small.shape[1])
        for cascade in cascades:
            faces = cascade.detectMultiScale(gray, scaleFactor=1.07, minNeighbors=4, minSize=(30, 30))
            for (_, _, fw, fh) in faces:
                best = max(best, (fw * fh) / area)
    return float(best)


def _eye_pair_score(bgr: np.ndarray) -> float:
    eyes = _get_eye_cascade()
    if eyes is False:
        return 0.0
    small, gray = _prep_gray(bgr)
    upper = gray[: max(1, gray.shape[0] * 2 // 3), :]
    hits = eyes.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=5, minSize=(16, 16))
    if len(hits) < 2:
        return 0.0
    hits = sorted(hits, key=lambda r: r[2] * r[3], reverse=True)[:2]
    area = float(small.shape[0] * small.shape[1])
    return float(sum(w * h for (_, _, w, h) in hits) / area)


def _skin_masks(bgr: np.ndarray):
    """Multi-colourspace skin masks (YCrCb ∩ HSV + elliptical CrCb prior)."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    y, cr, cb = cv2.split(ycrcb)
    # Elliptical skin cluster in Cr–Cb (common soft biometric prior)
    cr_f = cr.astype(np.float32) - 150.0
    cb_f = cb.astype(np.float32) - 100.0
    elliptical = ((cr_f / 38.0) ** 2 + (cb_f / 28.0) ** 2) <= 1.0
    classic = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127)) > 0
    broad = cv2.inRange(ycrcb, (0, 120, 70), (255, 185, 140)) > 0
    hsv_skin = (
        (cv2.inRange(hsv, (0, 18, 40), (28, 180, 245)) > 0)
        | (cv2.inRange(hsv, (155, 18, 40), (180, 180, 245)) > 0)
    )
    # Drop dark-brown object colours (cups/wood) that leak into CrCb skin priors
    lit = (y > 58) & (y < 235)
    fused = elliptical & broad & hsv_skin & lit
    vote = classic & hsv_skin & lit
    skin = fused | vote
    return skin, classic & lit, lab


def _largest_blob_frac(mask: np.ndarray) -> float:
    m = (mask.astype(np.uint8) * 255)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return float(areas.max() / mask.size)


def _skin_detector(bgr: np.ndarray) -> Check:
    """Proper skin / not-skin gate before any class prediction."""
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    center = small[40:216, 40:216]
    skin_full, classic_full, lab_full = _skin_masks(small)
    skin_c, classic_c, lab_c = _skin_masks(center)
    full_ratio = float(skin_full.mean())
    center_ratio = float(skin_c.mean())
    classic = float(classic_c.mean())
    blob = _largest_blob_frac(skin_c)
    ab = lab_c[:, :, 1:].reshape(-1, 2).astype(np.float32)
    med = np.median(ab, axis=0)
    compact = float((np.linalg.norm(ab - med, axis=1) < 14.0).mean())
    value = f"skin={full_ratio:.2f}, center={center_ratio:.2f}, blob={blob:.2f}, compact={compact:.2f}"
    score = min(full_ratio, center_ratio) * 0.7 + blob * 0.3

    # Obvious non-skin / object / scenery
    if center_ratio < SKIN_CENTER_FAIL or full_ratio < SKIN_RATIO_FAIL or classic < 0.08:
        return Check("Skin detector", FAIL, value,
                     "Not a close-up skin photo. Upload the lesion and surrounding skin — "
                     "not objects, food, screens, clothes or scenery.",
                     score)
    if blob < SKIN_BLOB_FAIL:
        return Check("Skin detector", FAIL, value,
                     "Skin pixels are scattered or missing. Move closer so one skin area fills the frame.",
                     score)
    if compact < CHROMA_COMPACT_FAIL and classic < 0.12:
        return Check("Skin detector", FAIL, value,
                     "Colours do not match skin. Retake a daylight photo of the skin lesion only.",
                     score)
    if center_ratio < SKIN_CENTER_WARN or full_ratio < SKIN_RATIO_WARN or blob < 0.16:
        return Check("Skin detector", WARN, value,
                     "Little skin is visible in the centre. Move closer so the lesion fills the frame.",
                     score)
    if compact < CHROMA_COMPACT_WARN:
        return Check("Skin detector", WARN, value,
                     "Skin colour reading is weak. Use even daylight and avoid strong filters.",
                     score)
    return Check("Skin detector", PASS, value, score=score)


def _face_selfie(bgr: np.ndarray) -> Check:
    ratio = _face_area_ratio(bgr)
    eyes = _eye_pair_score(bgr)
    value = f"face={ratio:.0%}, eyes={eyes:.1%}"
    score = max(ratio, eyes * 4.0)
    if ratio >= FACE_AREA_FAIL or eyes >= EYE_FAIL:
        return Check("Face / selfie", FAIL, value,
                     "Looks like a face or selfie. Crop tightly around one skin lesion only and retake.",
                     score)
    if ratio >= FACE_AREA_WARN or eyes >= EYE_WARN:
        return Check("Face / selfie", FAIL, value,
                     "A face may be visible. Move closer so only the lesion fills the photo, then retake.",
                     score)
    return Check("Face / selfie", PASS, value, score=score)


def _lesion_visible(bgr: np.ndarray) -> Check:
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local = cv2.GaussianBlur(gray, (0, 0), 3)
    smooth = cv2.GaussianBlur(gray, (0, 0), 25)
    contrast = np.abs(local - smooth)
    yy, xx = np.ogrid[:256, :256]
    center = (xx - 128) ** 2 + (yy - 128) ** 2 <= 70 ** 2
    ring = ((xx - 128) ** 2 + (yy - 128) ** 2 <= 120 ** 2) & (~center)
    peak = float(np.percentile(contrast[center], 95))
    ring_peak = float(np.percentile(contrast[ring], 95)) if np.any(ring) else peak
    focal = peak / max(ring_peak, 1e-3)
    value = f"contrast={peak:.1f}, focal={focal:.2f}"
    if peak < LESION_PEAK_FAIL:
        return Check("Lesion visible", FAIL, value,
                     "No clear lesion/spot stands out from the surrounding skin. "
                     "Photograph one spot up close in the centre of the frame.",
                     peak)
    if focal < 0.98:
        return Check("Lesion visible", FAIL, value,
                     "No single centred lesion stands out. Fill the frame with one spot only "
                     "(not a full face, room, or random photo).",
                     peak)
    if peak < LESION_PEAK_WARN and focal < LESION_FOCAL_FAIL:
        return Check("Lesion visible", FAIL, value,
                     "Lesion is not clear enough to screen. Center one spot, fill the frame, and retake.",
                     peak)
    if peak < LESION_PEAK_WARN or focal < LESION_FOCAL_FAIL:
        return Check("Lesion visible", WARN, value,
                     "Lesion contrast is weak. Center the spot and move closer.", peak)
    return Check("Lesion visible", PASS, value, score=peak)


def _lesion_framing(bgr: np.ndarray) -> Check:
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    edge_ratio = float((edges > 0).mean())
    yy, xx = np.ogrid[:256, :256]
    center = (xx - 128) ** 2 + (yy - 128) ** 2 <= 72 ** 2
    border = ~center
    c_edges = float((edges[center] > 0).mean()) if np.any(center) else 0.0
    b_edges = float((edges[border] > 0).mean()) if np.any(border) else 0.0
    focus = c_edges / max(b_edges, 1e-3)
    skin, _, _ = _skin_masks(small)
    skin_ratio = float(skin.mean())
    value = f"edges={edge_ratio:.2f}, focus={focus:.2f}, skin={skin_ratio:.2f}"
    if edge_ratio > EDGE_BUSY_FAIL and focus < EDGE_FOCUS_FAIL:
        return Check("Lesion framing", FAIL, value,
                     "Busy background / not a single lesion close-up. Fill the frame with one skin spot only.",
                     edge_ratio)
    if skin_ratio > 0.78 and edge_ratio < 0.030 and focus < 1.05:
        return Check("Lesion framing", FAIL, value,
                     "Mostly plain skin with no clear spot. Photograph one lesion centred and close-up.",
                     edge_ratio)
    if edge_ratio > EDGE_BUSY_WARN and focus < 1.0:
        return Check("Lesion framing", WARN, value,
                     "Background looks busy. Move closer so only the lesion fills the photo.",
                     edge_ratio)
    return Check("Lesion framing", PASS, value, score=focus)


def _central_skin_coverage(bgr: np.ndarray) -> Check:
    """Require skin dominance in the centre (blocks cups/objects with skin-like edges)."""
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    skin, _, _ = _skin_masks(small)
    yy, xx = np.ogrid[:256, :256]
    core = (xx - 128) ** 2 + (yy - 128) ** 2 <= 64 ** 2
    outer = (xx - 128) ** 2 + (yy - 128) ** 2 >= 100 ** 2
    core_skin = float(skin[core].mean()) if np.any(core) else 0.0
    outer_skin = float(skin[outer].mean()) if np.any(outer) else 0.0
    value = f"core={core_skin:.2f}, outer={outer_skin:.2f}"
    if core_skin < 0.20:
        return Check("Central skin", FAIL, value,
                     "The centre of the photo is not skin. Centre the lesion and retake.",
                     core_skin)
    if core_skin < 0.35 and outer_skin > core_skin + 0.15:
        return Check("Central skin", FAIL, value,
                     "Skin is mostly at the borders, not on the lesion. Centre the spot and move closer.",
                     core_skin)
    if core_skin < 0.40:
        return Check("Central skin", WARN, value,
                     "Centre the lesion more clearly in the middle of the frame.",
                     core_skin)
    return Check("Central skin", PASS, value, score=core_skin)


def _glare_or_shadow(bgr: np.ndarray) -> Check:
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bright = float((gray > 245).mean())
    dark = float((gray < 18).mean())
    value = f"bright={bright:.1%}, dark={dark:.1%}"
    if bright > 0.12 or dark > 0.25:
        return Check("Lighting extremes", FAIL, value,
                     "Too much glare or deep shadow. Use even daylight and avoid flash bounce.",
                     max(bright, dark))
    if bright > 0.06 or dark > 0.15:
        return Check("Lighting extremes", WARN, value,
                     "Lighting is uneven. Soft daylight works best.",
                     max(bright, dark))
    return Check("Lighting extremes", PASS, value, score=max(bright, dark))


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
        _skin_detector(original_bgr),
        _central_skin_coverage(original_bgr),
        _face_selfie(original_bgr),
        _lesion_visible(original_bgr),
        _lesion_framing(original_bgr),
        _glare_or_shadow(original_bgr),
    ])
