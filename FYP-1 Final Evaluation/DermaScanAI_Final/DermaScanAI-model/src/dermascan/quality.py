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

# There is deliberately no "lesion visible" check. The classical Otsu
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
    ])
