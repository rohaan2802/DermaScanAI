"""Photo quality gate. Thresholds are tiered (PASS/WARN/FAIL) because the
defense POC showed there is no single blur cut-off for smartphone skin photos.

Also rejects:
  * non-skin / irrelevant photos (objects, food, scenery)
  * full-face / selfie shots
  * clean skin with no distinct lesion

so the 6-class lesion model is never asked to invent a high-risk label for junk
or lesion-free skin (the training set has no "healthy skin" class).
"""
import cv2
import numpy as np

# calibrated on PAD-UFES-20 (see experiments/03_quality_calibration.py)
THRESH = {
    "sharpness": {"fail": 4.0, "warn": 10.0},    # variance of Laplacian at 256 px
    "brightness_low": {"fail": 40, "warn": 80},
    "brightness_high": {"fail": 235, "warn": 210},
    "min_side": {"fail": 224, "warn": 300},
    # classic YCrCb skin fraction (center crop)
    "skin_ratio": {"fail": 0.05, "warn": 0.15},
    # fraction of pixels near median Lab a/b — objects are chromatically scattered
    "chroma_compact": {"fail": 0.35, "warn": 0.55},
    # largest detected face as fraction of the frame (selfies are not lesion close-ups)
    "face_area": {"fail": 0.10, "warn": 0.05},
    # center lesion salience vs smooth surrounding skin (Lab residual peak)
    "lesion_peak": {"fail": 8.0, "warn": 12.0},
}

_face_cascade = None


def _tier(value: float, fail: float, warn: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "FAIL" if value < fail else "WARN" if value < warn else "PASS"
    return "FAIL" if value > fail else "WARN" if value > warn else "PASS"


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)
    return _face_cascade


def _face_area_ratio(bgr: np.ndarray) -> float:
    """Largest frontal-face box area / image area. 0 if no face found."""
    cascade = _get_face_cascade()
    if cascade.empty():
        return 0.0
    h, w = bgr.shape[:2]
    scale = 400.0 / max(w, 1)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    # Strict settings: avoid flagging lesion texture as a face (PAD-UFES demos).
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=7, minSize=(80, 80))
    if len(faces) == 0:
        return 0.0
    areas = [float(fw * fh) / float(small.shape[0] * small.shape[1]) for (_, _, fw, fh) in faces]
    return float(max(areas))


def _lesion_salience(bgr: np.ndarray) -> dict:
    """How distinct a central lesion is from surrounding skin.

    The classifier only knows 6 lesion classes — no healthy-skin label — so a
    photo of clear skin would still be forced into ACK/NEV/SCC/…. This score
    blocks those frames before referral.
    """
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.GaussianBlur(lab, (0, 0), 20)
    residual = np.linalg.norm(lab - bg, axis=2)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local = cv2.GaussianBlur(gray, (0, 0), 3)
    smooth = cv2.GaussianBlur(gray, (0, 0), 25)
    contrast = np.abs(local - smooth)

    yy, xx = np.ogrid[:256, :256]
    center = (xx - 128) ** 2 + (yy - 128) ** 2 <= 70 ** 2
    peak = float(np.percentile(contrast[center], 95))
    c90 = float(np.percentile(residual[center], 90))
    return {"peak": peak, "c90": c90}


def _skin_metrics(bgr: np.ndarray) -> dict:
    """Skin-likeness metrics for an out-of-domain gate (not a medical skin detector)."""
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    crop = small[32:224, 32:224]

    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    classic = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    broad = cv2.inRange(ycrcb, (0, 120, 70), (255, 185, 140))
    hsv_skin = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 15, 30), (35, 200, 255)),
        cv2.inRange(hsv, (150, 15, 30), (180, 200, 255)),
    )
    inter = cv2.bitwise_and(broad, hsv_skin)

    ab = lab[:, :, 1:].reshape(-1, 2).astype(np.float32)
    med = np.median(ab, axis=0)
    compact = float((np.linalg.norm(ab - med, axis=1) < 12.0).mean())

    return {
        "classic": float((classic > 0).mean()),
        "inter": float((inter > 0).mean()),
        "compact": compact,
    }


def _skin_status(metrics: dict) -> str:
    """FAIL obvious non-skin; keep real lesion photos (incl. darker skin) usable."""
    classic, inter, compact = metrics["classic"], metrics["inter"], metrics["compact"]
    if compact < THRESH["chroma_compact"]["fail"]:
        return "FAIL"
    if classic < THRESH["skin_ratio"]["fail"] and inter < 0.20 and compact < 0.85:
        return "FAIL"
    if classic < THRESH["skin_ratio"]["fail"] and inter < 0.05:
        return "FAIL"
    if (
        compact < THRESH["chroma_compact"]["warn"]
        or (classic < THRESH["skin_ratio"]["warn"] and inter < 0.30)
    ):
        return "WARN"
    return "PASS"


def check(img) -> dict:
    """Grade photo usability before any lesion prediction / referral."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    skin = _skin_metrics(img)
    skin_status = _skin_status(skin)
    face_ratio = _face_area_ratio(img)
    face_status = _tier(
        face_ratio,
        THRESH["face_area"]["fail"],
        THRESH["face_area"]["warn"],
        higher_is_better=False,
    )
    sal = _lesion_salience(img)
    lesion_status = _tier(sal["peak"], **THRESH["lesion_peak"])
    checks = {
        "sharpness": {"value": round(sharp, 2), "status": _tier(sharp, **THRESH["sharpness"])},
        "resolution": {"value": min(h, w), "status": _tier(min(h, w), **THRESH["min_side"])},
        "skin_content": {
            "value": round(skin["classic"], 3),
            "compactness": round(skin["compact"], 3),
            "status": skin_status,
        },
        "face_selfie": {
            "value": round(face_ratio, 3),
            "status": face_status,
        },
        "lesion_visible": {
            "value": round(sal["peak"], 2),
            "status": lesion_status,
        },
    }
    if bright < THRESH["brightness_low"]["warn"]:
        st = _tier(bright, **THRESH["brightness_low"])
    else:
        st = _tier(
            bright,
            THRESH["brightness_high"]["fail"],
            THRESH["brightness_high"]["warn"],
            higher_is_better=False,
        )
    checks["exposure"] = {"value": round(bright, 1), "status": st}
    statuses = [c["status"] for c in checks.values()]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    advice = []
    if checks["face_selfie"]["status"] == "FAIL":
        advice.append(
            "This looks like a face or selfie, not a lesion close-up. "
            "Crop tightly around the spot on the skin (about 15 cm away) and retake."
        )
    elif checks["face_selfie"]["status"] == "WARN":
        advice.append(
            "A face is visible in the frame. Move closer so only the lesion fills most of the photo."
        )
    if checks["lesion_visible"]["status"] == "FAIL":
        advice.append(
            "No clear lesion/spot stands out from the surrounding skin. "
            "This app only screens a visible lesion — not clear skin or a full face. "
            "Photograph one spot up close, or see a doctor if you are worried."
        )
    elif checks["lesion_visible"]["status"] == "WARN":
        advice.append(
            "The lesion contrast is weak. Move closer and center the spot so it fills more of the frame."
        )
    if checks["skin_content"]["status"] == "FAIL":
        advice.append(
            "This does not look like a close-up skin lesion photo. "
            "Upload a clear photo of the skin area (not objects, food, screens or scenery)."
        )
    elif checks["skin_content"]["status"] == "WARN":
        advice.append(
            "Little skin is visible. Move closer so the lesion and surrounding skin fill most of the frame."
        )
    if checks["sharpness"]["status"] != "PASS":
        advice.append("Hold the phone steady and tap the lesion to focus.")
    if checks["exposure"]["status"] != "PASS":
        advice.append("Retake in even daylight, avoid flash glare and shadows.")
    if checks["resolution"]["status"] != "PASS":
        advice.append("Move closer (about 15 cm) so the lesion fills the frame.")
    return {"overall": overall, "checks": checks, "advice": advice}
