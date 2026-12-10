"""Photo quality gate. Thresholds are tiered (PASS/WARN/FAIL) because the
defense POC showed there is no single blur cut-off for smartphone skin photos.

Also rejects clearly non-skin / irrelevant photos (coffee cups, objects, scenery)
so the lesion classifier never assigns a high-risk referral to junk input.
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
}


def _tier(value: float, fail: float, warn: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "FAIL" if value < fail else "WARN" if value < warn else "PASS"
    return "FAIL" if value > fail else "WARN" if value > warn else "PASS"


def _skin_metrics(bgr: np.ndarray) -> dict:
    """Skin-likeness metrics for an out-of-domain gate (not a medical skin detector)."""
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    crop = small[32:224, 32:224]

    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    # Classic OpenCV skin envelope (Cr/Cb). Broad envelope helps darker tones.
    classic = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    broad = cv2.inRange(ycrcb, (0, 120, 70), (255, 185, 140))
    # Cap saturation: paint/plastic/food are often hyper-saturated vs skin.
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
    # Objects / food / scenery: colors do not form a tight skin-like cluster.
    if compact < THRESH["chroma_compact"]["fail"]:
        return "FAIL"
    # Almost no skin-tone pixels — but a very tight chroma cluster can still be real skin
    # under odd white-balance (seen on some PAD-UFES phone photos).
    if classic < THRESH["skin_ratio"]["fail"] and inter < 0.20 and compact < 0.85:
        return "FAIL"
    # Uniform non-skin fields (blue wall, green screen): compact is high but skin masks are empty.
    if classic < THRESH["skin_ratio"]["fail"] and inter < 0.05:
        return "FAIL"
    if (
        compact < THRESH["chroma_compact"]["warn"]
        or (classic < THRESH["skin_ratio"]["warn"] and inter < 0.30)
    ):
        return "WARN"
    return "PASS"


def check(img) -> dict:
    """Grade sharpness, resolution, exposure and skin-likeness as PASS/WARN/FAIL."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    skin = _skin_metrics(img)
    skin_status = _skin_status(skin)
    checks = {
        "sharpness": {"value": round(sharp, 2), "status": _tier(sharp, **THRESH["sharpness"])},
        "resolution": {"value": min(h, w), "status": _tier(min(h, w), **THRESH["min_side"])},
        "skin_content": {
            "value": round(skin["classic"], 3),
            "compactness": round(skin["compact"], 3),
            "status": skin_status,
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
