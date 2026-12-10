"""Photo quality gate. Thresholds are tiered (PASS/WARN/FAIL) because the
defense POC showed there is no single blur cut-off for smartphone skin photos."""
import cv2

# calibrated on PAD-UFES-20 (see experiments/03_quality_calibration.py)
THRESH = {
    "sharpness": {"fail": 4.0, "warn": 10.0},    # variance of Laplacian at 256 px
    "brightness_low": {"fail": 40, "warn": 80},
    "brightness_high": {"fail": 235, "warn": 210},
    "min_side": {"fail": 224, "warn": 300},
}


def _tier(value: float, fail: float, warn: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "FAIL" if value < fail else "WARN" if value < warn else "PASS"
    return "FAIL" if value > fail else "WARN" if value > warn else "PASS"


def check(img) -> dict:
    """Grade sharpness, resolution and exposure as PASS/WARN/FAIL and give retake advice."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    checks = {
        "sharpness": {"value": round(sharp, 2), "status": _tier(sharp, **THRESH["sharpness"])},
        "resolution": {"value": min(h, w), "status": _tier(min(h, w), **THRESH["min_side"])},
    }
    if bright < THRESH["brightness_low"]["warn"]:
        st = _tier(bright, **THRESH["brightness_low"])
    else:
        st = _tier(bright, THRESH["brightness_high"]["fail"], THRESH["brightness_high"]["warn"], higher_is_better=False)
    checks["exposure"] = {"value": round(bright, 1), "status": st}
    statuses = [c["status"] for c in checks.values()]
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    advice = []
    if checks["sharpness"]["status"] != "PASS":
        advice.append("Hold the phone steady and tap the lesion to focus.")
    if checks["exposure"]["status"] != "PASS":
        advice.append("Retake in even daylight, avoid flash glare and shadows.")
    if checks["resolution"]["status"] != "PASS":
        advice.append("Move closer (about 15 cm) so the lesion fills the frame.")
    return {"overall": overall, "checks": checks, "advice": advice}
