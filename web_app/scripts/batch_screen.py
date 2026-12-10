"""Batch screening: run the full DermaScanAI pipeline on a folder of photos and write CSV summaries.

Same steps as POST /api/screen (quality gate -> enhancement -> classifier -> referral rule), in one
process and without a server. Useful for screening a clinic's photo folder or re-checking a dataset.

    cd web_app/backend
    python ../scripts/batch_screen.py PHOTO_FOLDER                     # writes ./batch_results/
    python ../scripts/batch_screen.py PHOTO_FOLDER -r --gradcam --out results_2026_12

Outputs (in --out)
    screening.csv   one row per photo: quality checks, all six class probabilities, referral and reasons
    summary.csv     photos per referral level and per top class, with percentages
    summary.json    the summary plus the model, thresholds and run time
    gradcam/        optional SCC Grad-CAM overlays

Exit codes: 0 done, 1 no photos / bad folder, 2 trained model not installed (demo mode).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))

import cv2  # noqa: E402

from app import config, enhance, main, quality, referral  # noqa: E402
from app.model_common import CLASSES  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
LEVELS = ["HIGH", "UNCERTAIN", "LOW", "RETAKE"]
COLUMNS = (["image", "quality", "sharpness", "exposure", "resolution", "top_class"]
           + [f"p_{c}" for c in CLASSES] + ["referral", "reasons", "seconds"])


def find_images(folder: str, recursive: bool = False) -> List[str]:
    """Photo paths under folder, sorted, relative to folder."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXT):
                found.append(os.path.relpath(os.path.join(root, f), folder))
        if not recursive:
            break
    return found


def screen_image(clf, path: str, name: str, gradcam_dir: Optional[str] = None) -> Dict[str, object]:
    """Screen one photo and return a flat CSV row."""
    t = time.perf_counter()
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    row: Dict[str, object] = {c: "" for c in COLUMNS}
    row["image"] = name
    if img is None:
        row.update(quality="UNREADABLE", referral="RETAKE", reasons="file is not a readable image")
    else:
        q = quality.check(img)
        row.update(quality=q["overall"], sharpness=q["checks"]["sharpness"]["value"],
                   exposure=q["checks"]["exposure"]["value"], resolution=q["checks"]["resolution"]["value"])
        if q["overall"] == "FAIL":
            dec = referral.decide({}, "FAIL")
        else:
            enh = enhance.apply(clf.enhancement, img)
            probs = clf.predict(enh)
            dec = referral.decide(probs, q["overall"])
            row["top_class"] = max(probs, key=probs.get)
            row.update({f"p_{c}": round(probs[c], 4) for c in CLASSES})
            if gradcam_dir:
                out = os.path.join(gradcam_dir, os.path.splitext(name.replace(os.sep, "__"))[0] + "_gradcam.jpg")
                cv2.imwrite(out, clf.gradcam(enh, "SCC"))
        row.update(referral=dec["level"], reasons="; ".join(dec["reasons"]))
    row["seconds"] = round(time.perf_counter() - t, 3)
    return row


def summarise(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Counts per referral level and per top class."""
    levels = Counter(r["referral"] for r in rows)
    tops = Counter(r["top_class"] for r in rows if r["top_class"])
    return {"photos": len(rows),
            "referral_levels": {lv: levels.get(lv, 0) for lv in LEVELS},
            "top_classes": {c: tops.get(c, 0) for c in CLASSES},
            "mean_seconds_per_photo": round(sum(float(r["seconds"]) for r in rows) / max(len(rows), 1), 3)}


def write_outputs(out: str, rows: List[Dict[str, object]], summary: Dict[str, object], clf) -> None:
    with open(os.path.join(out, "screening.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n = max(summary["photos"], 1)
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "value", "photos", "percent"])
        for lv, k in summary["referral_levels"].items():
            w.writerow(["referral", lv, k, round(100 * k / n, 1)])
        for c, k in summary["top_classes"].items():
            w.writerow(["top_class", c, k, round(100 * k / n, 1)])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"run_at": datetime.now().isoformat(timespec="seconds"), "app_version": config.APP_VERSION,
                   "model": {"arch": clf.arch, "enhancement": clf.enhancement},
                   "referral_thresholds": {"scc": referral.SCC_THRESHOLD, "cancer": referral.CANCER_THRESHOLD,
                                           "confidence_gate": referral.CONF_GATE},
                   "summary": summary}, fh, indent=1)


def main_cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Screen a folder of skin photos and write CSV summaries.")
    ap.add_argument("folder", help="folder with photos (.png .jpg .jpeg .bmp .webp)")
    ap.add_argument("--out", default="batch_results", help="output folder (default: ./batch_results)")
    ap.add_argument("-r", "--recursive", action="store_true", help="also look in sub-folders")
    ap.add_argument("--gradcam", action="store_true", help="save an SCC Grad-CAM overlay per photo")
    ap.add_argument("--limit", type=int, default=0, help="screen only the first N photos")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.folder):
        print(f"Folder not found: {args.folder}", file=sys.stderr)
        return 1
    names = find_images(args.folder, args.recursive)
    if args.limit > 0:
        names = names[:args.limit]
    if not names:
        print(f"No photos ({', '.join(IMAGE_EXT)}) in {args.folder}", file=sys.stderr)
        return 1
    clf = main.get_classifier()
    if not clf.trained and os.environ.get("DERMA_ALLOW_UNTRAINED") != "1":
        print("The trained model is not installed (web_app/backend/weights/model.onnx + head.npz), "
              "so nothing can be screened.", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    gdir = os.path.join(args.out, "gradcam") if args.gradcam else None
    if gdir:
        os.makedirs(gdir, exist_ok=True)

    rows = []
    for i, name in enumerate(names, 1):
        r = screen_image(clf, os.path.join(args.folder, name), name, gdir)
        rows.append(r)
        print(f"[{i}/{len(names)}] {name[:56]:56s} {r['quality']:10s} {r['top_class'] or '-':4s} {r['referral']}")
    summary = summarise(rows)
    write_outputs(args.out, rows, summary, clf)
    lv = summary["referral_levels"]
    print(f"{summary['photos']} photos: " + ", ".join(f"{k} {v}" for k, v in lv.items())
          + f". CSV files in {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
