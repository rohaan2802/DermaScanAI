"""Screen every photo in demo_images/ with the installed model and save the results.

Runs the same steps as POST /api/screen (quality gate -> enhancement -> classifier ->
referral rule) inside one Python process, so no server is needed.

    cd web_app/backend
    python ../scripts/screen_demo_images.py                  # writes ../demo_results/
    python ../scripts/screen_demo_images.py --gradcam        # also saves Grad-CAM overlays

Outputs
    demo_results/demo_screening.csv    one row per photo
    demo_results/demo_screening.json   the same rows plus the model and a summary
    demo_results/gradcam/*.jpg         optional SCC Grad-CAM overlays

The label column comes from the file name (PAD-UFES-20 diagnosis of the source photo).
Exit code 2 means the trained model is not installed (demo mode), so nothing was screened.
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(APP_ROOT, "backend"))

import cv2  # noqa: E402

from app import enhance, main, quality, referral  # noqa: E402
from app.model_common import CLASSES  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def label_from_name(name):
    parts = name.split("_")
    return parts[1] if len(parts) > 1 and parts[1] in CLASSES else ""


def screen_one(clf, path, gradcam_dir=None):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"not a readable image: {path}")
    t = time.perf_counter()
    q = quality.check(img)
    row = {"image": os.path.basename(path), "label": label_from_name(os.path.basename(path)),
           "quality": q["overall"], "top_class": "", "p_scc": "", "p_top": "", "referral": ""}
    if q["overall"] == "FAIL":
        row["referral"] = referral.decide({}, "FAIL")["level"]
    else:
        enh = enhance.apply(clf.enhancement, img)
        probs = clf.predict(enh)
        top = max(probs, key=probs.get)
        row.update(top_class=top, p_scc=round(probs["SCC"], 4), p_top=round(probs[top], 4),
                   referral=referral.decide(probs, q["overall"])["level"])
        if gradcam_dir:
            cv2.imwrite(os.path.join(gradcam_dir, os.path.splitext(row["image"])[0] + "_gradcam.jpg"),
                        clf.gradcam(enh, "SCC"))
    row["seconds"] = round(time.perf_counter() - t, 3)
    return row


def summarise(rows):
    levels = {}
    for r in rows:
        levels[r["referral"]] = levels.get(r["referral"], 0) + 1
    scc = [r for r in rows if r["label"] == "SCC"]
    return {
        "photos": len(rows),
        "referral_levels": levels,
        "scc_photos": len(scc),
        "scc_photos_referred_high": sum(r["referral"] == "HIGH" for r in scc),
        "scc_photos_rejected_by_quality_gate": sum(r["referral"] == "RETAKE" for r in scc),
        "top_class_matches_label": sum(r["label"] != "" and r["top_class"] == r["label"] for r in rows),
        "photos_with_label_and_prediction": sum(r["label"] != "" and r["top_class"] != "" for r in rows),
    }


def main_cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", default=os.path.join(APP_ROOT, "demo_images"), help="folder of photos")
    ap.add_argument("--out", default=os.path.join(APP_ROOT, "demo_results"), help="output folder")
    ap.add_argument("--gradcam", action="store_true", help="also save SCC Grad-CAM overlays")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.images):
        print(f"Image folder not found: {args.images}", file=sys.stderr)
        return 1
    files = sorted(f for f in os.listdir(args.images) if f.lower().endswith(IMAGE_EXT))
    if not files:
        print(f"No photos ({', '.join(IMAGE_EXT)}) in {args.images}", file=sys.stderr)
        return 1
    clf = main.get_classifier()
    if not clf.trained:
        print("The trained model is not installed (web_app/backend/weights/model.onnx + head.npz), "
              "so the app is in demo mode and no photo can be screened.", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    gdir = None
    if args.gradcam:
        gdir = os.path.join(args.out, "gradcam")
        os.makedirs(gdir, exist_ok=True)

    rows = []
    for f in files:
        r = screen_one(clf, os.path.join(args.images, f), gdir)
        rows.append(r)
        print(f"{r['image'][:58]:58s} {r['quality']:4s} {r['top_class'] or '-':4s} "
              f"p_SCC={r['p_scc'] if r['p_scc'] != '' else '-':<7} {r['referral']}")

    cols = ["image", "label", "quality", "top_class", "p_scc", "p_top", "referral", "seconds"]
    with open(os.path.join(args.out, "demo_screening.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    with open(os.path.join(args.out, "demo_screening.json"), "w", encoding="utf-8") as fh:
        json.dump({"run_at": datetime.now().isoformat(timespec="seconds"),
                   "python": platform.python_version(),
                   "model": {"arch": clf.arch, "enhancement": clf.enhancement},
                   "referral_thresholds": {"scc": referral.SCC_THRESHOLD, "cancer": referral.CANCER_THRESHOLD,
                                           "confidence_gate": referral.CONF_GATE},
                   "summary": summary, "rows": rows}, fh, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"Saved {len(rows)} rows to {os.path.join(args.out, 'demo_screening.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
