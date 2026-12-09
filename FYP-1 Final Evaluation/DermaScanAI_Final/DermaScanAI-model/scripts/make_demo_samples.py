"""Draw the bundled demo photos from the HELD-OUT TEST PATIENTS.

The demo must never show a photo the model was trained on, or a correct
answer proves nothing. This script recreates the same patient-level split as
training/train.py, then draws photos per class at random (fixed seed) from the
test patients only. Photos are drawn without looking at the model's output,
so the demo includes whatever mistakes the model makes on them.

Each photo is downscaled (longest edge 1024 px, JPEG) to keep the repository
small, and stored with its PAD-UFES-20 record minus every identifier.
PAD-UFES-20 is CC BY 4.0 (Pacheco et al., 2020).

    python scripts/make_demo_samples.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dermascan import enhance, metadata
from training.splits import patient_holdout
from training.train import SEED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples"
PER_CLASS = {"SCC": 3, "ACK": 2, "BCC": 2, "MEL": 1, "NEV": 2, "SEK": 2}
DRAW_SEED = 7
NAMES = {"SCC": "Squamous cell carcinoma", "ACK": "Actinic keratosis",
         "BCC": "Basal cell carcinoma", "MEL": "Melanoma", "NEV": "Nevus",
         "SEK": "Seborrheic keratosis"}


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    _, test = patient_holdout(df.label.to_numpy(), df.patient_id.to_numpy(), seed=SEED)
    pool = df.iloc[test]
    rng = np.random.default_rng(DRAW_SEED)

    for old in OUT.glob("*"):
        old.unlink()
    OUT.mkdir(exist_ok=True)
    index = []
    for label, n in PER_CLASS.items():
        cand = pool[pool.label == label].drop_duplicates("patient_id")
        picks = cand.iloc[rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
        for k, row in enumerate(picks.to_dict("records"), 1):
            img = enhance.load_image(ROOT / row["path"])
            h, w = img.shape[:2]
            s = 1024 / max(h, w)
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            name = f"{label.lower()}_{k}.jpg"
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(OUT / name))
            form = metadata.from_pad_row(row)
            index.append({
                "file": name, "label": label, "diagnosis": NAMES[label],
                "confirmed": "biopsy" if row["biopsed"] else "clinical consensus",
                "age": form["age"], "region": form["region"], "symptoms": form["symptoms"],
                "sex": form["sex"], "fitzpatrick": form["fitzpatrick"],
                "diameter_mm": form["diameter_mm"], "split": "test",
            })

    # Quality-gate demos: a real test photo, deliberately degraded.
    base = enhance.resize_to_work(enhance.load_image(OUT / "scc_1.jpg"))
    cv2.imencode(".jpg", cv2.GaussianBlur(base, (25, 25), 0))[1].tofile(
        str(OUT / "quality_test_blurred.jpg"))
    cv2.imencode(".jpg", (base * 0.22).astype(np.uint8))[1].tofile(
        str(OUT / "quality_test_too_dark.jpg"))
    index += [
        {"file": "quality_test_blurred.jpg", "label": None,
         "title": "Quality test: blurred photo",
         "note": "A test-set SCC photo deliberately blurred, to show the quality gate."},
        {"file": "quality_test_too_dark.jpg", "label": None,
         "title": "Quality test: too dark",
         "note": "A test-set SCC photo deliberately darkened, to show the quality gate."},
    ]
    (OUT / "samples_index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    (OUT / "ATTRIBUTION.md").write_text(
        "# Sample photos\n\n"
        "From PAD-UFES-20 (Pacheco et al., 2020, *Data in Brief*), "
        "https://data.mendeley.com/datasets/zr7vgbcyr2/1, licensed CC BY 4.0. "
        "Downscaled to 1024 px. All identifiers removed.\n\n"
        "Drawn at random (seed 7) from the held-out **test** patients, so the model "
        "never saw them in training. The two `quality_test_*` images are deliberately "
        "degraded copies of `scc_1.jpg`.\n", encoding="utf-8")
    print(f"wrote {len(index)} samples to {OUT}")


if __name__ == "__main__":
    main()
