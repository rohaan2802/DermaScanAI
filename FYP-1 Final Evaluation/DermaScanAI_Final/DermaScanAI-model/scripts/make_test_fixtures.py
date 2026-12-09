"""Embed the bundled sample photos once, so CI can test the real trained head
on real image features without PyTorch (tests/test_model_artifact.py).

    python scripts/make_test_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dermascan import enhance
from dermascan.encoder import ENCODER_ID, ImageEncoder

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    index = json.loads((ROOT / "samples" / "samples_index.json").read_text("utf-8"))
    enc = ImageEncoder(ENCODER_ID).load()
    if not enc.ready:
        raise SystemExit(enc.error)
    names = list(enhance.VIEWS)
    files, orig, enh, views = [], [], [], []
    for rec in index:
        work = enhance.resize_to_work(enhance.load_image(ROOT / "samples" / rec["file"]))
        rgb = enhance.bgr_to_rgb(work)
        orig.append(enc.embed([rgb])[0])
        enh.append(enc.embed([enhance.bgr_to_rgb(enhance.enhance(work))])[0])
        views.append(enc.embed(enhance.views(rgb, names)))       # (len(names), 768)
        files.append(rec["file"])
    out = ROOT / "tests" / "fixtures" / "sample_embeddings.npz"
    np.savez_compressed(out, files=np.array(files), original=np.array(orig),
                        enhanced=np.array(enh), views=np.array(views),
                        view_names=np.array(names), encoder_id=np.array(ENCODER_ID))
    print(f"wrote {out} ({len(files)} samples)")


if __name__ == "__main__":
    main()
