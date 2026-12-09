"""Embed flipped, rotated and zoomed copies of every photo (iteration 2).

The head in iteration 1 saw each photo once, as taken. Phone photos of a
lesion have no fixed orientation, so a flipped or rotated copy is still a
valid photo of the same lesion. This script embeds five such views with the
dermoscopy encoder so training/train.py can test two uses of them:

    E7  train on every view (6x more rows), predict on the photo as taken
    E8  same training, and average the prediction over all views at test time

E10, the iteration-2 model, combines E8 with the "unknown" fill (E9). The
views are defined once, in dermascan.enhance.VIEWS, so the app averages over
exactly the views the head was trained on.

Writes data/features/derm_views.npz with img_id (N,) and emb (N, V, 768),
V = 5 (every view except the original, which extract_features.py already
embeds). Resumable, like extract_features.py. About 40 minutes on a laptop CPU.

    python -m training.extract_views [--limit N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dermascan import enhance
from dermascan.encoder import ENCODER_ID, ImageEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "features"
BATCH = 32

VIEWS = [v for v in enhance.VIEWS if v != "original"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    if args.limit:
        df = df.head(args.limit)
    enc = ImageEncoder(ENCODER_ID).load()
    if not enc.ready:
        print(f"Could not load encoder: {enc.error}")
        return 1

    cache = OUT / "view_batches"
    cache.mkdir(parents=True, exist_ok=True)
    chunks = []
    start, computed = time.time(), 0
    for b in range(0, len(df), BATCH):
        rows = df.iloc[b:b + BATCH]
        part = cache / f"{b:05d}_{len(rows)}.npy"
        if part.exists():
            emb = np.load(part)
        else:
            photos = [enhance.bgr_to_rgb(enhance.resize_to_work(enhance.load_image(ROOT / p)))
                      for p in rows.path]
            per_view = [enc.embed([enhance.views(im, [v])[0] for im in photos])
                        for v in VIEWS]
            emb = np.stack(per_view, axis=1)              # (n, V, 768)
            np.save(part, emb)
            computed += len(rows)
        chunks.append(emb)
        done = min(b + BATCH, len(df))
        rate = computed / max(time.time() - start, 1e-6)
        left = (len(df) - done) / rate / 60 if rate else 0
        print(f"  {done}/{len(df)} images  ({rate:.1f} img/s, ~{left:.1f} min left)", flush=True)

    path = OUT / "derm_views.npz"
    np.savez_compressed(path, img_id=df.img_id.to_numpy().astype(str),
                        emb=np.concatenate(chunks).astype(np.float32),
                        views=np.array(VIEWS))
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
