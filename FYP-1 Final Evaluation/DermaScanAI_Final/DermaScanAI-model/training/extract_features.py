"""Run every image through the frozen encoder(s) once and cache the embeddings.

For each encoder and each input variant ("original" photo, "enhanced" photo)
this writes data/features/<encoder-tag>_<variant>.npz with:
    img_id (N,)   emb (N, 768)
The dermoscopy encoder on original photos also stores the stand-in's HAM10000
logits, so the POC classifier can be scored on PAD-UFES-20 as a baseline.

Embedding once means training and every experiment afterwards takes seconds,
not hours, on a laptop CPU. About 15 minutes for both encoders.

    python -m training.extract_features [--limit N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dermascan import enhance
from dermascan.encoder import ENCODER_ID, IMAGENET_ENCODER_ID, ImageEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "features"
ENCODERS = {"derm": ENCODER_ID, "imagenet": IMAGENET_ENCODER_ID}
VARIANTS = ("original", "enhanced")
BATCH = 32


def load_variants(path: Path) -> dict:
    work = enhance.resize_to_work(enhance.load_image(ROOT / path))
    return {"original": enhance.bgr_to_rgb(work),
            "enhanced": enhance.bgr_to_rgb(enhance.enhance(work))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    args = ap.parse_args(argv)

    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    if args.limit:
        df = df.head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)

    encoders = {}
    for tag in args.encoders:
        enc = ImageEncoder(ENCODERS[tag]).load()
        if not enc.ready:
            print(f"Could not load {tag} encoder: {enc.error}")
            return 1
        encoders[tag] = enc

    # Each batch is cached as soon as it is done, so an interrupted run picks
    # up where it stopped instead of starting the half-hour job again.
    cache = OUT / "batches"
    cache.mkdir(exist_ok=True)
    store = {(t, v): [] for t in encoders for v in VARIANTS}
    stand_in = []
    start, computed = time.time(), 0
    for b in range(0, len(df), BATCH):
        rows = df.iloc[b:b + BATCH]
        part = cache / f"{b:05d}_{len(rows)}.npz"
        if part.exists():
            z = np.load(part)
        else:
            images = [load_variants(p) for p in rows.path]
            out = {}
            for tag, enc in encoders.items():
                for variant in VARIANTS:
                    batch = [im[variant] for im in images]
                    if tag == "derm" and variant == "original":
                        out[f"{tag}_{variant}"], out["stand_in"] = enc.embed(
                            batch, with_stand_in_logits=True)
                    else:
                        out[f"{tag}_{variant}"] = enc.embed(batch)
            np.savez(part, **out)
            z = out
            computed += len(rows)
        for key in store:
            store[key].append(z[f"{key[0]}_{key[1]}"])
        if "stand_in" in z:
            stand_in.append(z["stand_in"])
        done = min(b + BATCH, len(df))
        rate = computed / max(time.time() - start, 1e-6)
        left = (len(df) - done) / rate / 60 if rate else 0
        print(f"  {done}/{len(df)} images  ({rate:.1f} img/s, ~{left:.1f} min left)",
              flush=True)

    ids = df.img_id.to_numpy().astype(str)   # plain strings: loads without pickle
    for (tag, variant), chunks in store.items():
        extra = {}
        if tag == "derm" and variant == "original":
            extra["stand_in_logits"] = np.concatenate(stand_in)
            extra["stand_in_labels"] = np.array(
                [encoders["derm"]._model.config.id2label[i]
                 for i in range(extra["stand_in_logits"].shape[1])])
        path = OUT / f"{tag}_{variant}.npz"
        np.savez_compressed(path, img_id=ids, emb=np.concatenate(chunks), **extra)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
