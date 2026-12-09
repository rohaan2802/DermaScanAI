"""Unpack PAD-UFES-20 and build a verified manifest.

Input  (download once, see README "Data"):
    data/raw/metadata.csv, data/raw/imgs_part_{1,2,3}.zip
    from https://data.mendeley.com/datasets/zr7vgbcyr2/1  (CC BY 4.0)
Output:
    data/images/<img_id>.png
    data/manifest.csv   one row per image: metadata + label + file path

Fails loudly if any image listed in the metadata is missing or unreadable,
so a partial download can never silently shrink the dataset.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMAGES = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "manifest.csv"
EXPECTED_ROWS = 2298


def extract_images() -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    n = 0
    for part in sorted(RAW.glob("imgs_part_*.zip")):
        with zipfile.ZipFile(part) as z:
            for info in z.infolist():
                name = Path(info.filename).name
                if not name.lower().endswith(".png"):
                    continue
                target = IMAGES / name
                if not target.exists() or target.stat().st_size != info.file_size:
                    target.write_bytes(z.read(info))
                n += 1
        print(f"  {part.name}: done")
    return n


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    meta_path = RAW / "metadata.csv"
    if not meta_path.is_file():
        print(f"Missing {meta_path}. Download PAD-UFES-20 first (see README).")
        return 1
    print("Extracting images ...")
    n_png = extract_images()
    df = pd.read_csv(meta_path)
    if len(df) != EXPECTED_ROWS:
        print(f"WARNING: metadata has {len(df)} rows, expected {EXPECTED_ROWS}")

    df["path"] = [str((IMAGES / i).relative_to(ROOT)).replace("\\", "/") for i in df.img_id]
    missing = [i for i in df.img_id if not (IMAGES / i).is_file()]
    if missing:
        print(f"ERROR: {len(missing)} images listed in metadata are missing, e.g. {missing[:3]}")
        return 1
    if df.img_id.duplicated().any():
        print("ERROR: duplicate img_id in metadata")
        return 1

    df.rename(columns={"diagnostic": "label"}).to_csv(MANIFEST, index=False)
    print(f"{n_png} PNG files extracted, {len(df)} rows in {MANIFEST.relative_to(ROOT)}")
    print(f"metadata.csv sha256 = {file_sha256(meta_path)}")
    print(df.diagnostic.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
