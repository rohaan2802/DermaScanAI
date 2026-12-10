"""Download the pretrained image encoder into model_cache/ (one time, ~330 MB).

    python scripts/fetch_encoder.py              # the encoder the app uses
    python scripts/fetch_encoder.py --imagenet   # also the comparison encoder

Only the three files the app needs are fetched. Used by the release pipeline
and by anyone setting the project up on a new machine.
"""

from __future__ import annotations

import argparse
import os

from dermascan import paths
from dermascan.encoder import ENCODER_ID, IMAGENET_ENCODER_ID

FILES = ["config.json", "preprocessor_config.json", "*.safetensors"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagenet", action="store_true")
    args = ap.parse_args()
    os.environ["HF_HOME"] = str(paths.encoder_cache_dir())
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download
    for model_id in [ENCODER_ID] + ([IMAGENET_ENCODER_ID] if args.imagenet else []):
        path = snapshot_download(model_id, allow_patterns=FILES)
        print(f"{model_id} -> {path}")


if __name__ == "__main__":
    main()
