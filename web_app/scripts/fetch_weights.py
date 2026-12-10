"""Download the trained model (model.onnx + head.npz) from the GitHub Release into backend/weights/.

    python scripts/fetch_weights.py            # skips files that are already there
    python scripts/fetch_weights.py --force    # download again

Same release the Dockerfile uses. MODEL_URL overrides the download folder.
"""
import argparse
import os
import sys
import urllib.request

URL = os.environ.get("MODEL_URL", "https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1")
WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "weights")
FILES = {"model.onnx": 100_000_000, "head.npz": 10_000}  # rough minimum sizes, catches HTML error pages


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(WEIGHTS, exist_ok=True)
    for name, min_size in FILES.items():
        dst = os.path.join(WEIGHTS, name)
        if os.path.exists(dst) and os.path.getsize(dst) >= min_size and not args.force:
            print(f"{name}: already present ({os.path.getsize(dst):,} bytes)")
            continue
        tmp = dst + ".part"
        print(f"{name}: downloading from {URL} ...", flush=True)
        try:
            urllib.request.urlretrieve(f"{URL}/{name}", tmp)
        except OSError as e:
            print(f"{name}: download failed: {e}", file=sys.stderr)
            return 1
        if os.path.getsize(tmp) < min_size:
            os.remove(tmp)
            print(f"{name}: the downloaded file is too small, the release may be missing it", file=sys.stderr)
            return 1
        os.replace(tmp, dst)
        print(f"{name}: saved ({os.path.getsize(dst):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
