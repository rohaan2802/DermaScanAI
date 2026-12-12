"""Ensure encoder.onnx + encoder_meta.json exist under models/ (scc_head.json is committed).

Used at Docker build and again at container start so Render free still works if the
build-time GitHub download was skipped or cached as a failed layer.
"""
from __future__ import annotations

import os
import sys
import urllib.request

DEFAULT_URL = "https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1"
FALLBACK_URL = "https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1"
FILES = {
    "encoder.onnx": 200_000_000,  # ViT-B/16 ~300 MB
    "encoder_meta.json": 50,      # tiny
}


def _dir() -> str:
    return os.environ.get(
        "DERMASCAN_MODELS_DIR",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
    )


def needed(models_dir: str) -> list[str]:
    missing = []
    for name, min_size in FILES.items():
        path = os.path.join(models_dir, name)
        if not os.path.isfile(path) or os.path.getsize(path) < min_size:
            missing.append(name)
    return missing


def _bases(base_url: str) -> list[str]:
    primary = (base_url or DEFAULT_URL).rstrip("/")
    bases = [primary]
    # Common misconfig: Render env still points at a non-existent final-onnx-v1 tag.
    for alt in (DEFAULT_URL, FALLBACK_URL):
        alt = alt.rstrip("/")
        if alt not in bases:
            bases.append(alt)
    return bases


def download(models_dir: str, base_url: str) -> None:
    os.makedirs(models_dir, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "DermaScanAI-final-ensure-weights/1.0")]
    urllib.request.install_opener(opener)
    for name, min_size in FILES.items():
        dst = os.path.join(models_dir, name)
        if os.path.isfile(dst) and os.path.getsize(dst) >= min_size:
            print(f"{name}: ok ({os.path.getsize(dst):,} bytes)", flush=True)
            continue
        tmp = dst + ".part"
        last_err = None
        done = False
        for base in _bases(base_url):
            url = f"{base}/{name}"
            print(f"{name}: downloading {url} ...", flush=True)
            for attempt in range(1, 4):
                try:
                    urllib.request.urlretrieve(url, tmp)
                    size = os.path.getsize(tmp)
                    if size < min_size:
                        raise OSError(f"{name} too small ({size} bytes) — got an error page?")
                    os.replace(tmp, dst)
                    print(f"{name}: saved ({size:,} bytes)", flush=True)
                    last_err = None
                    done = True
                    break
                except Exception as e:
                    last_err = e
                    print(f"{name}: attempt {attempt}/3 failed: {e}", flush=True)
                    if os.path.exists(tmp):
                        os.remove(tmp)
            if done:
                break
        if not done:
            raise SystemExit(f"failed to fetch {name}: {last_err}")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    require = "--require" in args
    models_dir = _dir()
    base = os.environ.get("MODEL_URL", DEFAULT_URL)
    missing = needed(models_dir)
    if not missing:
        print(f"models ready in {models_dir}", flush=True)
        return 0
    print(f"missing {missing} in {models_dir}; fetching from {base}", flush=True)
    try:
        download(models_dir, base)
    except SystemExit as e:
        if require:
            raise
        print(f"WARNING: {e} — app will start without ONNX encoder", flush=True)
        return 0
    return 0 if not needed(models_dir) else (1 if require else 0)


if __name__ == "__main__":
    raise SystemExit(main())
