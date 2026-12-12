"""Ensure ONNX encoder weights exist under models/ (scc_head.json is committed).

Prefers encoder.int8.onnx (~87 MB) for Render free 512 MB RAM, falls back to
encoder.onnx (~328 MB). Used at Docker build and again at container start.
"""
from __future__ import annotations

import os
import sys
import urllib.request

DEFAULT_URL = "https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1"
FALLBACK_URL = "https://github.com/rohaan2802/DermaScanAI/releases/download/models-v1"

# Prefer low-RAM int8 first; fp32 only if int8 missing.
CANDIDATES = [
    ("encoder.int8.onnx", 40_000_000),
    ("encoder.onnx", 200_000_000),
]
META = ("encoder_meta.json", 50)


def _dir() -> str:
    return os.environ.get(
        "DERMASCAN_MODELS_DIR",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
    )


def _encoder_present(models_dir: str) -> str | None:
    for name, min_size in CANDIDATES:
        path = os.path.join(models_dir, name)
        if os.path.isfile(path) and os.path.getsize(path) >= min_size:
            return name
    return None


def needed(models_dir: str) -> list[str]:
    missing = []
    if _encoder_present(models_dir) is None:
        # ask for int8 first (smaller download on free tier)
        missing.append(CANDIDATES[0][0])
    meta = os.path.join(models_dir, META[0])
    if not os.path.isfile(meta) or os.path.getsize(meta) < META[1]:
        missing.append(META[0])
    return missing


def _bases(base_url: str) -> list[str]:
    primary = (base_url or DEFAULT_URL).rstrip("/")
    bases = [primary]
    for alt in (DEFAULT_URL, FALLBACK_URL):
        alt = alt.rstrip("/")
        if alt not in bases:
            bases.append(alt)
    return bases


def _fetch_one(name: str, min_size: int, models_dir: str, base_url: str) -> None:
    dst = os.path.join(models_dir, name)
    if os.path.isfile(dst) and os.path.getsize(dst) >= min_size:
        print(f"{name}: ok ({os.path.getsize(dst):,} bytes)", flush=True)
        return
    tmp = dst + ".part"
    last_err = None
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
                return
            except Exception as e:
                last_err = e
                print(f"{name}: attempt {attempt}/3 failed: {e}", flush=True)
                if os.path.exists(tmp):
                    os.remove(tmp)
    raise SystemExit(f"failed to fetch {name}: {last_err}")


def download(models_dir: str, base_url: str) -> None:
    os.makedirs(models_dir, exist_ok=True)
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "DermaScanAI-final-ensure-weights/1.1")]
    urllib.request.install_opener(opener)

    if _encoder_present(models_dir) is None:
        # try int8 then fp32
        err = None
        for name, min_size in CANDIDATES:
            try:
                _fetch_one(name, min_size, models_dir, base_url)
                break
            except SystemExit as e:
                err = e
                print(f"WARNING: {e} — trying next candidate", flush=True)
        if _encoder_present(models_dir) is None:
            raise SystemExit(err or "no encoder weight downloaded")
    else:
        print(f"encoder ready: {_encoder_present(models_dir)}", flush=True)

    _fetch_one(META[0], META[1], models_dir, base_url)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    require = "--require" in args
    models_dir = _dir()
    base = os.environ.get("MODEL_URL", DEFAULT_URL)
    missing = needed(models_dir)
    if not missing:
        print(f"models ready in {models_dir} ({_encoder_present(models_dir)})", flush=True)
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
