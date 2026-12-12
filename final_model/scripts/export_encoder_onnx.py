"""Export the frozen ViT-B/16 encoder to ONNX for Render-free (no PyTorch) inference.

Usage (from final_model/, with torch+transformers installed once):
    python scripts/export_encoder_onnx.py
    python scripts/export_encoder_onnx.py --out models/encoder.onnx

Output: models/encoder.onnx (~300 MB) + models/encoder_meta.json
Upload both to a GitHub Release for Docker/Render download (same pattern as Mid).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "encoder.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    from dermascan.encoder import ENCODER_ID, ImageEncoder

    enc = ImageEncoder(ENCODER_ID).load()
    if not enc.ready:
        print(f"encoder load failed: {enc.error}", file=sys.stderr)
        return 1

    class EmbWrapper(torch.nn.Module):
        def __init__(self, vit):
            super().__init__()
            self.vit = vit

        def forward(self, pixel_values):
            # (N,3,H,W) -> (N,768) CLS embedding after final layernorm
            return self.vit(pixel_values=pixel_values).last_hidden_state[:, 0, :]

    wrapper = EmbWrapper(enc._backbone()).eval()
    dummy = torch.zeros(1, 3, enc.size, enc.size, dtype=torch.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".onnx.part")
    # dynamo=False: classic exporter (stable for ViT CLS extract on torch 2.15+)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(tmp),
        input_names=["pixel_values"],
        output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    tmp.replace(args.out)
    meta = {
        "encoder_id": enc.model_id,
        "size": enc.size,
        "mean": list(enc.mean),
        "std": list(enc.std),
        "embedding_dim": 768,
        "opset": args.opset,
    }
    meta_path = args.out.with_name("encoder_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    print(f"wrote {meta_path}")

    # smoke: onnxruntime vs torch
    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, enc.size, enc.size).astype(np.float32)
    with torch.no_grad():
        ref = wrapper(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"pixel_values": x})[0]
    err = float(np.max(np.abs(ref - got)))
    print(f"max abs error vs torch: {err:.6g}")
    return 0 if err < 1e-4 else 2


if __name__ == "__main__":
    raise SystemExit(main())
