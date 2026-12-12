"""ONNX Runtime image encoder (Render-free path; no PyTorch).

Prefers models/encoder.int8.onnx (~87 MB) for free-tier RAM, else encoder.onnx.
Grad-CAM is not available on this path.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import cv2
import numpy as np

from dermascan import paths


def _pick_onnx(models: Path) -> Path:
    int8 = models / "encoder.int8.onnx"
    fp32 = models / "encoder.onnx"
    if int8.is_file() and int8.stat().st_size > 1_000_000:
        return int8
    return fp32


class OnnxImageEncoder:
    def __init__(self, onnx_path=None, meta_path=None):
        models = paths.models_dir()
        self.onnx_path = Path(onnx_path or _pick_onnx(models))
        self.meta_path = Path(meta_path or (models / "encoder_meta.json"))
        self.ready = False
        self.error = None
        self.model_id = ""
        self.size, self.mean, self.std = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        self._sess = None

    def load(self) -> OnnxImageEncoder:
        try:
            import onnxruntime as ort

            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"missing {self.onnx_path}")
            if self.meta_path.is_file():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.model_id = meta.get("encoder_id", "")
                self.size = int(meta.get("size", self.size))
                self.mean = tuple(meta.get("mean", self.mean))
                self.std = tuple(meta.get("std", self.std))
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(os.environ.get("ORT_NUM_THREADS", "1"))
            so.inter_op_num_threads = 1
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            provider_opts = {
                "arena_extend_strategy": "kSameAsRequested",
                "intra_op_num_threads": so.intra_op_num_threads,
            }
            self._sess = ort.InferenceSession(
                str(self.onnx_path),
                so,
                providers=[("CPUExecutionProvider", provider_opts)],
            )
            self.ready = True
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.ready = False
        return self

    def _require(self):
        if not self.ready:
            raise RuntimeError(f"ONNX encoder not loaded: {self.error or 'call load() first'}")

    def preprocess(self, rgb_images):
        batch = []
        mean = np.array(self.mean, np.float32)
        std = np.array(self.std, np.float32)
        for rgb in rgb_images:
            img = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA)
            arr = img.astype(np.float32) / 255.0
            arr = (arr - mean) / std
            batch.append(arr.transpose(2, 0, 1))
        return np.ascontiguousarray(np.stack(batch), dtype=np.float32)

    def embed(self, rgb_images, with_stand_in_logits: bool = False):
        """Embed images one-at-a-time to keep peak RAM low on Render free."""
        self._require()
        if with_stand_in_logits:
            raise RuntimeError("stand-in logits are not available on the ONNX path")
        outs = []
        for rgb in rgb_images:
            x = self.preprocess([rgb])
            y = self._sess.run(None, {"pixel_values": x})[0]
            outs.append(y[0].astype(np.float32, copy=True))
            del x, y
        gc.collect()
        return np.stack(outs, axis=0)
