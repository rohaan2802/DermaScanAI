"""ONNX Runtime image encoder (Render-free path; no PyTorch).

Drop-in replacement for ImageEncoder.embed() when models/encoder.onnx exists.
Grad-CAM is not available in this path (returns None from ScreeningService).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dermascan import paths


class OnnxImageEncoder:
    def __init__(self, onnx_path=None, meta_path=None):
        self.onnx_path = Path(onnx_path or (paths.models_dir() / "encoder.onnx"))
        self.meta_path = Path(meta_path or (paths.models_dir() / "encoder_meta.json"))
        self.ready = False
        self.error = None
        self.model_id = ""
        self.size, self.mean, self.std = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        self._sess = None

    def load(self) -> "OnnxImageEncoder":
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
            so.intra_op_num_threads = 1
            so.enable_cpu_mem_arena = False
            self._sess = ort.InferenceSession(
                str(self.onnx_path), so, providers=["CPUExecutionProvider"]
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
            img = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
            arr = img.astype(np.float32) / 255.0
            arr = (arr - mean) / std
            batch.append(arr.transpose(2, 0, 1))
        return np.ascontiguousarray(np.stack(batch), dtype=np.float32)

    def embed(self, rgb_images, with_stand_in_logits: bool = False):
        self._require()
        if with_stand_in_logits:
            raise RuntimeError("stand-in logits are not available on the ONNX path")
        x = self.preprocess(rgb_images)
        return self._sess.run(None, {"pixel_values": x})[0].astype(np.float32)
