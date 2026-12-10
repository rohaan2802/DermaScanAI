"""Torch-free classifier: ONNX Runtime feature extractor + numpy head (avg-pool -> LayerNorm -> fc).
Grad-CAM is exact: the gradient of a class logit w.r.t. the pooled features is computed analytically."""
import json
import os

import cv2
import numpy as np

from .model_common import CLASSES, MEAN, STD


class OnnxClassifier:
    def __init__(self, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("TORCH_THREADS", "1"))
        so.enable_cpu_mem_arena = False
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        h = np.load(os.path.join(os.path.dirname(onnx_path), "head.npz"))
        self.ln_w, self.ln_b, self.eps = h["ln_w"], h["ln_b"], float(h["ln_eps"])
        self.fc_w, self.fc_b = h["fc_w"], h["fc_b"]
        meta = json.loads(str(h["meta"]))
        self.arch, self.size, self.enhancement = meta["arch"], meta["size"], meta["enhancement"]
        self.trained = True

    def _feats(self, img_bgr):
        im = cv2.resize(img_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        im = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB) / 255.0 - MEAN) / STD
        return self.sess.run(None, {"x": im.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]  # C,H,W

    def _head(self, f):
        x = f.mean((1, 2))
        if self.ln_w.size:
            mu, sd = x.mean(), np.sqrt(x.var() + self.eps)
            xh = (x - mu) / sd
            y = xh * self.ln_w + self.ln_b
        else:
            xh, sd, y = x, 1.0, x
        z = self.fc_w @ y + self.fc_b
        p = np.exp(z - z.max())
        return p / p.sum(), xh, sd

    def predict(self, img_bgr):
        p, _, _ = self._head(self._feats(img_bgr))
        return {c: float(v) for c, v in zip(CLASSES, p)}

    def gradcam(self, img_bgr, target="SCC"):
        f = self._feats(img_bgr)
        _, xh, sd = self._head(f)
        g = self.fc_w[CLASSES.index(target)]
        if self.ln_w.size:  # backprop through LayerNorm
            d = g * self.ln_w
            g = (d - d.mean() - xh * (d * xh).mean()) / sd
        cam = np.maximum((g[:, None, None] * f).sum(0), 0)
        cam = cam / (cam.max() + 1e-8)
        cam = cv2.resize(cam.astype(np.float32), (img_bgr.shape[1], img_bgr.shape[0]))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(img_bgr, 0.6, heat, 0.4, 0)
