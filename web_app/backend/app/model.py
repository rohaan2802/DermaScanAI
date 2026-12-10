"""Classifier wrapper + Grad-CAM. Loads weights/model.pt (fine-tuned on PAD-UFES-20)."""
import os
import cv2
import numpy as np
import torch
import timm

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
WEIGHTS = os.environ.get("DERMA_WEIGHTS", os.path.join(os.path.dirname(__file__), "..", "weights", "model.pt"))
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])


class Classifier:
    def __init__(self, weights=WEIGHTS, arch=None):
        ckpt = torch.load(weights, map_location="cpu", mmap=True, weights_only=False) if weights and os.path.exists(weights) else None
        self.arch = arch or (ckpt["arch"] if ckpt else "mobilenetv3_large_100")
        self.size = ckpt.get("size", 224) if ckpt else 224
        self.enhancement = ckpt.get("enhancement", "none") if ckpt else "none"
        self.net = timm.create_model(self.arch, pretrained=False, num_classes=len(CLASSES))
        self.trained = ckpt is not None
        if ckpt:
            self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

    def _tensor(self, img_bgr):
        im = cv2.resize(img_bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) / 255.0
        return torch.tensor((im - MEAN) / STD, dtype=torch.float32).permute(2, 0, 1)[None]

    def predict(self, img_bgr):
        with torch.no_grad():
            p = torch.softmax(self.net(self._tensor(img_bgr)), 1)[0].numpy()
        return {c: float(v) for c, v in zip(CLASSES, p)}

    def gradcam(self, img_bgr, target="SCC"):
        feats = {}
        layer = self._last_conv()
        # hook the 4-D feature map that goes into global pooling (works for every timm CNN)
        def pre(m, inp):
            a = inp[0]
            feats["a"] = a
            a.register_hook(lambda g: feats.__setitem__("g", g))
        h1 = layer.register_forward_pre_hook(pre)
        x = self._tensor(img_bgr).requires_grad_(True)
        out = self.net(x)
        self.net.zero_grad()
        out[0, CLASSES.index(target)].backward()
        h1.remove()
        w = feats["g"].mean((2, 3), keepdim=True)
        cam = torch.relu((w * feats["a"]).sum(1))[0].detach().numpy()
        cam = cam / (cam.max() + 1e-8)
        cam = cv2.resize(cam, (img_bgr.shape[1], img_bgr.shape[0]))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(img_bgr, 0.6, heat, 0.4, 0)

    def _last_conv(self):
        return getattr(self.net, "global_pool", None) or self.net.head.global_pool
