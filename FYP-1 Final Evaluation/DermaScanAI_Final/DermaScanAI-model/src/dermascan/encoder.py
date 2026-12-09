"""Pretrained image encoder and Grad-CAM (AI layer; FR-06, FR-08).

The encoder turns a photo into a 768-number embedding. It is a frozen,
publicly released Vision Transformer (ViT-B/16) -- a core-assist component in
the FAST guide's terms. Its weights are not changed; our classifier head
(model.py) is trained on top of its embeddings.

ENCODER_ID was chosen by experiment (training/train.py, experiment E4): a ViT
fine-tuned on HAM10000 dermoscopy images gave better PAD-UFES-20 features than
the same architecture pretrained only on ImageNet.

PyTorch and transformers are imported lazily, so the rest of the package (and
the CI tests) work without them.
"""

from __future__ import annotations

import json
import os

import numpy as np

from dermascan import paths

ENCODER_ID = "Anwarkh1/Skin_Cancer-Image_Classification"     # ViT-B/16, HAM10000
IMAGENET_ENCODER_ID = "google/vit-base-patch16-224"           # comparison baseline


def _configure_hf_cache() -> None:
    """Point Hugging Face at the app's own cache before transformers is imported."""
    cache = str(paths.encoder_cache_dir())
    os.environ.setdefault("HF_HOME", cache)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    if os.environ.get("DERMASCAN_OFFLINE", "1") == "1":
        # The app ships with its weights; never stall on network timeouts.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


class ImageEncoder:
    def __init__(self, model_id: str = ENCODER_ID):
        self.model_id = model_id
        self.ready = False
        self.error = None
        self._model = None
        self._torch = None
        self.size, self.mean, self.std = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

    # -- loading -----------------------------------------------------------------
    def load(self) -> ImageEncoder:
        """Load weights from the local cache. Blocking; the GUI calls it off-thread."""
        try:
            _configure_hf_cache()
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import AutoModelForImageClassification

            self._torch = torch
            cfg_path = hf_hub_download(self.model_id, "preprocessor_config.json")
            with open(cfg_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            size = cfg.get("size", 224)
            if isinstance(size, dict):
                size = size.get("shortest_edge") or size.get("height") or 224
            self.size = int(size)
            self.mean = tuple(cfg.get("image_mean", self.mean))
            self.std = tuple(cfg.get("image_std", self.std))
            self._model = AutoModelForImageClassification.from_pretrained(self.model_id)
            self._model.eval()
            self.ready = True
        except Exception as exc:                     # noqa: BLE001 - shown in the UI
            self.error = f"{type(exc).__name__}: {exc}"
            self.ready = False
        return self

    def _require(self):
        if not self.ready:
            raise RuntimeError(f"Encoder not loaded: {self.error or 'call load() first'}")

    # -- preprocessing -------------------------------------------------------------
    def preprocess(self, rgb_images):
        """List of RGB uint8 arrays -> normalised tensor (N, 3, size, size)."""
        import cv2
        batch = []
        for rgb in rgb_images:
            img = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
            arr = img.astype(np.float32) / 255.0
            arr = (arr - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
            batch.append(arr.transpose(2, 0, 1))
        return self._torch.from_numpy(np.ascontiguousarray(np.stack(batch)))

    def _backbone(self):
        return self._model.vit

    # -- embeddings ----------------------------------------------------------------
    def embed(self, rgb_images, with_stand_in_logits: bool = False):
        """Embeddings (N, 768): the [CLS] token after the final layer norm.

        With with_stand_in_logits=True also returns the original HAM10000
        classifier's logits, used only to measure the POC stand-in as a
        baseline on PAD-UFES-20.
        """
        self._require()
        torch = self._torch
        with torch.no_grad():
            hidden = self._backbone()(pixel_values=self.preprocess(rgb_images)).last_hidden_state
            cls = hidden[:, 0, :]
            emb = cls.numpy().astype(np.float32)
            if with_stand_in_logits:
                return emb, self._model.classifier(cls).numpy().astype(np.float32)
        return emb

    # -- Grad-CAM through our head -------------------------------------------------
    def gradcam(self, rgb, head, meta_vec, class_code: str) -> np.ndarray:
        """Heatmap (14x14, values 0-1) of which patches raised `class_code`'s score.

        The gradient flows from OUR head's logit, through the frozen encoder,
        to the last transformer block. Its patch tokens are weighted by the
        averaged gradient (Grad-CAM applied to a ViT's 14x14 patch grid).
        It shows where the model looked, not whether it was right.
        """
        self._require()
        torch = self._torch
        blocks = getattr(self._backbone(), "layers", None)
        if blocks is None:                            # transformers < 5
            blocks = self._backbone().encoder.layer
        captured = {}

        def hook(_module, _inputs, output):
            captured["act"] = output
            output.register_hook(lambda g: captured.__setitem__("grad", g))

        handle = blocks[-1].layernorm_before.register_forward_hook(hook)
        try:
            self._model.zero_grad(set_to_none=True)
            hidden = self._backbone()(pixel_values=self.preprocess([rgb])).last_hidden_state
            parts = [hidden[0, 0, :]]
            if head.uses_metadata:
                parts.append(torch.as_tensor(head.prepare_metadata(meta_vec)))
            x = torch.cat(parts).double()
            z = (x - torch.as_tensor(head.mean)) / torch.as_tensor(head.scale)
            k = head.classes.index(class_code)
            score = z @ torch.as_tensor(head.coef[k]) + float(head.intercept[k])
            score.backward()
        finally:
            handle.remove()

        act = captured["act"][0, 1:, :].detach()
        grad = captured["grad"][0, 1:, :].detach()
        cam = torch.relu((act * grad.mean(dim=0)).sum(dim=-1)).numpy()
        side = int(round(cam.size ** 0.5))
        cam = cam.reshape(side, side)
        span = cam.max() - cam.min()
        return (cam - cam.min()) / span if span > 1e-12 else np.zeros_like(cam)
