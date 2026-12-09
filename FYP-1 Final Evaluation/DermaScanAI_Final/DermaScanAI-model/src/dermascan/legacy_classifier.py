"""
classifier.py -- Deep-learning half of the pipeline.

Wraps a Swin Transformer fine-tuned on HAM10000 and exposes a single
`SkinLesionClassifier` object with `.load()` and `.predict()`.

Model weights are cached in a `model_cache` folder beside this file rather than
the global Hugging Face cache, so the whole project directory can be copied to
the demo machine (or bundled into an .exe) and run without a download.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

# Point the Hugging Face cache at a local folder BEFORE transformers is
# imported -- it reads these environment variables at import time.
from dermascan import paths  # noqa: E402

CACHE_DIR = paths.encoder_cache_dir()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if getattr(sys, "frozen", False):
    # The packaged app ships its own model_cache. Never touch the network, so it
    # starts instantly on a machine with no internet instead of waiting on
    # Hugging Face connection timeouts before falling back to the cache.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# Keep the demo quiet on a projector -- no progress bars, no chatty logs.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# Vision Transformer fine-tuned on HAM10000 (7 classes).
#
# Chosen by benchmarking candidates against a 42-image, diagnosis-balanced
# set pulled from the HAM10000 collection in the ISIC archive (6 per class).
# See BENCHMARK.md. The headline reason for picking this one over the
# swin-tiny model the project started with:
#
#     gianlab/swin-tiny...   21.4% top-1,  0/12 malignant lesions flagged
#     Anwarkh1/Skin_Cancer   69.0% top-1,  8/12 malignant lesions flagged
#
# The first model simply predicted the majority class (nevus) almost every
# time, which looks fine on paper and is useless in a live demo.
MODEL_ID = "Anwarkh1/Skin_Cancer-Image_Classification"

# Risk buckets, ordered by severity for display purposes.
BENIGN = "Benign"
PRECANCEROUS = "Precancerous"
MALIGNANT = "Malignant"

RISK_ORDER = {BENIGN: 0, PRECANCEROUS: 1, MALIGNANT: 2}

# The seven HAM10000 classes, keyed by a normalised form of the raw label so
# the mapping survives a model swap. Different HAM10000 checkpoints spell the
# same class very differently ("mel", "Melanoma", "melanoma"), which is exactly
# the kind of thing that silently mislabels a whole demo.
LABEL_INFO = {
    "akiec": {
        # HAM10000's "akiec" class is actinic keratoses *and* intraepithelial
        # carcinoma (Bowen's disease, i.e. SCC in situ) -- the SCC spectrum.
        "name": "Actinic keratosis / Bowen's (SCC in situ)",
        "risk": PRECANCEROUS,
        "note": "SCC precursor and SCC in situ. The main look-alike of invasive SCC.",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "risk": MALIGNANT,
        "note": "Most common skin cancer; locally invasive, rarely spreads.",
    },
    "bkl": {
        "name": "Benign Keratosis",
        "risk": BENIGN,
        "note": "Seborrhoeic keratosis / solar lentigo group. Non-cancerous.",
    },
    "df": {
        "name": "Dermatofibroma",
        "risk": BENIGN,
        "note": "Benign fibrous nodule, often follows a minor skin injury.",
    },
    "nv": {
        "name": "Melanocytic Nevus (Mole)",
        "risk": BENIGN,
        "note": "Ordinary mole. The most common class in HAM10000.",
    },
    "mel": {
        "name": "Melanoma",
        "risk": MALIGNANT,
        "note": "Aggressive skin cancer; early detection strongly affects outcome.",
    },
    "vasc": {
        "name": "Vascular Lesion",
        "risk": BENIGN,
        "note": "Angioma / haemorrhage group. Blood-vessel related, benign.",
    },
}

UNKNOWN = {
    "name": "Unrecognised class",
    "risk": BENIGN,
    "note": "This label is not in LABEL_INFO, so its risk bucket is a guess.",
}


def canonical_label(raw_label: str) -> str:
    """Reduce a model's raw class name to one of the seven HAM10000 keys.

    Checked most-specific first: 'melanocytic_Nevi' contains the substring
    'mel', so nevus has to be ruled out before melanoma is considered.
    """
    text = str(raw_label).lower().replace("_", " ").replace("-", " ")
    text = " ".join(text.split())

    if text == "nv" or any(k in text for k in ("nevi", "nevus", "melanocytic")):
        return "nv"
    if text == "mel" or "melanoma" in text:
        return "mel"
    if text == "bcc" or "basal" in text:
        return "bcc"
    if text in ("akiec", "ak") or "actinic" in text or "bowen" in text:
        return "akiec"
    if text == "bkl" or "keratosis" in text or "lentigo" in text:
        return "bkl"
    if text == "df" or "dermatofibroma" in text:
        return "df"
    if text == "vasc" or "vascular" in text or "angioma" in text:
        return "vasc"
    return raw_label


def describe(raw_label: str) -> dict:
    """Look up a raw model label, falling back gracefully on unknown labels."""
    return LABEL_INFO.get(canonical_label(raw_label), UNKNOWN)


@dataclass
class Prediction:
    """One class score."""

    raw_label: str
    name: str
    risk: str
    note: str
    probability: float


@dataclass
class ClassificationResult:
    """Full model output for one image, sorted most-likely first."""

    predictions: list          # list[Prediction]
    elapsed: float             # seconds spent on the forward pass

    @property
    def top(self) -> Prediction:
        return self.predictions[0]

    @property
    def risk(self) -> str:
        return self.top.risk

    def risk_confidence(self, bucket: str) -> float:
        """Total probability mass assigned to a whole risk bucket.

        Worth showing alongside the top-1 score: the model can be split across
        two malignant classes and still be confident the lesion is malignant.
        """
        return sum(p.probability for p in self.predictions if p.risk == bucket)


# Fallback preprocessing constants (ImageNet), used if the model repo does not
# ship a preprocessor_config.json.
DEFAULT_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class SkinLesionClassifier:
    """Lazy wrapper around the Swin image classifier.

    Kept deliberately thin: `load()` is slow and blocking (first run downloads
    ~110 MB), so the GUI calls it on a worker thread and only enables Analyze
    once `ready` flips to True.

    Preprocessing is done by hand (resize -> scale -> normalise) instead of via
    transformers' AutoImageProcessor. That drops the torchvision dependency,
    which keeps the PyInstaller bundle much smaller, and makes the exact input
    transform visible in the source rather than hidden behind a config.
    """

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.ready = False
        self.error: str | None = None
        self._model = None
        self._torch = None
        self._size = DEFAULT_SIZE
        self._mean = DEFAULT_MEAN
        self._std = DEFAULT_STD

    @property
    def is_cached(self) -> bool:
        """True if weights already sit in the local cache (offline-capable)."""
        hub = CACHE_DIR / "hub"
        folder = "models--" + self.model_id.replace("/", "--")
        return (hub / folder).exists()

    def _load_preprocessing(self) -> None:
        """Read the model's own preprocessing settings, if it publishes them."""
        try:
            import json

            from huggingface_hub import hf_hub_download

            path = hf_hub_download(self.model_id, "preprocessor_config.json")
            with open(path, encoding="utf-8") as fh:
                cfg = json.load(fh)

            size = cfg.get("size", DEFAULT_SIZE)
            if isinstance(size, dict):               # newer configs nest it
                size = size.get("shortest_edge") or size.get("height") or DEFAULT_SIZE
            self._size = int(size)
            self._mean = tuple(cfg.get("image_mean", DEFAULT_MEAN))
            self._std = tuple(cfg.get("image_std", DEFAULT_STD))
        except Exception:                            # noqa: BLE001 - defaults are fine
            self._size, self._mean, self._std = DEFAULT_SIZE, DEFAULT_MEAN, DEFAULT_STD

    def load(self) -> None:
        """Download (first run) and load the model. Blocking -- call off-thread."""
        try:
            import torch
            from transformers import AutoModelForImageClassification

            self._torch = torch
            self._load_preprocessing()
            self._model = AutoModelForImageClassification.from_pretrained(self.model_id)
            self._model.eval()
            self.ready = True
        except Exception as exc:                      # noqa: BLE001 - surfaced in UI
            self.error = f"{type(exc).__name__}: {exc}"
            self.ready = False

    def _preprocess(self, pil_image):
        """PIL RGB image -> normalised float tensor of shape (1, 3, size, size)."""
        import numpy as np
        from PIL import Image

        torch = self._torch
        resized = pil_image.convert("RGB").resize(
            (self._size, self._size), Image.Resampling.BICUBIC)

        array = np.asarray(resized, dtype=np.float32) / 255.0        # HWC, 0-1
        array = (array - np.array(self._mean, dtype=np.float32)) / \
            np.array(self._std, dtype=np.float32)
        array = np.transpose(array, (2, 0, 1))                       # CHW
        return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(0)

    def predict(self, pil_image) -> ClassificationResult:
        """Classify a PIL RGB image. Returns every class, sorted by probability."""
        if not self.ready:
            raise RuntimeError("Model is not loaded yet.")

        import time

        torch = self._torch
        started = time.time()

        pixel_values = self._preprocess(pil_image)
        with torch.no_grad():
            logits = self._model(pixel_values=pixel_values).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()

        id2label = self._model.config.id2label
        predictions = []
        for idx, prob in enumerate(probs):
            raw = id2label[idx]
            info = describe(raw)
            predictions.append(Prediction(
                raw_label=raw,
                name=info["name"],
                risk=info["risk"],
                note=info["note"],
                probability=float(prob),
            ))

        predictions.sort(key=lambda p: p.probability, reverse=True)
        return ClassificationResult(predictions=predictions,
                                    elapsed=time.time() - started)

    def gradcam(self, pil_image, raw_label: str | None = None):
        """Grad-CAM heatmap for a Vision Transformer, as a 2-D array in [0, 1].

        Standard Grad-CAM needs a convolutional feature map. A ViT has patch
        tokens instead, so the same idea is applied to the last encoder block:
        gradients of the target class score are averaged over tokens to weight
        each feature channel, the weighted activations are summed per patch,
        and the 14x14 patch grid becomes the heatmap. This is the same
        reshape-transform approach the pytorch-grad-cam library uses for ViTs.

        It shows which image regions pushed the score up -- not that the
        model's reasoning is correct.
        """
        if not self.ready:
            raise RuntimeError("Model is not loaded yet.")
        import numpy as np

        model = self._model
        backbone = model.vit
        # transformers renamed encoder.layer -> layers in v5; support both.
        blocks = getattr(backbone, "layers", None)
        if blocks is None:
            blocks = backbone.encoder.layer
        target_layer = blocks[-1].layernorm_before

        captured = {}

        def hook(_module, _inputs, output):
            captured["act"] = output
            output.register_hook(lambda grad: captured.__setitem__("grad", grad))

        handle = target_layer.register_forward_hook(hook)
        try:
            model.zero_grad(set_to_none=True)
            logits = model(pixel_values=self._preprocess(pil_image)).logits
            if raw_label is None:
                idx = int(logits.argmax(-1))
            else:
                label2id = {v: k for k, v in model.config.id2label.items()}
                idx = int(label2id[raw_label])
            logits[0, idx].backward()
        finally:
            handle.remove()

        act = captured["act"][0, 1:, :].detach()      # drop the CLS token
        grad = captured["grad"][0, 1:, :].detach()
        weights = grad.mean(dim=0)
        cam = self._torch.relu((act * weights).sum(dim=-1)).numpy()
        side = int(round(cam.size ** 0.5))
        cam = cam.reshape(side, side)
        span = cam.max() - cam.min()
        return (cam - cam.min()) / span if span > 1e-8 else np.zeros_like(cam)
