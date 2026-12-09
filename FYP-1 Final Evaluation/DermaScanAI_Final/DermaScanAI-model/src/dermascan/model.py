"""The SCC-focused classifier head trained on PAD-UFES-20 (FR-06, FR-07).

Architecture (see docs/architecture.md):

    photo --> image encoder (frozen ViT-B/16) --> 768-d embedding --+
                                                                    +--> standardise --> linear
    patient details --> metadata.encode() --> 29-d vector ----------+    softmax over 6 classes
                        (--> fill_unknown() --> 21-d, if the model has unknown_fill)

A model trained on several views of each photo (tta_views) is applied to
each view and its probabilities averaged (predict_views).

The encoder is a pretrained, publicly released model (core-assist). Everything
in this file is ours: the head is trained by training/train.py on PAD-UFES-20,
with SCC as its own class, class-balanced loss and a patient-level split.

The head is stored as plain JSON (no pickle), so it is small enough to commit,
diff-able, safe to load, and usable without PyTorch -- which is why the CI
tests can check it on every push.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from dermascan import enhance, metadata, paths

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]

CLASS_INFO = {
    "SCC": {"name": "Squamous cell carcinoma", "group": "cancer",
            "note": "Skin cancer that can spread. Usually grows from actinic keratosis."},
    "BCC": {"name": "Basal cell carcinoma", "group": "cancer",
            "note": "Most common skin cancer; grows locally and rarely spreads."},
    "MEL": {"name": "Melanoma", "group": "cancer",
            "note": "Aggressive skin cancer; early detection strongly affects outcome."},
    "ACK": {"name": "Actinic keratosis", "group": "precancer",
            "note": "Sun-damage patch that can turn into SCC. Worth a doctor's check."},
    "SEK": {"name": "Seborrheic keratosis", "group": "benign",
            "note": "Common, harmless skin growth."},
    "NEV": {"name": "Nevus (mole)", "group": "benign",
            "note": "Ordinary mole."},
}

CANCER = [c for c in CLASSES if CLASS_INFO[c]["group"] == "cancer"]
DEFAULT_PATH = "scc_head.json"


@dataclass
class HeadModel:
    classes: list
    image_dim: int                  # 0 for a metadata-only model
    meta_names: list                # [] for an image-only model
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray                # (n_classes, n_features)
    intercept: np.ndarray           # (n_classes,)
    scc_threshold: float = 0.5      # P(SCC) at or above this triggers an SCC alert
    encoder_id: str = ""
    image_variant: str = "original"  # "original" or "enhanced" input photo
    # feature -> training average used for an unknown answer; {} = flag unknowns
    unknown_fill: dict = field(default_factory=dict)
    # views (enhance.VIEWS) whose predictions are averaged; [] = the photo as taken
    tta_views: list = field(default_factory=list)
    version: str = ""
    info: dict = field(default_factory=dict)   # training config + headline metrics

    # -- shape helpers ---------------------------------------------------------
    @property
    def n_features(self) -> int:
        return self.image_dim + len(self.meta_names)

    @property
    def uses_image(self) -> bool:
        return self.image_dim > 0

    @property
    def uses_metadata(self) -> bool:
        return len(self.meta_names) > 0

    def check(self) -> None:
        """Raise ValueError if the stored arrays are inconsistent."""
        nc, nf = len(self.classes), self.n_features
        if nf == 0:
            raise ValueError("Model uses neither image nor metadata features")
        for name, arr, shape in (("mean", self.mean, (nf,)), ("scale", self.scale, (nf,)),
                                 ("coef", self.coef, (nc, nf)),
                                 ("intercept", self.intercept, (nc,))):
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or infinity")
        if np.any(self.scale <= 0):
            raise ValueError("scale must be positive")
        if "SCC" not in self.classes:
            raise ValueError("Model has no SCC class")
        if not 0.0 < self.scc_threshold < 1.0:
            raise ValueError("scc_threshold must be between 0 and 1")
        if self.unknown_fill:
            if self.meta_names != metadata.FILLED_FEATURE_NAMES:
                raise ValueError("A model with unknown_fill must use FILLED_FEATURE_NAMES")
            metadata.check_fill(self.unknown_fill)
        unknown_views = [v for v in self.tta_views if v not in enhance.VIEWS]
        if unknown_views:
            raise ValueError(f"Unknown views: {unknown_views}")

    # -- inference -------------------------------------------------------------
    def prepare_metadata(self, meta_vec) -> np.ndarray:
        """metadata.encode() output -> the vector this model was trained on."""
        meta_vec = np.asarray(meta_vec, np.float32).reshape(-1)
        if self.unknown_fill and meta_vec.shape == (metadata.N_FEATURES,):
            meta_vec = metadata.fill_unknown(meta_vec, self.unknown_fill).astype(np.float32)
        return meta_vec

    def assemble(self, image_emb, meta_vec) -> np.ndarray:
        """Concatenate the inputs this model was trained on, in training order."""
        parts = []
        if self.uses_image:
            if image_emb is None:
                raise ValueError("This model needs an image embedding")
            image_emb = np.asarray(image_emb, np.float32).reshape(-1)
            if image_emb.shape != (self.image_dim,):
                raise ValueError(f"Image embedding must have {self.image_dim} values")
            parts.append(image_emb)
        if self.uses_metadata:
            if meta_vec is None:
                raise ValueError("This model needs a metadata vector")
            meta_vec = self.prepare_metadata(meta_vec)
            if meta_vec.shape != (len(self.meta_names),):
                raise ValueError(f"Metadata vector must have {len(self.meta_names)} values")
            parts.append(meta_vec)
        return np.concatenate(parts)

    def logits_batch(self, features: np.ndarray) -> np.ndarray:
        z = (np.asarray(features, np.float64) - self.mean) / self.scale
        return z @ self.coef.T + self.intercept

    def predict_proba_batch(self, features: np.ndarray) -> np.ndarray:
        logits = self.logits_batch(features)
        logits -= logits.max(axis=1, keepdims=True)       # numerical stability
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, image_emb=None, meta_vec=None) -> dict:
        """Class code -> probability, summing to 1."""
        x = self.assemble(image_emb, meta_vec)[None, :]
        probs = self.predict_proba_batch(x)[0]
        return {c: float(p) for c, p in zip(self.classes, probs, strict=True)}

    def predict_views(self, image_embs, meta_vec=None) -> dict:
        """Average of predict() over the embeddings of several views of one photo."""
        image_embs = np.asarray(image_embs, np.float32)
        if image_embs.ndim != 2 or len(image_embs) == 0:
            raise ValueError("Expected one embedding per view, shape (views, dim)")
        x = np.stack([self.assemble(e, meta_vec) for e in image_embs])
        probs = self.predict_proba_batch(x).mean(axis=0)
        return {c: float(p) for c, p in zip(self.classes, probs, strict=True)}

    # -- persistence -----------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("mean", "scale", "coef", "intercept"):
            d[key] = np.round(np.asarray(getattr(self, key), np.float64), 7).tolist()
        return d

    def save(self, path) -> None:
        self.check()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> HeadModel:
        model = cls(
            classes=list(d["classes"]), image_dim=int(d["image_dim"]),
            meta_names=list(d["meta_names"]),
            mean=np.asarray(d["mean"], np.float64), scale=np.asarray(d["scale"], np.float64),
            coef=np.asarray(d["coef"], np.float64),
            intercept=np.asarray(d["intercept"], np.float64),
            scc_threshold=float(d["scc_threshold"]), encoder_id=d.get("encoder_id", ""),
            image_variant=d.get("image_variant", "original"),
            unknown_fill={k: float(v) for k, v in d.get("unknown_fill", {}).items()},
            tta_views=list(d.get("tta_views", [])), version=d.get("version", ""),
            info=d.get("info", {}))
        model.check()
        return model

    @classmethod
    def load(cls, path=None) -> HeadModel:
        path = Path(path) if path else paths.models_dir() / DEFAULT_PATH
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
