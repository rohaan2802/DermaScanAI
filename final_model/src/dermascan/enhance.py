"""Image loading and enhancement for smartphone lesion photos.

Processing layer, pipeline step "Enhance". Three operations, in order:

  1. Colour constancy (Shades-of-Grey, p = 6): removes the colour cast of the
     light source and the phone camera, so the same lesion has the same colour
     whatever phone took it.
  2. Local contrast (CLAHE on the L channel of Lab): lesion borders stand out
     without shifting skin colour.
  3. Denoise (bilateral filter): smooths sensor grain but stops at strong
     edges, so the lesion border stays sharp.

Design change since the proposal POC: the POC also had an Otsu-threshold
lesion segmentation and ABCD measurements, written for dermoscope images. On
PAD-UFES-20 phone photos it traced skin texture instead of the lesion, so it
was removed rather than shipped as a misleading feature (see
docs/architecture.md, "Design evolution").
"""

from __future__ import annotations

import cv2
import numpy as np

# Longest edge used for quality checks and enhancement. Keeps measurements
# comparable between photos taken at very different resolutions.
WORK_SIZE = 512

ENHANCE_STEPS = [
    ("Colour constancy", "Shades-of-Grey (p = 6) removes the colour cast of "
                         "indoor lighting and different phone cameras"),
    ("Local contrast", "CLAHE on the L channel of Lab, so lesion borders stand "
                       "out without shifting skin colour"),
    ("Denoise", "Edge-preserving bilateral filter to suppress sensor noise"),
]


def load_image(path) -> np.ndarray:
    """Read an image as BGR. Goes through numpy so non-ASCII Windows paths work."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"Not a readable image: {path}")
    return img


def resize_to_work(img: np.ndarray, size: int = WORK_SIZE) -> np.ndarray:
    """Scale so the longest edge is at most `size`, preserving aspect ratio."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    if scale >= 1.0:
        return img.copy()
    return cv2.resize(img, (max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)),
                      interpolation=cv2.INTER_AREA)


def _zoom(img: np.ndarray, keep: float = 0.8) -> np.ndarray:
    h, w = img.shape[:2]
    dh, dw = int(h * (1 - keep) / 2), int(w * (1 - keep) / 2)
    return img[dh:h - dh, dw:w - dw]


# Other valid photos of the same lesion: a phone photo has no fixed
# orientation, and a slightly closer framing shows the same lesion. Used to
# train the head (training/extract_views.py) and, for a model trained that
# way, to average its prediction over all views (ScreeningService.screen).
# Training and the app must use exactly these functions.
VIEWS = {
    "original": lambda im: im,
    "hflip": lambda im: im[:, ::-1],
    "vflip": lambda im: im[::-1, :],
    "rot90": lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
    "rot270": lambda im: cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE),
    "zoom": _zoom,
}


def views(img: np.ndarray, names) -> list:
    """The named views of one image, in order. KeyError for an unknown name."""
    return [np.ascontiguousarray(VIEWS[n](img)) for n in names]


def shades_of_grey(img: np.ndarray, p: int = 6) -> np.ndarray:
    """Colour constancy: rescale each channel so the scene's p-norm is grey.

    p = 1 is grey-world, p = infinity is max-RGB; p = 6 is the value commonly
    used for skin-lesion images.
    """
    f = img.astype(np.float32) / 255.0
    norms = np.power(np.mean(np.power(f, p), axis=(0, 1)), 1.0 / p)
    norms = np.maximum(norms, 1e-6)
    gain = norms.mean() / norms
    return np.clip(f * gain * 255.0, 0, 255).astype(np.uint8)


def enhance(img: np.ndarray) -> np.ndarray:
    """Full enhancement chain. Input and output are BGR uint8 of the same size."""
    out = shades_of_grey(img)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    out = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(out, d=5, sigmaColor=40, sigmaSpace=40)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def heat_overlay(img_bgr: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Blend a [0,1] heatmap over the image; weak regions stay transparent.

    Shared by the desktop and web front ends so both show the same picture.
    """
    h, w = img_bgr.shape[:2]
    cam = np.clip(cv2.resize(cam.astype(np.float32), (w, h),
                             interpolation=cv2.INTER_CUBIC), 0, 1)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = (0.7 * cam ** 2)[..., None]    # squared: only strong regions show
    return (img_bgr * (1 - alpha) + heat * alpha).astype(np.uint8)
