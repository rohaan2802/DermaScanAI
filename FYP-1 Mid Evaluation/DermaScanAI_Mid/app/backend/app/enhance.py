"""Image enhancement techniques compared in our Mid-1 study.
All functions take and return a BGR uint8 image (OpenCV convention)."""
import cv2
import numpy as np


def none(img):
    return img


def gray_world(img):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / (means + 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def shades_of_gray(img, p=6):
    # Finlayson & Trezzi 2004, Minkowski p-norm illuminant estimate
    f = img.astype(np.float32)
    illum = np.power(np.mean(np.power(f.reshape(-1, 3), p), 0), 1.0 / p)
    illum = illum / np.sqrt((illum ** 2).sum())
    f = f / (illum * np.sqrt(3) + 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def hist_eq(img):
    # global HE on luminance only (equalising each RGB channel shifts hue)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def clahe(img, clip=2.0, tiles=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma_auto(img):
    # pick gamma so that mean luminance moves to ~0.5
    v = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() / 255.0
    g = np.log(0.5) / np.log(min(max(v, 0.05), 0.95))
    lut = (np.power(np.arange(256) / 255.0, g) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def unsharp(img, sigma=2.0, amount=1.0):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def bilateral(img):
    return cv2.bilateralFilter(img, 7, 50, 7)


def nlm(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)


def dullrazor(img):
    # Lee et al. 1997 style: black-hat to find dark hair, then inpaint
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    _, mask = cv2.threshold(bh, 12, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def msrcr(img, sigmas=(15, 80, 200), alpha=125.0, beta=46.0, gain=1.0):
    # Jobson et al. 1997 multi-scale retinex with colour restoration
    f = img.astype(np.float32) + 1.0
    r = np.zeros_like(f)
    for s in sigmas:
        r += np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), s))
    r /= len(sigmas)
    crf = beta * (np.log(alpha * f) - np.log(f.sum(2, keepdims=True)))
    out = gain * r * crf
    out = (out - out.min()) / (out.max() - out.min() + 1e-6) * 255
    return out.astype(np.uint8)


def sog_clahe(img):
    return clahe(shades_of_gray(img))


def sog_clahe_nlm(img):  # what our defense POC used (colour constancy -> CLAHE -> denoise)
    return nlm(clahe(shades_of_gray(img)))


def dullrazor_sog(img):
    return shades_of_gray(dullrazor(img))


TECHNIQUES = {
    "none": none, "gray_world": gray_world, "shades_of_gray": shades_of_gray,
    "hist_eq": hist_eq, "clahe": clahe, "gamma_auto": gamma_auto,
    "unsharp": unsharp, "bilateral": bilateral, "nlm": nlm,
    "dullrazor": dullrazor, "msrcr": msrcr, "sog_clahe": sog_clahe,
    "sog_clahe_nlm": sog_clahe_nlm, "dullrazor_sog": dullrazor_sog,
}


def apply(name, img):
    if name not in TECHNIQUES:
        raise ValueError(f"unknown technique {name}")
    return TECHNIQUES[name](img)
