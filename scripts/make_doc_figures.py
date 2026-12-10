"""Build the evidence figures for README.md and docs/ (1440x900 full size, 960x600 previews).

Charts are drawn from the saved result files in the repository; UI figures are framed from
screenshots taken with scripts/capture_ui_figures.py against a locally running web_app.

    python scripts/capture_ui_figures.py --out captures      # needs the app running and Playwright
    python web_app/scripts/screen_demo_images.py --gradcam   # run from web_app/backend
    python scripts/make_doc_figures.py --captures captures --gradcam web_app/demo_results/gradcam

Every figure has its source written in the footer. Titles and captions come from figures_manifest.json.
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "web_app", "ml", "results")
FM = os.path.join(ROOT, "final_model", "docs", "results")
OUT = os.path.join(ROOT, "docs", "assets", "figures")
MANIFEST = json.load(open(os.path.join(ROOT, "scripts", "figures_manifest.json"), encoding="utf-8"))
BY_ID = {m["id"]: m for m in MANIFEST}
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
NAMES = {"ACK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "MEL": "Melanoma",
         "NEV": "Naevus", "SCC": "Squamous cell carcinoma", "SEK": "Seborrhoeic keratosis"}
TEAL, CORAL, SLATE, AMBER, GREEN, INK = "#0f766e", "#c2410c", "#475569", "#b45309", "#15803d", "#0f172a"
NAVY = "#0b2545"
LEVEL_COL = {"HIGH": CORAL, "UNCERTAIN": AMBER, "LOW": GREEN, "RETAKE": "#64748b",
             "High risk": CORAL, "Needs review": AMBER, "Low risk": GREEN}
BG = "#d9e5ec"        # tinted backdrop, so white app screenshots and white chart cards stand out
CARD = "#ffffff"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.titlesize": 19,
                     "axes.labelsize": 17, "xtick.labelsize": 15.5, "ytick.labelsize": 15.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#334155",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "legend.fontsize": 15})


def frame(fid, card=True):
    """1440x900 figure: navy title band, tinted backdrop, optional white card for charts, source footer."""
    m = BY_ID[fid]
    fig = plt.figure(figsize=(14.4, 9.0), dpi=100, facecolor=BG)
    fig.add_artist(plt.Rectangle((0, 0.905), 1, 0.095, transform=fig.transFigure, color=NAVY, zorder=0))
    fig.text(0.025, 0.952, f"Fig. {int(fid)}  {m['title']}", fontsize=24, fontweight="bold", color="white", va="center")
    badge = {"Verified run": "#14b8a6", "Project diagram": "#94a3b8"}.get(m["evidence"], "#f59e0b")
    fig.text(0.975, 0.952, m["evidence"].upper(), fontsize=14.5, fontweight="bold", color=NAVY, va="center", ha="right",
             bbox=dict(boxstyle="round,pad=0.5", fc=badge, ec="none"))
    if card:
        fig.add_artist(FancyBboxPatch((0.018, 0.068), 0.964, 0.82, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=CARD, ec="#9fb3c1", lw=1.2, zorder=0))
    fig.text(0.025, 0.033, "Source: " + m["source"], fontsize=15.5, color="#1e293b", va="center")
    fig.text(0.975, 0.033, "DermaScanAI · FYP F26-056 · FAST-NUCES", fontsize=15.5, color="#1e293b", va="center", ha="right")
    return fig


def save(fig, fid):
    name = BY_ID[fid]["file"]
    full = os.path.join(OUT, "full", name + ".png")
    fig.savefig(full, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(full).convert("RGB")
    assert im.size == (1440, 900), (name, im.size)
    im.resize((960, 600), Image.LANCZOS).save(os.path.join(OUT, "preview", name + ".jpg"), quality=90, optimize=True)
    print("wrote", name)


def _place(fig, im, box, label=None):
    """Draw a screenshot as large as fits in box=(x0, y0, x1, y1) (figure fractions), framed with a shadow."""
    x0, y0, x1, y1 = box
    if label:
        fig.text((x0 + x1) / 2, y0 + 0.012, label, ha="center", va="bottom", fontsize=17, fontweight="bold", color=NAVY)
        y0 += 0.055
    bw, bh = (x1 - x0) * 1440, (y1 - y0) * 900
    s = min(bw / im.width, bh / im.height)
    w, h = im.width * s / 1440, im.height * s / 900
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, bottom = cx - w / 2, cy - h / 2
    fig.add_artist(plt.Rectangle((left + 0.004, bottom - 0.006), w, h, transform=fig.transFigure, color="#7d95a6",
                                 alpha=0.55, zorder=1))
    ax = fig.add_axes([left, bottom, w, h], zorder=2)
    ax.imshow(im, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#334155"); sp.set_linewidth(1.5)
    return ax


def picture(fid, panels, notes=None):
    """panels: list of (path or PIL image, crop box in pixels or None, label or None), laid out side by side.
    notes: optional bullet list shown in a white card on the right (facts from the same run)."""
    fig = frame(fid, card=False)
    right = 0.70 if notes else 0.975
    n = len(panels)
    gap = 0.02
    w = (right - 0.025 - gap * (n - 1)) / n
    for i, (src, crop, label) in enumerate(panels):
        im = src if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
        if crop:
            im = im.crop(crop)
        x0 = 0.025 + i * (w + gap)
        _place(fig, im, (x0, 0.075, x0 + w, 0.88), label)
    if notes:
        fig.add_artist(FancyBboxPatch((0.725, 0.12), 0.25, 0.70, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=CARD, ec="#9fb3c1", lw=1.2))
        fig.text(0.745, 0.78, notes[0], fontsize=18, fontweight="bold", color=NAVY, va="top")
        fig.text(0.745, 0.72, "\n".join(notes[1:]), fontsize=16.5, color=INK, va="top", linespacing=1.75)
    save(fig, fid)


def chart_axes(fig, rect=(0.08, 0.15, 0.88, 0.70)):
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e2e8f0", lw=1)
    ax.set_axisbelow(True)
    return ax


def fig12_demo_set(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    fig = frame("12")
    ax = chart_axes(fig, (0.07, 0.25, 0.9, 0.6))
    x = np.arange(len(rows))
    vals = [float(r["p_scc"]) * 100 if r["p_scc"] else 0 for r in rows]
    cols = [LEVEL_COL[r["referral"]] for r in rows]
    ax.bar(x, vals, color=cols, width=0.72)
    for i, r in enumerate(rows):
        if not r["p_scc"]:
            ax.text(i, 1.5, "rejected", rotation=90, ha="center", va="bottom", fontsize=13.5, color="#334155")
        else:
            ax.text(i, vals[i] + 1.2, f"{vals[i]:.0f}", ha="center", fontsize=13.5, color=INK)
    ax.axhline(20, color=CORAL, ls="--", lw=1.5)
    ax.text(len(rows) - 0.5, 21.5, "SCC referral threshold 20%", ha="right", color=CORAL, fontsize=14.5)
    ax.set_ylim(0, 100); ax.set_ylabel("SCC probability (%)")
    labs = [r["image"].split("_")[0] + " " + (r["label"] or ("cup" if "coffee" in r["image"] else "qual")) for r in rows]
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=13.5)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LEVEL_COL[k], label=k) for k in ("HIGH", "UNCERTAIN", "LOW", "RETAKE")],
              title="Referral", loc="upper right", fontsize=14.5, title_fontsize=14.5, frameon=False, ncol=4)
    save(fig, "12")


def fig13_gradcam(gdir, csv_path):
    rows = {r["image"]: r for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
    files = sorted(f for f in os.listdir(gdir) if f.split("_")[1] == "SCC")[:5]
    fig = frame("13")
    w = 0.94 / 5
    for i, f in enumerate(files):
        src = f.replace("_gradcam.jpg", ".png")
        r = rows[src]
        ax = fig.add_axes([0.03 + i * w + 0.005, 0.2, w - 0.01, 0.62])
        ax.imshow(Image.open(os.path.join(gdir, f)).convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Photo {src[:2]}", fontsize=17, fontweight="bold", color=INK)
        ax.set_xlabel(f"SCC {float(r['p_scc']) * 100:.1f}%  ·  top {r['top_class']}\nreferral {r['referral']}", fontsize=16.5,
                      color=LEVEL_COL[r["referral"]], labelpad=10)
    save(fig, "13")


def fig15_missing(ms):
    fig = frame("15")
    ax = chart_axes(fig, (0.07, 0.15, 0.4, 0.68))
    r = ms["missing_rate_by_class"]
    ax.bar(CLASSES, [r[c] * 100 for c in CLASSES], color=[TEAL if r[c] == 0 else AMBER for c in CLASSES], width=0.6)
    for i, c in enumerate(CLASSES):
        ax.text(i, r[c] * 100 + 1.5, f"{r[c] * 100:.0f}%", ha="center", fontsize=15.5)
    ax.set_ylabel("Photos with missing patient details (%)"); ax.set_ylim(0, 100)
    ax.set_title("Missing details by class", loc="left", fontweight="bold")
    ax2 = chart_axes(fig, (0.57, 0.15, 0.39, 0.68))
    keys = [("missingness_flag_only", "missing flag only"), ("image_only", "photo only"), ("image+all_meta", "photo + details")]
    met = [("cancer_recall", "Cancer recall"), ("bal_acc", "Balanced acc.")]
    x = np.arange(len(keys))
    for j, (k, lab) in enumerate(met):
        vals = [ms[kk][k] for kk, _ in keys]
        b = ax2.bar(x + (j - 0.5) * 0.36, vals, 0.34, label=lab, color=[CORAL, SLATE][j])
        for rect, v in zip(b, vals):
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=14.5)
    ax2.set_xticks(x); ax2.set_xticklabels([lab for _, lab in keys]); ax2.set_ylim(0, 1.12)
    ax2.legend(frameon=False, loc="upper right", fontsize=14.5, ncol=2)
    ax2.set_title("What the missing flag alone predicts (CV)", loc="left", fontweight="bold")
    save(fig, "15")


def fig16_backbones():
    rows = list(csv.DictReader(open(os.path.join(RES, "model_table.csv"))))
    rows = [r for r in rows if r["cpu_ms"]]
    fig = frame("16")
    ax = chart_axes(fig)
    ax.grid(axis="x", color="#e2e8f0")
    short = {"mobilenetv3": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3",
             "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny",
             "vit_small": "ViT-S/16", "swin_tiny": "Swin-T"}
    for r in rows:
        name = next(v for k, v in short.items() if r["model"].startswith(k))
        x, y, s = float(r["cpu_ms"]), float(r["bal_acc"]), float(r["bal_acc_sd"])
        best = name == "ConvNeXt-Tiny"
        ax.errorbar(x, y, yerr=s, fmt="o", ms=13 if best else 10, color=CORAL if best else TEAL, capsize=5, lw=1.4)
        off = {"ViT-S/16": (12, -16), "EfficientNet-B3": (12, 8), "ResNet-50": (12, -14), "MobileNetV3-L": (12, -12)}.get(name, (12, 6))
        ax.annotate(f"{name}  {y:.3f}  ({float(r['params_M']):.1f} M params)", (x, y), xytext=off,
                    textcoords="offset points", fontsize=14.5, fontweight="bold" if best else "normal")
    ax.set_xscale("log"); ax.set_xlim(6, 400); ax.set_ylim(0.43, 0.66)
    ax.set_xticks([8, 10, 20, 30, 50, 100, 200]); ax.set_xticklabels(["8", "10", "20", "30", "50", "100", "200"])
    ax.set_xlabel("CPU time per photo (ms, log scale)"); ax.set_ylabel("Balanced accuracy, 6 classes (± SD over folds)")
    save(fig, "16")


def fig17_enhancement():
    rows = list(csv.DictReader(open(os.path.join(RES, "enhancement_table.csv"))))
    rows.sort(key=lambda r: float(r["scc_auc"]))
    fig = frame("17")
    ax = chart_axes(fig, (0.18, 0.12, 0.78, 0.74))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e2e8f0")
    names = [r["technique"] for r in rows]
    v = [float(r["scc_auc"]) for r in rows]
    cols = [CORAL if n == "shades_of_gray" else SLATE if n == "none" else TEAL for n in names]
    ax.barh(names, v, color=cols, height=0.64)
    for i, r in enumerate(rows):
        ax.text(v[i] + 0.002, i, f"{v[i]:.3f}   bal. acc {float(r['bal_acc']):.3f}   {float(r['ms_per_img_256']):.1f} ms",
                va="center", fontsize=14.5)
    ax.set_xlim(0.6, 0.76); ax.set_xlabel("SCC AUC (5-fold CV, frozen EfficientNet-B0 + logistic regression)")
    save(fig, "17")


def fig18_confusion():
    y = np.array([CLASSES.index(r["diagnostic"]) for r in csv.DictReader(open(os.path.join(ROOT, "data", "meta_folds.csv")))])
    p = np.load(os.path.join(RES, "colab_final1_fixed", "oof_image_probs.npy")).argmax(1)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (y, p), 1)
    fig = frame("18")
    ax = fig.add_axes([0.12, 0.11, 0.5, 0.74])
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="GnBu", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.0f}%", ha="center", va="center", fontsize=15.5,
                    color="white" if norm[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (PAD-UFES-20 label)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(plt.Rectangle((-0.5, 3.5), 6, 1, fill=False, ec=CORAL, lw=3))
    m = json.load(open(os.path.join(RES, "colab_final1_fixed", "metrics.json")))["image_oof"]
    fig.text(0.66, 0.72, "Out-of-fold, photo only", fontsize=19, fontweight="bold", color=NAVY)
    fig.text(0.66, 0.40, "\n".join([f"Balanced accuracy  {m['bal_acc']:.3f}", f"Macro AUC  {m['macro_auc']:.3f}",
                                  f"SCC AUC  {m['scc_auc']:.3f}", f"SCC recall  {m['scc_recall']:.3f}",
                                  f"Cancer recall  {m['cancer_recall']:.3f}"]), fontsize=16.5, color=INK, linespacing=1.8)
    save(fig, "18")


def stacked_referrals(fid, table, levels, ylabel):
    fig = frame(fid)
    ax = chart_axes(fig, (0.08, 0.15, 0.66, 0.7))
    x = np.arange(len(CLASSES))
    base = np.zeros(len(CLASSES))
    for L in levels:
        v = np.array([table[c][L] / sum(table[c].values()) * 100 for c in CLASSES])
        ax.bar(x, v, 0.62, bottom=base, color=LEVEL_COL[L], label=L)
        for i, c in enumerate(CLASSES):
            if v[i] >= 6:
                ax.text(i, base[i] + v[i] / 2, f"{table[c][L]}", ha="center", va="center", color="white", fontsize=15.5,
                        fontweight="bold")
        base += v
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\nn={sum(table[c].values())}" for c in CLASSES])
    ax.set_ylim(0, 100); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=15.5)
    return fig


def fig20_live_rule():
    sys.path.insert(0, os.path.join(ROOT, "web_app", "backend"))
    from app import referral
    y = [r["diagnostic"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "meta_folds.csv")))]
    P = np.load(os.path.join(RES, "colab_final1_fixed", "oof_image_probs.npy"))
    t = {c: {"HIGH": 0, "UNCERTAIN": 0, "LOW": 0} for c in CLASSES}
    for lab, p in zip(y, P):
        t[lab][referral.decide(dict(zip(CLASSES, map(float, p))), "PASS")["level"]] += 1
    fig = stacked_referrals("20", t, ["HIGH", "UNCERTAIN", "LOW"], "Share of photos (%)")
    s = t["SCC"]
    fig.text(0.76, 0.42, f"SCC: {s['HIGH']} HIGH, {s['UNCERTAIN']} UNCERTAIN,\n{s['LOW']} LOW of {sum(s.values())}\n\n"
             f"Thresholds: SCC {referral.SCC_THRESHOLD:.0%},\ncancer {referral.CANCER_THRESHOLD:.0%}, "
             f"confidence {referral.CONF_GATE:.0%}", fontsize=15.5, color=INK, linespacing=1.5)
    save(fig, "20")
    return t


def fig21_experiments():
    rows = list(csv.DictReader(open(os.path.join(FM, "experiments_cv.csv"))))
    fig = frame("21")
    ax = chart_axes(fig, (0.38, 0.14, 0.58, 0.72))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e2e8f0")
    rows = rows[::-1]
    v = [float(r["balanced_accuracy_mean"]) for r in rows]
    sd = [float(r["balanced_accuracy_sd"]) for r in rows]
    cols = [CORAL if r["id"] == "E10" else TEAL if r["eligible"] == "True" else "#7fb5ae" for r in rows]
    ax.barh(range(len(rows)), v, xerr=sd, color=cols, height=0.62, capsize=4, error_kw=dict(ecolor="#334155"))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['id']}  " + r["experiment"].replace("(iteration 1)", "(iter. 1)").replace("(iteration 2)", "(iter. 2)")
                        + ("" if r["eligible"] == "True" else "  [ineligible]") for r in rows], fontsize=14.5)
    for i, r in enumerate(rows):
        ax.text(0.405, i, f"{v[i]:.3f}   SCC rec. {float(r['scc_recall_mean']):.2f}", va="center", color="white",
                fontsize=14.5, fontweight="bold")
    ax.set_xlim(0.4, 0.82); ax.set_xlabel("Balanced accuracy (5-fold CV on the development set, ± SD)")
    save(fig, "21")


def fig22_final_test():
    rows = list(csv.DictReader(open(os.path.join(FM, "referral_outcomes_test.csv"))))
    t = {r["true"]: {k: int(r[k]) for k in ("High risk", "Needs review", "Low risk")} for r in rows}
    tm = json.load(open(os.path.join(FM, "test_metrics.json")))["test"]
    fig = stacked_referrals("22", t, ["High risk", "Needs review", "Low risk"], "Share of test photos (%)")
    fig.text(0.76, 0.36, "\n".join([f"Balanced accuracy  {tm['balanced_accuracy']:.3f}",
                                    f"SCC-alert recall  {tm['scc_alert_recall']:.3f}",
                                    f"  95% CI  {tm['scc_alert_recall_ci95'][0]:.2f}–{tm['scc_alert_recall_ci95'][1]:.2f}",
                                    f"Cancer rated Low  {tm['false_reassurance_cancer']:.0%}",
                                    f"Benign rated Low  {tm['benign_rated_low']:.1%}"]), fontsize=15.5, color=INK,
             linespacing=1.6)
    save(fig, "22")


def fig14_dataset(st):
    fig = frame("14")
    ax = chart_axes(fig, (0.20, 0.13, 0.33, 0.68))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e2e8f0")
    order = sorted(st["class_counts"], key=st["class_counts"].get)
    v = [st["class_counts"][c] for c in order]
    ax.barh([f"{NAMES[c]}\n({c})" for c in order], v, color=[CORAL if c == "SCC" else TEAL for c in order], height=0.64)
    for i, c in enumerate(order):
        ax.text(v[i] + 15, i, f"{v[i]}  ({st['class_pct'][c]:.1f}%)", va="center", fontsize=15.5, color=INK)
    ax.set_xlim(0, 1250); ax.set_xlabel("Photos")
    fig.text(0.035, 0.85, f"Class balance: {st['n_images']:,} photos, {st['n_patients']:,} patients, {st['n_lesions']:,} lesions",
             fontsize=17, fontweight="bold", color=NAVY)
    ax2 = chart_axes(fig, (0.62, 0.14, 0.34, 0.68))
    order = sorted(CLASSES, key=lambda c: st["age_by_class"][c]["mean"])
    mu = [st["age_by_class"][c]["mean"] for c in order]
    sd = [st["age_by_class"][c]["std"] for c in order]
    ax2.bar(order, mu, yerr=sd, capsize=7, color=[CORAL if c == "SCC" else TEAL for c in order], width=0.62,
            error_kw=dict(ecolor="#334155", lw=1.5))
    for i, c in enumerate(order):
        ax2.text(i, 4, f"{mu[i]:.1f}", ha="center", color="white", fontsize=16, fontweight="bold")
    ax2.set_ylabel("Patient age (years, mean ± SD)"); ax2.set_ylim(0, 95)
    fig.text(0.62, 0.85, "Patient age by diagnosis", fontsize=17, fontweight="bold", color=NAVY)
    save(fig, "14")


def fig19_roc_pr():
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
    y = np.array([CLASSES.index(r["diagnostic"]) for r in csv.DictReader(open(os.path.join(ROOT, "data", "meta_folds.csv")))])
    P = np.load(os.path.join(RES, "colab_final1_fixed", "oof_image_probs.npy"))
    cols = {"ACK": "#2563eb", "BCC": "#7c3aed", "MEL": "#0891b2", "NEV": "#16a34a", "SCC": CORAL, "SEK": "#a16207"}
    fig = frame("19")
    a1 = chart_axes(fig, (0.075, 0.15, 0.4, 0.68)); a1.grid(axis="x", color="#e2e8f0")
    a2 = chart_axes(fig, (0.565, 0.15, 0.4, 0.68)); a2.grid(axis="x", color="#e2e8f0")
    aucs = []
    for i, c in enumerate(CLASSES):
        t = y == i
        fpr, tpr, _ = roc_curve(t, P[:, i])
        a = auc(fpr, tpr); aucs.append(a)
        lw = 3.4 if c == "SCC" else 1.8
        a1.plot(fpr, tpr, color=cols[c], lw=lw, label=f"{c}  AUC {a:.3f}")
        pr, rc, _ = precision_recall_curve(t, P[:, i])
        a2.plot(rc, pr, color=cols[c], lw=lw, label=f"{c}  AP {average_precision_score(t, P[:, i]):.3f}")
    a1.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1.2)
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate")
    a1.set_title(f"ROC, one vs rest (macro AUC {np.mean(aucs):.3f})", loc="left", fontweight="bold", color=NAVY, pad=12)
    a2.axhline((y == 4).mean(), ls="--", color=CORAL, lw=1.2)
    a2.text(0.02, (y == 4).mean() + 0.02, f"SCC base rate {(y == 4).mean():.1%}", color=CORAL, fontsize=14.5)
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
    a2.set_title("Precision-recall, one vs rest", loc="left", fontweight="bold", color=NAVY, pad=12)
    for a in (a1, a2):
        a.set_xlim(0, 1); a.set_ylim(0, 1.02)
        a.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=14, loc="lower right" if a is a1 else "lower left")
    save(fig, "19")


def fig23_code_tests():
    import inspect
    sys.path.insert(0, os.path.join(ROOT, "web_app", "backend"))
    from app import referral
    src = inspect.getsource(referral.decide).splitlines()
    src = [ln for ln in src if not ln.strip().startswith(('"""', "Order matters", "and only a confident", "Map class"))
           and ln.strip() != "and only a confident, good-quality, low-risk photo is rated LOW."]
    fig = frame("23", card=False)
    fig.add_artist(FancyBboxPatch((0.022, 0.075), 0.53, 0.805, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, fc="#0f1b2d", ec="#334155", lw=1.2))
    fig.text(0.04, 0.85, "web_app/backend/app/referral.py", fontsize=15, color="#7dd3fc", family="DejaVu Sans Mono", va="top")
    wrapped = []
    for ln in src:
        while len(ln) > 70:
            cut = ln.rfind(" ", 0, 70)
            cut = cut if cut > 20 else 70
            wrapped.append(ln[:cut]); ln = " " * 12 + ln[cut:].lstrip()
        wrapped.append(ln)
    y0, dy = 0.80, min(0.031, 0.70 / max(len(wrapped), 1))
    for k, ln in enumerate(wrapped):
        col = "#f8fafc"
        if ln.strip().startswith("#"):
            col = "#94a3b8"
        elif ln.strip().startswith(("def ", "return ")):
            col = "#fbbf24"
        elif ln.strip().startswith(("if ", "reasons.append")):
            col = "#a5f3fc"
        fig.text(0.04, y0 - k * dy, ln, fontsize=11.6, color=col, family="DejaVu Sans Mono", va="top")
    t = json.load(open(os.path.join(ROOT, "scripts", "test_summary.json")))  # written from pytest --junitxml
    fig.add_artist(FancyBboxPatch((0.57, 0.075), 0.408, 0.805, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, fc=CARD, ec="#9fb3c1", lw=1.2, zorder=0))
    y = 0.70
    for suite, col in (("web_app", TEAL), ("final_model", "#1d4ed8")):
        files = t["suites"][suite]["files"]
        fig.text(0.59, y, suite, fontsize=15, fontweight="bold", color=col, va="top")
        y -= 0.034
        items = list(files.items())
        half = (len(items) + 1) // 2
        for k, (f, c) in enumerate(items):
            x = 0.59 if k < half else 0.785
            yy = y - (k % half) * 0.03
            fig.text(x, yy, f.replace("test_", ""), fontsize=12.5, color=INK, va="top", family="DejaVu Sans Mono")
            fig.text(x + 0.17, yy, str(c["passed"]) + ("+1s" if c["skipped"] else ""), fontsize=12.5, color=col,
                     va="top", ha="right", fontweight="bold", family="DejaVu Sans Mono")
        y -= half * 0.03 + 0.03
    w, m = t["suites"]["web_app"], t["suites"]["final_model"]
    fig.text(0.59, 0.85, "pytest, " + t["run"].split(",")[0], fontsize=17, fontweight="bold", color=NAVY, va="top")
    fig.text(0.59, 0.81, f"web_app: {w['tests'] - w['skipped']} passed, {w['skipped']} skipped\n"
             f"final_model: {m['tests'] - m['skipped']} passed\nfailed: {w['failures'] + m['failures']}",
             fontsize=14.5, color=INK, va="top", linespacing=1.5)
    save(fig, "23")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--captures", required=True, help="folder with the screenshots from capture_ui_figures.py")
    ap.add_argument("--gradcam", default=os.path.join(ROOT, "web_app", "demo_results", "gradcam"))
    ap.add_argument("--demo-csv", default=os.path.join(ROOT, "web_app", "demo_results", "demo_screening.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "full"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    c = lambda n: os.path.join(a.captures, n + ".png")  # noqa: E731
    picture("01", [(c("ui_start"), (120, 0, 2760, 1560), None)])
    picture("02", [(c("ui_camera"), None, None)],
            ["Live camera", "Round guide for framing", "Light meter: PASS", "Focus meter: PASS",
             "Capture, retake, use photo", "Front / back camera switch", "Falls back to the phone's", "camera app or a file"])
    picture("03", [(c("ui_quality_fail"), (0, 700, 1152, 1720), None)],
            ["Server photo check", "Sharpness 2.79: FAIL (< 4)", "Resolution 1,059 px: PASS", "Exposure 122.6: PASS",
             "Overall: FAIL", "Advice: hold the phone", "steady and tap to focus", "Classifier not run"])
    picture("04", [(c("ui_crop"), None, None)],
            ["Crop / zoom tool", "Zoom 2.0x on photo 02", "Drag to move the frame", "Output size shown live",
             "Cropped photo is checked", "for quality again", "before screening"])
    picture("05", [(c("ui_result_high"), (0, 0, 1152, 1240), "Level, reasons, next steps"),
                   (c("ui_result_high"), (0, 1170, 1152, 1720), "Class probabilities")])
    picture("06", [(c("ui_gradcam"), None, "SCC heat map (Grad-CAM)"), (c("ui_side_by_side"), None, "Photo and model input")])
    picture("07", [(c("ui_result_low"), (0, 0, 1152, 1240), "Level and advice"),
                   (c("ui_result_low"), (0, 1170, 1152, 1720), "Class probabilities")])
    pdf = Image.open(c("ui_pdf")).convert("RGB")
    picture("08", [(pdf, (0, 0, pdf.width, int(pdf.height * 0.80)), None)],
            ["Report contents", "Level and reasons", "Six class probabilities", "Photo quality values", "Body site and risk flags",
             "Photo, enhanced photo,", "Grad-CAM heat map", "Next steps, disclaimer", "Written in the browser"])
    hs, hl = Image.open(c("ui_history_server")).convert("RGB"), Image.open(c("ui_history_local")).convert("RGB")
    stack = Image.new("RGB", (max(hs.width, hl.width), hs.height + hl.height + 40), "#d9e5ec")
    stack.paste(hs, (0, 0)); stack.paste(hl, (0, hs.height + 40))
    picture("09", [(stack, None, None)])
    picture("10", [(c("ui_urdu"), (1180, 0, 2880, 1560), "Urdu (right-to-left)"), (c("ui_dark"), (0, 0, 1700, 1560), "Dark theme")])
    picture("11", [(c("m_start"), None, "Start"), (c("m_result"), None, "Result (photo 01)"), (c("m_gradcam"), None, "Heat map")])
    fig12_demo_set(a.demo_csv)
    fig13_gradcam(a.gradcam, a.demo_csv)
    fig14_dataset(json.load(open(os.path.join(RES, "dataset_stats.json"))))
    fig15_missing(json.load(open(os.path.join(RES, "metadata_shortcut.json"))))
    fig16_backbones()
    fig17_enhancement()
    fig18_confusion()
    fig19_roc_pr()
    fig20_live_rule()
    fig21_experiments()
    fig22_final_test()
    fig23_code_tests()
    d = os.path.join(ROOT, "web_app", "docs", "diagrams", "png")
    arch = Image.open(os.path.join(d, "ARCH-01_architecture_deployment.png")).convert("RGB")
    picture("24", [(arch, (0, 0, arch.width, arch.height - 40), None)])


if __name__ == "__main__":
    main()
