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
TEAL, CORAL, SLATE, AMBER, GREEN, INK = "#0f766e", "#c2410c", "#475569", "#ca8a04", "#15803d", "#0f172a"
LEVEL_COL = {"HIGH": CORAL, "UNCERTAIN": AMBER, "LOW": GREEN, "RETAKE": "#64748b",
             "High risk": CORAL, "Needs review": AMBER, "Low risk": GREEN}
BG = "#f8fafb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17,
                     "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#334155",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def frame(fid):
    """1440x900 figure with the title band and the source footer; returns (fig, content rect)."""
    m = BY_ID[fid]
    fig = plt.figure(figsize=(14.4, 9.0), dpi=100, facecolor=BG)
    fig.text(0.03, 0.945, f"Fig. {int(fid)}  {m['title']}", fontsize=23, fontweight="bold", color=INK, va="center")
    badge = {"Verified run": TEAL, "Project diagram": SLATE}.get(m["evidence"], "#7c3aed")
    fig.text(0.97, 0.945, m["evidence"].upper(), fontsize=13, fontweight="bold", color="white", va="center", ha="right",
             bbox=dict(boxstyle="round,pad=0.45", fc=badge, ec="none"))
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.9, 0.9], color="#cbd5e1", lw=1.2))
    fig.text(0.03, 0.03, "Source: " + m["source"], fontsize=13, color="#334155", va="center")
    fig.text(0.97, 0.03, "DermaScanAI · FYP F26-056 · FAST-NUCES", fontsize=13, color="#334155", va="center", ha="right")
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


def picture(fid, paths, labels=None, crop_bottom=0):
    """Frame one or more screenshots/diagrams side by side inside the content area."""
    fig = frame(fid)
    n = len(paths)
    left, right, bottom, top, gap = 0.03, 0.97, 0.075, 0.88, 0.015
    w = (right - left - gap * (n - 1)) / n
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        if crop_bottom:
            im = im.crop((0, 0, im.width, im.height - crop_bottom))
        ax = fig.add_axes([left + i * (w + gap), bottom + (0.04 if labels else 0), w, top - bottom - (0.04 if labels else 0)])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#94a3b8"); s.set_linewidth(1.2)
        if labels:
            ax.set_xlabel(labels[i], fontsize=15, color=INK, labelpad=8)
    save(fig, fid)


def chart_axes(fig, rect=(0.08, 0.15, 0.88, 0.70)):
    ax = fig.add_axes(rect)
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e2e8f0", lw=1)
    ax.set_axisbelow(True)
    return ax


def fig10_demo_set(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    fig = frame("10")
    ax = chart_axes(fig, (0.07, 0.25, 0.9, 0.6))
    x = np.arange(len(rows))
    vals = [float(r["p_scc"]) * 100 if r["p_scc"] else 0 for r in rows]
    cols = [LEVEL_COL[r["referral"]] for r in rows]
    ax.bar(x, vals, color=cols, width=0.72)
    for i, r in enumerate(rows):
        if not r["p_scc"]:
            ax.text(i, 1.5, "rejected", rotation=90, ha="center", va="bottom", fontsize=12, color="#334155")
        else:
            ax.text(i, vals[i] + 1.2, f"{vals[i]:.0f}", ha="center", fontsize=12, color=INK)
    ax.axhline(20, color=CORAL, ls="--", lw=1.5)
    ax.text(len(rows) - 0.5, 21.5, "SCC referral threshold 20%", ha="right", color=CORAL, fontsize=13)
    ax.set_ylim(0, 100); ax.set_ylabel("SCC probability (%)")
    labs = [r["image"].split("_")[0] + " " + (r["label"] or ("cup" if "coffee" in r["image"] else "qual")) for r in rows]
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=12)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LEVEL_COL[k], label=k) for k in ("HIGH", "UNCERTAIN", "LOW", "RETAKE")],
              title="Referral", loc="upper right", fontsize=13, title_fontsize=13, frameon=False, ncol=4)
    save(fig, "10")


def fig11_gradcam(gdir, csv_path):
    rows = {r["image"]: r for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
    files = sorted(f for f in os.listdir(gdir) if f.split("_")[1] == "SCC")[:5]
    fig = frame("11")
    w = 0.94 / 5
    for i, f in enumerate(files):
        src = f.replace("_gradcam.jpg", ".png")
        r = rows[src]
        ax = fig.add_axes([0.03 + i * w + 0.005, 0.2, w - 0.01, 0.62])
        ax.imshow(Image.open(os.path.join(gdir, f)).convert("RGB"))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Photo {src[:2]}", fontsize=17, fontweight="bold", color=INK)
        ax.set_xlabel(f"SCC {float(r['p_scc']) * 100:.1f}%  ·  top {r['top_class']}\nreferral {r['referral']}", fontsize=15,
                      color=LEVEL_COL[r["referral"]], labelpad=10)
    save(fig, "11")


def fig12_classes(st):
    fig = frame("12")
    ax = chart_axes(fig, (0.24, 0.13, 0.7, 0.72))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e2e8f0")
    order = sorted(st["class_counts"], key=st["class_counts"].get)
    v = [st["class_counts"][c] for c in order]
    ax.barh([f"{NAMES[c]} ({c})" for c in order], v, color=[CORAL if c == "SCC" else TEAL for c in order], height=0.62)
    for i, c in enumerate(order):
        ax.text(v[i] + 10, i, f"{v[i]}  ({st['class_pct'][c]:.1f}%)   biopsied {st['biopsied_by_class'][c] * 100:.0f}%",
                va="center", fontsize=14, color=INK)
    ax.set_xlim(0, 1250); ax.set_xlabel("Photos")
    fig.text(0.24, 0.86, f"{st['n_images']:,} photos · {st['n_patients']:,} patients · {st['n_lesions']:,} lesions",
             fontsize=15, color="#334155")
    save(fig, "12")


def fig13_age(st):
    fig = frame("13")
    ax = chart_axes(fig)
    order = sorted(CLASSES, key=lambda c: st["age_by_class"][c]["mean"])
    mu = [st["age_by_class"][c]["mean"] for c in order]
    sd = [st["age_by_class"][c]["std"] for c in order]
    ax.bar(order, mu, yerr=sd, capsize=8, color=[CORAL if c == "SCC" else TEAL for c in order], width=0.6,
           error_kw=dict(ecolor="#334155", lw=1.5))
    for i, c in enumerate(order):
        a = st["age_by_class"][c]
        ax.text(i, 3, f"{a['mean']:.1f} ± {a['std']:.1f}\nrange {a['min']:.0f}–{a['max']:.0f}", ha="center",
                color="white", fontsize=13, fontweight="bold")
    ax.set_ylabel("Age (years)"); ax.set_ylim(0, 95)
    save(fig, "13")


def fig14_missing(ms):
    fig = frame("14")
    ax = chart_axes(fig, (0.07, 0.15, 0.4, 0.68))
    r = ms["missing_rate_by_class"]
    ax.bar(CLASSES, [r[c] * 100 for c in CLASSES], color=[TEAL if r[c] == 0 else AMBER for c in CLASSES], width=0.6)
    for i, c in enumerate(CLASSES):
        ax.text(i, r[c] * 100 + 1.5, f"{r[c] * 100:.0f}%", ha="center", fontsize=14)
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
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=13)
    ax2.set_xticks(x); ax2.set_xticklabels([lab for _, lab in keys]); ax2.set_ylim(0, 1.12)
    ax2.legend(frameon=False, loc="upper right", fontsize=13, ncol=2)
    ax2.set_title("What the missing flag alone predicts (CV)", loc="left", fontweight="bold")
    save(fig, "14")


def fig15_backbones():
    rows = list(csv.DictReader(open(os.path.join(RES, "model_table.csv"))))
    rows = [r for r in rows if r["cpu_ms"]]
    fig = frame("15")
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
                    textcoords="offset points", fontsize=13, fontweight="bold" if best else "normal")
    ax.set_xscale("log"); ax.set_xlim(6, 400); ax.set_ylim(0.43, 0.66)
    ax.set_xticks([8, 10, 20, 30, 50, 100, 200]); ax.set_xticklabels(["8", "10", "20", "30", "50", "100", "200"])
    ax.set_xlabel("CPU time per photo (ms, log scale)"); ax.set_ylabel("Balanced accuracy, 6 classes (± SD over folds)")
    save(fig, "15")


def fig16_enhancement():
    rows = list(csv.DictReader(open(os.path.join(RES, "enhancement_table.csv"))))
    rows.sort(key=lambda r: float(r["scc_auc"]))
    fig = frame("16")
    ax = chart_axes(fig, (0.18, 0.12, 0.78, 0.74))
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e2e8f0")
    names = [r["technique"] for r in rows]
    v = [float(r["scc_auc"]) for r in rows]
    cols = [CORAL if n == "shades_of_gray" else SLATE if n == "none" else TEAL for n in names]
    ax.barh(names, v, color=cols, height=0.64)
    for i, r in enumerate(rows):
        ax.text(v[i] + 0.002, i, f"{v[i]:.3f}   bal. acc {float(r['bal_acc']):.3f}   {float(r['ms_per_img_256']):.1f} ms",
                va="center", fontsize=13)
    ax.set_xlim(0.6, 0.76); ax.set_xlabel("SCC AUC (5-fold CV, frozen EfficientNet-B0 + logistic regression)")
    save(fig, "16")


def fig17_confusion():
    y = np.array([CLASSES.index(r["diagnostic"]) for r in csv.DictReader(open(os.path.join(ROOT, "data", "meta_folds.csv")))])
    p = np.load(os.path.join(RES, "colab_final1_fixed", "oof_image_probs.npy")).argmax(1)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (y, p), 1)
    fig = frame("17")
    ax = fig.add_axes([0.28, 0.1, 0.5, 0.76])
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="GnBu", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.0f}%", ha="center", va="center", fontsize=14,
                    color="white" if norm[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class (PAD-UFES-20 label)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(plt.Rectangle((-0.5, 3.5), 6, 1, fill=False, ec=CORAL, lw=3))
    m = json.load(open(os.path.join(RES, "colab_final1_fixed", "metrics.json")))["image_oof"]
    fig.text(0.8, 0.7, "Out-of-fold, photo only", fontsize=16, fontweight="bold", color=INK)
    fig.text(0.8, 0.5, "\n".join([f"Balanced accuracy  {m['bal_acc']:.3f}", f"Macro AUC  {m['macro_auc']:.3f}",
                                  f"SCC AUC  {m['scc_auc']:.3f}", f"SCC recall  {m['scc_recall']:.3f}",
                                  f"Cancer recall  {m['cancer_recall']:.3f}"]), fontsize=15, color=INK, linespacing=1.8)
    save(fig, "17")


def fig18_fusion():
    m = json.load(open(os.path.join(RES, "colab_final1_fixed", "metrics.json")))
    keys = [("bal_acc", "Balanced\naccuracy"), ("macro_f1", "Macro F1"), ("scc_recall", "SCC recall"),
            ("scc_auc", "SCC AUC"), ("macro_auc", "Macro AUC"), ("cancer_recall", "Cancer recall")]
    fig = frame("18")
    ax = chart_axes(fig)
    x = np.arange(len(keys))
    for j, (k, lab, col) in enumerate([("image_oof", "Photo only (live model)", TEAL),
                                       ("fusion_oof", "Photo + patient details", CORAL)]):
        vals = [m[k][kk] for kk, _ in keys]
        b = ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, label=lab, color=col)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in keys]); ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_ylabel(f"Score (fine-tuned ConvNeXt-Tiny, {m['epochs']} epochs, 5 folds)")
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
                ax.text(i, base[i] + v[i] / 2, f"{table[c][L]}", ha="center", va="center", color="white", fontsize=14,
                        fontweight="bold")
        base += v
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\nn={sum(table[c].values())}" for c in CLASSES])
    ax.set_ylim(0, 100); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=14)
    return fig


def fig19_live_rule():
    sys.path.insert(0, os.path.join(ROOT, "web_app", "backend"))
    from app import referral
    y = [r["diagnostic"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "meta_folds.csv")))]
    P = np.load(os.path.join(RES, "colab_final1_fixed", "oof_image_probs.npy"))
    t = {c: {"HIGH": 0, "UNCERTAIN": 0, "LOW": 0} for c in CLASSES}
    for lab, p in zip(y, P):
        t[lab][referral.decide(dict(zip(CLASSES, map(float, p))), "PASS")["level"]] += 1
    fig = stacked_referrals("19", t, ["HIGH", "UNCERTAIN", "LOW"], "Share of photos (%)")
    s = t["SCC"]
    fig.text(0.76, 0.42, f"SCC: {s['HIGH']} HIGH, {s['UNCERTAIN']} UNCERTAIN,\n{s['LOW']} LOW of {sum(s.values())}\n\n"
             f"Thresholds: SCC {referral.SCC_THRESHOLD:.0%},\ncancer {referral.CANCER_THRESHOLD:.0%}, "
             f"confidence {referral.CONF_GATE:.0%}", fontsize=14, color=INK, linespacing=1.5)
    save(fig, "19")
    return t


def fig20_leakage():
    lk = json.load(open(os.path.join(RES, "leakage.json")))
    keys = [("bal_acc", "Balanced acc."), ("macro_auc", "Macro AUC"), ("scc_auc", "SCC AUC"), ("scc_recall", "SCC recall")]
    fig = frame("20")
    ax = chart_axes(fig, (0.08, 0.15, 0.62, 0.7))
    x = np.arange(len(keys))
    for j, (k, lab, col) in enumerate([("patient_grouped", "Patient-grouped folds (used)", TEAL),
                                       ("random_image_split", "Random image split", SLATE)]):
        vals = [lk[k][kk] for kk, _ in keys]
        b = ax.bar(x + (j - 0.5) * 0.38, vals, 0.36, label=lab, color=col)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=13)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in keys]); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.73, 0.55, f"{lk['pct_test_patients_also_in_train_random']:.0f}%", fontsize=60, fontweight="bold", color=CORAL)
    fig.text(0.73, 0.43, "of test patients also appear\nin training with a random\nimage split", fontsize=16, color=INK)
    save(fig, "20")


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
                        + ("" if r["eligible"] == "True" else "  [ineligible]") for r in rows], fontsize=13)
    for i, r in enumerate(rows):
        ax.text(0.405, i, f"{v[i]:.3f}   SCC rec. {float(r['scc_recall_mean']):.2f}", va="center", color="white",
                fontsize=13, fontweight="bold")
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
                                    f"Benign rated Low  {tm['benign_rated_low']:.1%}"]), fontsize=14, color=INK,
             linespacing=1.6)
    save(fig, "22")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--captures", required=True, help="folder with the screenshots from capture_ui_figures.py")
    ap.add_argument("--gradcam", default=os.path.join(ROOT, "web_app", "demo_results", "gradcam"))
    ap.add_argument("--demo-csv", default=os.path.join(ROOT, "web_app", "demo_results", "demo_screening.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "full"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    c = lambda n: os.path.join(a.captures, n + ".png")  # noqa: E731
    picture("01", [c("ui_start_light")])
    picture("02", [c("ui_quality_fail")])
    picture("03", [c("ui_crop")])
    picture("04", [c("ui_result_high")])
    picture("05", [c("ui_result_gradcam")])
    picture("06", [c("ui_side_by_side")])
    picture("07", [c("ui_result_low")])
    picture("08", [c("ui_urdu"), c("ui_dark")], ["Urdu (right-to-left)", "Dark theme"])
    picture("09", [c("m_start"), c("m_result"), c("m_gradcam")], ["Start", "Result (photo 01)", "Heat map"])
    fig10_demo_set(a.demo_csv)
    fig11_gradcam(a.gradcam, a.demo_csv)
    st = json.load(open(os.path.join(RES, "dataset_stats.json")))
    fig12_classes(st)
    fig13_age(st)
    fig14_missing(json.load(open(os.path.join(RES, "metadata_shortcut.json"))))
    fig15_backbones()
    fig16_enhancement()
    fig17_confusion()
    fig18_fusion()
    fig19_live_rule()
    fig20_leakage()
    fig21_experiments()
    fig22_final_test()
    d = os.path.join(ROOT, "web_app", "docs", "diagrams", "png")
    picture("23", [os.path.join(d, "ARCH-01_architecture_deployment.png")], crop_bottom=40)
    # the diagram is very wide (2008 x 683); each row is cut once at an arrow and the halves are stacked,
    # so the text stays readable at 1440 px
    pipe = Image.open(os.path.join(d, "PIPE-01_end_to_end_pipeline.png")).convert("RGB")
    W = pipe.width
    strips = [pipe.crop((0, 0, 995, 235)), pipe.crop((985, 85, W, 235)),
              pipe.crop((0, 395, 1165, 560)), pipe.crop((1155, 415, W, 560)), pipe.crop((0, 630, 1165, pipe.height))]
    cw = max(x.width for x in strips)
    tight = Image.new("RGB", (cw, sum(x.height for x in strips) + 18 * 4), "white")
    y = 0
    for x in strips:
        tight.paste(x, (0, y)); y += x.height + 18
    tmp = os.path.join(OUT, "_pipe_tmp.png"); tight.save(tmp)
    picture("24", [tmp]); os.remove(tmp)


if __name__ == "__main__":
    main()
