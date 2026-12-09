"""Train and evaluate the SCC-focused classifier head on PAD-UFES-20.

Protocol (docs/model-card.md explains why each step exists):

  1. Hold out ~20% of PATIENTS as a test set. It is used exactly once, at the
     end, for the final model only.
  2. On the remaining development set, run six experiments with 5-fold
     patient-grouped cross-validation:
        E1 image only, no class weighting          (does imbalance hurt SCC?)
        E2 image only, class-balanced              (fix 1: weighting)
        E3 image only, enhanced photo              (does enhancement help?)
        E4 image only, ImageNet encoder            (does dermoscopy pretraining help?)
        E5 metadata only                           (how much do symptoms carry?)
        E6 image + metadata                        (the iteration-1 model)
     and four more in iteration 2:
        E7 E6 trained on six views of each photo   (flips, rotations, zoom)
        E8 E7, prediction averaged over the views  (test-time averaging)
        E9 E6 with "unknown" answers filled        (no recording-artefact input)
        E10 E8 + E9                                (the iteration-2 model)
     Each picks its regularisation strength C by cross-validated balanced
     accuracy from a small grid. Views of a photo always stay in its fold, and
     the fill values are computed on the training folds only.
  3. Select the final configuration by cross-validation score, not test score,
     among experiments whose inputs pass the leakage audit: models that use
     the symptom "unknown" flags are reported but not eligible (see
     metadata.py, "Unknown symptom answers").
  4. Tune the SCC alert threshold on out-of-fold predictions so that >= 90%
     of SCCs trigger it.
  5. Fit on all development data, evaluate once on the held-out patients,
     including the full referral rules and the POC stand-in as a baseline.

Writes models/scc_head.json, docs/results/*, docs/model-card.md.

    python -m training.train
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dermascan import __version__, metadata, screening
from dermascan.encoder import ENCODER_ID, IMAGENET_ENCODER_ID
from dermascan.model import CLASSES, HeadModel
from training import metrics as M
from training.splits import check_no_leak, cv_folds, patient_holdout

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "docs" / "results"
SEED = 42
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
SCC_RECALL_TARGET = 0.90



class Exp(NamedTuple):
    id: str
    label: str
    image: str | None          # cached feature file, or None for metadata only
    meta: bool                 # use the patient details
    weighting: str | None      # class_weight for the logistic regression
    views: str = "one"         # "one", "train" (6 views in training), "average" (+ at test)
    unknown: str = "flag"      # symptom "unknown": own input ("flag") or filled ("fill")


EXPERIMENTS = [
    Exp("E1", "Image only, no class weighting", "derm_original", False, None),
    Exp("E2", "Image only (class-balanced)", "derm_original", False, "balanced"),
    Exp("E3", "Image only, enhanced photo", "derm_enhanced", False, "balanced"),
    Exp("E4", "Image only, ImageNet encoder", "imagenet_original", False, "balanced"),
    Exp("E5", "Metadata only", None, True, "balanced"),
    Exp("E6", "Image + metadata (iteration 1)", "derm_original", True, "balanced"),
    Exp("E7", "E6 trained on 6 views", "derm_original", True, "balanced", views="train"),
    Exp("E8", "E6, 6 views, averaged", "derm_original", True, "balanced", views="average"),
    Exp("E9", "E6, unknown answers filled", "derm_original", True, "balanced", unknown="fill"),
    Exp("E10", "6 views averaged, unknown filled (iteration 2)", "derm_original", True,
        "balanced", views="average", unknown="fill"),
]


def eligible(exp: Exp) -> bool:
    """Can be the final model: class-balanced, and no recording-artefact input."""
    return exp.weighting == "balanced" and not (exp.meta and exp.unknown == "flag")


def load_data():
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    meta = np.stack([metadata.encode(metadata.from_pad_row(r))[0]
                     for r in df.to_dict("records")])
    feats, stand_in = {}, None
    for path in sorted(FEATURES.glob("*.npz")):
        if path.stem == "derm_views":               # (N, views, 768); see load_views()
            continue
        z = np.load(path, allow_pickle=False)
        order = pd.Series(np.arange(len(z["img_id"])), index=z["img_id"])
        idx = order.loc[df.img_id].to_numpy()
        feats[path.stem] = z["emb"][idx]
        if "stand_in_logits" in z:
            stand_in = (z["stand_in_logits"][idx], list(z["stand_in_labels"]))
    return df, meta, feats, stand_in


def load_views(df):
    """Embeddings of the extra views (training/extract_views.py): (N, 5, 768), names."""
    path = FEATURES / "derm_views.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m training.extract_views first")
    z = np.load(path, allow_pickle=False)
    order = pd.Series(np.arange(len(z["img_id"])), index=z["img_id"])
    return z["emb"][order.loc[df.img_id].to_numpy()], [str(v) for v in z["views"]]


def build_X(exp: Exp, meta, feats, views=None) -> np.ndarray:
    """(V, N, F): one feature matrix per view; V = 1 unless the experiment uses views.

    View 0 is always the photo as taken. Metadata columns come last, in
    metadata.FEATURE_NAMES order (the fill is applied per fold by Pipeline).
    """
    images = [feats[exp.image]] if exp.image else [None]
    if exp.views != "one":
        images += [views[:, k] for k in range(views.shape[1])]
    out = []
    for img in images:
        parts = ([img] if img is not None else []) + ([meta] if exp.meta else [])
        out.append(np.hstack(parts))
    return np.stack(out).astype(np.float64)


def fit(X, y, C, weighting):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, class_weight=weighting, max_iter=4000)
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def proba(scaler, clf, X):
    p = clf.predict_proba(scaler.transform(X))
    order = [list(clf.classes_).index(c) for c in CLASSES]
    return p[:, order]


class Pipeline:
    """What is fitted, in the order the app applies it: unknown fill (optional),
    standardise, logistic regression; predictions averaged over views (optional)."""

    def __init__(self, exp: Exp, C: float):
        self.exp, self.C, self.rates = exp, C, {}

    def _prep(self, X):
        if self.exp.meta and self.exp.unknown == "fill":
            n = metadata.N_FEATURES
            return np.hstack([X[:, :-n], metadata.fill_unknown(X[:, -n:], self.rates)])
        return X

    def fit(self, Xv, y):
        if self.exp.meta and self.exp.unknown == "fill":
            self.rates = metadata.fill_values(Xv[0][:, -metadata.N_FEATURES:])
        X = np.concatenate([self._prep(x) for x in Xv])        # every view is a training row
        self.scaler, self.clf = fit(X, np.tile(y, len(Xv)), self.C, self.exp.weighting)
        return self

    def proba(self, Xv):
        use = Xv if self.exp.views == "average" else Xv[:1]   # view 0 = photo as taken
        return np.mean([proba(self.scaler, self.clf, self._prep(x)) for x in use], axis=0)


def cross_validate(exp, Xv, y, folds, C, cache=None):
    """5-fold CV. `cache` shares fitted folds between experiments that train
    identically and differ only in how they predict (E7/E8)."""
    rows, oof = [], np.zeros((len(y), len(CLASSES)))
    train_key = (exp.image, exp.meta, exp.weighting, exp.views != "one", exp.unknown, C)
    for k, (train_idx, val_idx) in enumerate(folds):
        key = (*train_key, k)
        if cache is not None and key in cache:
            pipe = cache[key]
        else:
            pipe = Pipeline(exp, C).fit(Xv[:, train_idx], y[train_idx])
            if cache is not None:
                cache[key] = pipe
        pipe.exp = exp                       # same fit, this experiment's prediction rule
        p = pipe.proba(Xv[:, val_idx])
        oof[val_idx] = p
        rows.append(M.classification_metrics(y[val_idx], np.array(CLASSES)[p.argmax(1)],
                                             CLASSES))
    return rows, oof


def summarise(rows) -> dict:
    keys = ["scc_recall", "scc_precision", "scc_f1", "scc_called_ack",
            "balanced_accuracy", "macro_f1", "cancer_recall"]
    return {k: M.mean_std(rows, k) for k in keys}


def selection_score(summary) -> float:
    return (summary["balanced_accuracy"][0] + summary["scc_f1"][0]) / 2


def stand_in_predictions(stand_in):
    """Map the HAM10000 stand-in's 7 labels onto PAD-UFES-20's 6 classes."""
    from dermascan.legacy_classifier import canonical_label
    logits, labels = stand_in
    to_pad = {"akiec": "ACK", "bcc": "BCC", "mel": "MEL", "nv": "NEV", "bkl": "SEK",
              "df": "NEV", "vasc": "NEV"}          # no SCC class exists to map to
    names = [to_pad.get(canonical_label(lbl), "NEV") for lbl in labels]
    return np.array(names)[logits.argmax(1)]


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (dataset label)")
    ax.set_title(title, fontsize=10)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.55 else "black")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ablation(summaries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = list(summaries)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    w = 0.38
    x = np.arange(len(ids))
    for k, (key, label, color) in enumerate((("scc_recall", "SCC recall", "#E0952C"),
                                             ("balanced_accuracy", "Balanced accuracy",
                                              "#2297A9"))):
        means = [summaries[i][key][0] for i in ids]
        stds = [summaries[i][key][1] for i in ids]
        bars = ax.bar(x + (k - 0.5) * w, means, w, yerr=stds, capsize=3, label=label,
                      color=color)
        ax.bar_label(bars, labels=[f"{m:.2f}" for m in means], fontsize=7, padding=2)
    ax.set_xticks(x, ids)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("5-fold CV, mean ± sd")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outcome_table(y_true, decisions) -> pd.DataFrame:
    t = pd.crosstab(pd.Series(y_true, name="true"),
                    pd.Series([d.level for d in decisions], name="level"))
    return t.reindex(index=CLASSES, columns=list(screening.LEVELS), fill_value=0)


def main() -> int:
    t0 = time.time()
    df, meta, feats, stand_in = load_data()
    views, view_names = load_views(df)
    y = df.label.to_numpy()
    groups = df.patient_id.to_numpy()
    print(f"{len(df)} images, {len(set(groups))} patients, features: {sorted(feats)}")

    dev, test = patient_holdout(y, groups, seed=SEED)
    check_no_leak(groups, dev, test)
    folds = cv_folds(y[dev], groups[dev], seed=SEED)
    print(f"dev {len(dev)} images / test {len(test)} images "
          f"(SCC: dev {int((y[dev] == 'SCC').sum())}, test {int((y[test] == 'SCC').sum())})")

    # -- experiments on the development set ---------------------------------------
    summaries, chosen_C, oofs, table, cache = {}, {}, {}, [], {}
    is_scc_dev = y[dev] == "SCC"
    for exp in EXPERIMENTS:
        Xv = build_X(exp, meta, feats, views)[:, dev]
        best = None
        for C in C_GRID:
            rows, oof = cross_validate(exp, Xv, y[dev], folds, C, cache)
            s = summarise(rows)
            if best is None or s["balanced_accuracy"][0] > best[1]["balanced_accuracy"][0]:
                best = (C, s, oof)
        chosen_C[exp.id], summaries[exp.id], oofs[exp.id] = best
        s = summaries[exp.id]
        # alert precision if this model's threshold were tuned like the final one's
        p_scc = oofs[exp.id][:, CLASSES.index("SCC")]
        t = M.threshold_for_recall(is_scc_dev, p_scc, SCC_RECALL_TARGET)
        oof_prec = M.alert_metrics(is_scc_dev, p_scc, t)["scc_alert_precision"]
        table.append({"id": exp.id, "experiment": exp.label, "C": chosen_C[exp.id],
                      "eligible": eligible(exp),
                      **{f"{k}_mean": round(v[0], 4) for k, v in s.items()},
                      **{f"{k}_sd": round(v[1], 4) for k, v in s.items()},
                      "oof_alert_precision_at_target": round(oof_prec, 4)})
        print(f"{exp.id:3s} {exp.label:46s} C={chosen_C[exp.id]:<6} "
              f"SCC recall {s['scc_recall'][0]:.3f}±{s['scc_recall'][1]:.3f}  "
              f"SCC->ACK {s['scc_called_ack'][0]:.3f}  "
              f"bal.acc {s['balanced_accuracy'][0]:.3f}±{s['balanced_accuracy'][1]:.3f}  "
              f"alert prec. {oof_prec:.3f}", flush=True)
    cache.clear()

    # -- model selection by CV score (never by test score) --------------------------
    candidates = [e for e in EXPERIMENTS if eligible(e)]
    final = max(candidates, key=lambda e: selection_score(summaries[e.id]))
    fid = final.id
    print(f"Selected {fid}: {final.label}")

    # -- SCC alert threshold from out-of-fold predictions ---------------------------
    oof = oofs[fid]
    threshold = M.threshold_for_recall(y[dev] == "SCC", oof[:, CLASSES.index("SCC")],
                                       SCC_RECALL_TARGET)
    oof_alert = M.alert_metrics(y[dev] == "SCC", oof[:, CLASSES.index("SCC")], threshold)
    print(f"SCC alert threshold {threshold:.4f} -> OOF recall "
          f"{oof_alert['scc_alert_recall']:.3f}, alert rate {oof_alert['alert_rate']:.3f}")

    # -- final fit and the single test evaluation ----------------------------------
    Xv_all = build_X(final, meta, feats, views)
    pipe = Pipeline(final, chosen_C[fid]).fit(Xv_all[:, dev], y[dev])
    scaler, clf = pipe.scaler, pipe.clf
    p_test = pipe.proba(Xv_all[:, test])
    pred = np.array(CLASSES)[p_test.argmax(1)]
    test_m = M.classification_metrics(y[test], pred, CLASSES)
    test_alert = M.alert_metrics(y[test] == "SCC", p_test[:, CLASSES.index("SCC")], threshold)
    n_scc = int((y[test] == "SCC").sum())
    k_alert = int(round(test_alert["scc_alert_recall"] * n_scc))
    ci = M.wilson_interval(k_alert, n_scc)
    decisions = [screening.decide(dict(zip(CLASSES, row, strict=True)), threshold)
                 for row in p_test]
    outcomes = outcome_table(y[test], decisions)
    cancer_mask = np.isin(y[test], M.CANCER)
    false_reassurance = float(np.mean([d.level == screening.LOW
                                       for d, c in zip(decisions, cancer_mask, strict=True)
                                       if c]))
    benign_mask = np.isin(y[test], ["NEV", "SEK"])
    benign_low = float(np.mean([d.level == screening.LOW
                                for d, b in zip(decisions, benign_mask, strict=True) if b]))
    alert = p_test[:, CLASSES.index("SCC")] >= threshold
    # Most lesions in this clinic need a doctor anyway, so the useful question
    # is where the false SCC alerts land: on other cancers/AK, or on harmless lesions.
    alert_needs_doctor = float(np.isin(y[test][alert], ["SCC", "BCC", "MEL", "ACK"]).mean())
    benign_alerted = float(alert[np.isin(y[test], ["NEV", "SEK"])].mean())
    scc_high = float(np.mean([d.level == screening.HIGH
                              for d, t in zip(decisions, y[test], strict=True) if t == "SCC"]))

    stand_in_m = None
    if stand_in is not None:
        si_pred = stand_in_predictions((stand_in[0][test], stand_in[1]))
        stand_in_m = M.classification_metrics(y[test], si_pred, CLASSES)
        RESULTS.mkdir(parents=True, exist_ok=True)
        plot_confusion(M.confusion(y[test], si_pred, CLASSES),
                       "POC stand-in (HAM10000 model), held-out patients",
                       RESULTS / "confusion_stand_in.png")

    # -- subgroup report (FR-11): only where n is large enough to say anything ------
    sub = []
    test_df = df.iloc[test].assign(pred=pred)
    for col, name in (("gender", "Sex"), ("fitspatrick", "Fitzpatrick")):
        for value, g in test_df.groupby(test_df[col].fillna("not recorded")):
            scc_g = g[g.label == "SCC"]
            sub.append({"group": f"{name} = {value}", "images": len(g),
                        "scc_images": len(scc_g),
                        "scc_recall": float((scc_g.pred == "SCC").mean())
                        if len(scc_g) else None})

    # -- save -------------------------------------------------------------------------
    RESULTS.mkdir(parents=True, exist_ok=True)
    plot_confusion(M.confusion(y[test], pred, CLASSES),
                   f"DermaScanAI {fid}, held-out patients", RESULTS / "confusion_test.png")
    plot_ablation(summaries, RESULTS / "ablation_cv.png")
    pd.DataFrame(table).to_csv(RESULTS / "experiments_cv.csv", index=False)
    outcomes.to_csv(RESULTS / "referral_outcomes_test.csv")
    pd.DataFrame(sub).to_csv(RESULTS / "subgroups_test.csv", index=False)

    data_sha = hashlib.sha256((ROOT / "data" / "raw" / "metadata.csv").read_bytes()).hexdigest()
    info = {
        "trained": str(date.today()), "package_version": __version__,
        "dataset": "PAD-UFES-20 (Pacheco et al., 2020), CC BY 4.0",
        "metadata_sha256": data_sha, "split_seed": SEED,
        "n_dev_images": int(len(dev)), "n_test_images": int(len(test)),
        "n_test_scc": n_scc, "experiment": fid, "experiment_label": final.label,
        "C": chosen_C[fid], "class_weight": final.weighting,
        "views": final.views, "unknown_answers": final.unknown,
        "scc_recall_target": SCC_RECALL_TARGET,
        "cv": {k: v[0] for k, v in summaries[fid].items()},
        "oof_alert": oof_alert,
        "test": {**test_m, **test_alert, "scc_alert_recall_ci95": list(ci),
                 "false_reassurance_cancer": false_reassurance,
                 "benign_rated_low": benign_low, "scc_rated_high": scc_high,
                 "alert_needs_doctor": alert_needs_doctor, "benign_alerted": benign_alerted},
        "stand_in_test": stand_in_m,
        # CI fails if a retrained model drops below these (tests/test_model_artifact.py)
        "acceptance": {"scc_alert_recall_min": 0.80, "false_reassurance_cancer_max": 0.10},
    }
    image_src = final.image or ""
    filled = final.meta and final.unknown == "fill"
    meta_names = (metadata.FILLED_FEATURE_NAMES if filled else metadata.FEATURE_NAMES)
    head = HeadModel(
        classes=list(CLASSES),
        image_dim=feats[image_src].shape[1] if image_src else 0,
        meta_names=list(meta_names) if final.meta else [],
        mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_[[list(clf.classes_).index(c)
                                                                for c in CLASSES]],
        intercept=clf.intercept_[[list(clf.classes_).index(c) for c in CLASSES]],
        scc_threshold=threshold,
        encoder_id=(IMAGENET_ENCODER_ID if image_src.startswith("imagenet") else ENCODER_ID)
        if image_src else "",
        image_variant="enhanced" if image_src.endswith("enhanced") else "original",
        unknown_fill=pipe.rates if filled else {},
        tta_views=["original", *view_names] if final.views == "average" else [],
        version=f"{__version__}-{fid}", info=info)
    head.save(ROOT / "models" / "scc_head.json")
    with open(RESULTS / "test_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)

    write_model_card(summaries, table, fid, final, info, outcomes, sub, threshold, head)
    print(json.dumps(info["test"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def write_model_card(summaries, table, fid, final, info, outcomes, sub, threshold, head):
    t, si = info["test"], info["stand_in_test"]
    n_meta = len(head.meta_names)
    meta_text = (f"{n_meta} patient-detail features (an unanswered question is replaced "
                 "by the average answer in the training photos)" if head.unknown_fill
                 else f"{n_meta} patient-detail features")
    views_text = (f" The prediction is averaged over {len(head.tta_views)} views of the photo "
                  f"({', '.join(head.tta_views)}), the same views the head was trained on."
                  if head.tta_views else "")
    oof_prec = {r["id"]: r["oof_alert_precision_at_target"] for r in table}
    lines = [
        "# Model card: DermaScanAI SCC classifier head",
        "",
        f"*Generated by `python -m training.train` on {info['trained']}. Do not edit by hand;"
        " rerun the script.*",
        "",
        "## What it is",
        "",
        "- **Task:** 6-class skin lesion classification (ACK, BCC, MEL, NEV, SCC, SEK) with a "
        "separate **SCC alert**, for screening support only.",
        f"- **Selected configuration:** {fid}, {final.label}.",
        "- **Architecture:** frozen ViT-B/16 image encoder (public, HAM10000-fine-tuned: "
        f"`{ENCODER_ID}`) producing a 768-d embedding, concatenated with "
        f"{meta_text}, standardised, then a multinomial logistic-regression head trained "
        f"by us.{views_text}",
        f"- **Training data:** {info['dataset']}; {info['n_dev_images']} development images. "
        "Class-balanced loss (`class_weight='balanced'`), regularisation "
        f"C = {info['C']} chosen by cross-validation.",
        f"- **SCC alert threshold:** P(SCC) >= {threshold:.3f}, tuned on out-of-fold "
        f"predictions for >= {int(SCC_RECALL_TARGET * 100)}% SCC recall.",
        "",
        "## Evaluation protocol",
        "",
        "1. About 20% of **patients** held out as a test set, used once, for this model only.",
        "2. Experiments compared with 5-fold **patient-grouped** cross-validation on the rest.",
        "3. Final configuration chosen by cross-validation score, never by test score, among "
        "experiments whose inputs pass the leakage audit. Experiments marked † use the "
        "symptom 'unknown' flags, which are recorded far more often for cancers (39% of SCC "
        "vs under 1% of AK for growth); they are reported for comparison but not eligible.",
        "4. No patient appears in both training and test (enforced by "
        "`training/splits.py`, tested in `tests/test_splits.py`).",
        "",
        "## Experiments (5-fold patient-grouped CV, development set)",
        "",
        "| ID | Experiment | SCC recall | SCC called AK | Balanced acc. | Macro F1 "
        "| SCC alert precision at 90% recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for exp in EXPERIMENTS:
        s = summaries[exp.id]
        mark = " **(selected)**" if exp.id == fid else ("" if eligible(exp) or not exp.weighting
                                                         else " †")
        lines.append(
            f"| {exp.id} | {exp.label}{mark} | {s['scc_recall'][0]:.2f} ± "
            f"{s['scc_recall'][1]:.2f} | {s['scc_called_ack'][0]:.2f} | "
            f"{s['balanced_accuracy'][0]:.2f} ± {s['balanced_accuracy'][1]:.2f} | "
            f"{s['macro_f1'][0]:.2f} | {oof_prec[exp.id]:.2f} |")
    lines += [
        "",
        "SCC recall here is for the most likely class. The alert precision column uses each "
        "model's out-of-fold predictions with its own threshold set for 90% SCC recall.",
        "",
        "![CV ablation](results/ablation_cv.png)",
        "",
        f"## Held-out test patients ({info['n_test_images']} images, {info['n_test_scc']} SCC)",
        "",
        "| Metric | Stand-in (POC) | DermaScanAI |",
        "|---|---|---|",
        f"| SCC recall (most-likely class) | {pct(si and si['scc_recall'])} | "
        f"{pct(t['scc_recall'])} |",
        f"| SCC called actinic keratosis | {pct(si and si['scc_called_ack'])} | "
        f"{pct(t['scc_called_ack'])} |",
        f"| **SCC alert recall** (threshold) | n/a | **{pct(t['scc_alert_recall'])}** "
        f"(95% CI {pct(t['scc_alert_recall_ci95'][0])}-{pct(t['scc_alert_recall_ci95'][1])}) |",
        f"| SCC alert precision | n/a | {pct(t['scc_alert_precision'])} |",
        f"| SCC alerts on a lesion that needs a doctor anyway (cancer or AK) | n/a | "
        f"{pct(t['alert_needs_doctor'])} |",
        f"| Harmless lesions (NEV, SEK) given an SCC alert | n/a | {pct(t['benign_alerted'])} |",
        f"| Balanced accuracy (6 classes) | {pct(si and si['balanced_accuracy'])} | "
        f"{pct(t['balanced_accuracy'])} |",
        f"| Any cancer predicted as a cancer | {pct(si and si['cancer_recall'])} | "
        f"{pct(t['cancer_recall'])} |",
        "",
        "![Confusion matrix](results/confusion_test.png)",
        "",
        "## What the user would be told (full referral rules, test patients)",
        "",
        "| True diagnosis | High risk | Needs review | Low risk |",
        "|---|---|---|---|",
    ]
    for cls, row in outcomes.iterrows():
        n = int(row.sum())
        lines.append(f"| {cls} (n={n}) | " + " | ".join(
            f"{int(row[lv])} ({row[lv] / max(n, 1):.0%})" for lv in screening.LEVELS[::-1]) + " |")
    lines += [
        "",
        f"- **Cancers told \"Low risk\" (false reassurance): {pct(t['false_reassurance_cancer'])}**",
        f"- SCCs rated High risk: {pct(t['scc_rated_high'])}",
        f"- Benign moles/keratoses rated Low risk: {pct(t['benign_rated_low'])} "
        "(the cost of recall-first rules: many benign lesions are referred)",
        "",
        "## Subgroups on the test set (SCC recall, most-likely class)",
        "",
        "Sex and Fitzpatrick type are recorded only for biopsied lesions, so 'not recorded' "
        "is mostly benign lesions. Numbers are small; read as a check, not a result.",
        "",
        "| Group | Images | SCC images | SCC recall |",
        "|---|---|---|---|",
    ]
    for r in sub:
        lines.append(f"| {r['group']} | {r['images']} | {r['scc_images']} | "
                     f"{pct(r['scc_recall'])} |")
    lines += [
        "",
        "## Limitations",
        "",
        "- One clinic in Brazil; mostly Fitzpatrick I-III. Performance on darker skin is "
        "unknown and likely lower.",
        "- Only 24.4% of actinic keratosis labels are biopsy-proven; some 'AK' training "
        "images may be early SCC.",
        "- The encoder is frozen. Fine-tuning it on PAD-UFES-20 is the next iteration.",
        "- To reach 90% SCC recall the alert fires on about half of all lesions in this "
        "clinic. Almost all of those need a doctor anyway (other cancers or AK), but SCC "
        "precision on its own is low.",
        "- Feeding the enhanced photo to the frozen encoder made SCC recall worse (E3): the "
        "encoder was pretrained on unenhanced images. The app shows the enhanced photo but "
        "classifies the original. Fine-tuning on enhanced photos is planned.",
        "- Not validated on any external dataset yet; numbers will drop on new clinics "
        "and cameras.",
        "- Screening support only. Not a diagnosis and not a medical device.",
        "",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "model-card.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
