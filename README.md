<div align="center">

# DermaScanAI – SCC-Focused Skin Lesion Screening

**A phone-photo screening aid that flags possible squamous cell carcinoma and tells the user how urgently to see a dermatologist. Final Year Project F26-056, FAST-NUCES Islamabad.**

[![Live demo](https://img.shields.io/badge/Live%20demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://dermascanai-flkd.onrender.com)
[![GitHub Pages](https://img.shields.io/badge/Website-GitHub%20Pages-222222?style=for-the-badge&logo=githubpages&logoColor=white)](https://rohaan2802.github.io/DermaScanAI/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](final_model/pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](final_model/src/dermascan/web.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?style=for-the-badge&logo=onnx&logoColor=white)](final_model/src/dermascan/onnx_encoder.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](web_app/colab/DermaScanAI_Colab_Training_FINAL.ipynb)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-logistic%20head-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](final_model/training)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-ViT--B%2F16-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](final_model/src/dermascan)
[![PWA](https://img.shields.io/badge/Frontend-Vanilla%20JS%20PWA-5A0FC8?style=for-the-badge&logo=pwa&logoColor=white)](web_app/frontend)
[![Docker](https://img.shields.io/badge/Docker-Dockerfile-2496ED?style=for-the-badge&logo=docker&logoColor=white)](final_model/Dockerfile)
[![Tests](https://img.shields.io/badge/Tests-434%20passed-2E7D32?style=for-the-badge&logo=pytest&logoColor=white)](#16-testing)
[![Dataset](https://img.shields.io/badge/Dataset-PAD--UFES--20-0f766e?style=for-the-badge&logo=databricks&logoColor=white)](https://doi.org/10.17632/zr7vgbcyr2.1)
[![Model release](https://img.shields.io/badge/Model-models--v1-c2410c?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1)

</div>

---

## Live Links

| What | Link |
|------|------|
| Live demo (Render) | [https://dermascanai-flkd.onrender.com](https://dermascanai-flkd.onrender.com) |
| GitHub Pages | [https://rohaan2802.github.io/DermaScanAI/](https://rohaan2802.github.io/DermaScanAI/) |
| Repository | [https://github.com/rohaan2802/DermaScanAI](https://github.com/rohaan2802/DermaScanAI) |
| PAD-UFES-20 dataset (Mendeley Data) | [https://doi.org/10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1) |
| Live Final weights (Release models-v1: encoder.onnx + scc_head) | [https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1](https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1) |

## Why this looks like a full FYP

DermaScanAI is the product of **6+ months** of FYP-1 work: proposal and defense prototype, Mid ConvNeXt web pilot, Final ViT-B/16 + ONNX Render deploy, 24 evidence figures, and **434** automated tests. Mid stays in `web_app/` for record; the live demo is Final. **Three further iterations** (literature, features, polish) are planned after this pilot step.

## Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [What Is Inside](#4-what-is-inside)
5. [System Architecture](#5-system-architecture)
6. [API Reference](#6-api-reference)
7. [Model Pipeline](#7-model-pipeline)
8. [Photo Quality Gate](#8-photo-quality-gate)
9. [Referral Rules and Thresholds](#9-referral-rules-and-thresholds)
10. [Dataset](#10-dataset)
11. [Results](#11-results)
12. [Folder Structure](#12-folder-structure)
13. [Technologies](#13-technologies)
14. [Setup and Run](#14-setup-and-run)
15. [Demo Workflow](#15-demo-workflow)
16. [Testing](#16-testing)
17. [Project Timeline](#17-project-timeline)
18. [Team and Roles](#18-team-and-roles)
19. [Limitations](#19-limitations)
20. [Verification Log](#20-verification-log)
21. [Figures](#21-figures)
22. [References](#22-references)
23. [About the Author](#23-about-the-author)

---

## 1. Overview

DermaScanAI takes one photo of a skin lesion, checks that the photo is usable, and returns a referral level (HIGH, UNCERTAIN, LOW or RETAKE) with the probabilities of six lesion classes and a Grad-CAM heat map. It is built around one cancer in particular, cutaneous squamous cell carcinoma (SCC). The rules are tuned so that an SCC is very unlikely to be told "low risk", even when the classifier picks the wrong class.

The repository holds two working implementations from FYP-1:

| Folder | What it is | Model | Used for |
|--------|------------|-------|----------|
| [`web_app/`](web_app) | FastAPI backend + vanilla JS progressive web app | ConvNeXt-Tiny fine-tuned on Colab, exported to ONNX | Mid evaluation and earlier ConvNeXt pilot (kept in repo) |
| [`final_model/`](final_model) | Python package `dermascan` v0.3.0 (CLI, local web, desktop, Render Docker) | Frozen ViT-B/16 encoder (ONNX) + logistic head + patient details; quality gates | FYP-1 final evaluation and the live Render demo |

Team: **Saifullah Imran** (22I-1310), **Umer Mahmood** (21I-0683) and **Mohammad Rohaan** (22I-2327). Supervisor: **Dr. Labiba Fahad**.

> DermaScanAI is screening support for research use. It does not diagnose and it is not a medical device. Only a doctor, usually with a biopsy, can confirm skin cancer.

## 2. Problem Statement

SCC is the second most common skin cancer. It is curable when it is removed early, but patients often come late because the lesion looks like a harmless scaly patch, and its precursor, actinic keratosis (ACK), looks very similar. Most public skin-lesion models are trained on dermoscope images (HAM10000, ISIC) and have no separate SCC class. A tool that people can use with a normal phone camera needs three things: it has to reject bad photos, it must not reassure someone who has an SCC, and it has to be honest about what it does not know.

PAD-UFES-20 is one of the few public datasets of **smartphone** photos with biopsy-proven SCC, so the project is built on it. The expensive mistake in screening is a missed cancer, not an extra referral, and the referral rule is designed around that: on the saved out-of-fold predictions it sends 188 of 192 SCC photos to HIGH (Section 11).

## 3. Key Features

**Live demo** runs [`final_model/`](final_model) (ViT-B/16 ONNX + logistic head, quality gates, Render-free Docker). The Mid **progressive web app** below ([`web_app/frontend`](web_app/frontend)) remains as the FYP-1 mid / pilot UI:

| Feature | How it works | Code |
|---------|--------------|------|
| Live camera, front and back | `getUserMedia` preview with a round framing guide, capture / retake / use, and a front-back switch on phones | [`camera.js`](web_app/frontend/camera.js) |
| In-browser photo check | Live light and focus meters with the same measures and thresholds as the server gate | [`camera.js`](web_app/frontend/camera.js) |
| Upload and phone camera app | Drag and drop, file picker, or the phone's own camera app where the live camera is not available | [`app.js`](web_app/frontend/app.js) |
| Crop and zoom | Square crop with zoom; the crop is checked for quality again before screening | [`crop.js`](web_app/frontend/crop.js) |
| Result card | Level, reasons, next steps, six class probabilities, risk flags from the patient details | [`app.js`](web_app/frontend/app.js) |
| Heat map viewer | Grad-CAM with a strength slider, and a side-by-side view of the photo and the model input | [`app.js`](web_app/frontend/app.js) |
| PDF report | Written in the browser with the images, probabilities, quality values and disclaimer; print, share and copy too | [`pdf.js`](web_app/frontend/pdf.js) |
| History | De-identified reports on the server (view, delete), and scans kept on the device (IndexedDB) to compare two scans of one lesion | [`store.js`](web_app/frontend/store.js) |
| Urdu | Full Urdu translation with right-to-left layout | [`i18n.js`](web_app/frontend/i18n.js) |
| Offline and install | Service worker caches the app shell; installable as an app | [`sw.js`](web_app/frontend/sw.js), [`manifest.webmanifest`](web_app/frontend/manifest.webmanifest) |
| Accessibility | Dark theme, larger-text toggle, labelled controls, keyboard use | [`style.css`](web_app/frontend/style.css) |

**Backend and tools:**

- **Quality gate** with PASS/WARN/FAIL tiers calibrated on PAD-UFES-20; a failed photo is never classified.
- **Shades-of-gray** colour constancy, chosen by a 14-technique study.
- **ONNX Runtime inference** with no torch at run time, and an **analytic Grad-CAM** computed in NumPy through the head.
- **Recall-first referral rule** with SCC, combined-cancer and ACK triggers.
- **`/api/model-info`** reports the model, classes and every threshold, so a result can be reproduced.
- **Settings through environment variables** and a request log with timings (`X-Process-Time-ms` header).
- **Batch screening CLI** that screens a folder and writes CSV summaries.
- **Demo mode**: without weights the app still runs and says so instead of inventing a result.

## 4. What Is Inside

| Area | Location | Contents |
|------|----------|----------|
| Web app | [`web_app/`](web_app) | `backend/app` (FastAPI), `frontend` (PWA), `Dockerfile`, `run_app.bat`, `scripts/` |
| Web app tests | [`web_app/backend/tests`](web_app/backend/tests) | 13 test files: API, model info and settings, batch screening, quality gate, referral, ONNX head, frontend, demo script, upload validation |
| Research scripts | [`web_app/ml`](web_app/ml) | `01_dataset.py` to `10_confusion_from_oof.py`, saved results in `ml/results` |
| GPU training notebook | [`web_app/colab`](web_app/colab) | ConvNeXt-Tiny fine-tune on a Colab T4 (5 folds, 12 epochs) |
| Demo photos and results | [`web_app/demo_images`](web_app/demo_images), [`web_app/demo_results`](web_app/demo_results) | 21 photos with an index PDF, and the CSV/JSON from the demo run |
| Final model package | [`final_model/`](final_model) | `src/dermascan`, `training/`, `tests/` (352 tests), `models/scc_head.json`, model card and results |
| Dataset metadata | [`data/`](data) | `metadata.csv` and `meta_folds.csv` (PAD-UFES-20 with patient-grouped folds) |
| Design diagrams | [`web_app/docs/diagrams`](web_app/docs/diagrams) | 19 draw.io project files with PNG exports (use case, activity, architecture, sequence, system sequence, ERD, pipeline) |
| Reports and decks | [`reports/`](reports) | Proposal, defense, mid and final reports, presentations, scripts, poster |
| Mid report source | [`web_app/docs/report`](web_app/docs/report) | Report PDF/DOCX and the LaTeX source on the FAST template |
| Archive | [`archive/`](archive) | Defense proof-of-concept notes and samples, earlier Colab runs |
| Figures and website | [`scripts/`](scripts), [`docs/`](docs) | Figure capture and plotting scripts, the manifest, the site builder, and the GitHub Pages site |

The trained web-app weights (`model.onnx`, 111 MB, and `head.npz`) are kept whole in the GitHub Release [models-v1](https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1), not in git.

`archive/defense_prototype` keeps the run notes and samples of the proposal-defense proof of concept, a desktop app with a stand-in HAM10000 classifier. `archive/mid_colab_runs` keeps the first executed Colab notebook from 14 Oct 2026, whose file name records that its best epoch was picked on the test fold, and the blank template. The final notebook in `web_app/colab` replaced both and uses the last epoch.

## 5. System Architecture

```text
 Offline (research and training)
 PAD-UFES-20 ─► patient-grouped 5-fold split ─► enhancement study (14) ─► backbone study (8)
            ─► Colab fine-tune ConvNeXt-Tiny ─► export model.onnx + head.npz ─► Release models-v1

 Run time (web_app, one Docker service on Render)
 browser PWA ──multipart──► FastAPI /api/screen
     quality.check ─► enhance.apply(shades_of_gray) ─► OnnxClassifier.predict ─► gradcam(SCC)
     ─► referral.decide ─► JSON result ─► reports.save (SQLite, no images, no names)
 browser ◄── result card, heat map, PDF, history (IndexedDB on the device)
```

| Component | File | Role |
|-----------|------|------|
| API and routing | [`main.py`](final_model/src/dermascan/web.py) | Endpoints, upload checks, demo mode, request log, static PWA files |
| Settings | [`config.py`](web_app/backend/app/config.py) | Environment variables, logging, app version |
| Quality gate | [`quality.py`](web_app/backend/app/quality.py) | Sharpness, exposure and resolution tiers with advice |
| Enhancement | [`enhance.py`](web_app/backend/app/enhance.py) | 14 techniques; shades-of-gray in production |
| Classifier | [`onnx_model.py`](final_model/src/dermascan/onnx_encoder.py) | ONNX feature map, NumPy LayerNorm + linear head, analytic Grad-CAM |
| Torch fallback | [`model.py`](web_app/backend/app/model.py) | Same model in PyTorch, used for export and tests |
| Referral | [`referral.py`](web_app/backend/app/referral.py) | Recall-first decision with reasons |
| Patient details | [`metadata.py`](web_app/backend/app/metadata.py) | Validation, risk flags, missing fields |
| Report store | [`reports.py`](web_app/backend/app/reports.py) | SQLite, de-identified results only |

The team's draw.io architecture diagram is Fig. 24; the other 18 diagrams (use case, activity, sequence, system sequence, ERD, pipeline) are in [`web_app/docs/diagrams`](web_app/docs/diagrams).

## 6. API Reference

All endpoints are under the same origin as the PWA. Uploads are multipart; the photo field is `image` (JPEG/PNG, up to `DERMA_MAX_UPLOAD_MB`, 10 MB by default).

| Endpoint | Method | Request | Response fields |
|----------|--------|---------|-----------------|
| `/api/health` | GET | – | `status`, `model`, `trained`, `model_loaded`, `mode`, `enhancement`, `version` |
| `/api/model-info` | GET | – | `app_version`; `model` (`arch`, `trained`, `backend`, `input_size`, `enhancement`, `classes`); `referral` (thresholds, cancer and precursor classes, levels); `quality_thresholds`; `limits` |
| `/api/quality` | POST | `image` | `overall` (PASS/WARN/FAIL); `checks` (`sharpness`, `resolution`, `exposure`, each `value` + `status`); `advice` |
| `/api/enhance` | POST | `image`, `technique` | `technique`, `image` (data URL) |
| `/api/screen` | POST | `image`, optional `patient` (JSON object), `save` (default true) | `quality`, `enhancement`, `probabilities` (6 classes), `top_class`, `referral` (`level`, `message`, `reasons`), `patient_flags`, `missing_fields`, `model`, `gradcam` and `enhanced_image` (data URLs), `report_id`, `disclaimer` |
| `/api/reports` | GET | – | list of saved reports (`id`, `created`, `level`, newest first) |
| `/api/reports/{id}` | GET / DELETE | – | the stored report, or `{"deleted": id}` |

Errors: 400 empty upload or unknown technique, 413 file too large, 415 not an image, 422 bad patient details, 404 unknown report. Without weights, `/api/screen` returns `MODEL_NOT_LOADED` instead of a result.

Example from the local run with the trained model:

```json
GET /api/model-info
{"app_version": "0.2.1",
 "model": {"arch": "convnext_tiny", "trained": true, "backend": "onnx", "input_size": 224,
           "enhancement": "shades_of_gray", "classes": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]},
 "referral": {"scc_threshold": 0.2, "cancer_threshold": 0.4, "confidence_gate": 0.5,
              "cancer_classes": ["BCC", "MEL", "SCC"], "precursor_class": "ACK",
              "levels": ["HIGH", "UNCERTAIN", "LOW", "RETAKE"]},
 "quality_thresholds": {"sharpness": {"fail": 4.0, "warn": 10.0}, "...": "..."},
 "limits": {"max_upload_mb": 10.0}}
```

## 7. Model Pipeline

**Web app model (live).**

1. PAD-UFES-20 photos are square-cropped to 256 px ([`ml/prep.py`](web_app/ml/prep.py)) and split into 5 patient-grouped folds (`StratifiedGroupKFold`), so no patient is in two folds.
2. Studies on frozen features chose the parts: 14 enhancement techniques (shades-of-gray best) and 8 ImageNet backbones (ConvNeXt-Tiny best).
3. ConvNeXt-Tiny (`fb_in22k_ft_in1k`) is fine-tuned on a Colab T4 for 12 epochs per fold with class weights ([notebook](web_app/colab/DermaScanAI_Colab_Training_FINAL.ipynb)). The last epoch is used, never one picked on the test fold.
4. The fold-0 model (trained on folds 1–4) is exported by [`09_export_live_model.py`](web_app/ml/09_export_live_model.py) as `model.onnx` (feature map) plus `head.npz` (LayerNorm and linear layer), so run time needs only ONNX Runtime and NumPy.
5. At run time: quality gate → shades-of-gray → ONNX features → head → softmax → Grad-CAM for SCC → referral rule.

**Final model v0.3.0 ([`final_model`](final_model)).** Six augmented views of each photo go through a frozen ViT-B/16 (Hugging Face `Anwarkh1/Skin_Cancer-Image_Classification`), the 768-d embeddings are averaged, leak-free patient features are added, and a class-balanced multinomial logistic regression (C = 0.003) makes the prediction. The SCC alert threshold (7.4%) is set so that at least 90% of validation SCCs trigger it. It was trained on 1,838 development photos and tested once on 460 photos from unseen patients.

## 8. Photo Quality Gate

Measured on the photo resized to 256 × 256 ([`quality.py`](web_app/backend/app/quality.py)); thresholds were calibrated on PAD-UFES-20 ([`03_quality_calibration.py`](web_app/ml/03_quality_calibration.py)).

| Check | Measure | FAIL | WARN | Advice when not PASS |
|-------|---------|------|------|----------------------|
| Sharpness | Variance of the Laplacian | < 4 | < 10 | Hold the phone steady and tap the lesion to focus |
| Exposure (dark) | Mean grey level | < 40 | < 80 | Retake in even daylight, avoid flash glare and shadows |
| Exposure (bright) | Mean grey level | > 235 | > 210 | Same as above |
| Resolution | Shortest side of the original | < 224 px | < 300 px | Move closer (about 15 cm) so the lesion fills the frame |

Any FAIL gives RETAKE and the classifier is not run. A WARN can never give LOW. The camera page estimates the same light and focus measures in the browser before capture (Fig. 2).

## 9. Referral Rules and Thresholds

[`referral.py`](web_app/backend/app/referral.py) applies these rules in order (code in Fig. 23):

| Order | Condition | Level |
|-------|-----------|-------|
| 1 | Photo check FAIL | **RETAKE** |
| 2 | P(SCC) ≥ 0.20, or P(SCC) + P(BCC) + P(MEL) ≥ 0.40, or the top class is ACK (SCC precursor) | **HIGH**, with every reason that applied |
| 3 | Top probability < 0.50, or photo check WARN | **UNCERTAIN** |
| 4 | Otherwise | **LOW**, with the most likely class |

The 20% SCC threshold is far below the usual 50% because SCC is rare (8.4% of photos) and is often predicted as BCC or ACK. On the out-of-fold predictions this sends 188 of 192 SCC photos to HIGH (Fig. 20). The cost is that many benign lesions are referred too, which is the intended trade-off for screening.

## 10. Dataset

**PAD-UFES-20** (Pacheco et al., 2020, *Data in Brief* 32:106221), CC BY 4.0, from the Federal University of Espírito Santo, Brazil: [doi.org/10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1). 2,298 smartphone photos of 1,641 lesions from 1,373 patients (1.67 photos per patient on average).

| Class | Name | Photos | Share | Biopsy-proven | Patient age (mean ± SD) |
|-------|------|--------|-------|---------------|-------------------------|
| BCC | Basal cell carcinoma | 845 | 36.8% | 100% | 63.1 ± 13.5 |
| ACK | Actinic keratosis | 730 | 31.8% | 24.4% | 61.7 ± 12.7 |
| NEV | Naevus | 244 | 10.6% | 24.6% | 35.6 ± 15.6 |
| SEK | Seborrhoeic keratosis | 235 | 10.2% | 6.4% | 65.9 ± 12.2 |
| **SCC** | **Squamous cell carcinoma** | **192** | **8.4%** | **100%** | **68.9 ± 12.2** |
| MEL | Melanoma | 52 | 2.3% | 100% | 59.8 ± 13.9 |

Patient details include age, region, Fitzpatrick type, diameter and symptoms (itch, grew, hurt, changed, bleed, elevation), with many fields missing. Missingness itself differs by class (Fig. 15), so it was treated as a shortcut, not a feature.

In this repository: [`data/metadata.csv`](data/metadata.csv) is the original metadata and [`data/meta_folds.csv`](data/meta_folds.csv) adds the image size, an SCC flag and the patient-grouped fold used by every experiment. The images are not committed. To rerun the research scripts, download the dataset into `data/raw/` and run `web_app/ml/prep.py`, then `01_dataset.py`. The demo photos come from PAD-UFES-20, plus derived quality-test copies and one non-skin photo (the scikit-image coffee cup).

## 11. Results

All numbers below come from saved result files in the repository; "recomputed" means re-derived from saved predictions on 10 Dec 2026.

**Web app model: fine-tuned ConvNeXt-Tiny, 5-fold out-of-fold (2,298 photos)** – [`metrics.json`](web_app/ml/results/colab_final1_fixed/metrics.json)

| Metric | Photo only (live app) | Photo + patient details (offline) |
|--------|----------------------|-----------------------------------|
| Balanced accuracy (6 classes) | 0.680 | 0.725 |
| Macro F1 | 0.678 | 0.691 |
| Macro AUC | 0.917 | 0.938 |
| SCC AUC | 0.797 | 0.821 |
| SCC recall (top class) | 0.349 | 0.500 |
| SCC precision | 0.275 | 0.252 |
| Cancer recall (BCC, MEL, SCC) | 0.849 | 0.891 |

**Per-class results, photo only** (recomputed from [`oof_image_probs.npy`](web_app/ml/results/colab_final1_fixed/oof_image_probs.npy))

| Class | Precision | Recall | F1 | AUC | Average precision | Photos |
|-------|-----------|--------|----|-----|-------------------|--------|
| ACK | 0.812 | 0.777 | 0.794 | 0.932 | 0.884 | 730 |
| BCC | 0.793 | 0.757 | 0.775 | 0.917 | 0.831 | 845 |
| MEL | 0.708 | 0.654 | 0.680 | 0.923 | 0.743 | 52 |
| NEV | 0.773 | 0.754 | 0.763 | 0.967 | 0.824 | 244 |
| **SCC** | **0.275** | **0.349** | **0.307** | **0.797** | **0.287** | **192** |
| SEK | 0.707 | 0.791 | 0.747 | 0.968 | 0.842 | 235 |

**Live referral rule on the same predictions** (recomputed): SCC photos are 188 HIGH, 1 UNCERTAIN and 3 LOW of 192; naevi are 204 LOW of 244 (Fig. 20).

**Patient-grouped against random split** – [`leakage.json`](web_app/ml/results/leakage.json) (frozen EfficientNet-B0 features)

| Split | Balanced accuracy | Macro AUC | SCC AUC | SCC recall |
|-------|-------------------|-----------|---------|------------|
| Patient-grouped folds (used everywhere) | 0.530 | 0.854 | 0.700 | 0.250 |
| Random image split | 0.549 | 0.860 | 0.701 | 0.255 |

With a random split, 55% of test patients also appear in training, which makes the scores look better than they are.

**Backbone study** – [`model_table.csv`](web_app/ml/results/model_table.csv) (frozen features + logistic regression, 5-fold patient-grouped CV)

| Backbone | Params (M) | CPU ms / photo | Balanced acc. | SCC AUC | With patient details |
|----------|-----------|----------------|---------------|---------|----------------------|
| **ConvNeXt-Tiny** | 27.8 | 19 | **0.610** | **0.759** | 0.707 |
| ViT-S/16 | 21.7 | 28 | 0.599 | 0.749 | 0.705 |
| Swin-T | 27.5 | 32 | 0.541 | 0.695 | 0.695 |
| EfficientNet-B0 | 4.0 | 11 | 0.530 | 0.700 | 0.674 |
| DenseNet-121 | 7.0 | 104 | 0.528 | 0.708 | 0.648 |
| MobileNetV3-L | 4.2 | 9 | 0.518 | 0.696 | 0.643 |
| EfficientNet-B3 | 10.7 | 32 | 0.488 | 0.668 | 0.614 |
| ResNet-50 | 23.5 | 29 | 0.477 | 0.686 | 0.622 |

**Enhancement study** – [`enhancement_table.csv`](web_app/ml/results/enhancement_table.csv): shades-of-gray gave the best SCC AUC of 14 techniques (0.700 against 0.669 with none, at 1.8 ms per photo), CLAHE variants were close (0.696–0.698), and hair removal (DullRazor) and non-local means lowered it (0.677 and 0.621).

**Final model v0.3.0** – [`experiments_cv.csv`](final_model/docs/results/experiments_cv.csv) and [`test_metrics.json`](final_model/docs/results/test_metrics.json)

| Experiment | Balanced acc. (CV) | SCC recall (CV) | Eligible |
|------------|--------------------|-----------------|----------|
| E2 Image only (class-balanced) | 0.605 | 0.443 | yes |
| E4 Image only, ImageNet encoder | 0.608 | 0.391 | yes |
| E6 Image + metadata (iteration 1) | 0.691 | 0.430 | no |
| E8 E6, 6 views averaged | 0.724 | 0.462 | no |
| E9 E6, unknown answers filled | 0.667 | 0.410 | yes |
| **E10 6 views averaged, unknown filled (shipped)** | **0.710** | **0.430** | **yes** |

Held-out test set (460 photos, 39 SCC, unseen patients): balanced accuracy 0.718, macro F1 0.710, SCC-alert recall 0.897 (95% CI 0.76–0.96), 37 of 39 SCC rated High risk, 0% of cancers rated Low risk, and 71.9% of benign lesions rated Low risk.

## 12. Folder Structure

```text
DermaScanAI/
├── README.md
├── run_app.bat                   Final local web (Windows). Mid: web_app\run_app.bat
├── render.yaml                    Render Blueprint (rootDir: web_app)
├── .github/workflows/             ci.yml (both packages + Docker), cd.yml, export-onnx.yml
├── web_app/                       web app (live demo)
│   ├── backend/
│   │   ├── app/                   main.py, config.py, quality.py, enhance.py, onnx_model.py,
│   │   │                          model.py, referral.py, metadata.py, reports.py, model_common.py
│   │   ├── tests/                 13 pytest files + samples/
│   │   ├── tools/                 export_onnx.py, ui_smoke.py (Playwright end-to-end check)
│   │   ├── weights/               model.onnx + head.npz (Release models-v1, gitignored)
│   │   └── requirements*.txt
│   ├── frontend/                  index.html, app.js, camera.js, crop.js, i18n.js, pdf.js,
│   │                              store.js, sw.js, manifest.webmanifest, icons/
│   ├── scripts/                   batch_screen.py, screen_demo_images.py, fetch_weights.py,
│   │                              setup_local.ps1, start_demo.ps1, run_local.ps1, run_local.sh
│   ├── ml/                        research scripts 01–10 and ml/results
│   ├── colab/                     DermaScanAI_Colab_Training_FINAL.ipynb
│   ├── demo_images/ demo_results/ 21 demo photos and the demo run output
│   ├── docs/                      diagrams/ (draw.io + PNG), report/ (PDF, DOCX, LaTeX), research/, demo/
│   ├── Dockerfile
│   └── run_app.bat
├── final_model/                   dermascan v0.3.0 (FYP-1 final model)
│   ├── src/dermascan/             cli, service, screening, quality, enhance, encoder, model, web, gui
│   ├── training/                  prepare_data, splits, extract_features, extract_views, train, metrics
│   ├── tests/                     352 tests
│   ├── models/scc_head.json       trained classifier head
│   ├── docs/                      model card, requirements, architecture, results/
│   ├── scripts/                   fetch_encoder.py, start_gui_demo.cmd, build_exe.ps1, ...
│   └── pyproject.toml
├── data/                          metadata.csv, meta_folds.csv
├── reports/                       fyp1_defense/, fyp1_mid/, fyp1_final/ (reports, decks, poster)
├── archive/                       defense_prototype/, mid_colab_runs/
├── scripts/                       capture_ui_figures.py, make_doc_figures.py, build_site.py,
│                                  figures_manifest.json, test_summary.json
└── docs/                          GitHub Pages site (index.html, assets/, 24 figures)
```

## 13. Technologies

| Layer | Tools |
|-------|-------|
| Backend | Python 3.12, FastAPI 0.115, Uvicorn, Pydantic 2, OpenCV (headless), NumPy |
| Inference | ONNX Runtime 1.31 (CPU), analytic Grad-CAM in NumPy |
| Training | PyTorch, timm (ConvNeXt-Tiny), scikit-learn, Google Colab T4 |
| Final model | Hugging Face Transformers (ViT-B/16), scikit-learn logistic regression, CustomTkinter GUI |
| Frontend | Vanilla JavaScript PWA: service worker, IndexedDB, camera API, canvas crop, PDF writer, English/Urdu |
| Storage | SQLite (de-identified reports) |
| Delivery | Docker (two-stage), Render web service, GitHub Releases for weights, GitHub Actions |
| Quality | pytest, ruff, Playwright UI smoke test |
| Design | draw.io (UML, ERD, sequence, pipeline), LaTeX (FAST template), matplotlib figures |

## 14. Setup and Run

You need Python 3.10–3.13 (3.12 is what CI and Docker use) and about 400 MB of disk for the packages and the model.

```bash
git clone https://github.com/rohaan2802/DermaScanAI.git
cd DermaScanAI
python web_app/scripts/fetch_weights.py      # model.onnx + head.npz from Release models-v1
```

Without the two weight files the app still starts in **demo mode**: the quality check and enhancement work, and screening returns `MODEL_NOT_LOADED` instead of a made-up result.

**Windows**

```bat
run_app.bat                 :: Final ONNX web (needs models\encoder.onnx)
web_app\run_app.bat          :: Mid ConvNeXt PWA (venv + weights on first run)
web_app\run_app.bat demo
web_app\run_app.bat test
```

**Linux / macOS**

```bat
run_app.bat                 :: Final live web (root)
web_app\run_app.bat         :: Mid PWA (record)
web_app\run_app.bat demo
web_app\run_app.bat test
```

**Docker** (the image Render builds; the model is downloaded during the build):

```bash
docker build -t dermascanai web_app
docker run -p 7860:7860 dermascanai          # http://localhost:7860
```

**Render.** `render.yaml` describes the service with `rootDir: web_app` and the health check `/api/health`.

**Configuration** ([`config.py`](web_app/backend/app/config.py)):

| Variable | Default | Meaning |
|----------|---------|---------|
| `DERMA_LOG_LEVEL` | `INFO` | Log level of the app and the request log |
| `DERMA_MAX_UPLOAD_MB` | `10` | Largest accepted photo |
| `DERMA_BACKEND` | `onnx` | `onnx` (no torch) or `torch` |
| `DERMA_WEIGHTS` | `backend/weights/model.pt` | Weights path; `model.onnx` and `head.npz` sit beside it |
| `DERMA_DB` | `backend/reports.db` | SQLite file for saved reports |

**Batch screening** ([`batch_screen.py`](web_app/scripts/batch_screen.py)) screens a whole folder without a server:

```bash
cd web_app/backend
python ../scripts/batch_screen.py ../demo_images --out batch_results      # add -r for sub-folders, --gradcam for heat maps
```

It writes `screening.csv` (quality values, all six probabilities, level and reasons per photo), `summary.csv` and `summary.json`. On the 21 demo photos it reported HIGH 9, UNCERTAIN 4, LOW 3 and RETAKE 5.

**Final model v0.3.0**

```bash
cd final_model
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml,web]"
python scripts/fetch_encoder.py              # ViT-B/16 encoder, about 330 MB, into model_cache/
dermascan screen samples/scc_1.jpg --age 70 --region Face
dermascan web                                # http://127.0.0.1:8000
```

On Windows, `final_model\scripts\start_gui_demo.cmd` opens the desktop app.

## 15. Demo Workflow

[`screen_demo_images.py`](web_app/scripts/screen_demo_images.py) runs every photo in `demo_images/` through the same steps as `/api/screen` and writes [`demo_screening.csv`](web_app/demo_results/demo_screening.csv) and [`demo_screening.json`](web_app/demo_results/demo_screening.json). Add `--gradcam` to save the heat maps.

| Photo | Label | Quality | Top class | P(SCC) | Referral |
|-------|-------|---------|-----------|--------|----------|
| 01 | SCC | PASS | SCC | 0.927 | HIGH |
| 02 | SCC | PASS | SCC | 0.643 | HIGH |
| 03 | SCC | PASS | BCC | 0.008 | HIGH |
| 04 | SCC | PASS | ACK | 0.044 | HIGH |
| 05 | SCC | PASS | BCC | 0.363 | HIGH |
| 08 | NEV | PASS | NEV | 0.003 | LOW |
| 12 | SEK | PASS | ACK | 0.368 | HIGH (false positive) |
| 14 | BCC | PASS | NEV | 0.017 | UNCERTAIN (missed BCC) |
| 17–20 | quality copies of 02 | FAIL | – | – | RETAKE |
| 21 | coffee cup | PASS | NEV | 0.096 | UNCERTAIN |

21 photos: 9 HIGH, 3 LOW, 4 UNCERTAIN, 5 RETAKE, and all 5 SCC photos HIGH. The set was hand-picked to show correct cases, errors and quality failures, so its accuracy says nothing about the model in general. The photos come from fold 0, which the exported model did not train on.

## 16. Testing

| Suite | Command | Covers | Result (10 Dec 2026) |
|-------|---------|--------|----------------------|
| Web app unit + API | `cd web_app/backend && pytest -q` | API, model info, settings, batch CLI, quality, referral, enhancement, ONNX head, frontend files, demo script, upload validation | 82 passed, 1 skipped (ONNX export test needs timm + onnx) |
| Web app lint | `ruff check app tests tools ../scripts` | style and errors | clean |
| Browser end-to-end | `python tools/ui_smoke.py` (app running, Playwright) | upload, quality fail, crop, result, heat map, PDF, history, Urdu, dark theme, phone layout | 44 passed, 0 failed |
| Final model | `cd final_model && pytest -q` | encoder, views, head, metadata, screening service, CLI, web, splits | 352 passed |
| Final model lint | `ruff check .` | style and errors | clean |
| Figures and site | `scripts/` + Playwright site check | 24 figures, links, anchors, layout at 1440/820/390 px in both themes | all checks passed |

Per-file counts are in [`scripts/test_summary.json`](scripts/test_summary.json) and in Fig. 23. CI ([`ci.yml`](.github/workflows/ci.yml)) runs both suites and a Docker build on every push.

## 17. Project Timeline

| Stage | When | Delivered | Where |
|-------|------|-----------|-------|
| Proposal and defense | Aug–Sep 2026 | Proposal and research-gap study, desktop proof of concept with a stand-in classifier (demo video of 19 Aug 2026), defense deck | [`reports/fyp1_defense`](reports/fyp1_defense), [`archive/defense_prototype`](archive/defense_prototype) |
| Mid evaluation | Oct 2026 | Web app with quality gate and referral rule, enhancement and backbone studies, ConvNeXt-Tiny fine-tuned on Colab (first run 14 Oct 2026), live Render demo | [`reports/fyp1_mid`](reports/fyp1_mid), [`web_app`](web_app) |
| Final evaluation | Oct–Dec 2026 | Four supervisor meetings (20 Oct to 19 Nov), view augmentation and leak-free patient features, v0.3.0 trained on 5 Dec 2026 and tested once on held-out patients, final report and poster | [`reports/fyp1_final`](reports/fyp1_final), [`final_model`](final_model) |
| Repository and website | Dec 2026 | Organised repository, model-info endpoint, settings, batch screening, 24 evidence figures, this README and the GitHub Pages site | this repository |

## 18. Team and Roles

From Table 8.1 of the [FYP-1 final report](reports/fyp1_final/FYP1_Final_Report_F26-056_DermaScanAI.pdf). The research, the report and the demo rehearsal were shared.

| Member | Roll no. | Area | Must be able to explain |
|--------|----------|------|-----------------|
| Saifullah Imran | 22I-1310 | Data and literature | PAD-UFES-20 classes, biopsy rates and missing fields; the literature comparison; the enhancement findings |
| Umer Mahmood | 21I-0683 | System and model pipeline | The service and web API; the quality gate; Grad-CAM through the head; view augmentation; CI/CD and release |
| Mohammad Rohaan | 22I-2327 | Evaluation and testing | Balanced accuracy and SCC recall; the threshold and referral rules; the protocol check; the error analysis; the test suite |

Supervisor: Dr. Labiba Fahad. FAST School of Computing, NUCES Islamabad, session Fall 2026.

## 19. Limitations

- Not a diagnostic device. It has not been validated clinically, and it is trained on one Brazilian dataset with mostly Fitzpatrick II–III skin. The v0.3.0 subgroup table shows that SCC recall differs a lot between subgroups, and some groups have only one or two SCC photos.
- SCC is often predicted as BCC or ACK (SCC recall 0.349 as the top class). The referral rule covers this by referring all three, which also means many benign lesions are referred.
- Content gates use classical colour + Haar heuristics (not a trained lesion localizer), so unusual lighting, heavy phone filters, or partial occlusion can still cause false retakes or rare false passes.
- The live web app uses the photo only. Patient-detail fusion is used in v0.3.0 and was tested offline for ConvNeXt.
- On Render, saved reports live in the container's temporary storage and are lost when the service restarts.
- The two FYP-1 models are separate code bases; FYP-2 is planned to merge them.

## 20. Verification Log

Checked on the Windows PC in `D:\ALL SEMESTERS\DermaScanAI`, 10–11 Dec 2026 (PKT):

- `run_app.bat test`: ruff clean; pytest 79 passed, 1 skipped.
- `final_model`: pytest 351 passed, 1 failed. The failure is the timing test `test_screening_is_fast_enough` (one screening took about 4.7 s, limit 3 s) while other programs were using the CPU. Without Transformers installed, 349 passed and the encoder test is skipped.
- ruff: clean on `web_app/backend` (`app`, `tests`, `tools`, `../scripts`), on the top-level `scripts/` and on `final_model`.
- The app served with the trained ConvNeXt-Tiny model: `/api/health` returned `"trained": true, "version": "0.2.1"`, and `/api/model-info` returned the classes, thresholds and upload limit shown in Section 6. The Playwright UI smoke test against it passed 44 of 44 checks (run with `OUT` pointing to a temporary folder).
- `git fetch`: local `HEAD` and `origin/main` are the same commit (c9453c3). All changes of this pass are local and uncommitted.

Checked after the small-screen and website fixes of 11 Dec 2026:

- App frontend: a headless Chromium audit of 96 states (320, 360, 390 and 414 px; Urdu and English; including the dark theme and enlarged text) found no horizontal overflow. The same checks on the D: copy: `run_app.bat test` gave ruff clean and 79 passed, 1 skipped, and the UI smoke test passed 44 of 44.
- Website: 238 of 238 checks in light and dark themes, including the mobile menu at 360x640 (every option reachable by scrolling), table cells of at most two lines, the horizontally scrollable table containers, and the copy button in a header bar above each code box.

Checked after adding the Demo samples section to the app (11 Dec 2026):

- The app has a Demo samples section with 5 photos from the demo set (HIGH, UNCERTAIN twice, LOW, RETAKE). Each card shows the output saved in advance from `POST /api/screen` with the trained model: risk level, top class and probability, referral advice, quality gate and Grad-CAM. "Try this sample" sends the same photo through the live `/api/screen` without saving a report. The demo files are about 0.4 MB and are cached by the service worker (shell cache v4).
- Box checks: pytest 80 passed, 1 skipped at that time (one new test for the section); ruff clean; UI smoke test 44 of 44.

Checked after the Demo samples grew to 6 and the Back to Top button was added (11 Dec 2026):

- web_app pytest: 82 passed, 1 skipped, on the box and on the D: copy (`run_app.bat test`, ruff clean). The UI smoke test passed 44 of 44 on both. With 352 passed in final_model, the total is 434 automated tests passing.

Checked earlier the same day:

- `batch_screen.py` on the 21 demo photos gave HIGH 9, UNCERTAIN 4, LOW 3, RETAKE 5, the same as the demo table.
- `GET https://dermascanai-flkd.onrender.com/api/health` returned `"trained": true, "model": "convnext_tiny"`.
- The Docker start command (`uvicorn app.main:app --port $PORT`) was run under Python with `PORT` set, and `/api/health` returned trained. A Docker build itself was not run.
- The website was checked at 1440, 820 and 390 px in light and dark themes: navigation, menu button, theme toggle, Back to Top, gallery fit, search, filters, lightbox zoom and pan, keyboard and swipe, and every link, anchor and image (208 of 208 checks at that time).

## 21. Figures

The same 24 figures, in the same order and with the same captions, are in the website gallery. Click a preview to open the full 1440 × 900 image. The site page is built from this README and [`scripts/figures_manifest.json`](scripts/figures_manifest.json) by [`scripts/build_site.py`](scripts/build_site.py). [`capture_ui_figures.py`](scripts/capture_ui_figures.py) takes the app screenshots and [`make_doc_figures.py`](scripts/make_doc_figures.py) draws the charts and frames.

### 1. Start screen with the model loaded

<p align="left"><a href="docs/assets/figures/full/01_start_screen.png"><img src="docs/assets/figures/preview/01_start_screen.jpg" alt="Fig. 1: Start screen with the model loaded" width="900"></a></p>

Desktop layout at 1440 px after start-up. The status pill reads "Model ready: convnext_tiny", taken from /api/health. Step 1 offers Take photo (live camera) and Upload photo, and the screening-support notice stays above the three steps.  
*App UI · Verified run · Source: `web_app/frontend (local run, 10 Dec 2026)`*

### 2. Live camera with the photo check

<p align="left"><a href="docs/assets/figures/full/02_live_camera.png"><img src="docs/assets/figures/preview/02_live_camera.jpg" alt="Fig. 2: Live camera with the photo check" width="900"></a></p>

The live camera panel with the round framing guide and the Light and Focus meters, which use the same measures and thresholds as the server's quality gate. The capture ran headless, so Chromium's fake camera was fed demo photo 02. On a phone, the switch button changes between the front and back cameras.  
*App UI · Verified run · Source: `web_app/frontend/camera.js`*

### 3. Quality gate asks for a retake

<p align="left"><a href="docs/assets/figures/full/03_quality_gate_retake.png"><img src="docs/assets/figures/preview/03_quality_gate_retake.jpg" alt="Fig. 3: Quality gate asks for a retake" width="900"></a></p>

Demo photo 17 is a blurred copy of an SCC photo. Its sharpness is 2.79, below the fail limit of 4 (variance of the Laplacian at 256 px), so the photo check fails and the classifier never runs. Resolution (1,059 px) and exposure (122.6) pass.  
*Screening · Verified run · Source: `POST /api/quality, demo photo 17`*

### 4. Crop and zoom before screening

<p align="left"><a href="docs/assets/figures/full/04_crop_and_zoom.png"><img src="docs/assets/figures/preview/04_crop_and_zoom.jpg" alt="Fig. 4: Crop and zoom before screening" width="900"></a></p>

The crop tool at 2x zoom on demo photo 02. It shows the output size, and the cropped photo is checked for quality again before it can be screened.  
*App UI · Verified run · Source: `web_app/frontend/crop.js`*

### 5. HIGH referral for a biopsy-proven SCC

<p align="left"><a href="docs/assets/figures/full/05_high_referral_scc.png"><img src="docs/assets/figures/preview/05_high_referral_scc.jpg" alt="Fig. 5: HIGH referral for a biopsy-proven SCC" width="900"></a></p>

Demo photo 02 with age 64 and forearm as the site. SCC is 64.3% against the 20% referral threshold and the combined cancer probability is 76%, so the result is HIGH, with the reasons, the next steps and all six class probabilities. The live Render service returned the same 64.3%.  
*Screening · Verified run · Source: `POST /api/screen, demo photo 02 (PAT_882, biopsy-proven SCC)`*

### 6. Grad-CAM heat map and the model's input

<p align="left"><a href="docs/assets/figures/full/06_gradcam_and_model_input.png"><img src="docs/assets/figures/preview/06_gradcam_and_model_input.jpg" alt="Fig. 6: Grad-CAM heat map and the model&#x27;s input" width="900"></a></p>

Left: the SCC heat map for photo 02. The red area is the ulcerated centre that pushed the SCC score up. Right: the uploaded photo next to the shades-of-gray version the model actually sees. The heat map shows where the model looked; it is not a diagnosis.  
*Screening · Verified run · Source: `final_model/src/dermascan/onnx_encoder.py, enhance.py`*

### 7. LOW result for a naevus

<p align="left"><a href="docs/assets/figures/full/07_low_result_naevus.png"><img src="docs/assets/figures/preview/07_low_result_naevus.jpg" alt="Fig. 7: LOW result for a naevus" width="900"></a></p>

Demo photo 08 is a benign naevus. The top class is NEV at 98.4% and SCC is 0.3%, so the result is LOW, with advice to keep watching the lesion and see a doctor if it changes.  
*Screening · Verified run · Source: `POST /api/screen, demo photo 08 (PAT_1603, naevus)`*

### 8. PDF screening report

<p align="left"><a href="docs/assets/figures/full/08_pdf_report.png"><img src="docs/assets/figures/preview/08_pdf_report.jpg" alt="Fig. 8: PDF screening report" width="900"></a></p>

Page 1 of the PDF that the app writes in the browser for photo 02: level, reasons, class probabilities, quality values, risk flags, the photo, the enhanced photo, the heat map and the disclaimer. The photo never leaves the device; the server keeps only the de-identified result.  
*App UI · Verified run · Source: `web_app/frontend/pdf.js (report for demo photo 02)`*

### 9. Scan history on the server and on the device

<p align="left"><a href="docs/assets/figures/full/09_scan_history.png"><img src="docs/assets/figures/preview/09_scan_history.jpg" alt="Fig. 9: Scan history on the server and on the device" width="900"></a></p>

Top: de-identified reports saved on the server, with View and Delete. Bottom: scans kept in this browser (IndexedDB), grouped by lesion with a thumbnail, so two scans of the same lesion can be compared over time.  
*App UI · Verified run · Source: `GET /api/reports and web_app/frontend/store.js`*

### 10. Urdu interface and dark theme

<p align="left"><a href="docs/assets/figures/full/10_urdu_and_dark_theme.png"><img src="docs/assets/figures/preview/10_urdu_and_dark_theme.jpg" alt="Fig. 10: Urdu interface and dark theme" width="900"></a></p>

Left: the Urdu toggle switches labels and layout to right-to-left. Right: the dark theme after a LOW result. Both were captured from the same session.  
*App UI · Verified run · Source: `web_app/frontend/i18n.js, style.css`*

### 11. Phone layout: start, result and heat map

<p align="left"><a href="docs/assets/figures/full/11_phone_layout.png"><img src="docs/assets/figures/preview/11_phone_layout.jpg" alt="Fig. 11: Phone layout: start, result and heat map" width="900"></a></p>

The PWA at phone width, screening demo photo 01 (SCC 92.7%, HIGH). The steps stack in one column and the heat map keeps its controls.  
*App UI · Verified run · Source: `web_app/frontend (390 x 844 viewport)`*

### 12. SCC probability and referral, 21 demo photos

<p align="left"><a href="docs/assets/figures/full/12_demo_set_scc_probability.png"><img src="docs/assets/figures/preview/12_demo_set_scc_probability.jpg" alt="Fig. 12: SCC probability and referral, 21 demo photos" width="900"></a></p>

Output of scripts/screen_demo_images.py. All five SCC photos are referred HIGH, including 03 and 04, which the model labels BCC and ACK. Photos 16 to 20 fail the quality gate, and the coffee cup (21) passes it, a known limitation.  
*Screening · Verified run · Source: `web_app/demo_results/demo_screening.csv`*

### 13. Grad-CAM on the five SCC demo photos

<p align="left"><a href="docs/assets/figures/full/13_gradcam_scc_demo_photos.png"><img src="docs/assets/figures/preview/13_gradcam_scc_demo_photos.jpg" alt="Fig. 13: Grad-CAM on the five SCC demo photos" width="900"></a></p>

SCC heat maps from the demo run, with each photo's SCC probability. On 01 and 02 the heat sits on the lesion. On 03 and 04 the SCC score is low and the HIGH referral comes from the BCC and ACK rules.  
*Screening · Verified run · Source: `web_app/demo_results/gradcam (screen_demo_images.py --gradcam)`*

### 14. PAD-UFES-20: classes and patient age

<p align="left"><a href="docs/assets/figures/full/14_dataset_classes_and_age.png"><img src="docs/assets/figures/preview/14_dataset_classes_and_age.jpg" alt="Fig. 14: PAD-UFES-20: classes and patient age" width="900"></a></p>

Left: 2,298 smartphone photos from 1,373 patients. SCC is 8.4% of the photos (192), which is why the referral rule puts SCC recall first. Right: mean age with one standard deviation. SCC patients are the oldest (68.9 years) and naevus patients the youngest (35.6).  
*Dataset · Saved result · Source: `web_app/ml/results/dataset_stats.json`*

### 15. Missing patient details leak the label

<p align="left"><a href="docs/assets/figures/full/15_missing_details_shortcut.png"><img src="docs/assets/figures/preview/15_missing_details_shortcut.jpg" alt="Fig. 15: Missing patient details leak the label" width="900"></a></p>

The share of photos with missing details differs sharply by class: 0% for BCC, MEL and SCC, but 80% for SEK. A model given only the "is missing" flag already reaches 100% cancer recall, so missingness is a shortcut and not a symptom.  
*Dataset · Saved result · Source: `web_app/ml/results/metadata_shortcut.json`*

### 16. Backbones: accuracy against CPU time

<p align="left"><a href="docs/assets/figures/full/16_backbone_comparison.png"><img src="docs/assets/figures/preview/16_backbone_comparison.jpg" alt="Fig. 16: Backbones: accuracy against CPU time" width="900"></a></p>

Balanced accuracy of eight frozen ImageNet backbones with a logistic-regression head (5-fold patient-grouped CV) against CPU milliseconds per photo. ConvNeXt-Tiny scored highest (0.610) at 19 ms, so it became the live model.  
*Model results · Saved result · Source: `web_app/ml/results/model_table.csv`*

### 17. Image enhancement study (14 techniques)

<p align="left"><a href="docs/assets/figures/full/17_enhancement_study.png"><img src="docs/assets/figures/preview/17_enhancement_study.jpg" alt="Fig. 17: Image enhancement study (14 techniques)" width="900"></a></p>

SCC AUC for each enhancement on the same frozen EfficientNet-B0 features. Shades-of-gray scored highest (0.700 against 0.669 with no enhancement), and hair removal (DullRazor) lowered it, so the app uses shades-of-gray.  
*Model results · Saved result · Source: `web_app/ml/results/enhancement_table.csv`*

### 18. Confusion matrix, fine-tuned ConvNeXt-Tiny

<p align="left"><a href="docs/assets/figures/full/18_confusion_matrix_finetuned.png"><img src="docs/assets/figures/preview/18_confusion_matrix_finetuned.jpg" alt="Fig. 18: Confusion matrix, fine-tuned ConvNeXt-Tiny" width="900"></a></p>

Out-of-fold predictions for all 2,298 photos, recomputed by ml/10_confusion_from_oof.py and matching metrics.json. SCC is confused mostly with BCC (78) and ACK (41), and its recall as the top class is 0.349.  
*Model results · Saved result (recomputed) · Source: `web_app/ml/results/colab_final1_fixed/oof_image_probs.npy`*

### 19. ROC and precision-recall curves

<p align="left"><a href="docs/assets/figures/full/19_roc_and_pr_curves.png"><img src="docs/assets/figures/preview/19_roc_and_pr_curves.jpg" alt="Fig. 19: ROC and precision-recall curves" width="900"></a></p>

One-vs-rest curves from the saved out-of-fold probabilities of the fine-tuned ConvNeXt-Tiny (2,298 photos). Macro AUC is 0.917 and SCC AUC 0.797. SCC has the lowest average precision (0.287 against an 8.4% base rate), which is why the app refers on a low 20% SCC threshold.  
*Model results · Saved result (recomputed) · Source: `web_app/ml/results/colab_final1_fixed/oof_image_probs.npy`*

### 20. Live referral rule by true class

<p align="left"><a href="docs/assets/figures/full/20_referral_outcomes_live_rule.png"><img src="docs/assets/figures/preview/20_referral_outcomes_live_rule.jpg" alt="Fig. 20: Live referral rule by true class" width="900"></a></p>

The app's referral rule applied to the saved out-of-fold probabilities. 188 of 192 SCC photos are HIGH, 1 is UNCERTAIN and 3 are LOW, while 204 of 244 naevi are LOW.  
*Model results · Saved result (recomputed) · Source: `web_app/backend/app/referral.py on oof_image_probs.npy`*

### 21. FYP-1 final model: experiments E1 to E10

<p align="left"><a href="docs/assets/figures/full/21_final_model_experiments.png"><img src="docs/assets/figures/preview/21_final_model_experiments.jpg" alt="Fig. 21: FYP-1 final model: experiments E1 to E10" width="900"></a></p>

Cross-validated balanced accuracy of the frozen ViT-B/16 + logistic-regression experiments. Patient details (E6) and averaging six views (E8) gave the largest gains. E10 (0.710) is the best experiment marked eligible in the saved table and ships as v0.3.0. Faded bars are the ineligible ones.  
*Model results · Saved result · Source: `final_model/docs/results/experiments_cv.csv`*

### 22. Final model v0.3.0 on the held-out test set

<p align="left"><a href="docs/assets/figures/full/22_final_model_test_referrals.png"><img src="docs/assets/figures/preview/22_final_model_test_referrals.jpg" alt="Fig. 22: Final model v0.3.0 on the held-out test set" width="900"></a></p>

Referral outcomes on 460 test photos from patients the model never saw. 37 of 39 SCC are High risk and none is rated Low. Balanced accuracy is 0.718 and SCC-alert recall 0.897.  
*Model results · Saved result · Source: `final_model/docs/results/referral_outcomes_test.csv`*

### 23. Referral rule in code and the test results

<p align="left"><a href="docs/assets/figures/full/23_referral_code_and_tests.png"><img src="docs/assets/figures/preview/23_referral_code_and_tests.jpg" alt="Fig. 23: Referral rule in code and the test results" width="900"></a></p>

Left: decide() from web_app/backend/app/referral.py, the rule behind every result in the app. Right: pytest results per test file from the run on 11 Dec 2026: 82 passed and 1 skipped in web_app, 352 passed in final_model.  
*Code and tests · Verified run · Source: `web_app/backend/app/referral.py, scripts/test_summary.json`*

### 24. Architecture and deployment diagram

<p align="left"><a href="docs/assets/figures/full/24_architecture_deployment.png"><img src="docs/assets/figures/preview/24_architecture_deployment.jpg" alt="Fig. 24: Architecture and deployment diagram" width="900"></a></p>

The team's draw.io diagram as drawn at Mid-1 (stale footnote cropped). It shows the browser PWA, the FastAPI routes, the quality, enhancement and metadata modules, the ONNX classifier with Grad-CAM, the referral rules and the SQLite report store, plus the build path from Colab through the GitHub Release to Render.  
*Design · Project diagram · Source: `web_app/docs/diagrams/ARCH-01_architecture_deployment.drawio`*

## 22. References

1. Pacheco AGC, Lima GR, Salomão AS, et al. PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief* 32 (2020) 106221. [doi:10.1016/j.dib.2020.106221](https://doi.org/10.1016/j.dib.2020.106221)
2. Pacheco AGC, Krohling RA. The impact of patient clinical information on automated skin cancer detection. *Computers in Biology and Medicine* 116 (2020) 103545. [doi:10.1016/j.compbiomed.2019.103545](https://doi.org/10.1016/j.compbiomed.2019.103545)
3. Pacheco AGC, Krohling RA. An attention-based mechanism to combine images and metadata in deep learning models applied to skin cancer classification. *IEEE JBHI* 25(9) (2021) 3554–3563. [doi:10.1109/JBHI.2021.3062002](https://doi.org/10.1109/JBHI.2021.3062002)
4. Karia PS, Han J, Schmults CD. Cutaneous squamous cell carcinoma: estimated incidence of disease, nodal metastasis, and deaths from disease in the United States, 2012. *J Am Acad Dermatol* 68(6) (2013) 957–966.
5. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s. *CVPR* (2022).
6. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR* (2021).
7. Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV* (2017) 618–626.
8. Finlayson GD, Trezzi E. Shades of gray and colour constancy. *IS&T/SID Color Imaging Conference* (2004) 37–41.
9. Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset. *Scientific Data* 5 (2018) 180161. [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)
10. Freeman K, Dinnes J, Chuchu N, et al. Algorithm based smartphone apps to assess risk of skin cancer in adults: systematic review of diagnostic accuracy studies. *BMJ* 368 (2020) m127. [doi:10.1136/bmj.m127](https://doi.org/10.1136/bmj.m127)
11. Daneshjou R, Vodrahalli K, Novoa RA, et al. Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances* 8(32) (2022) eabq6147. [doi:10.1126/sciadv.abq6147](https://doi.org/10.1126/sciadv.abq6147)
12. Anwarkh1. Skin_Cancer-Image_Classification (ViT-B/16 fine-tuned on HAM10000). Hugging Face, [huggingface.co/Anwarkh1/Skin_Cancer-Image_Classification](https://huggingface.co/Anwarkh1/Skin_Cancer-Image_Classification)

The full list of 21 references is in the final report.

## 23. About the Author

**Mohammad Rohaan** – BS Computer Science, FAST-NUCES Islamabad (22I-2327)

On this project I worked on evaluation and testing: balanced accuracy and SCC recall, the threshold and referral rules, the protocol check, the error analysis and the test suite. I also prepared this repository and its website.

- GitHub: [@rohaan2802](https://github.com/rohaan2802)
- Email: [m.rohaanarshad@gmail.com](mailto:m.rohaanarshad@gmail.com)

Project F26-056 was built with Saifullah Imran and Umer Mahmood under the supervision of Dr. Labiba Fahad. Umer's repository for the v0.3.0 model is linked in [`reports/fyp1_final/notes/Umer_Repo_Link.txt`](reports/fyp1_final/notes/Umer_Repo_Link.txt).
