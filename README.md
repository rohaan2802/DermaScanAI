<div align="center">

# DermaScanAI – SCC-Focused Skin Lesion Screening

**A phone-photo screening aid that flags possible squamous cell carcinoma and tells the user how urgently to see a dermatologist. Final Year Project F26-056, FAST-NUCES Islamabad.**

[![Live demo](https://img.shields.io/badge/Live%20demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://dermascanai-flkd.onrender.com)
[![GitHub Pages](https://img.shields.io/badge/Website-GitHub%20Pages-222222?style=for-the-badge&logo=githubpages&logoColor=white)](https://rohaan2802.github.io/DermaScanAI/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](web_app/backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](web_app/backend/app/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?style=for-the-badge&logo=onnx&logoColor=white)](web_app/backend/app/onnx_model.py)
[![PWA](https://img.shields.io/badge/Frontend-Vanilla%20JS%20PWA-5A0FC8?style=for-the-badge&logo=pwa&logoColor=white)](web_app/frontend)
[![Dataset](https://img.shields.io/badge/Dataset-PAD--UFES--20-0f766e?style=for-the-badge&logo=databricks&logoColor=white)](https://data.mendeley.com/datasets/zr7vgbcyr2/1)
[![Docker](https://img.shields.io/badge/Docker-Dockerfile-2496ED?style=for-the-badge&logo=docker&logoColor=white)](web_app/Dockerfile)
[![Model release](https://img.shields.io/badge/Model-models--v1-c2410c?style=for-the-badge&logo=github&logoColor=white)](https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1)

</div>

---

## Live Links

| What | Link |
|------|------|
| Repository | [https://github.com/rohaan2802/DermaScanAI](https://github.com/rohaan2802/DermaScanAI) |
| GitHub Pages | [https://rohaan2802.github.io/DermaScanAI/](https://rohaan2802.github.io/DermaScanAI/) |
| Live demo (Render) | [https://dermascanai-flkd.onrender.com](https://dermascanai-flkd.onrender.com) |

The live demo runs on Render's free plan, so after about 15 idle minutes the first request takes 30 to 60 seconds to wake the service.

---

## Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [What the Project Does](#3-what-the-project-does)
4. [What Is Inside](#4-what-is-inside)
5. [Workflow and Architecture](#5-workflow-and-architecture)
6. [Folder Structure](#6-folder-structure)
7. [Technologies](#7-technologies)
8. [Dataset](#8-dataset)
9. [Inputs, Methods and Outputs](#9-inputs-methods-and-outputs)
10. [Setup](#10-setup)
11. [Build and Run](#11-build-and-run)
12. [Demo Workflow](#12-demo-workflow)
13. [Tests](#13-tests)
14. [Results](#14-results)
15. [Verified, Saved and Illustrative Material](#15-verified-saved-and-illustrative-material)
16. [Limitations](#16-limitations)
17. [Verification Log](#17-verification-log)
18. [Figures](#18-figures)
19. [About the Author](#19-about-the-author)

---

## 1. Overview

DermaScanAI takes one photo of a skin lesion, checks that the photo is usable, and returns a referral level (HIGH, UNCERTAIN, LOW or RETAKE) with class probabilities and a Grad-CAM heat map. It is built around one cancer in particular, cutaneous squamous cell carcinoma (SCC). The rules are tuned so that an SCC is very unlikely to be told "low risk", even when the classifier picks the wrong class.

The repository holds two working implementations from FYP-1:

| Folder | What it is | Model | Used for |
|--------|------------|-------|----------|
| [`web_app/`](web_app) | FastAPI backend + vanilla JS progressive web app | ConvNeXt-Tiny fine-tuned on Colab, exported to ONNX | Mid evaluation and the live Render demo |
| [`final_model/`](final_model) | Python package `dermascan` v0.3.0 (CLI, local web page, desktop app) | Frozen ViT-B/16 encoder + our logistic-regression head, with patient details | FYP-1 final evaluation |

Team: **Saifullah Imran** (22I-1310), **Umer Mahmood** (21I-0683) and **Mohammad Rohaan** (22I-2327). Supervisor: **Ms. Labiba Fahad**.

> DermaScanAI is screening support for research use. It does not diagnose and it is not a medical device. Only a doctor, usually with a biopsy, can confirm skin cancer.

## 2. Problem Statement

SCC is the second most common skin cancer. It is curable when it is removed early, but patients often come late because the lesion looks like a harmless scaly patch, and the precursor, actinic keratosis (ACK), looks very similar. Most public skin-lesion models are trained on dermoscope images (HAM10000, ISIC) and have no separate SCC class. A tool that people can use with a normal phone camera needs three things: it has to reject bad photos, it must not reassure someone who has an SCC, and it has to be honest about what it does not know.

PAD-UFES-20 is one of the few public datasets of **smartphone** photos with biopsy-proven SCC, so the project is built on it.

## 3. What the Project Does

- **Quality gate.** Sharpness (variance of the Laplacian), exposure and resolution are checked with PASS/WARN/FAIL tiers calibrated on PAD-UFES-20. A failed photo is never classified.
- **Enhancement.** Shades-of-gray colour constancy, chosen by a 14-technique study.
- **Classification.** Six classes: ACK, BCC, MEL, NEV, SCC and SEK. The web app uses ConvNeXt-Tiny on ONNX Runtime with no torch at run time. The v0.3.0 package uses a frozen ViT-B/16 with a logistic-regression head over image and patient features.
- **Explanation.** An analytic Grad-CAM for the SCC class, computed in numpy from the ONNX feature map.
- **Referral rule.** HIGH if SCC ≥ 20%, combined cancer probability ≥ 40%, or the top class is ACK (the SCC precursor). UNCERTAIN if the top probability is under 50% or the photo quality was only borderline. Otherwise LOW.
- **Reports.** De-identified history in SQLite, with no names and no images stored. The browser can also keep its own history (IndexedDB), compare two scans of the same lesion, export a PDF and switch to Urdu.

It matters because the expensive mistake in screening is a missed cancer, not an extra referral. The rule and the thresholds are designed around that: on the saved out-of-fold predictions, the live rule sends 188 of 192 SCC photos to HIGH (Section 14).

## 4. What Is Inside

| Area | Location | Contents |
|------|----------|----------|
| Web app (maintained) | [`web_app/`](web_app) | `backend/app` (FastAPI), `frontend` (PWA), `Dockerfile`, `START_DEMO.bat`, `scripts/` |
| Web app tests | [`web_app/backend/tests`](web_app/backend/tests) | 11 test files: API, quality gate, referral, ONNX head, frontend, demo script, upload validation |
| Research scripts | [`web_app/ml`](web_app/ml) | `01_dataset.py` to `10_confusion_from_oof.py`, saved results in `ml/results` |
| GPU training notebook | [`web_app/colab`](web_app/colab) | ConvNeXt-Tiny fine-tune on Colab T4 (5 folds, 12 epochs) |
| Demo photos and results | [`web_app/demo_images`](web_app/demo_images), [`web_app/demo_results`](web_app/demo_results) | 21 photos with an index PDF, and the CSV/JSON from the demo run |
| Final model package | [`final_model/`](final_model) | `src/dermascan`, `training/`, `tests/` (352 tests), `models/scc_head.json`, model card and results |
| Dataset metadata | [`data/`](data) | `metadata.csv` and `meta_folds.csv` (PAD-UFES-20, with patient-grouped folds) |
| Design diagrams | [`web_app/docs/diagrams`](web_app/docs/diagrams) | 19 draw.io sources with PNG exports (use case, architecture, sequence, ERD, pipeline) |
| Reports and decks | [`reports/`](reports) | Proposal, defense, mid and final reports, presentations, scripts, poster |
| Mid report source | [`web_app/docs/report`](web_app/docs/report) | Report PDF/DOCX and the LaTeX source on the FAST template |
| Archive | [`archive/`](archive) | Defense proof-of-concept notes and samples, earlier Colab runs |
| Website | [`docs/`](docs) | This project's GitHub Pages site and the 24 evidence figures |

The trained web-app weights (`model.onnx`, 111 MB, and `head.npz`) are kept whole in the GitHub Release [models-v1](https://github.com/rohaan2802/DermaScanAI/releases/tag/models-v1), not in git.

## 5. Workflow and Architecture

```text
 Offline (research / training)
 PAD-UFES-20 ─► patient-grouped 5-fold split ─► enhancement study (14) ─► backbone study (8)
            ─► Colab fine-tune ConvNeXt-Tiny ─► export model.onnx + head.npz ─► Release models-v1

 Run time (web_app, one Docker service)
 photo ─► /api/quality ─► shades-of-gray ─► ONNX ConvNeXt-Tiny ─► Grad-CAM (SCC)
       ─► referral rule ─► JSON report ─► SQLite history (no images, no names)
```

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/health` | GET | Model name, `trained` flag and enhancement in use |
| `/api/quality` | POST `image` | Quality checks only |
| `/api/enhance` | POST `image`, `technique` | Returns the enhanced photo |
| `/api/screen` | POST `image`, optional `patient` (JSON), `save` | Full pipeline: probabilities, Grad-CAM, referral, report id |
| `/api/reports` | GET, and GET/DELETE `/{id}` | Saved de-identified reports |

Fig. 23 and Fig. 24 show the team's own draw.io architecture and pipeline diagrams.

## 6. Folder Structure

```text
DermaScanAI/
├── README.md
├── run_app.bat                    Windows: start / demo / test the web app
├── run_app.sh                     Linux and macOS: same three commands
├── render.yaml                    Render Blueprint (rootDir: web_app)
├── .github/workflows/             ci.yml (both packages + Docker), cd.yml, export-onnx.yml
├── web_app/                       maintained web app (live demo)
│   ├── backend/
│   │   ├── app/                   main.py, quality.py, enhance.py, onnx_model.py, model.py,
│   │   │                          referral.py, metadata.py, reports.py, model_common.py
│   │   ├── tests/                 pytest suite + samples/scc_sample.png
│   │   ├── tools/                 export_onnx.py, ui_smoke.py (Playwright end-to-end check)
│   │   ├── weights/               model.onnx + head.npz (from Release models-v1, gitignored)
│   │   └── requirements*.txt
│   ├── frontend/                  index.html, app.js, camera.js, crop.js, i18n.js, pdf.js,
│   │                              store.js, sw.js, manifest.webmanifest, icons/
│   ├── demo_images/               21 demo photos + DEMO_IMAGES_INDEX.pdf
│   ├── demo_results/              demo_screening.csv / .json (output of the demo script)
│   ├── ml/                        research scripts 01–10 and ml/results (saved metrics, figures)
│   ├── colab/                     DermaScanAI_Colab_Training_FINAL.ipynb
│   ├── docs/                      diagrams/, report/ (PDF, DOCX, LaTeX), research/, demo/
│   ├── scripts/                   setup_local.ps1, start_demo.ps1, run_local.ps1, run_local.sh,
│   │                              fetch_weights.py, screen_demo_images.py
│   ├── Dockerfile
│   └── START_DEMO.bat
├── final_model/                   dermascan v0.3.0 (FYP-1 final model)
│   ├── src/dermascan/             cli, service, screening, quality, enhance, encoder, model, web, app/gui
│   ├── training/                  prepare_data, splits, extract_features, extract_views, train, metrics
│   ├── tests/                     352 tests (+ fixtures/sample_embeddings.npz)
│   ├── models/scc_head.json       trained classifier head
│   ├── samples/                   PAD-UFES-20 test photos + ATTRIBUTION.pdf
│   ├── docs/                      model card, requirements, architecture, results/
│   ├── scripts/                   fetch_encoder.py, start_gui_demo.cmd, build_exe.ps1, ...
│   └── pyproject.toml
├── data/                          metadata.csv, meta_folds.csv
├── reports/
│   ├── fyp1_defense/              proposal/, guidelines/, scripts/, visuals/, defense deck
│   ├── fyp1_mid/                  mid deck, Platform_Decision.pdf, guidelines/ (rubrics, sample LaTeX)
│   └── fyp1_final/                final report, presentation, metrics, scripts/, poster/, guidelines/
├── archive/
│   ├── defense_prototype/         HOW_TO_RUN.txt, README.pdf, samples_pad/ (proposal-defense POC)
│   └── mid_colab_runs/            first executed Colab run and the unexecuted template
├── scripts/                       figure capture and plotting, figures_manifest.json, build_site.py
└── docs/                          GitHub Pages site (index.html, assets/, figures)
```

**Archive notes.** `archive/defense_prototype` keeps the run notes and sample photos of the proposal-defense proof of concept. That was a desktop app with a stand-in HAM10000 classifier, and its `.exe` was never in git. `archive/mid_colab_runs` keeps the first executed Colab notebook from 14 Oct 2026, whose file name records that its best epoch was picked on the test fold, and the blank template. The final notebook in `web_app/colab` replaced both and uses the last epoch. An older copy of the web app that sat under the final-evaluation folder was removed. Every file in it was identical to, or older than, the same file in `web_app/`, and it is still in the git history.

## 7. Technologies

| Layer | Tools |
|-------|-------|
| Backend | Python 3.12, FastAPI 0.115, Uvicorn, Pydantic 2, OpenCV (headless), NumPy |
| Inference | ONNX Runtime 1.31 (CPU), analytic Grad-CAM in NumPy |
| Training | PyTorch, timm (ConvNeXt-Tiny `fb_in22k_ft_in1k`), scikit-learn, Google Colab T4 |
| Final model | Hugging Face Transformers (ViT-B/16), scikit-learn logistic regression, CustomTkinter GUI |
| Frontend | Vanilla JavaScript PWA: service worker, IndexedDB, camera API, canvas crop, PDF export, English/Urdu |
| Storage | SQLite (de-identified reports) |
| Delivery | Docker (two-stage), Render free web service, GitHub Releases for weights, GitHub Actions |
| Quality | pytest, ruff, Playwright UI smoke test |
| Design | draw.io (UML, ERD, sequence and pipeline diagrams), LaTeX (FAST template) |

## 8. Dataset

**PAD-UFES-20** (Pacheco et al., 2020, *Data in Brief* 32:106221), CC BY 4.0, from the Federal University of Espírito Santo, Brazil. [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1).

| Property | Value |
|----------|-------|
| Photos | 2,298 smartphone photos |
| Patients / lesions | 1,373 / 1,641 |
| Classes | ACK 730, BCC 845, MEL 52, NEV 244, SCC 192, SEK 235 |
| Biopsy-proven | BCC, MEL and SCC 100%; ACK 24.4%, NEV 24.6%, SEK 6.4% |
| Patient details | age, region, Fitzpatrick type, diameter, itch/grew/hurt/changed/bleed/elevation and more; about 35% missing for most fields |

What is in this repository: [`data/metadata.csv`](data/metadata.csv) is the original metadata. [`data/meta_folds.csv`](data/meta_folds.csv) adds the original image size, an SCC flag and the patient-grouped fold (`StratifiedGroupKFold`, 5 folds) used by every experiment. The images themselves are not committed. To rerun the research scripts, download the dataset into `data/raw/` and run `web_app/ml/prep.py` (square crop, 256 px) and then `01_dataset.py`. The demo photos in `web_app/demo_images` and `final_model/samples` come from PAD-UFES-20, plus derived quality-test copies and one non-skin photo (the scikit-image coffee cup).

## 9. Inputs, Methods and Outputs

**Inputs.** A JPEG/PNG photo up to 10 MB (multipart field `image`) and optional patient details as a JSON object. The web-app model uses the photo only; patient details are shown as risk flags.

**Methods (web app).**

1. Quality gate: Laplacian variance at 256 px (FAIL < 4, WARN < 10), mean brightness (FAIL < 40 or > 235), shortest side (FAIL < 224 px).
2. Shades-of-gray colour constancy.
3. ConvNeXt-Tiny fine-tuned for 12 epochs on folds 1–4, exported to ONNX with a NumPy LayerNorm + linear head (`head.npz`). Fold 0 is held out.
4. Grad-CAM for SCC from the last feature map.
5. The referral rule in [`referral.py`](web_app/backend/app/referral.py).

**Methods (v0.3.0).** Six augmented views per photo through the frozen ViT-B/16, averaged 768-d embeddings, leak-free patient features, and class-balanced multinomial logistic regression (C = 0.003). The SCC alert threshold (7.4%) is set so that at least 90% of validation SCCs trigger it.

**Outputs.** JSON with `quality`, `probabilities`, `top_class`, `referral` (level, message, reasons), `gradcam` and `enhanced_image` as data URLs, `patient_flags`, `missing_fields` and `report_id`. The browser turns this into the result card, the heat-map viewer and a PDF.

**Saved results.** These were produced during the semester and are kept as files:
- [`web_app/ml/results`](web_app/ml/results): dataset stats, backbone table, enhancement table, leakage check, metadata-shortcut study, quality calibration, referral grid and fine-tuned out-of-fold probabilities.
- [`final_model/docs/results`](final_model/docs/results): v0.3.0 CV experiments, held-out test metrics, subgroup and referral tables.

## 10. Setup

You need Python 3.10–3.13 (3.12 is what CI and Docker use) and about 400 MB of disk for the packages and the model.

```bash
git clone https://github.com/rohaan2802/DermaScanAI.git
cd DermaScanAI
python web_app/scripts/fetch_weights.py      # model.onnx + head.npz from Release models-v1
```

Without the two weight files the app still starts in **demo mode**: quality check and enhancement work, and screening returns `MODEL_NOT_LOADED` instead of a made-up result.

## 11. Build and Run

**Windows**

```bat
run_app.bat            :: first run creates web_app\backend\.venv, downloads the model if missing, opens the browser
run_app.bat demo       :: screens the 21 demo photos into web_app\demo_results
run_app.bat test       :: ruff + pytest
```

**Linux / macOS**

```bash
./run_app.sh           # http://127.0.0.1:8000  (PORT and HOST can be set)
./run_app.sh demo
./run_app.sh test
```

**Docker** (the same image Render builds; the model is downloaded during the build):

```bash
docker build -t dermascanai web_app
docker run -p 7860:7860 dermascanai          # http://localhost:7860
```

**Render.** `render.yaml` describes the service with `rootDir: web_app`. The health check path is `/api/health`.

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

## 12. Demo Workflow

[`web_app/scripts/screen_demo_images.py`](web_app/scripts/screen_demo_images.py) runs every photo in `demo_images/` through the same steps as `/api/screen` and writes [`demo_screening.csv`](web_app/demo_results/demo_screening.csv) and [`demo_screening.json`](web_app/demo_results/demo_screening.json). Add `--gradcam` to save the heat maps.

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

Summary of the run on 10 Dec 2026: 21 photos, 9 HIGH, 3 LOW, 4 UNCERTAIN, 5 RETAKE, and all 5 SCC photos HIGH. The demo set was hand-picked to show correct cases, errors and quality failures, so its accuracy says nothing about the model in general. The photos come from fold 0, which the exported model did not train on.

## 13. Tests

| Suite | Command | Result on 10 Dec 2026 |
|-------|---------|-----------------------|
| Web app unit + API | `cd web_app/backend && pytest -q` | 66 passed, 1 skipped (ONNX export test needs timm + onnx) |
| Web app lint | `ruff check app tests tools ../scripts` | no issues |
| Browser end-to-end | `python tools/ui_smoke.py` (app running, Playwright) | 44 passed, 0 failed |
| Final model | `cd final_model && pytest -q` | 352 passed with torch installed; 349 passed + 1 skipped without it |
| Final model lint | `ruff check .` | no issues |

The tests include a check for an empty upload (it returned HTTP 500 before this pass and now returns 400), patient details that are not a JSON object, the demo script, demo mode without weights, ONNX head consistency, and the quality-gate tiers.

## 14. Results

**Web app model (fine-tuned ConvNeXt-Tiny, 5-fold out-of-fold, photo only)**, from `ml/results/colab_final1_fixed/metrics.json`:

| Metric | Photo only (live) | Photo + patient details (offline) |
|--------|-------------------|-----------------------------------|
| Balanced accuracy (6 classes) | 0.680 | 0.725 |
| Macro AUC | 0.917 | 0.938 |
| SCC AUC | 0.797 | 0.821 |
| SCC recall (top class) | 0.349 | 0.500 |
| Cancer recall | 0.849 | 0.891 |

**Live referral rule on the same out-of-fold predictions** (recomputed with `referral.py`): SCC photos are 188 HIGH, 1 UNCERTAIN and 3 LOW out of 192. Naevi are 204 LOW out of 244.

**Final model v0.3.0 (E10), held-out test set** of 460 photos from unseen patients, from `final_model/docs/results/test_metrics.json`: balanced accuracy 0.718, SCC-alert recall 0.897 (95% CI 0.76–0.96), 0% of cancers rated Low risk, and 71.9% of benign lesions rated Low risk.

**Research findings that shaped the design:**
- ConvNeXt-Tiny was the best of 8 frozen backbones (balanced accuracy 0.610 at 19 ms per photo on CPU).
- Shades-of-gray gave the best SCC AUC of 14 enhancements (0.700 against 0.669 with none), while hair removal hurt.
- A random image split leaks patients: 55% of test patients also appear in training.
- Missing patient details alone predict the cancer classes, so missingness was treated as a shortcut.

## 15. Verified, Saved and Illustrative Material

| Type | What it covers | How to tell |
|------|----------------|-------------|
| **Verified run** | Figures 1–11, the demo table, the test counts and the live-demo check, all re-run on 10 Dec 2026 | Badge "VERIFIED RUN" on the figure |
| **Saved result** | Training and CV metrics in `ml/results` and `final_model/docs/results`, produced earlier on Colab and CPU (no GPU was available for this pass) | Badge "SAVED RESULT"; "recomputed" means re-derived today from saved predictions |
| **Project diagram** | draw.io diagrams drawn by the team during the semester | Badge "PROJECT DIAGRAM" |

Nothing in this README or on the website is a mock-up. The screenshots in `web_app/docs/demo/ui_screenshots` are older saved output of `ui_smoke.py`. The report PDFs describe the state at each evaluation and are kept unchanged.

## 16. Limitations

- Not a diagnostic device. It has not been validated clinically, and it is trained on one Brazilian dataset with mostly Fitzpatrick II–III skin. The v0.3.0 subgroup table shows SCC recall differs a lot between subgroups, and some groups have only one or two SCC photos.
- SCC is often classified as BCC or ACK (SCC recall 0.349 as top class). The referral rule covers this by referring all three, which also means many benign lesions are referred.
- There is no skin detector, so a non-skin photo that passes the quality gate (the coffee cup, demo photo 21) still gets a screening result. It is UNCERTAIN, but it should be refused.
- The live web app uses the photo only. Patient-detail fusion is used in v0.3.0 and was tested offline for ConvNeXt.
- Render's free plan sleeps when idle, and saved reports live in `/tmp` there, so they are lost when the service restarts.
- The two FYP-1 models are separate code bases; FYP-2 is planned to merge them.

## 17. Verification Log

Checked on 10 Dec 2026 (PKT) for this version of the repository:

- `GET https://dermascanai-flkd.onrender.com/api/health` returned `"trained": true, "model": "convnext_tiny"`, and demo photo 02 on the live site gave SCC 64% and HIGH, the same as locally.
- The Docker start command (`uvicorn app.main:app --port $PORT`) was run under Python with `PORT` set, and `/api/health` returned trained. Docker itself was not available on the test machine.
- `run_app.sh test|serve|demo` on Linux. On Windows, `run_app.bat test` passed (ruff clean; pytest 66 passed, 1 skipped), and the app served from `web_app\backend` with the same `.venv` answered `/api/health` with `"trained": true`.
- pytest, ruff and the Playwright UI smoke test as listed in Section 13.
- The website was checked at 1440, 820 and 390 px in light and dark themes: navigation, theme toggle, gallery search and filters, zoom, keyboard and swipe, Back to Top, and every relative link and image.

## 18. Figures

The same 24 figures, in the same order, are in the website gallery. Click a preview to open the full 1440 × 900 image. The site page is built from this README and `scripts/figures_manifest.json` by `scripts/build_site.py`, so the two always carry the same text. `scripts/capture_ui_figures.py` takes the app screenshots and `scripts/make_doc_figures.py` draws the charts and frames.

### Fig. 1 – Start screen with the model loaded

<a href="docs/assets/figures/full/01_start_screen.png"><img src="docs/assets/figures/preview/01_start_screen.jpg" alt="Fig. 1: Start screen with the model loaded" width="720"></a>

Desktop layout at 1440 px after start-up. The status pill reads "Model ready: convnext_tiny", which comes from /api/health, and the screening-support notice stays above the three steps.  
*App UI · Verified run · Source: `web_app (local run, 10 Dec 2026)`*

### Fig. 2 – Quality gate rejects a blurred photo

<a href="docs/assets/figures/full/02_quality_gate_reject.png"><img src="docs/assets/figures/preview/02_quality_gate_reject.jpg" alt="Fig. 2: Quality gate rejects a blurred photo" width="720"></a>

Demo photo 17 is a blurred copy of an SCC photo. The sharpness check fails, so the server asks for a retake and the classifier never runs.  
*Screening · Verified run · Source: `web_app/demo_images/17_quality_blurred_from_PAT_882_1677_789.png`*

### Fig. 3 – Crop and zoom before screening

<a href="docs/assets/figures/full/03_crop_and_zoom.png"><img src="docs/assets/figures/preview/03_crop_and_zoom.jpg" alt="Fig. 3: Crop and zoom before screening" width="720"></a>

The crop tool at 2x zoom on demo photo 02. It shows the output size, and the cropped photo is checked for quality again before it can be screened.  
*App UI · Verified run · Source: `web_app/frontend/crop.js`*

### Fig. 4 – HIGH referral for a biopsy-proven SCC

<a href="docs/assets/figures/full/04_high_referral_scc.png"><img src="docs/assets/figures/preview/04_high_referral_scc.jpg" alt="Fig. 4: HIGH referral for a biopsy-proven SCC" width="720"></a>

Demo photo 02 gives SCC 64.3% against the 20% referral threshold, with 76% combined cancer probability, so the result is HIGH with next steps. The live Render service returned the same result.  
*Screening · Verified run · Source: `POST /api/screen, demo photo 02 (PAT_882, biopsy-proven SCC)`*

### Fig. 5 – Grad-CAM heat map for the SCC class

<a href="docs/assets/figures/full/05_gradcam_heat_map.png"><img src="docs/assets/figures/preview/05_gradcam_heat_map.jpg" alt="Fig. 5: Grad-CAM heat map for the SCC class" width="720"></a>

The heat map for the same photo. The red area is the ulcerated centre that pushed the SCC score up. The slider sets the overlay strength. The heat map shows where the model looked, not a diagnosis.  
*Screening · Verified run · Source: `web_app/backend/app/onnx_model.py (analytic Grad-CAM)`*

### Fig. 6 – Original photo and shades-of-gray model input

<a href="docs/assets/figures/full/06_original_vs_enhanced.png"><img src="docs/assets/figures/preview/06_original_vs_enhanced.jpg" alt="Fig. 6: Original photo and shades-of-gray model input" width="720"></a>

Side-by-side view of the uploaded photo and the colour-constancy version that the model actually sees. Patient answers appear only as risk flags (age 60+, sun-exposed site).  
*Screening · Verified run · Source: `web_app/backend/app/enhance.py (shades_of_gray)`*

### Fig. 7 – LOW result for a naevus

<a href="docs/assets/figures/full/07_low_result_naevus.png"><img src="docs/assets/figures/preview/07_low_result_naevus.jpg" alt="Fig. 7: LOW result for a naevus" width="720"></a>

Demo photo 08 is a benign naevus. The top class is NEV with SCC at 0.3%, so the result is LOW, with advice to keep watching the lesion.  
*Screening · Verified run · Source: `POST /api/screen, demo photo 08 (PAT_1603, naevus)`*

### Fig. 8 – Urdu interface and dark theme

<a href="docs/assets/figures/full/08_urdu_and_dark_theme.png"><img src="docs/assets/figures/preview/08_urdu_and_dark_theme.jpg" alt="Fig. 8: Urdu interface and dark theme" width="720"></a>

Left: the Urdu toggle switches labels and layout to right-to-left. Right: the dark theme after a LOW result. Both were captured from the same session.  
*App UI · Verified run · Source: `web_app/frontend/i18n.js, style.css`*

### Fig. 9 – Phone layout: start, result and heat map

<a href="docs/assets/figures/full/09_phone_layout.png"><img src="docs/assets/figures/preview/09_phone_layout.jpg" alt="Fig. 9: Phone layout: start, result and heat map" width="720"></a>

The PWA at phone width, screening demo photo 01 (SCC 92.7%, HIGH). The steps stack in one column and the heat map keeps its controls.  
*App UI · Verified run · Source: `web_app/frontend (390 x 844 viewport)`*

### Fig. 10 – SCC probability and referral, 21 demo photos

<a href="docs/assets/figures/full/10_demo_set_scc_probability.png"><img src="docs/assets/figures/preview/10_demo_set_scc_probability.jpg" alt="Fig. 10: SCC probability and referral, 21 demo photos" width="720"></a>

Output of scripts/screen_demo_images.py. All five SCC photos are referred HIGH, including 03 and 04, which the model labels BCC and ACK. Photos 16 to 20 fail the quality gate, and the coffee cup (21) passes it, a known limitation.  
*Screening · Verified run · Source: `web_app/demo_results/demo_screening.csv`*

### Fig. 11 – Grad-CAM on the five SCC demo photos

<a href="docs/assets/figures/full/11_gradcam_scc_demo_photos.png"><img src="docs/assets/figures/preview/11_gradcam_scc_demo_photos.jpg" alt="Fig. 11: Grad-CAM on the five SCC demo photos" width="720"></a>

SCC heat maps from the demo run, with each photo's SCC probability. On 01 and 02 the heat sits on the lesion. On 03 and 04 the SCC score is low and the HIGH referral comes from the BCC and ACK rules.  
*Screening · Verified run · Source: `web_app/demo_results/gradcam (screen_demo_images.py --gradcam)`*

### Fig. 12 – PAD-UFES-20 class balance

<a href="docs/assets/figures/full/12_dataset_class_balance.png"><img src="docs/assets/figures/preview/12_dataset_class_balance.jpg" alt="Fig. 12: PAD-UFES-20 class balance" width="720"></a>

2,298 smartphone photos from 1,373 patients. SCC is 8.4% of the photos (192), which is why the referral rule puts SCC recall first. BCC, MEL and SCC are all biopsy-proven.  
*Dataset · Saved result · Source: `web_app/ml/results/dataset_stats.json`*

### Fig. 13 – Patient age by diagnosis

<a href="docs/assets/figures/full/13_dataset_age_by_class.png"><img src="docs/assets/figures/preview/13_dataset_age_by_class.jpg" alt="Fig. 13: Patient age by diagnosis" width="720"></a>

Mean age with one standard deviation. SCC patients are the oldest (68.9 years) and naevus patients the youngest (35.6), so age carries real signal.  
*Dataset · Saved result · Source: `web_app/ml/results/dataset_stats.json`*

### Fig. 14 – Missing patient details leak the label

<a href="docs/assets/figures/full/14_missing_details_shortcut.png"><img src="docs/assets/figures/preview/14_missing_details_shortcut.jpg" alt="Fig. 14: Missing patient details leak the label" width="720"></a>

The share of photos with missing details differs sharply by class: 0% for BCC, MEL and SCC, but 80% for SEK. A model given only the "is missing" flag already reaches 100% cancer recall, so missingness is a shortcut and not a symptom.  
*Dataset · Saved result · Source: `web_app/ml/results/metadata_shortcut.json`*

### Fig. 15 – Backbone comparison: accuracy against CPU time

<a href="docs/assets/figures/full/15_backbone_comparison.png"><img src="docs/assets/figures/preview/15_backbone_comparison.jpg" alt="Fig. 15: Backbone comparison: accuracy against CPU time" width="720"></a>

Balanced accuracy of eight frozen ImageNet backbones with a logistic-regression head (5-fold patient-grouped CV) against CPU milliseconds per photo. ConvNeXt-Tiny scored highest (0.610) at 19 ms, so it became the live model.  
*Model results · Saved result · Source: `web_app/ml/results/model_table.csv`*

### Fig. 16 – Image enhancement study (14 techniques)

<a href="docs/assets/figures/full/16_enhancement_study.png"><img src="docs/assets/figures/preview/16_enhancement_study.jpg" alt="Fig. 16: Image enhancement study (14 techniques)" width="720"></a>

SCC AUC for each enhancement on the same frozen EfficientNet-B0 features. Shades-of-gray scored highest (0.700 against 0.669 with no enhancement), and hair removal (DullRazor) lowered it, so the app uses shades-of-gray.  
*Model results · Saved result · Source: `web_app/ml/results/enhancement_table.csv`*

### Fig. 17 – Confusion matrix of the fine-tuned ConvNeXt-Tiny

<a href="docs/assets/figures/full/17_confusion_matrix_finetuned.png"><img src="docs/assets/figures/preview/17_confusion_matrix_finetuned.jpg" alt="Fig. 17: Confusion matrix of the fine-tuned ConvNeXt-Tiny" width="720"></a>

Out-of-fold predictions for all 2,298 photos, recomputed by ml/10_confusion_from_oof.py and matching metrics.json. SCC is confused mostly with BCC (78) and ACK (41), and its recall is 0.349.  
*Model results · Saved result (recomputed) · Source: `web_app/ml/results/colab_final1_fixed/oof_image_probs.npy`*

### Fig. 18 – Photo only against photo plus patient details

<a href="docs/assets/figures/full/18_image_vs_patient_details.png"><img src="docs/assets/figures/preview/18_image_vs_patient_details.jpg" alt="Fig. 18: Photo only against photo plus patient details" width="720"></a>

Fine-tuned ConvNeXt-Tiny out-of-fold metrics. Adding patient details raised balanced accuracy from 0.680 to 0.725 and SCC recall from 0.349 to 0.500. The live app still uses the photo-only model.  
*Model results · Saved result · Source: `web_app/ml/results/colab_final1_fixed/metrics.json`*

### Fig. 19 – Live referral rule: outcomes by true class

<a href="docs/assets/figures/full/19_referral_outcomes_live_rule.png"><img src="docs/assets/figures/preview/19_referral_outcomes_live_rule.jpg" alt="Fig. 19: Live referral rule: outcomes by true class" width="720"></a>

The app's referral rule applied to the saved out-of-fold probabilities. 188 of 192 SCC photos are HIGH, 1 is UNCERTAIN and 3 are LOW, while 204 of 244 naevi are LOW.  
*Model results · Saved result (recomputed) · Source: `web_app/backend/app/referral.py on oof_image_probs.npy`*

### Fig. 20 – Patient-grouped split against random split

<a href="docs/assets/figures/full/20_patient_leakage_check.png"><img src="docs/assets/figures/preview/20_patient_leakage_check.jpg" alt="Fig. 20: Patient-grouped split against random split" width="720"></a>

With a random image split, 55% of test patients also appear in training, which inflates balanced accuracy (0.549 against 0.530). All reported numbers use patient-grouped folds.  
*Model results · Saved result · Source: `web_app/ml/results/leakage.json`*

### Fig. 21 – FYP-1 final model: experiments E1 to E10

<a href="docs/assets/figures/full/21_final_model_experiments.png"><img src="docs/assets/figures/preview/21_final_model_experiments.jpg" alt="Fig. 21: FYP-1 final model: experiments E1 to E10" width="720"></a>

Cross-validated balanced accuracy of the frozen ViT-B/16 + logistic-regression experiments. Patient details (E6) and averaging six views (E8) gave the largest gains. E10 (0.710) is the best experiment marked eligible in the saved table and ships as v0.3.0. Faded bars are the ineligible ones.  
*Model results · Saved result · Source: `final_model/docs/results/experiments_cv.csv`*

### Fig. 22 – Final model v0.3.0 on the held-out test set

<a href="docs/assets/figures/full/22_final_model_test_referrals.png"><img src="docs/assets/figures/preview/22_final_model_test_referrals.jpg" alt="Fig. 22: Final model v0.3.0 on the held-out test set" width="720"></a>

Referral outcomes on 460 test photos from patients the model never saw. 37 of 39 SCC are High risk and none is rated Low. Balanced accuracy is 0.718 and SCC-alert recall 0.897.  
*Model results · Saved result · Source: `final_model/docs/results/referral_outcomes_test.csv`*

### Fig. 23 – Architecture and deployment diagram

<a href="docs/assets/figures/full/23_architecture_deployment.png"><img src="docs/assets/figures/preview/23_architecture_deployment.jpg" alt="Fig. 23: Architecture and deployment diagram" width="720"></a>

The team's draw.io diagram as drawn at Mid-1 (stale footnote cropped). It shows the browser PWA, the FastAPI routes, the quality, enhancement and metadata modules, the ONNX classifier with Grad-CAM, the referral rules and the SQLite report store, plus the build path from Colab through the GitHub Release to Render.  
*Design · Project diagram · Source: `web_app/docs/diagrams/ARCH-01_architecture_deployment.drawio`*

### Fig. 24 – End-to-end pipeline from dataset to referral

<a href="docs/assets/figures/full/24_end_to_end_pipeline.png"><img src="docs/assets/figures/preview/24_end_to_end_pipeline.jpg" alt="Fig. 24: End-to-end pipeline from dataset to referral" width="720"></a>

The offline research path (patient-level 5-fold split, a 14-technique enhancement study, an 8-backbone study, a Colab fine-tune and the ONNX export) and the live path from photo to de-identified report.  
*Design · Project diagram · Source: `web_app/docs/diagrams/PIPE-01_end_to_end_pipeline.drawio`*

## 19. About the Author

**Mohammad Rohaan** – BS Computer Science, FAST-NUCES Islamabad (22I-2327)

On this project I worked on evaluation and testing: balanced accuracy and SCC recall, the referral thresholds, the test suites and the end-to-end checks. I also handled the web app's deployment on Render and this repository.

- GitHub: [@rohaan2802](https://github.com/rohaan2802)
- Email: [m.rohaanarshad@gmail.com](mailto:m.rohaanarshad@gmail.com)

Project F26-056 was built with Saifullah Imran and Umer Mahmood under the supervision of Ms. Labiba Fahad. Umer's repository for the v0.3.0 model is linked in [`reports/fyp1_final/notes/Umer_Repo_Link.txt`](reports/fyp1_final/notes/Umer_Repo_Link.txt).
