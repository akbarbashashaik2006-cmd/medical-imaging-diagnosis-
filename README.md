# LUCENT — Autonomous Medical Imaging Diagnosis & Clinical Decision Agent

![LUCENT 3D chest view with the AI result](docs/images/lucent_3d_view.jpg)

## 🎬 Watch the demo (1:20)

[![Play the demo video](docs/images/demo.jpg)](https://akbarbashashaik2006-cmd.github.io/?demo=medical)

### An AI that reads a chest X-ray, and shows its reasons

It looks for signs of pneumonia, marks where they are, and drafts a report with guideline sources. A second agent
checks the report, and a doctor makes the final decision.

- **92.2 %** of pneumonia cases caught, at 71.3 % specificity (AUC **0.908**)
- Tested on **4,003** patients kept out of training
- Vision models, search over medical guidelines, a verifier agent and doctor sign-off in one working app

**[▶ Play the video](https://akbarbashashaik2006-cmd.github.io/?demo=medical)** · *Narrated by an AI voice (ElevenLabs).*

## About the project

**Hackathon PS #05, team project** · Chest X-ray pneumonia diagnosis with deep learning, Grad-CAM explainability,
guideline-grounded RAG, a clinical verifier agent and human-in-the-loop sign-off. Runs fully offline on one
consumer GPU (tested on an RTX 4050 Laptop, 6 GB — far inside the 24 GB budget).

## What it does (mapped to the problem statement)

| PS #05 requirement | Where it is implemented |
|---|---|
| Analyse frontal chest X-rays + Age / Sex / View Position | `src/dicom_utils.py` reads DICOM/PNG/JPG and metadata; metadata is an input to the classifier (`src/vision_model.py`) |
| Classification: Normal / Lung Opacity / Other abnormality | `CXRClassifier` (ConvNeXt-Tiny ImageNet-22k + metadata fusion, 384 px, EMA, early stopping), `src/train.py` |
| Lesion localisation (bounding boxes) | Faster R-CNN ResNet50-FPN v2, `src/train_detector.py` |
| Explainable heat-map (Grad-CAM) | `VisionEngine.gradcam` in `src/inference.py`; alignment with GT boxes measured in `src/evaluate.py` |
| Confidence score + calibration | temperature scaling fitted on VAL; ECE reported on TEST |
| High recall, few false negatives | two thresholds chosen on VAL: a **screening** threshold (≥ 90 % recall) that raises triage priority, and a **label** threshold (best macro-F1 with ≥ 80 % recall) for the displayed diagnosis |
| RAG over trusted guidelines + literature | FAISS over ATS/IDSA 2019 CAP guideline, guidance text only: its reference list, author list and footers are not indexed (`src/guideline_retriever.py`), Semantic Scholar (`src/literature_api.py`) |
| Multi-agent clinical reasoning | `src/agents/`: Perception → Evidence → Diagnostic (Llama 3.2 3B) → Clinical Verifier → Report, coordinated by `orchestrator.py` with a verifier-driven rewrite loop |
| Clinical Verifier Agent | `src/agents/verifier.py`: label consistency, laterality, every citation checked (real guidance, supports the text, does not say the opposite; stricter for AI-written suggestions, which are dropped if they fail), dose/over-certainty checks, uncertainty routing |
| Human-in-the-loop approval report | Web app sign-off tab: approve / revise / reject, clinician diagnosis, signed PDF |
| Treatment guidance | `src/treatment.py`: CURB-65 + ATS/IDSA severe-CAP criteria pick the care setting, then the guideline's empiric regimens (doses, recommendation strength, page citations), MRSA / P. aeruginosa rules and general advice |
| Fixed evaluation set | RSNA Pneumonia Detection Challenge, 70/15/15 split by sorted patientId, `random_state=42` (`src/prepare_data.py`) |

**Extra features:** batch triage worklist (URGENT/HIGH/ROUTINE/LOW), similar confirmed cases from the training
set, out-of-distribution gate ("this is probably not a chest X-ray"), upload sanity checks (DICOM modality/body
part, colour, resolution), flip test-time augmentation, signed PDF reports, clinician-disagreement feedback queue
for retraining, audit trail (`data/logs/pipeline_audit.jsonl`), model-performance page.

## Architecture

```mermaid
graph LR
  U[Upload DICOM/PNG/JPG] --> I[Intake + checks]
  I --> V[Vision: classifier + detector + Grad-CAM + OOD + similar cases]
  V --> P[Perception agent]
  P --> E[Evidence agent: FAISS ATS/IDSA + Semantic Scholar]
  E --> D[Diagnostic agent: Llama 3.2 3B]
  D --> Q{Clinical verifier}
  Q -- critical issue --> D
  Q --> R[Report agent: text + PDF]
  R --> H[Clinician sign-off] --> DB[(SQLite + feedback queue)]
```

## Quick start (Windows)

```powershell
# 1. environment (Python 3.12)
py -3.12 -m venv .venv312
.\.venv312\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv312\Scripts\pip install -r requirements.txt

# 2. data: unzip Kaggle "rsna-pneumonia-detection-challenge.zip" into data\raw
#    (data\raw\stage_2_train_images\*.dcm, stage_2_train_labels.csv, stage_2_detailed_class_info.csv)

# 3. guideline: download the ATS/IDSA 2019 community-acquired pneumonia guideline (PDF) from the
#    publisher and save it as src\rag\ATS.pdf  (the search index is built on first use)

# 4. train + evaluate (≈3 h on an RTX 4050; every epoch is checkpointed, re-run to resume)
.\train_all.ps1            # or  .\train_all.ps1 -From 3   to start at a later step

# 5. local LLM (optional but recommended)
winget install Ollama.Ollama
ollama pull llama3.2:3b

# 6. run the 3D web app -> http://localhost:8600
.\run_web.ps1
#    (the older Streamlit dashboard still works: .\run_app.ps1 -> http://localhost:8501)
```

### What is not in this repository

* **X-ray images and patient tables**: the RSNA data has its own terms, so download it from Kaggle (step 2).
* **The guideline text**: it is copyrighted by its publisher (step 3). Tests that need it are skipped until it is there.
* **Trained weights** (`models/*.pt`): too large for GitHub. `train_all.ps1` creates them; the app shows an error without them.

### The web app (`web/`)

FastAPI backend (`web/server.py`, API docs at `/api/docs`) + a dependency-free JavaScript front-end with Three.js
(vendored in `web/static/vendor/`, so it works offline):

* **Analyze** — drag-and-drop DICOM/PNG/JPG with age/sex/view, or one click on a held-out RSNA test X-ray.
  A live overlay shows every agent (intake → vision → perception → evidence → diagnostic → verifier → report) as it runs.
* **Case** — three views of the X-ray:
  * **Anatomy 3D** (default): a GPU ray-marched 3D reconstruction of *this patient's* chest (see below), with the
    pneumonia glowing amber inside the lungs, AI boxes as 3D frames, per-structure layer toggles and a cut-away slider
    that slices the chest open from the front.
  * **Film 3D**: the film as a relief (brightness = depth) with the Grad-CAM heat-map glowing on it.
  * **2D**: the plain film with boxes and heat-map.

  AI lesion boxes and, for test cases, the radiologists' boxes (dashed magenta) are shown in every view. Next to the
  viewer: diagnosis with confidence ring, triage badge, plain-language explanation, lung-zone map and calibrated
  probabilities with both thresholds.
* Tabs: **Report** (recommendations with guideline citations; advice the guideline does not cover is labelled general advice), **Treatment** (interactive severity
  form → guideline regimens, updates instantly), **Evidence**, **Similar cases**, **Quality & safety** (verifier,
  OOD gate, detector agreement), **Agent trace** (timeline) and **Sign-off** (stamp, PDF / text download).
* **Worklist** (batch triage), **History** (signed reports), **Performance** (TEST metrics + figures), **System**.

#### How the 3D anatomy is built (`src/anatomy.py` → `web/static/viewer3d.js`)

A chest X-ray is a single 2D projection, so **outlines and positions come from the film; depth comes from anatomy**.
Nothing is invented where the film shows it, and the viewer says how each case was built.

| Structure | Taken from this film | Modelled (typical adult anatomy) |
|---|---|---|
| Lungs | outline segmented on the film (CLAHE + Otsu, multi-scale erosion to separate the lungs from outside air, row-smoothed edges); density inside follows the film, so consolidation is denser in 3D | front-to-back thickness (distance-transform dome), lobes: oblique fissures and the right horizontal fissure |
| Heart | cardiac silhouette from the gap between the lung fields | depth, long-axis tilt to the apex; lungs wrap around it |
| Ribs | rib spacing and phase **fitted to the ribs visible on the film** | 12 rib pairs wrapped on the chest wall, costal cartilages, floating ribs |
| Spine, sternum, clavicles | midline and rib levels from the film | vertebral bodies, posterior elements, sternum, clavicles |
| Airways, great vessels | carina, hila and heart position from the film | trachea and bronchi; aorta (arch, knob, descending), pulmonary trunk and arteries, superior vena cava |
| Disease | Grad-CAM + AI lesion boxes | soft volumetric clouds inside the lung |

When the lungs cannot be traced (white-out, portable films with lines and leads), the method label says so:
*mirrored* (the other lung's shape), *reconstructed* (an anatomical lung shape fitted over the extent that was
seen) or *template*. On 120 films of the dataset, 69 % are segmented directly and 6 % fall back to the template.
The renderer adapts ray steps and resolution to keep frame rates interactive on integrated GPUs.

Tests: `.\.venv312\Scripts\python -m pytest tests -q`

## Results

All numbers are on the held-out **TEST split (4,003 patients, never used for training or tuning)**; every
threshold was chosen on VAL. Full details: `models/metrics.json`, `reports/figures/`, and the **Model performance** page.

| Task | Metric | TEST |
|---|---|---|
| 3-class classification | macro AUC (one-vs-rest) | **0.901** |
| | accuracy / macro-F1 (label threshold 0.24) | 72.2 % / 0.724 |
| | recall Normal / Lung Opacity / Other | 87.7 % / 84.1 % / 54.6 % |
| Pneumonia (lung-opacity) screening | AUC | **0.908** |
| | sensitivity / specificity at screening threshold 0.14 | **92.2 %** / 71.3 % |
| | NPV (screening-negative is truly opacity-free) | **96.8 %** |
| Calibration | expected calibration error, before → after temperature scaling | 0.050 → **0.031** |
| Lesion localisation | RSNA challenge mAP (IoU 0.40-0.75), full pipeline / detector alone | **0.240** / 0.209 |
| Explainability | Grad-CAM pointing game (peak inside a radiologist box) | **84.1 %** |
| Out-of-distribution gate | non-X-ray test images rejected (noise, blank, photos) | 9 / 9 |
| | real test X-rays wrongly refused (300 sampled) | 3 (1 %) |

Training: classifier best at epoch 7 (VAL macro-AUC 0.894, early stopping), detector 8 epochs (VAL mAP 0.316).
"Other Abnormality" (no opacity, but not normal) is the hardest class: it overlaps visually with both others,
which is why it has the lowest recall. Cases that are screening-positive but not labelled Lung Opacity are still
routed to HIGH priority with a "pneumonia cannot be excluded" warning.

## Repository layout

```
web/server.py            FastAPI app (3D web UI + JSON API)  web/static/*       app.js, viewer3d.js, app.css
src/treatment.py         CURB-65 / ATS-IDSA treatment planner
src/anatomy.py           3D anatomy maps from one X-ray (lungs, heart, ribs, airways, great vessels)
tools/anatomy_qc/        contact sheets: lung outlines, rib fit, segmentation debug -> reports/figures/anatomy3d/qc
app/main.py              Streamlit clinician dashboard      app/db_handler.py  sign-off store
src/config.py            paths + hyper-parameters            src/prepare_data.py official split + PNG cache
src/dataset.py           datasets / augmentation             src/vision_model.py classifier + detector
src/train.py             classifier training + calibration   src/train_detector.py detector training
src/build_case_index.py  similar cases + OOD threshold       src/evaluate.py     TEST metrics + figures
src/inference.py         VisionEngine (no mock fallbacks)    src/metrics.py      RSNA mAP, ECE, CAM alignment
src/guideline_retriever.py  FAISS RAG                        src/literature_api.py Semantic Scholar
src/llm.py               Ollama client                       src/agents/*        multi-agent layer
```

## Safety notes

* The app never shows simulated results: if a model is missing it shows an error.
* Input gate (`src/input_gate.py`): colour photos, non-radiograph DICOMs (not CR/DX/DR), blank images and images
  unlike every training X-ray (out-of-distribution) are **refused**: no label, no triage priority, no report, and the
  refusal is written to the audit trail. On 300 held-out test X-rays the out-of-distribution rule refused 3 (1 %);
  those films should go to a radiologist.
* "How the AI decided" (`explain_decision` in `src/agents/perception_agent.py`) is built from the vision model's own values
  (scores and thresholds, detector, heat-map overlap, similar cases). The LLM does not write it: it never sees the image, and
  when it did write this text it repeated itself, misquoted the guideline and described findings that were not there.
* Patient explanation (`src/patient_note.py`, tab **For the patient**): simple English, Hindi and Telugu. The sentences
  are pre-written and only selected by the case facts; the LLM does not write them, because Llama 3.2 3B reversed the
  antibiotic warning when asked to translate it into Telugu. Printing needs a clinician's sign-off, and the signed sheet follows
  the clinician's diagnosis, not the AI's. The wording still has to be checked by clinicians who speak each language
  (`WORDING_REVIEWED`).
* Every AI report is a draft until a named clinician signs it.
* This is a research prototype trained on one public dataset; it is not a medical device.
