"""Central configuration for the LUCENT pneumonia diagnosis system (Hackathon PS #05).

Every path and hyper-parameter used by training, inference, RAG and the app lives here,
so the whole project agrees on one set of values.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ── Data ────────────────────────────────────────────────────────────────────────
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_IMG_DIR = RAW_DIR / "stage_2_train_images"
LABELS_CSV = RAW_DIR / "stage_2_train_labels.csv"
CLASS_INFO_CSV = RAW_DIR / "stage_2_detailed_class_info.csv"

PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_CSV = PROCESSED_DIR / "splits.csv"          # one row per patient (label, boxes, split, metadata)
CACHE_SIZE = 512                                  # DICOMs are cached as 512x512 PNGs
CACHE_DIR = DATA_DIR / f"cache_{CACHE_SIZE}"
ORIG_SIZE = 1024                                  # every RSNA image is 1024x1024

# Official PS #05 split rule: 70/15/15 by patientId, sorted, random_state=42
SPLIT_SEED = 42

CLASS_NAMES = ["Normal", "Lung Opacity", "No Lung Opacity / Not Normal"]
CLASS_SHORT = ["Normal", "Lung Opacity", "Other Abnormality"]
OPACITY_IDX = 1

# ── Models ──────────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "models"
CLASSIFIER_CKPT = MODELS_DIR / "classifier.pt"
DETECTOR_CKPT = MODELS_DIR / "detector.pt"
EMBED_INDEX = MODELS_DIR / "case_embeddings.npz"
METRICS_JSON = MODELS_DIR / "metrics.json"
FIGURES_DIR = ROOT / "reports" / "figures"

# ConvNeXt-Tiny (ImageNet-22k): ~4x faster than EfficientNetV2-S on an RTX 4050 at equal resolution
CLS_BACKBONE = os.environ.get("LUCENT_BACKBONE", "convnext_tiny.fb_in22k_ft_in1k")
CLS_IMG_SIZE = int(os.environ.get("LUCENT_IMG_SIZE", "384"))
DET_IMG_SIZE = CACHE_SIZE
TARGET_RECALL = 0.90          # operating point for "Lung Opacity" (high recall, few false negatives)

# Metadata vector: [age/100, age_known, sex_M, sex_F, view_AP, view_PA]
META_DIM = 6

# ── RAG ─────────────────────────────────────────────────────────────────────────
KB_DIR = ROOT / "knowledge_base"
FAISS_INDEX = KB_DIR / "ats_idsa_2019.index"
FAISS_META = KB_DIR / "ats_idsa_2019_chunks.pkl"
LEGACY_CHUNKS = DATA_DIR / "faiss" / "metadata.pkl"   # recovered ATS/IDSA 2019 text chunks
GUIDELINE_PDF = ROOT / "src" / "rag" / "ATS.pdf"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LIT_CACHE_DIR = DATA_DIR / "docs" / "literature_cache"

# ── LLM (local, offline) ────────────────────────────────────────────────────────
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LUCENT_LLM", "llama3.2:3b")
LLM_TIMEOUT = int(os.environ.get("LUCENT_LLM_TIMEOUT", "180"))

# ── App / logging ───────────────────────────────────────────────────────────────
LOG_DIR = DATA_DIR / "logs"
REPORTS_DIR = DATA_DIR / "reports"
FEEDBACK_DIR = DATA_DIR / "feedback"
DB_PATH = DATA_DIR / "lucent.db"

for _d in (PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, KB_DIR, LIT_CACHE_DIR, LOG_DIR, REPORTS_DIR, FEEDBACK_DIR):
    _d.mkdir(parents=True, exist_ok=True)
