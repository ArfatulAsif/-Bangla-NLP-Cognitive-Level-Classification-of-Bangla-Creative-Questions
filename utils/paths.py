"""Central path registry. Every script resolves files through here so the
project can be relocated without editing code.

Large binary artefacts (fine-tuned checkpoints, cached prediction arrays) are
written to ``ARTIFACTS_DIR``. It defaults to ``<repo>/artifacts`` (git-ignored)
but can be moved outside a synced folder (e.g. OneDrive) with the environment
variable ``BLOOM_ARTIFACTS_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- dataset -----------------------------------------------------------------
DATASET_DIR = ROOT / "dataset"
RAW_XLSX = DATASET_DIR / "raw" / "dataset.xlsx"
PROCESSED_DIR = DATASET_DIR / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
AUDIT_DIR = PROCESSED_DIR / "audit"
DATASET_REPORT_DIR = DATASET_DIR / "report"

SUBQUESTIONS_CSV = PROCESSED_DIR / "subquestions.csv"          # long format, 1 row / sub-question
CREATIVE_QUESTIONS_CSV = PROCESSED_DIR / "creative_questions.csv"  # wide format, 1 row / stimulus

# --- pipeline stages ---------------------------------------------------------
PREPROCESSING_DIR = ROOT / "preprocessing"
PREPROCESSING_REPORT_DIR = PREPROCESSING_DIR / "report"
MODELING_DIR = ROOT / "modeling"
ANALYSIS_DIR = ROOT / "analysis"
STIMULUS_ANALYSIS_DIR = ANALYSIS_DIR / "stimulus_effect"
EVALUATION_DIR = ROOT / "evaluation"
EVALUATION_REPORT_DIR = EVALUATION_DIR / "report"
CONFIG_DIR = ROOT / "configs"
PUBLISH_DIR = ROOT / "research_publish"

ARTIFACTS_DIR = Path(os.environ.get("BLOOM_ARTIFACTS_DIR", ROOT / "artifacts"))
PREDICTION_CACHE_DIR = ARTIFACTS_DIR / "predictions"
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
EMBEDDING_DIR = ARTIFACTS_DIR / "embeddings"


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def rel(path: Path) -> str:
    """Path relative to the repo root, with forward slashes (for markdown links)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()
