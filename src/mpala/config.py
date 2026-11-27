"""Project-wide paths and settings for running MPALA locally.

Images are large (about 5 GB), so they live outside the OneDrive-synced project folder, in
``~/mpala_data`` by default. Small outputs (CSVs, figures, reports) are written to ``outputs/``
inside the project so they are versioned with the code.

Override any location with environment variables, either in the shell or in the project's ``.env``:
    MPALA_DATA_ROOT    images, labels, crops, model checkpoints   (default: ~/mpala_data)
    MPALA_OUTPUT_ROOT  CSVs, figures, reports                     (default: <project>/outputs)
    ROBOFLOW_API_KEY   Roboflow private API key (required to download the dataset)
"""
import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_ROOT = Path(os.environ.get("MPALA_DATA_ROOT", "~/mpala_data")).expanduser().resolve()
OUTPUT_ROOT = Path(os.environ.get("MPALA_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser().resolve()

ROBOFLOW_WORKSPACE = "mpala-cow-muzzle-dataset"
ROBOFLOW_PROJECT = "muzzle-annotation-0fzpo"
ROBOFLOW_VERSION = 2          # the version used for every result in this project
EXPORT_FORMAT = "yolov8"      # YOLO txt labels, also what the Week 2 detector trains on

SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# DataLoader workers: leave one core for the notebook process itself.
NUM_WORKERS = max(0, min(4, (os.cpu_count() or 1) - 1))


def week_dir(week: int) -> Path:
    """outputs/weekN, created if missing."""
    d = OUTPUT_ROOT / f"week{week}"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def roboflow_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"ROBOFLOW_API_KEY is not set. Add it to {PROJECT_ROOT / '.env'} "
                           "(see .env.example).")
    return key


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
