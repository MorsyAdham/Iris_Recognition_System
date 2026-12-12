"""Central paths and parameters."""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "CASIA-Iris-Interval"
RESULTS_DIR = ROOT / "results"
DB_DIR = ROOT / "db"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
MODELS_DIR = ROOT / "models"      # downloaded models (gitignored cache)
CAPTURES_DIR = ROOT / "captures"  # saved webcam crops (gitignored)

# Camera index: None = auto-detect. Override with the IRIS_CAMERA environment variable
# or the --camera option.
CAMERA_INDEX: int | None = None
