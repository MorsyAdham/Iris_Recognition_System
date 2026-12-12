"""Central paths and parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "CASIA-Iris-Interval"
RESULTS_DIR = ROOT / "results"
DB_DIR = ROOT / "db"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
