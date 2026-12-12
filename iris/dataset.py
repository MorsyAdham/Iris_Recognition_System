"""CASIA-Iris-Interval iteration: data/CASIA-Iris-Interval/<subject>/<L|R>/*.jpg"""
from dataclasses import dataclass
from pathlib import Path

from .config import DATASET_DIR, IMAGE_EXTENSIONS


@dataclass(frozen=True)
class Sample:
    path: Path
    subject: str
    eye: str  # "L" or "R"

    @property
    def identity(self) -> str:
        """Left and right eyes are different irises, so identity = subject + eye."""
        return f"{self.subject}{self.eye}"


def iter_samples(root: Path = DATASET_DIR) -> list[Sample]:
    samples = [
        Sample(p, p.parent.parent.name, p.parent.name)
        for p in root.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.parent.name in ("L", "R")
    ]
    return sorted(samples, key=lambda s: s.path)
