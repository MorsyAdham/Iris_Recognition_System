"""Image I/O that works on non-ASCII (e.g. Arabic) Windows paths.

cv2.imread/imwrite fail on such paths, so bytes are read/written with numpy
and decoded/encoded by OpenCV.
"""
from pathlib import Path

import cv2
import numpy as np


def read_gray(path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def read_color(path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image: np.ndarray) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if ok:
        encoded.tofile(str(path))
    return bool(ok)
