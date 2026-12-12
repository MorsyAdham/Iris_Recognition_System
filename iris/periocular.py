"""Eye-region (periocular) features for the webcam: aligned crop -> LBP and HOG descriptors.

At a webcam's ~14 px iris radius in visible light the iris code carries no identity
(CHANGES.md, S7a), but the region around the eye (lid shape, folds, lashes, brow,
skin texture) is resolved. Each eye is cut from the full frame aligned on its two
corner landmarks: the corner line is made level and scaled to half the crop width,
with the eye a little below the centre so the brow is inside.

Descriptors (classical, numpy + OpenCV only):
- uniform LBP (8 neighbours, radius 1, 59 bins) histograms on a grid of cells,
  square-rooted and L2-normalised, so the dot product is the Hellinger similarity;
- HOG (OpenCV HOGDescriptor), L2-normalised.
The distance between two descriptors is 1 - cosine similarity.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import EYE_LANDMARKS

CROP_W, CROP_H = 160, 112   # aligned eye-region crop
EYE_SPAN = 0.5              # corner-to-corner distance as a fraction of CROP_W
EYE_Y = 0.60                # eye centre height as a fraction of CROP_H (brow above it)
LBP_GRID = (4, 6)           # rows, columns of LBP cells
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def corners(landmarks: np.ndarray, eye: str) -> tuple[np.ndarray, np.ndarray]:
    """The eye's two corners, ordered left to right in the image."""
    a, b = landmarks[list(EYE_LANDMARKS[eye]["corners"])]
    return (a, b) if a[0] <= b[0] else (b, a)


def align(frame: np.ndarray, landmarks: np.ndarray, eye: str, gray: str = "luma") -> np.ndarray:
    """Aligned, contrast-normalised grey crop of one eye region (CROP_H x CROP_W)."""
    left, right = corners(landmarks, eye)
    center = (left + right) / 2
    span = float(np.linalg.norm(right - left)) or 1.0
    angle = float(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0])))
    scale = EYE_SPAN * CROP_W / span
    m = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
    m[0, 2] += CROP_W / 2 - center[0]
    m[1, 2] += EYE_Y * CROP_H - center[1]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    crop = cv2.warpAffine(frame, m, (CROP_W, CROP_H), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    if crop.ndim == 3:
        crop = crop[:, :, 2] if gray == "red" else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return _clahe.apply(crop)


# ----------------------------------------------------------------------------- LBP

def _uniform_table() -> np.ndarray:
    """Map each 8-bit LBP code to one of 59 bins: 58 uniform patterns + 1 for the rest."""
    table = np.full(256, 58, np.uint8)
    k = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[code] = k
            k += 1
    return table


_UNIFORM = _uniform_table()
_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def lbp_codes(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros(c.shape, np.uint8)
    h, w = g.shape
    for bit, (dy, dx) in enumerate(_OFFSETS):
        n = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= ((n >= c).astype(np.uint8) << bit)
    return _UNIFORM[code]


def lbp_descriptor(gray: np.ndarray, grid: tuple[int, int] = LBP_GRID) -> np.ndarray:
    codes = lbp_codes(gray)
    rows, cols = grid
    hs, ws = codes.shape[0] // rows, codes.shape[1] // cols
    hists = []
    for r in range(rows):
        for c in range(cols):
            cell = codes[r * hs:(r + 1) * hs, c * ws:(c + 1) * ws]
            hists.append(np.bincount(cell.ravel(), minlength=59).astype(np.float32))
    v = np.sqrt(np.concatenate(hists))
    return v / (np.linalg.norm(v) + 1e-9)


# ----------------------------------------------------------------------------- HOG

_HOG = cv2.HOGDescriptor((CROP_W, CROP_H), (16, 16), (8, 8), (8, 8), 9)


def hog_descriptor(gray: np.ndarray) -> np.ndarray:
    v = _HOG.compute(gray).ravel().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


# ----------------------------------------------------------------------------- features

@dataclass
class EyeFeatures:
    lbp: np.ndarray
    hog: np.ndarray


def features(frame: np.ndarray, landmarks: np.ndarray, eye: str, gray: str = "luma") -> EyeFeatures:
    crop = align(frame, landmarks, eye, gray)
    return EyeFeatures(lbp_descriptor(crop), hog_descriptor(crop))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity of two L2-normalised descriptors (0 = identical)."""
    return float(1.0 - np.dot(a, b))
