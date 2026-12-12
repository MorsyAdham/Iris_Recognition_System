"""Daugman rubber-sheet normalization.

The iris annulus between the pupil circle and the iris circle (which need not
be concentric) is unwrapped into a fixed-size strip: rows run from the pupil
boundary (row 0) to the iris boundary, columns run over the angle theta from
0 to 2*pi (counter-clockwise in image coordinates starting at the +x axis).
A rotation of the eye therefore becomes a circular column shift of the strip.
"""
from __future__ import annotations

import cv2
import numpy as np

STRIP_SHAPE = (64, 512)  # (radial samples, angular samples)


def rubber_sheet_maps(pupil, iris, shape=STRIP_SHAPE) -> tuple[np.ndarray, np.ndarray]:
    """Float32 (map_x, map_y) for cv2.remap: point = (1 - r) * P(theta) + r * I(theta)."""
    rows, cols = shape
    theta = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    # sample at the centre of each radial bin so neither boundary itself is sampled
    r = (np.arange(rows) + 0.5) / rows
    px, py, pr = pupil
    ix, iy, ir = iris
    cos, sin = np.cos(theta), -np.sin(theta)  # image y points down: -sin keeps theta counter-clockwise
    p_x, p_y = px + pr * cos, py + pr * sin
    i_x, i_y = ix + ir * cos, iy + ir * sin
    map_x = (1 - r)[:, None] * p_x[None, :] + r[:, None] * i_x[None, :]
    map_y = (1 - r)[:, None] * p_y[None, :] + r[:, None] * i_y[None, :]
    return map_x.astype(np.float32), map_y.astype(np.float32)


def normalize(gray: np.ndarray, pupil, iris, mask: np.ndarray, shape=STRIP_SHAPE) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap image and noise mask. Returns (strip float32, strip_mask bool).

    The image is sampled bilinearly, the mask with nearest neighbour; samples
    that fall outside the image are masked out.
    """
    map_x, map_y = rubber_sheet_maps(pupil, iris, shape)
    strip = cv2.remap(gray.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    strip_mask = cv2.remap(mask.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    h, w = gray.shape
    inside = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
    return strip, strip_mask & inside
