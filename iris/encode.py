"""Iris code: 1-D log-Gabor filtering along the angle, phase quantized to 2 bits.

Each strip row is filtered in the frequency domain (the angular axis is
circular, so the FFT wrap-around is exact). The sign of the real and the
imaginary response gives 2 bits per sample. A bit is valid when its sample is
unmasked and the response is not near zero (fragile bits).

The code is subsampled (every ROW_STEP-th row, every COL_STEP-th column) to
keep matching fast; neighbouring samples are strongly correlated anyway.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WAVELENGTH = 24.0       # log-Gabor centre wavelength, in strip columns (of 512)
SIGMA_ON_F = 0.5        # bandwidth: sigma / f0
ROW_STEP, COL_STEP = 4, 2
MIN_MAGNITUDE = 0.1     # fraction of the row's median response magnitude below which bits are fragile


@dataclass
class Template:
    code: np.ndarray  # bool (rows, cols, 2)
    mask: np.ndarray  # bool (rows, cols, 2), True = valid bit

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, code=self.code, mask=self.mask, **extra)

    @classmethod
    def load(cls, path: Path) -> "Template":
        with np.load(path) as z:
            return cls(z["code"].astype(bool), z["mask"].astype(bool))


def log_gabor(n: int, wavelength: float = WAVELENGTH, sigma_on_f: float = SIGMA_ON_F) -> np.ndarray:
    """One-sided log-Gabor transfer function for an FFT of length n (zero at DC and negative frequencies)."""
    f = np.fft.fftfreq(n)
    g = np.zeros(n)
    pos = f > 0
    f0 = 1.0 / wavelength
    g[pos] = np.exp(-(np.log(f[pos] / f0) ** 2) / (2 * np.log(sigma_on_f) ** 2))
    return g


def encode(strip: np.ndarray, strip_mask: np.ndarray, wavelength: float = WAVELENGTH,
           row_step: int = ROW_STEP, col_step: int = COL_STEP,
           min_magnitude: float = MIN_MAGNITUDE) -> Template:
    strip = np.asarray(strip, np.float64)
    m = np.asarray(strip_mask, bool)
    # fill masked samples with the row mean of the valid ones so eyelids and
    # reflections do not ring into the neighbouring valid samples
    counts = m.sum(axis=1, keepdims=True)
    row_mean = np.where(counts > 0, (strip * m).sum(axis=1, keepdims=True) / np.maximum(counts, 1), strip.mean())
    filled = np.where(m, strip, row_mean) - row_mean
    response = np.fft.ifft(np.fft.fft(filled, axis=1) * log_gabor(strip.shape[1], wavelength)[None, :], axis=1)
    response = response[::row_step, ::col_step]
    m = m[::row_step, ::col_step]
    code = np.stack([response.real > 0, response.imag > 0], axis=-1)
    mag = np.abs(response)
    valid_mag = np.where(m, mag, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows with no valid sample
        ref = np.nanmedian(valid_mag, axis=1, keepdims=True)
    strong = mag > min_magnitude * np.nan_to_num(ref, nan=np.inf)
    valid = m & strong
    return Template(code, np.repeat(valid[..., None], 2, axis=-1))
