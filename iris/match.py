"""Template distances.

Iris codes are boolean arrays shaped (rows, cols, ...) where axis 1 is the
angular direction, so a head tilt becomes a circular column shift. Any trailing
axes (for example 2 phase bits per sample) move together with their column.
"""
import numpy as np


def hamming_distance(code_a, mask_a, code_b, mask_b, max_shift: int = 0) -> tuple[float, int]:
    """Fractional Hamming distance over bits valid in both masks.

    Code b is shifted circularly along axis 1 by -max_shift..+max_shift columns
    and the smallest distance is kept. Returns (distance, best_shift). When no
    bit is valid in both masks for any shift, the distance is 1.0.
    """
    code_a = np.asarray(code_a, dtype=bool)
    code_b = np.asarray(code_b, dtype=bool)
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    best, best_shift = 1.0, 0
    for shift in range(-max_shift, max_shift + 1):
        cb = np.roll(code_b, shift, axis=1)
        mb = np.roll(mask_b, shift, axis=1)
        valid = mask_a & mb
        n = np.count_nonzero(valid)
        if n == 0:
            continue
        hd = np.count_nonzero((code_a ^ cb) & valid) / n
        if hd < best or (hd == best and abs(shift) < abs(best_shift)):
            best, best_shift = hd, shift
    return best, best_shift


def euclidean_distance(a, b) -> np.ndarray:
    """Plain distance for float feature vectors (the legacy 8-dim features).

    Broadcasts over leading axes, so (N, D) against (N, D) or (D,) works.
    """
    return np.linalg.norm(np.asarray(a, float) - np.asarray(b, float), axis=-1)
