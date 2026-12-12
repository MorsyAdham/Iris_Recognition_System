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


# ---------------------------------------------------------------- packed, batched

def pack_code(code) -> np.ndarray:
    """Pack a bool (rows, cols, ...) code into uint64 words per angular column: (cols, words).

    Each column keeps all of its bits together, so a circular column shift is a
    roll along axis 0 of the packed array.
    """
    code = np.asarray(code, dtype=bool)
    cols = code.shape[1]
    per_col = np.moveaxis(code, 1, 0).reshape(cols, -1)
    packed = np.packbits(per_col, axis=1)
    pad = (-packed.shape[1]) % 8
    if pad:
        packed = np.pad(packed, ((0, 0), (0, pad)))
    return np.ascontiguousarray(packed).view(np.uint64)


def hamming_packed(codes_a, masks_a, codes_b, masks_b, max_shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized hamming_distance for N pairs of packed templates, each shaped (N, cols, words).

    Returns (distances, best_shifts), both of length N; same rules as
    hamming_distance (shift applied to b, ties go to the smaller |shift|,
    1.0 when no bit is valid in both masks).
    """
    n = len(codes_a)
    best = np.ones(n)
    best_shift = np.zeros(n, dtype=int)
    for shift in sorted(range(-max_shift, max_shift + 1), key=abs):
        cb = np.roll(codes_b, shift, axis=1)
        valid = masks_a & np.roll(masks_b, shift, axis=1)
        nvalid = np.bitwise_count(valid).sum(axis=(1, 2), dtype=np.int64)
        ndiff = np.bitwise_count((codes_a ^ cb) & valid).sum(axis=(1, 2), dtype=np.int64)
        hd = np.where(nvalid > 0, ndiff / np.maximum(nvalid, 1), 1.0)
        better = hd < best
        best[better] = hd[better]
        best_shift[better] = shift
    return best, best_shift
