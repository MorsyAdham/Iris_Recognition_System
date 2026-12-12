"""Full template pipeline over CASIA: segment -> CLAHE -> normalize -> encode.

    python -m iris.pipeline [--limit N] [--workers N] [--no-clahe]

Segmentation runs on the raw image (it was validated that way in S3); CLAHE is
applied to the image that gets unwrapped. Each image gives
results/templates/<subject>/<eye>/<stem>.npz holding the iris code, its mask,
the normalized strip and the circles; results/templates/index.csv lists every
image with its status.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import DATASET_DIR, RESULTS_DIR
from .encode import Template, encode
from .normalize import normalize
from .segment import segment

TEMPLATE_DIR = RESULTS_DIR / "templates"


def enhance(gray: np.ndarray) -> np.ndarray:
    """CLAHE with a tile size that scales with the image."""
    tiles = max(1, round(min(gray.shape) / 40))
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tiles, tiles)).apply(gray)


def make_template(gray: np.ndarray, clahe: bool = True, seed=None, region: np.ndarray | None = None):
    """gray eye image -> (Segmentation, strip, strip_mask, Template or None).

    `seed` is an optional iris circle (x, y, r) and `region` an optional bool mask of
    the visible eye (e.g. the eyelid contour from face landmarks), both in image
    coordinates; the noise mask is limited to `region`.
    """
    seg = segment(gray, seed)
    if not seg.ok:
        return seg, None, None, None
    if region is not None:
        seg.mask = seg.mask & region
    img = enhance(gray) if clahe else gray
    strip, strip_mask = normalize(img, seg.pupil, seg.iris, seg.mask)
    return seg, strip, strip_mask, encode(strip, strip_mask)


def _process(job):
    from .io import read_gray

    path, out_path, clahe = job
    seg, strip, strip_mask, tpl = make_template(read_gray(path), clahe)
    if tpl is not None:
        tpl.save(out_path, strip=np.clip(np.round(strip), 0, 255).astype(np.uint8), strip_mask=strip_mask,
                 pupil=np.array(seg.pupil), iris=np.array(seg.iris))
    return seg.ok, seg.reason, float(tpl.mask.mean()) if tpl is not None else 0.0


def main(argv=None) -> None:
    from .dataset import iter_samples

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--workers", type=int, default=0, help="processes (0 = all cores)")
    ap.add_argument("--no-clahe", action="store_true", help="unwrap the raw image instead of the CLAHE image")
    args = ap.parse_args(argv)

    samples = iter_samples()
    if not samples:
        raise SystemExit(f"No images found under {DATASET_DIR}")
    if args.limit:
        samples = samples[: args.limit]
    rel = [s.path.relative_to(DATASET_DIR) for s in samples]
    jobs = [(s.path, TEMPLATE_DIR / r.with_suffix(".npz"), not args.no_clahe) for s, r in zip(samples, rel)]
    workers = args.workers or os.cpu_count() or 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_process, jobs, chunksize=8))

    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    reasons = Counter()
    with open(TEMPLATE_DIR / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "identity", "ok", "reason", "valid_bits"])
        for s, r, (ok, reason, valid) in zip(samples, rel, results):
            reasons[reason or "ok"] += 1
            w.writerow([Path(r).with_suffix(".npz").as_posix(), s.identity, int(ok), reason, f"{valid:.3f}"])
    n = len(samples)
    print(f"templates: {reasons['ok']}/{n} ok ({100 * reasons['ok'] / n:.1f}%)")
    for reason, k in reasons.most_common():
        if reason != "ok":
            print(f"  {reason}: {k}")
    print(f"-> {TEMPLATE_DIR}")


if __name__ == "__main__":
    main()
