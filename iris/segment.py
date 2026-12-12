"""Iris segmentation: pupil and iris circles plus a noise mask.

Steps (all sizes are fractions of min(h, w), so the code also works on
webcam eye crops; grey-level thresholds are percentiles, not absolute values):

1. Fill small bright specular spots (white top-hat + inpaint).
2. Pupil: dark mask -> distance transform gives a coarse center/radius, then an
   integro-differential search refines the circle.
3. Iris: integro-differential search on the lateral, lower sectors only (the
   upper arc is usually covered by the eyelid), centered near the pupil.
4. Noise mask: iris disk minus pupil disk, minus reflections, eyelashes and
   the parts above/below fitted eyelid parabolas.

Run over CASIA:  python -m iris.segment [--debug 30] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import RESULTS_DIR

# Radius ranges as fractions of min(h, w). CASIA (280 px): pupil 20-75 px, iris 70-140 px.
PUPIL_R = (0.065, 0.28)
IRIS_R = (0.25, 0.52)
RATIO = (0.15, 0.75)       # pupil radius / iris radius
MIN_IRIS_EDGE = 0.015      # iris edge jump as a fraction of the grey range: below this there is no edge
MIN_VALID_FRACTION = 0.30  # usable fraction of the iris annulus


@dataclass
class Segmentation:
    pupil: tuple[float, float, float] | None
    iris: tuple[float, float, float] | None
    mask: np.ndarray | None  # bool, True = usable iris pixel
    ok: bool
    reason: str = ""
    valid_fraction: float = 0.0
    lids: dict = field(default_factory=dict)  # eyelid curves y(x) as polynomial coefficients
    pupil_assumed: bool = False  # seeded mode only: no pupil edge found, pupil set concentric


def _odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def reflection_mask(gray: np.ndarray) -> np.ndarray:
    """Small, very bright spots (LED reflections), dilated slightly."""
    base = min(gray.shape)
    k = _odd(0.06 * base)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    spread = float(np.percentile(gray, 99) - np.percentile(gray, 1)) or 1.0
    spots = ((tophat > 0.25 * spread) & (gray >= np.percentile(gray, 97))).astype(np.uint8)
    # keep compact blobs only: thin bright gaps between eyelashes are not reflections
    n, labels, stats, _ = cv2.connectedComponentsWithStats(spots, connectivity=8)
    side = 0.05 * base
    keep = np.zeros(n, bool)
    keep[1:] = ((stats[1:, cv2.CC_STAT_WIDTH] <= side) & (stats[1:, cv2.CC_STAT_HEIGHT] <= side)
                & (stats[1:, cv2.CC_STAT_AREA] >= 0.3 * stats[1:, cv2.CC_STAT_WIDTH] * stats[1:, cv2.CC_STAT_HEIGHT]))
    spots = keep[labels].astype(np.uint8)
    d = max(1, round(0.01 * base))
    return cv2.dilate(spots, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0


def _circle_search(img, cx0, cy0, window, r_lo, r_hi, sectors, sigma, step=1.0, inner=0.0):
    """Integro-differential operator: the circle with the largest dark->bright jump.

    Samples the image along circles of every radius in [r_lo, r_hi] for each center
    in a grid of +-window around (cx0, cy0). `sectors` is a list of angle arrays: each
    sector gets its own radial profile, and only its positive (dark->bright) jumps
    count, so a shadow on one side cannot cancel a real edge on the other.
    Samples outside the image repeat the border pixel, which adds no false edge.
    With inner > 0, the innermost local peak of at least inner * max is taken instead of
    the global maximum (the iris edge comes before eyelid/skin edges further out).
    Returns (cx, cy, r, jump) where jump is the mean grey-level increase across the edge.
    """
    h, w = img.shape
    radii = np.arange(r_lo, r_hi + 1e-6, 1.0, dtype=np.float32)
    angles = np.concatenate(sectors).astype(np.float32)
    bounds = np.cumsum([0] + [len(s) for s in sectors])
    dx, dy = radii[:, None] * np.cos(angles)[None, :], radii[:, None] * np.sin(angles)[None, :]
    offsets = np.arange(-window, window + 1e-6, step) if window > 0 else np.array([0.0])
    gk = cv2.getGaussianKernel(_odd(6 * sigma), sigma).ravel()[:, None]
    half = len(gk) // 2
    best = (cx0, cy0, float(r_lo), -np.inf)
    for oy in offsets:
        for ox in offsets:
            cx, cy = cx0 + ox, cy0 + oy
            xs, ys = (cx + dx).astype(np.float32), (cy + dy).astype(np.float32)
            inside = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
            if inside.mean() < 0.25:
                continue
            vals = cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            profiles = np.stack([vals[:, bounds[k]:bounds[k + 1]].mean(axis=1)
                                 for k in range(len(sectors))], axis=1)  # (radii, sectors)
            padded = np.pad(profiles, ((half, half), (0, 0)), mode="edge")
            smooth = cv2.filter2D(padded, -1, gk, borderType=cv2.BORDER_CONSTANT)[half:-half]
            jumps = np.zeros_like(smooth)
            jumps[2:-2] = smooth[4:] - smooth[:-4]  # increase over 4 px, centered
            jump = np.clip(jumps, 0, None).mean(axis=1)
            i = int(np.argmax(jump))
            if inner > 0 and jump[i] > 0:
                peaks = np.flatnonzero((jump[1:-1] >= jump[:-2]) & (jump[1:-1] >= jump[2:])
                                       & (jump[1:-1] >= inner * jump[i])) + 1
                if peaks.size:
                    i = int(peaks[0])
            if jump[i] > best[3]:
                best = (float(cx), float(cy), float(radii[i]), float(jump[i]))
    return best


def find_pupil(img: np.ndarray, within: np.ndarray | None = None, r_range=None):
    """Coarse pupil from the darkest roughly-round blob, then refined. Returns (x, y, r) or None.

    `within` (bool mask) limits the search to a region, e.g. the seeded iris disk;
    `r_range` overrides the radius range in pixels.
    """
    base = min(img.shape)
    r_min, r_max = r_range if r_range is not None else (PUPIL_R[0] * base, PUPIL_R[1] * base)
    vals = img[within] if within is not None else img
    lo, mid = float(np.percentile(vals, 0.5)), float(np.median(vals))
    candidates = []
    for f in (0.08, 0.12, 0.17, 0.23, 0.30, 0.38, 0.46):
        dark = img <= lo + f * (mid - lo)
        if within is not None:
            dark &= within
        dark = dark.astype(np.uint8)
        k = _odd(0.02 * base)  # drop thin eyelashes
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(dark)
        cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)  # fill holes (pupil glow)
        dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
        _, r, _, (x, y) = cv2.minMaxLoc(dist)
        if not (r_min * 0.8 <= r <= r_max):
            continue
        contour = next(c for c in contours if cv2.pointPolygonTest(c, (x, y), False) >= 0)
        area, perim = cv2.contourArea(contour), cv2.arcLength(contour, True)
        excess = area / (np.pi * r * r)              # 1 for a disk, large when merged with lashes
        circularity = 4 * np.pi * area / max(perim * perim, 1e-6)
        candidates.append((excess < 1.6 and circularity > 0.6, r, -excess, x, y))
    if not candidates:
        return None
    round_ones = [c for c in candidates if c[0]]
    best = max(round_ones, key=lambda c: c[1]) if round_ones else max(candidates, key=lambda c: c[2])
    _, r, _, x, y = best
    sigma = max(1.0, 0.006 * base)
    sectors = [np.linspace(0, 2 * np.pi, 64, endpoint=False)]
    cx, cy, rr, jump = _circle_search(img, x, y, max(2.0, 0.25 * r),
                                      max(r_min, 0.8 * r), min(r_max, 1.5 * r + 2), sectors, sigma)
    if jump <= 0:
        return None
    return cx, cy, rr


def _sclera_inside(img, cx, cy, r, pr, sectors) -> bool:
    """True when the band just inside the circle is already sclera-bright on some side,
    i.e. the circle overshoots the real iris edge."""
    h, w = img.shape

    def band(r0, r1, ang):
        rr = np.linspace(r0, r1, 4)[:, None]
        xs, ys = (cx + rr * np.cos(ang)).ravel(), (cy + rr * np.sin(ang)).ravel()
        ok = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
        return float(np.median(img[ys[ok].astype(int), xs[ok].astype(int)])) if ok.sum() > 8 else None

    for ang in sectors:
        r_in = max(1.3 * pr, 0.55 * r)
        inner, near, outer = band(r_in, r_in + 0.1 * r, ang), band(0.85 * r, 0.95 * r, ang), band(1.05 * r, 1.15 * r, ang)
        if None in (inner, near, outer) or outer - inner < 10:
            continue
        if near - inner > 0.5 * (outer - inner):
            return True
    return False


def find_iris(img: np.ndarray, pupil):
    """Iris/sclera boundary near the pupil. Returns (x, y, r, jump, at_limit) or None."""
    base = min(img.shape)
    px, py, pr = pupil
    r_lo = max(IRIS_R[0] * base, pr / RATIO[1])
    r_hi = min(IRIS_R[1] * base, pr / RATIO[0])
    deg = np.deg2rad
    sectors = [np.linspace(deg(-15), deg(30), 24), np.linspace(deg(150), deg(195), 24)]  # right, left
    sigma = max(1.0, 0.01 * base)
    window = max(2.0, 0.04 * base)
    step = max(1.0, window / 4)
    for _ in range(4):
        if r_hi <= r_lo + 2:
            return None
        cx, cy, r, _ = _circle_search(img, px, py, window, r_lo, r_hi, sectors, sigma, step, inner=0.6)
        cx, cy, r, jump = _circle_search(img, cx, cy, step, max(r_lo, r - 3 * step),
                                         min(r_hi, r + 3 * step), sectors, sigma, inner=0.6)
        if not _sclera_inside(img, cx, cy, r, pr, sectors):
            return cx, cy, r, jump, r <= r_lo + 1 or r >= r_hi - 1
        r_hi = 0.92 * r  # overshoot: search again inside
    return None


def find_iris_seeded(img: np.ndarray, seed):
    """Iris boundary near a seed circle (x, y, r), e.g. from face landmarks.

    The radius is searched within +-15% of the seed and the center within 15% of it
    (landmark iris circles are close; a wider range lets the search jump to the skin edge).
    Returns (x, y, r, jump, at_limit) or None.
    """
    base = min(img.shape)
    sx, sy, sr = seed
    r_lo = max(0.85 * sr, 0.15 * base)
    r_hi = min(1.15 * sr, 0.6 * base)
    if r_hi <= r_lo + 2:
        return None
    deg = np.deg2rad
    sectors = [np.linspace(deg(-15), deg(30), 24), np.linspace(deg(150), deg(195), 24)]
    sigma = max(1.0, 0.01 * base)
    window = max(2.0, 0.15 * sr)
    step = max(1.0, window / 4)
    cx, cy, r, _ = _circle_search(img, sx, sy, window, r_lo, r_hi, sectors, sigma, step, inner=0.6)
    cx, cy, r, jump = _circle_search(img, cx, cy, step, max(r_lo, r - 3 * step),
                                     min(r_hi, r + 3 * step), sectors, sigma, inner=0.6)
    return cx, cy, r, jump, r <= r_lo + 1 or r >= r_hi - 1


def _lid_boundary(occl, ix, iy, ir, y_start, upper, run):
    """Eyelid curve from a per-column scan.

    For each column across the iris, walk from y_start (next to the pupil) towards the
    iris edge and stop at the first run of `run` occluded pixels. A robust parabola
    through the stop points is the lid. Returns polynomial coefficients y(x) or None
    when the iris is not occluded on this side.
    """
    h, w = occl.shape
    pts = []
    for x in range(max(0, int(ix - 0.75 * ir)), min(w, int(ix + 0.75 * ir) + 1)):
        half = np.sqrt(max(ir * ir - (x - ix) ** 2, 0.0))
        y_end = int(max(0, iy - half)) if upper else int(min(h - 1, iy + half))
        ys = np.arange(int(y_start), y_end - 1, -1) if upper else np.arange(int(y_start), y_end + 1)
        ys = ys[(ys >= 0) & (ys < h)]
        if len(ys) < run:
            continue
        col = occl[ys, x].astype(np.int32)
        runs = np.convolve(col, np.ones(run, np.int32), mode="valid")
        hit = np.flatnonzero(runs == run)
        pts.append((x, ys[hit[0]] if hit.size else y_end, bool(hit.size)))
    pts = np.array(pts, dtype=np.float64)
    if len(pts) < 10 or pts[:, 2].mean() < 0.25:  # occluded in under a quarter of the columns
        return None
    x, y = pts[:, 0], pts[:, 1]
    keep = np.ones(len(x), bool)
    for _ in range(3):  # robust fit: drop outliers and refit
        coef = np.polyfit(x[keep], y[keep], 2)
        res = np.abs(np.polyval(coef, x) - y)
        keep = res <= 2.5 * np.median(res[keep]) + 2
    # an upper lid curves down at the sides (a >= 0), a lower lid curves up (a <= 0);
    # otherwise fall back to a horizontal line at the median stop point
    if (coef[0] < 0) if upper else (coef[0] > 0) or abs(coef[0]) > 1.0 / ir:
        coef = np.array([0.0, 0.0, float(np.median(y[keep]))])
    return coef


def noise_mask(img: np.ndarray, raw: np.ndarray, refl: np.ndarray, pupil, iris, pupil_assumed: bool = False):
    """Usable iris pixels: annulus minus reflections, eyelids and eyelashes.

    With an assumed pupil the pupil disk is iris-coloured, so the darkest 1% of the
    image stands in for the pupil grey level."""
    h, w = img.shape
    base = min(h, w)
    px, py, pr = pupil
    ix, iy, ir = iris
    yy, xx = np.mgrid[0:h, 0:w]
    annulus = (((xx - ix) ** 2 + (yy - iy) ** 2) <= ir * ir) & (((xx - px) ** 2 + (yy - py) ** 2) > (pr * 1.05) ** 2)
    mask = annulus & ~refl

    pupil_level = (float(np.percentile(img, 1)) if pupil_assumed
                   else float(np.median(img[((xx - px) ** 2 + (yy - py) ** 2) <= (0.7 * pr) ** 2])))
    lower_band = annulus & (yy > py) & ~refl  # least occluded part of the iris
    iris_level = float(np.median(img[lower_band])) if lower_band.any() else float(np.median(img[annulus]))
    hi = float(np.percentile(img, 99))
    lash_t = pupil_level + 0.55 * (iris_level - pupil_level)
    skin_t = iris_level + 0.45 * (hi - iris_level)

    smooth = cv2.GaussianBlur(img, (0, 0), max(1.0, 0.012 * base))
    occl = (smooth < lash_t) | (smooth > skin_t)
    run = max(2, round(0.012 * base))
    lids = {}
    for key, upper, y_start in (("upper", True, py - 1.1 * pr), ("lower", False, py + 1.1 * pr)):
        coef = _lid_boundary(occl, ix, iy, ir, y_start, upper, run)
        if coef is not None:
            lids[key] = coef
            curve = np.polyval(coef, xx)
            mask &= (yy > curve) if upper else (yy < curve)

    # isolated eyelashes / deep shadow: clearly darker than the iris itself
    mask &= raw > lash_t
    return mask, lids


ASSUMED_RATIO = 0.4  # seeded mode: pupil/iris ratio used when no pupil edge is visible


def segment(gray: np.ndarray, seed=None) -> Segmentation:
    """Segment an eye image.

    Without a seed (CASIA), the pupil is found first and the iris around it. With a
    seed circle (x, y, r) for the iris, e.g. from face landmarks on a webcam crop, the
    iris is searched near the seed first and the pupil inside it; when the pupil edge
    is invisible (dark iris in visible light) the pupil is assumed concentric with
    radius ASSUMED_RATIO * r and `pupil_assumed` is set.
    """
    if gray is None or gray.ndim != 2 or min(gray.shape) < 32:
        return Segmentation(None, None, None, False, "bad_image")
    if float(gray.std()) < 5:
        return Segmentation(None, None, None, False, "no_contrast")
    base = min(gray.shape)
    refl = reflection_mask(gray)
    filled = cv2.inpaint(gray, refl.astype(np.uint8), max(2, round(0.01 * base)), cv2.INPAINT_TELEA)
    img = cv2.medianBlur(filled, _odd(0.012 * base)).astype(np.float32)

    # grey opening erases bright features smaller than the kernel (LED ring, halos)
    # but keeps the large dark pupil intact
    k = _odd(0.06 * base)
    raw = cv2.medianBlur(gray, _odd(0.012 * base)).astype(np.float32)  # inpainting leaves a ghost ring
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    assumed = False
    if seed is None:
        pupil = find_pupil(opened)
        if pupil is None:
            return Segmentation(None, None, None, False, "no_pupil")
        res = find_iris(img, pupil)
        if res is None:
            return Segmentation(pupil, None, None, False, "no_iris")
        ix, iy, ir, jump, at_limit = res
    else:
        res = find_iris_seeded(img, seed)
        if res is None:
            return Segmentation(None, None, None, False, "no_iris")
        ix, iy, ir, jump, at_limit = res
        yy, xx = np.mgrid[: gray.shape[0], : gray.shape[1]]
        disk = (xx - ix) ** 2 + (yy - iy) ** 2 <= (0.8 * ir) ** 2
        pupil = find_pupil(opened, within=disk, r_range=(RATIO[0] * ir, 0.65 * ir))
        if pupil is None or np.hypot(ix - pupil[0], iy - pupil[1]) + pupil[2] > ir * 0.95:
            pupil, assumed = (ix, iy, ASSUMED_RATIO * ir), True
    iris = (ix, iy, ir)
    grey_range = float(np.percentile(img, 99) - np.percentile(img, 1)) or 1.0

    def fail(reason):
        return Segmentation(pupil, iris, None, False, reason)

    if jump / grey_range < MIN_IRIS_EDGE:
        return fail("weak_iris_edge")
    if at_limit:
        return fail("iris_radius_at_limit")
    if np.hypot(ix - pupil[0], iy - pupil[1]) + pupil[2] > ir * 0.95:
        return fail("pupil_outside_iris")
    if not RATIO[0] <= pupil[2] / ir <= RATIO[1]:
        return fail("bad_ratio")

    mask, lids = noise_mask(img, gray.astype(np.float32), refl, pupil, iris, assumed)
    frac = float(mask.sum() / (np.pi * (ir * ir - pupil[2] ** 2)))
    if frac < MIN_VALID_FRACTION:
        return Segmentation(pupil, iris, mask, False, "occluded", frac, lids, assumed)
    return Segmentation(pupil, iris, mask, True, "", frac, lids, assumed)


def draw_overlay(gray: np.ndarray, seg: Segmentation) -> np.ndarray:
    """Color debug image: usable mask tinted green, pupil red, iris green, lids blue."""
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if seg.mask is not None:
        tint = out.copy()
        tint[seg.mask] = (0.6 * tint[seg.mask] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
        out = tint
    for name, color in (("pupil", (0, 0, 255)), ("iris", (0, 255, 0))):
        c = getattr(seg, name)
        if c is not None:
            cv2.circle(out, (round(c[0]), round(c[1])), round(c[2]), color, 1, cv2.LINE_AA)
    w = gray.shape[1]
    for coef in seg.lids.values():
        xs = np.arange(w)
        ys = np.polyval(coef, xs)
        pts = np.stack([xs, ys], 1).round().astype(np.int32)
        cv2.polylines(out, [pts], False, (255, 128, 0), 1, cv2.LINE_AA)
    if not seg.ok:
        cv2.putText(out, seg.reason, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return out


INDEX_FIELDS = ["path", "identity", "ok", "reason", "pupil_x", "pupil_y", "pupil_r",
                "iris_x", "iris_y", "iris_r", "valid_fraction"]


def main(argv=None):
    from collections import Counter

    from .config import DATASET_DIR
    from .dataset import iter_samples
    from .io import read_gray, write_image

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--debug", type=int, default=30, help="number of random debug overlays (seeded)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    args = ap.parse_args(argv)

    samples = iter_samples()
    if not samples:
        raise SystemExit(f"No images found under {DATASET_DIR}")
    if args.limit:
        samples = samples[: args.limit]
    rng = np.random.default_rng(0)
    debug_ids = set(rng.choice(len(samples), min(args.debug, len(samples)), replace=False).tolist())

    out_csv = RESULTS_DIR / "segmentation" / "index.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    debug_dir = RESULTS_DIR / "debug"
    reasons = Counter()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(INDEX_FIELDS)
        for i, s in enumerate(samples):
            gray = read_gray(s.path)
            seg = segment(gray)
            reasons[seg.reason or "ok"] += 1
            p = seg.pupil or (np.nan,) * 3
            c = seg.iris or (np.nan,) * 3
            writer.writerow([s.path.relative_to(DATASET_DIR).as_posix(), s.identity, int(seg.ok), seg.reason,
                             *(f"{v:.1f}" for v in p), *(f"{v:.1f}" for v in c), f"{seg.valid_fraction:.3f}"])
            if i in debug_ids or (not seg.ok and args.debug):
                sub = "random" if i in debug_ids else "failed"
                write_image(debug_dir / sub / f"{s.path.stem}.png", draw_overlay(gray, seg))
    n = len(samples)
    print(f"segmented {n} images: ok {reasons['ok']} ({100 * reasons['ok'] / n:.1f}%)")
    for r, k in reasons.most_common():
        if r != "ok":
            print(f"  {r}: {k}")
    print(f"index -> {out_csv}")


if __name__ == "__main__":
    main()
