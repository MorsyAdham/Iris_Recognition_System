"""Build the data and pictures of the "How it works" page (iris/web/explain/).

    python -m iris.explain            # results files + stock photo -> data.js and img/

The page is static and works opened straight from the file, so everything it shows is
written here into `data.js` (a script, since a page opened from disk cannot fetch JSON)
and `img/`. Both are committed: the page then works from a fresh clone, without the
CASIA dataset or the results folder.

Inputs (each optional; a missing one keeps what data.js already holds for it):
- results/eval/iriscode/{metrics,curves}.json   CASIA verification (python -m iris.evaluate)
- results/eval/legacy/metrics.json             the prototype's features, for the before/after
- results/eval/identify_sim.json               open-set simulation (python -m iris.database --simulate)
- results/segmentation/index.csv               segmentation success and iris radii on CASIA
- results/eval/webcam.json                     webcam sessions (python -m iris.session --evaluate --out ...)
- captures/rec/*/*/*.npz                       webcam landmarks (numbers only, for the iris size)

Pictures of the pipeline come from a licensed stock photo (img/stock/portrait.jpg), never
from CASIA (its licence forbids redistribution) or from the people who recorded sessions.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import camera as cam
from . import periocular as peri
from .config import CAPTURES_DIR, RESULTS_DIR
from .encode import WAVELENGTH, log_gabor
from .io import read_color, write_image
from .match import hamming_distance
from .pipeline import make_template
from .segment import draw_overlay

OUT_DIR = Path(__file__).parent / "web" / "explain"
IMG_DIR = OUT_DIR / "img"
STOCK = IMG_DIR / "stock" / "portrait.jpg"
MACRO = IMG_DIR / "stock" / "green-eye.webp"   # close-up of one eye, like a CASIA image
DATA_JS = OUT_DIR / "data.js"
PREFIX = "window.EXPLAIN = "
EVAL = RESULTS_DIR / "eval"
RADIUS_EDGES = list(range(0, 141, 4))   # iris radius histogram bins, pixels
WEBCAM_IRIS_PX = 14.0   # iris radius the "webcam distance" picture is shrunk to


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_existing(path: Path | None = None) -> dict:
    path = path or DATA_JS
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text[len(PREFIX):].rstrip(";")) if text.startswith(PREFIX) else {}


def _hist(values, edges) -> list[int]:
    return np.histogram(np.asarray(values, float), np.asarray(edges, float))[0].tolist()


# ----------------------------------------------------------------------------- numbers

def casia() -> dict | None:
    metrics = _read_json(EVAL / "iriscode" / "metrics.json")
    curves = _read_json(EVAL / "iriscode" / "curves.json")
    if metrics is None or curves is None:
        return None
    out = {"metrics": metrics, "curves": curves, "legacy": _read_json(EVAL / "legacy" / "metrics.json")}
    index = RESULTS_DIR / "segmentation" / "index.csv"
    if index.exists():
        with index.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        radii = [float(r["iris_r"]) for r in rows if r["ok"] == "1"]
        out["segmentation"] = {"images": len(rows), "ok": len(radii),
                               "iris_r_median": float(np.median(radii)),
                               "iris_r_p5_p95": np.percentile(radii, [5, 95]).round(1).tolist()}
        out["iris_r_counts"] = _hist(radii, RADIUS_EDGES)
    return out


def simulation() -> dict | None:
    sim = _read_json(EVAL / "identify_sim.json")
    if sim is None:
        return None
    key = f"{sim['default_threshold']:.3f}"
    return {k: sim[k] for k in ("seed", "subjects", "enrolled_users", "gallery_templates", "default_threshold")} | {
        "at_default": sim["results"][key],
        "sweep": {t: {"single": r["single"], "fused": r["fused"]} for t, r in sim["results"].items()},
    }


def webcam_iris_radii(root: Path = CAPTURES_DIR / "rec") -> list[float]:
    radii = []
    for npz in sorted(root.glob("*/*/*.npz")):
        with np.load(npz) as z:
            for g in cam.eye_geometry(z["landmarks"]).values():
                radii.append(g.radius)
    return radii


def webcam() -> dict | None:
    rep = _read_json(EVAL / "webcam.json")
    if rep is None:
        return None
    edges = np.round(np.arange(0.0, 0.9001, 0.01), 4)
    out = {"sessions": len(rep["sessions"]), "people": len({s.split("/")[0] for s in rep["sessions"]}),
           "enroll_shots": rep["enroll_shots"], "edges": edges.tolist(), "matchers": {}}
    for name, m in rep["matchers"].items():
        used = [v.split("/") for v in m["usable_frames"].values()]
        out["matchers"][name] = {
            "genuine": m["genuine"], "impostor": m["impostor"], "eer": m.get("eer"), "dprime": m.get("dprime"),
            "usable": sum(int(a) for a, _ in used), "frames": sum(int(b) for _, b in used),
            "genuine_counts": _hist(m["distances"]["genuine"], edges),
            "impostor_counts": _hist(m["distances"]["impostor"], edges) if m["distances"]["impostor"] else [],
        }
    radii = webcam_iris_radii()
    if radii:
        out["iris_r_counts"] = _hist(radii, RADIUS_EDGES)
        out["iris_r_median"] = float(np.median(radii))
    return out


def vote_example(root: Path = CAPTURES_DIR / "rec", window: int = 16, votes: int = 3) -> dict | None:
    """A real stretch of frames from a recorded session's analysis, for the K-frame vote chart.

    Each frame becomes "x" (failed the gate), "N" (no registered user close enough) or a
    letter per registered user, in order of first appearance; names and ids are dropped.
    The window with the most variety (kinds of answer plus decision changes) is kept."""
    best, best_score = None, -1
    for path in sorted(root.glob("*/*/analysis.json")):
        rep = json.loads(path.read_text(encoding="utf-8"))
        for name in ("iris", "eye", "face"):
            m = rep.get("matchers", {}).get(name)
            if not m:
                continue
            tl = m["timeline"]
            for start in range(0, max(1, len(tl) - window + 1)):
                part = tl[start:start + window]
                if len(part) < window:
                    continue
                letters, frames = {}, []
                for f in part:
                    if not f["usable"]:
                        frames.append("x")
                    elif f["user"] is None:
                        frames.append("N")
                    else:
                        frames.append(letters.setdefault(f["user"], "ABCDEFG"[len(letters)]))
                shown, run, current = [], [], None
                for a in frames:
                    if a != "x":
                        run = (run + [a])[-votes:]
                        if len(run) == votes and len(set(run)) == 1:
                            current = a
                    shown.append(current)
                score = len(set(frames)) + 2 * sum(1 for i in range(1, len(shown)) if shown[i] != shown[i - 1])
                if shown[-1] is None:
                    score -= 3
                if score > best_score:
                    best, best_score = {"frames": frames, "shown": shown, "matcher": name, "votes": votes,
                                        "seconds": round(part[-1]["t"] - part[0]["t"], 1)}, score
    return best


# ----------------------------------------------------------------------------- pictures

def _png(name: str, img: np.ndarray) -> str:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    path = IMG_DIR / name
    if path.suffix == ".jpg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        buf.tofile(str(path))
    else:
        write_image(path, img)
    return f"img/{name}"


def _code_image(tpl, scale: int = 3) -> np.ndarray:
    """Iris code as a picture: each sample's two bits side by side, invalid bits in mid grey."""
    rows, cols, _ = tpl.code.shape
    img = np.where(tpl.code, 235, 20).astype(np.uint8)
    img[~tpl.mask] = 128
    img = img.reshape(rows, cols * 2)
    return cv2.resize(img, (cols * 2 * scale // 2, rows * scale * 2), interpolation=cv2.INTER_NEAREST)


def _landmark_frame(frame: np.ndarray, lm: np.ndarray, geoms) -> np.ndarray:
    out = frame.copy()
    for x, y in lm[:468:3]:
        cv2.circle(out, (round(x), round(y)), 2, (240, 240, 240), -1, cv2.LINE_AA)
    for g in geoms.values():
        cv2.polylines(out, [np.round(g.contour).astype(np.int32)], True, (60, 200, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (round(g.center[0]), round(g.center[1])), round(g.radius), (60, 200, 255), 2, cv2.LINE_AA)
    return out


def _face_crop(img: np.ndarray, lm: np.ndarray, pad: float = 0.25, size: int = 900) -> np.ndarray:
    """Square crop around the face landmarks, resized to size x size."""
    x0, y0 = lm.min(axis=0)
    x1, y1 = lm.max(axis=0)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    f = size / side
    m = np.array([[f, 0, size / 2 - f * cx], [0, f, size / 2 - f * cy]])
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def timings(frame: np.ndarray, tracker, repeats: int = 15, gallery: int = 100) -> dict:
    """Median milliseconds of each pipeline stage on one frame (this machine, one core)."""
    from .encode import encode
    from .match import hamming_packed, pack_code
    from .normalize import normalize
    from .segment import segment
    from .pipeline import enhance

    def ms(fn):
        out, times = None, []
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000)
        return out, float(np.median(times))

    lm, t_lm = ms(lambda: tracker.detect(frame))
    geom = cam.eye_geometry(lm)["L"]

    def crop_gate():
        crop, factor = cam.crop_eye(frame, geom.center, geom.radius)
        cam.quality(geom, cam.native_sharpness(frame, geom), None, check_motion=False)
        return cam.to_gray(crop), factor
    (gray, factor), t_crop = ms(crop_gate)
    seed = (cam.CROP_SIZE / 2, cam.CROP_SIZE / 2, geom.radius * factor)
    seg, t_seg = ms(lambda: segment(gray, seed))
    img = enhance(gray)
    (strip, smask), t_norm = ms(lambda: normalize(img, seg.pupil, seg.iris, seg.mask))
    tpl, t_enc = ms(lambda: encode(strip, smask))
    codes = np.repeat(pack_code(tpl.code)[None], gallery, 0)
    masks = np.repeat(pack_code(tpl.mask)[None], gallery, 0)
    _, t_match = ms(lambda: hamming_packed(codes, masks, codes, masks, 8))
    return {"landmarks": t_lm, "crop_gate": t_crop, "segment": t_seg, "unwrap": t_norm, "encode": t_enc,
            "match": t_match, "gallery": gallery}


def _search_band(cap) -> np.ndarray:
    """The seeded search: landmark circle, the +-15 % band searched, the circles found."""
    out = cv2.cvtColor(cap.gray, cv2.COLOR_GRAY2BGR)
    sx, sy, sr = cap.seed
    band = out.copy()
    cv2.circle(band, (round(sx), round(sy)), round(sr * 1.15), (60, 200, 255), -1)
    cv2.circle(band, (round(sx), round(sy)), round(sr * 0.85), (0, 0, 0), -1)
    ring = cv2.circle(np.zeros(out.shape[:2], np.uint8), (round(sx), round(sy)), round(sr * 1.15), 1, -1)
    cv2.circle(ring, (round(sx), round(sy)), round(sr * 0.85), 0, -1)
    out[ring > 0] = (0.65 * out[ring > 0] + 0.35 * band[ring > 0]).astype(np.uint8)
    if cap.seg is not None and cap.seg.iris is not None:
        ix, iy, ir = cap.seg.iris
        cv2.circle(out, (round(ix), round(iy)), round(ir), (80, 220, 80), 2, cv2.LINE_AA)
    if cap.seg is not None and cap.seg.pupil is not None:
        px, py, pr = cap.seg.pupil
        cv2.circle(out, (round(px), round(py)), round(pr), (70, 70, 240), 2, cv2.LINE_AA)
    return out


def pictures(stock: Path = STOCK) -> dict:
    frame = read_color(stock)
    tracker = cam.FaceTracker()
    try:
        lm = tracker.detect(frame)
        times = timings(frame, tracker) if lm is not None else None
    finally:
        tracker.close()
    if lm is None:
        raise RuntimeError(f"no face found in {stock}")
    geoms = cam.eye_geometry(lm)
    caps = cam.process_frame(frame, lm, check_motion=False)
    pics: dict = {"frame": _png("pipe-frame.jpg", cv2.resize(frame, None, fx=0.75, fy=0.75)),
                  "landmarks": _png("pipe-landmarks.jpg", _face_crop(_landmark_frame(frame, lm, geoms), lm)),
                  "frame_size": list(frame.shape[1::-1]), "timings_ms": times, "eyes": {}}
    for eye, cap in caps.items():
        e = {"scores": {k: (None if v is None else round(float(v), 3)) for k, v in cap.scores.items()},
             "failed": cap.failed, "good": cap.good,
             "crop": _png(f"pipe-crop-{eye}.jpg", cap.crop),
             "gray": _png(f"pipe-gray-{eye}.png", cap.gray),
             "search": _png(f"pipe-search-{eye}.png", _search_band(cap))}
        if cap.seg is not None and cap.seg.ok:
            e["seg"] = _png(f"pipe-seg-{eye}.png", draw_overlay(cap.gray, cap.seg))
            e["valid_fraction"] = round(float(cap.seg.valid_fraction), 3)
            e["iris_crop_px"] = round(float(cap.seg.iris[2]), 1)
            e["pupil_crop_px"] = round(float(cap.seg.pupil[2]), 1)
        if cap.strip is not None:
            strip = np.clip(cap.strip, 0, 255).astype(np.uint8)
            e["strip"] = _png(f"pipe-strip-{eye}.png", cv2.resize(strip, (1024, 128), interpolation=cv2.INTER_CUBIC))
        if cap.template is not None:
            e["code"] = _png(f"pipe-code-{eye}.png", _code_image(cap.template))
            e["code_bits"] = int(cap.template.code.size)
            e["code_valid"] = round(float(cap.template.mask.mean()), 3)
        crop, mask = peri.align(frame, lm, eye, with_mask=True)
        filled, _ = peri.masked_crop(frame, lm, eye)
        e["region"] = _png(f"pipe-region-{eye}.png", cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        e["region_masked"] = _png(f"pipe-region-masked-{eye}.png",
                                  cv2.resize(filled, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        lbp = peri.lbp_codes(filled)
        lbp = np.round(lbp.astype(np.float32) * (255.0 / max(1, int(lbp.max())))).astype(np.uint8)
        e["lbp"] = _png(f"pipe-lbp-{eye}.png", cv2.resize(lbp, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        pics["eyes"][eye] = e

    # The same eye as a laptop webcam sees it at arm's length: the photo shrunk until
    # the iris radius is the webcam's, then run through the same steps.
    r_eye = max(caps, key=lambda k: caps[k].scores["iris_px"])
    scale = WEBCAM_IRIS_PX / caps[r_eye].scores["iris_px"]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_lm = lm * scale
    small_caps = cam.process_frame(small, small_lm, check_motion=False)
    sc = small_caps[r_eye]
    g = cam.eye_geometry(small_lm)[r_eye]
    native = round(cam.CROP_SCALE * g.radius)
    tiny, _ = cam.crop_eye(small, g.center, g.radius, size=native)
    pics["webcam"] = {
        "eye": r_eye, "iris_px": round(float(sc.scores["iris_px"]), 1), "scale": round(scale, 3),
        "native": _png("webcam-native.png", cv2.resize(tiny, (280, 280), interpolation=cv2.INTER_NEAREST)),
        "crop": _png("webcam-crop.jpg", sc.crop),
        "failed": sc.failed,
    }
    if sc.strip is not None:
        strip = np.clip(sc.strip, 0, 255).astype(np.uint8)
        pics["webcam"]["strip"] = _png("webcam-strip.png", cv2.resize(strip, (1024, 128), interpolation=cv2.INTER_CUBIC))
    if sc.seg is not None and sc.seg.ok:
        pics["webcam"]["seg"] = _png("webcam-seg.png", draw_overlay(sc.gray, sc.seg))

    # Matching: distance against rotation for the same eye seen twice (full size and the
    # photo taken again at 80 %) and for the other eye, which is a different iris.
    far = cam.process_frame(cv2.resize(frame, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA), lm * 0.8,
                            check_motion=False)
    a = caps[r_eye].template
    other = "L" if r_eye == "R" else "R"
    shifts = list(range(-8, 9))
    curves = {}
    for label, b in (("same", far[r_eye].template), ("other", caps[other].template)):
        if a is None or b is None:
            continue
        curves[label] = [round(hamming_distance(a.code, a.mask, np.roll(b.code, s, axis=1),
                                                np.roll(b.mask, s, axis=1))[0], 4) for s in shifts]
    pics["shift"] = {"shifts": shifts, "curves": curves, "eye": r_eye}
    return pics


def macro_pictures(path: Path = MACRO, side: int = 320) -> dict | None:
    """A close-up eye through the CASIA path (no landmarks, unseeded segmentation)."""
    from .encode import encode
    from .normalize import normalize, rubber_sheet_maps
    from .pipeline import enhance
    from .segment import segment

    img = read_color(path)
    if img is None:
        return None
    color = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    gray = cam.to_gray(color)
    seg = segment(gray)
    if not seg.ok:
        print(f"macro: segmentation failed ({seg.reason})")
        return None
    strip, smask = normalize(enhance(gray), seg.pupil, seg.iris, seg.mask)
    tpl = encode(strip, smask)
    # the rubber-sheet grid: rings of constant r and spokes of constant angle
    big = 3
    grid = cv2.resize(color, None, fx=big, fy=big, interpolation=cv2.INTER_CUBIC)
    mx, my = rubber_sheet_maps(seg.pupil, seg.iris, (8, 48))
    for i in range(mx.shape[0]):
        pts = np.stack([mx[i], my[i]], 1) * big
        cv2.polylines(grid, [np.round(pts).astype(np.int32)], True, (240, 240, 240), 2, cv2.LINE_AA)
    for j in range(mx.shape[1]):
        p0 = (round(float(mx[0, j]) * big), round(float(my[0, j]) * big))
        p1 = (round(float(mx[-1, j]) * big), round(float(my[-1, j]) * big))
        cv2.line(grid, p0, p1, (240, 240, 240), 2, cv2.LINE_AA)
    strip8 = np.clip(strip, 0, 255).astype(np.uint8)
    shown = cv2.cvtColor(strip8, cv2.COLOR_GRAY2BGR)
    shown[~smask] = (0.45 * shown[~smask] + 0.55 * np.array([201, 199, 248])).astype(np.uint8)  # pink = masked
    return {
        "seg": _png("macro-seg.png", cv2.resize(draw_overlay(gray, seg), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)),
        "grid": _png("macro-grid.jpg", grid),
        "strip": _png("macro-strip.png", cv2.resize(strip8, (1024, 128), interpolation=cv2.INTER_CUBIC)),
        "strip_masked": _png("macro-strip-mask.png", cv2.resize(shown, (1024, 128), interpolation=cv2.INTER_NEAREST)),
        "code": _png("macro-code.png", _code_image(tpl, 4)),
        "pupil_r": round(float(seg.pupil[2]), 1), "iris_r": round(float(seg.iris[2]), 1), "side": side,
        "valid_fraction": round(float(seg.valid_fraction), 3), "code_valid": round(float(tpl.mask.mean()), 3),
        "code_shape": list(tpl.code.shape), "code_bits": int(tpl.code.size),
    }


def filter_curves(n: int = 512) -> dict:
    """The log-Gabor filter: transfer function and its real/imaginary impulse response."""
    g = log_gabor(n)
    f = np.fft.fftfreq(n)
    keep = (f > 0) & (f < 0.2)
    h = np.fft.fftshift(np.fft.ifft(g))
    mid = n // 2
    span = int(WAVELENGTH * 2.5)
    h = h[mid - span: mid + span + 1]
    h = h / np.abs(h).max()
    return {"wavelength": WAVELENGTH, "freq": f[keep].round(5).tolist(), "gain": g[keep].round(5).tolist(),
            "real": h.real.round(4).tolist(), "imag": h.imag.round(4).tolist()}


# ----------------------------------------------------------------------------- main

def build(with_pictures: bool = True) -> dict:
    data = load_existing()
    for key, fn in (("casia", casia), ("simulation", simulation), ("webcam", webcam)):
        value = fn()
        if value is not None:
            data[key] = value
        elif key not in data:
            print(f"{key}: no results found; that part of the page stays empty")
    vote = vote_example()
    if vote is not None:
        data["vote_example"] = vote
    data["filter"] = filter_curves()
    from .normalize import STRIP_SHAPE
    data["strip_rows"], data["strip_cols"] = STRIP_SHAPE
    data["radius_edges"] = RADIUS_EDGES
    data["gate"] = {"min_iris_px": cam.MIN_IRIS_PX, "min_sharpness": cam.MIN_SHARPNESS,
                    "min_openness": cam.MIN_OPENNESS, "max_motion": cam.MAX_MOTION, "crop_scale": cam.CROP_SCALE,
                    "crop_size": cam.CROP_SIZE}
    data["matching"] = {"max_shift": 8, "threshold": 0.40, "votes": 3}
    if with_pictures and STOCK.exists():
        data["pictures"] = pictures()
    if with_pictures and MACRO.exists():
        data["macro"] = macro_pictures()
    data["built"] = time.strftime("%Y-%m-%d")
    DATA_JS.write_text(PREFIX + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    return data


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-pictures", action="store_true", help="numbers only (no face model needed)")
    args = ap.parse_args(argv)
    data = build(not args.no_pictures)
    print(f"wrote {DATA_JS} ({DATA_JS.stat().st_size // 1024} KB) with: {', '.join(sorted(data))}")


if __name__ == "__main__":
    main()
