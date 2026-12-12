"""Record webcam sessions for offline experiments: face crop + landmarks per usable frame.

    python -m iris.record --label adham              # 60 s; files go to captures/rec/<label>/<time>/
    options: --seconds S, --camera N, --rate R (frames saved per second, default 4)

Each saved frame is a lossless PNG of the face at the camera's full resolution
(landmark box plus a 25% margin) and an .npz with the 478 landmarks in that crop's
coordinates. Every eye crop, iris template and eye-region descriptor can then be
recomputed offline from the same frames. A frame is saved when a face is found and
both eyes are open (the iris gate is not required).
"""
from __future__ import annotations

import argparse
import re
import time

import cv2
import numpy as np

from . import camera as cam
from .config import CAPTURES_DIR
from .io import write_image

REC_DIR = CAPTURES_DIR / "rec"
MARGIN = 0.25


def face_box(landmarks: np.ndarray, shape, margin: float = MARGIN) -> tuple[int, int, int, int]:
    (x0, y0), (x1, y1) = landmarks.min(axis=0), landmarks.max(axis=0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    h, w = shape[:2]
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1))


def save_frame(out, k: int, frame: np.ndarray, landmarks: np.ndarray, t: float) -> None:
    """Write frame number k of a session: the face crop (PNG) and its landmarks (.npz)."""
    x0, y0, x1, y1 = face_box(landmarks, frame.shape)
    stem = out / f"{k:04d}"
    write_image(stem.with_suffix(".png"), frame[y0:y1, x0:x1])
    np.savez_compressed(stem.with_suffix(".npz"), landmarks=landmarks - np.array([x0, y0], np.float32),
                        frame_size=np.array(frame.shape[:2]), t=t)


def usable(landmarks: np.ndarray) -> bool:
    """A frame is recorded when both eyes are open."""
    return min(g.openness for g in cam.eye_geometry(landmarks).values()) >= cam.MIN_OPENNESS


def check_label(label: str) -> str:
    if not re.fullmatch(r"[\w-]{1,40}", label or ""):
        raise ValueError("label: 1-40 letters, digits, - and _ only")
    return label


def record(label: str, seconds: float = 60, index: int | None = None, rate: float = 4.0) -> dict:
    try:
        check_label(label)
    except ValueError as exc:
        raise SystemExit(str(exc))
    idx = cam.camera_index(index)
    if idx is None:
        raise SystemExit("no working camera found (set --camera or IRIS_CAMERA)")
    out = REC_DIR / label / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    tracker = cam.FaceTracker()
    saved, frames, last_save, last_n = 0, 0, 0.0, -1
    print(f"camera {idx}: recording {label} for {seconds:.0f} s into {out}")
    t0 = time.monotonic()
    with cam.Camera(idx) as camera:
        while time.monotonic() - t0 < seconds:
            frame, n = camera.latest()
            if frame is None or n == last_n:
                time.sleep(0.003)
                continue
            last_n, frames = n, frames + 1
            landmarks = tracker.detect(frame)
            now = time.monotonic()
            if landmarks is None or now - last_save < 1.0 / rate:
                continue
            if not usable(landmarks):
                continue
            save_frame(out, saved, frame, landmarks, now - t0)
            saved, last_save = saved + 1, now
            if saved % 20 == 0:
                print(f"  {saved} frames saved")
    tracker.close()
    return {"label": label, "camera": idx, "seconds": round(time.monotonic() - t0, 1),
            "frames": frames, "saved": saved, "folder": str(out)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="who is in front of the camera (one word)")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--rate", type=float, default=4.0, help="frames saved per second")
    args = ap.parse_args(argv)
    for k, v in record(args.label, args.seconds, args.camera, args.rate).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
