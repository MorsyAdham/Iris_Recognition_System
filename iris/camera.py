"""Live camera pipeline: webcam frame -> face landmarks -> quality-checked eye crops -> templates.

    python -m iris.camera --debug                 # live window with crops, overlays and scores
    python -m iris.camera --seconds 30 --save     # headless: report good captures per second
    options: --camera N (default: auto-detect, or the IRIS_CAMERA variable), --gray red|luma

Steps for each frame:
1. MediaPipe Face Landmarker (478 points, iris included) runs on a downscaled copy.
2. For each eye, a square around the landmark iris circle is cut from the full frame
   (side = CROP_SCALE x iris radius, so the iris sits where `segment()` expects it) and
   resized to CROP_SIZE.
3. Quality gate: iris radius in pixels, sharpness (Laplacian variance), eye openness
   (lid gap / eye width) and motion (iris movement since the last frame).
4. Eyes that pass are segmented with the landmark circle as a seed and encoded.

`Voter` turns per-frame identifications into a decision after K consistent good frames.
The model file is downloaded on first run into models/ (gitignored).
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import CAMERA_INDEX, CAPTURES_DIR, MODELS_DIR

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = MODELS_DIR / "face_landmarker.task"

DETECT_WIDTH = 640    # the landmarker runs on a copy this wide; crops come from the full frame
CROP_SCALE = 2.6      # crop side / iris radius: the iris radius is then ~0.38 of the crop (segment() range 0.25-0.52)
CROP_SIZE = 280       # crop side after resizing (CASIA images are 280 px high)
GRAY_MODE = "red"     # red channel or luminance; see CHANGES.md S6 for the experiment

# Quality gate
MAX_FACES = 4          # faces tracked and identified at once
MIN_IRIS_PX = 12.0    # iris radius in the full frame
MIN_SHARPNESS = 60.0  # Laplacian variance of the eye crop at native resolution (no resizing)
MIN_OPENNESS = 0.20   # lid gap / eye width
MAX_MOTION = 0.12     # iris center movement since the last frame / iris radius

# MediaPipe face mesh indices, by the subject's anatomical eye (CASIA naming: L, R).
# In an unmirrored frame the subject's right eye is on the image's left.
EYE_LANDMARKS = {
    "R": {"iris": (468, 469, 470, 471, 472), "corners": (33, 133), "lids": (159, 145),
          "contour": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)},
    "L": {"iris": (473, 474, 475, 476, 477), "corners": (362, 263), "lids": (386, 374),
          "contour": (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)},
}
LID_MARGIN = 0.08     # the eye-opening polygon is eroded by this fraction of the iris radius (lashes)


# ----------------------------------------------------------------------------- camera

def _backend() -> int:
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a camera at the highest resolution it offers."""
    cap = cv2.VideoCapture(index, _backend())
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    return cap


def is_live_frame(frame: np.ndarray | None) -> bool:
    """False for missing or near-uniform frames (virtual cameras showing a placeholder)."""
    if frame is None or frame.size == 0:
        return False
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return float(small.std()) > 12.0 and float(small.mean()) > 15.0


def find_camera(max_index: int = 5, warmup: int = 10) -> int | None:
    """Index of the working camera with the largest frame, skipping blank virtual cameras."""
    best, best_area = None, 0
    for i in range(max_index):
        cap = open_camera(i)
        if not cap.isOpened():
            cap.release()
            continue
        frame = None
        for _ in range(warmup):
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        if is_live_frame(frame) and frame.shape[0] * frame.shape[1] > best_area:
            best, best_area = i, frame.shape[0] * frame.shape[1]
    return best


def camera_index(requested: int | None = None) -> int | None:
    """--camera option, then IRIS_CAMERA, then iris.config.CAMERA_INDEX, then auto-detect."""
    for value in (requested, os.environ.get("IRIS_CAMERA"), CAMERA_INDEX):
        if value is not None and str(value).strip() != "":
            return int(value)
    return find_camera()


class Camera:
    """Background capture thread that always holds the newest frame."""

    def __init__(self, index: int):
        self.index = index
        self.cap = open_camera(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        self._frame, self._t, self._n = None, 0.0, 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._t, self._n = frame, time.monotonic(), self._n + 1

    def start(self) -> "Camera":
        self._thread.start()
        return self

    def latest(self) -> tuple[np.ndarray | None, int]:
        """(newest frame, its sequence number); the number changes only for a new frame."""
        with self._lock:
            return self._frame, self._n

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


class DemoSource:
    """Plays a still photo or a video file in place of the webcam (same latest()/stop() as Camera).

    A photo is served as a new frame `fps` times a second; a video loops. Used for
    demonstrations and screenshots, so no real person has to sit in front of the camera."""

    def __init__(self, path: Path | str, fps: float = 15.0):
        from .io import read_color
        self.path, self.period = Path(path), 1.0 / fps
        self._still = None
        self._cap = None
        if self.path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            self._still = read_color(self.path)
            if self._still is None:
                raise RuntimeError(f"cannot read demo image {self.path}")
        else:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"cannot open demo video {self.path}")
        self._frame, self._n, self._next = None, 0, 0.0
        self._lock = threading.Lock()

    def start(self) -> "DemoSource":
        return self

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            now = time.monotonic()
            if now >= self._next:
                self._next = now + self.period
                if self._still is not None:
                    self._frame = self._still
                else:
                    ok, frame = self._cap.read()
                    if not ok:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = self._cap.read()
                    if ok:
                        self._frame = frame
                self._n += 1
            return self._frame, self._n

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


# ----------------------------------------------------------------------------- landmarks

def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Download the Face Landmarker model on first use."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"downloading {MODEL_URL} -> {path}")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


class FaceTracker:
    """MediaPipe Face Landmarker. detect() returns (478, 2) pixel coordinates or None.

    video=True (the camera) tracks the face from frame to frame; video=False detects
    afresh in every image (uploaded photos, which are unrelated to each other)."""

    def __init__(self, model_path: Path | None = None, video: bool = True, max_faces: int = MAX_FACES):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path or MODEL_PATH))),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE, num_faces=max_faces,
            min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._video = video
        self._last_ms = -1

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """The largest face, or None."""
        faces = self.detect_all(frame_bgr)
        return faces[0] if faces else None

    def detect_all(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        """Every face found, largest first, as (478, 2) pixel coordinates."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, DETECT_WIDTH / w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            ms = max(self._last_ms + 1, int(time.monotonic() * 1000))
            self._last_ms = ms
            result = self._landmarker.detect_for_video(image, ms)
        else:
            result = self._landmarker.detect(image)
        faces = [np.array([(p.x * w, p.y * h) for p in f], dtype=np.float32)
                 for f in (result.face_landmarks or []) if len(f) >= 478]
        return sorted(faces, key=lambda lm: -float(np.ptp(lm[:, 0])))

    def close(self) -> None:
        self._landmarker.close()


# ----------------------------------------------------------------------------- eye crops

@dataclass
class EyeGeometry:
    eye: str                      # "L" or "R", the subject's anatomical eye
    center: tuple[float, float]   # iris center in the frame
    radius: float                 # iris radius in the frame
    openness: float               # lid gap / eye width
    contour: np.ndarray | None = None  # eye-opening polygon (eyelid margins) in the frame


def eye_geometry(landmarks: np.ndarray) -> dict[str, EyeGeometry]:
    out = {}
    for eye, idx in EYE_LANDMARKS.items():
        iris = landmarks[list(idx["iris"])]
        center = iris[0]
        radius = float(np.linalg.norm(iris[1:] - center, axis=1).mean())
        c0, c1 = landmarks[list(idx["corners"])]
        l0, l1 = landmarks[list(idx["lids"])]
        width = float(np.linalg.norm(c1 - c0)) or 1e-6
        out[eye] = EyeGeometry(eye, (float(center[0]), float(center[1])), radius,
                               float(np.linalg.norm(l1 - l0)) / width, landmarks[list(idx["contour"])])
    return out


def crop_eye(frame: np.ndarray, center, radius: float, scale: float = CROP_SCALE, size: int = CROP_SIZE):
    """Square crop of side scale*radius around center, resized to size x size.

    Parts outside the frame are filled by replicating the border. Returns
    (crop, factor) where factor = size / (crop side in frame pixels); the iris circle
    in crop coordinates is then (size/2, size/2, radius * factor).
    """
    side = scale * radius
    factor = size / side
    # affine map: frame -> crop, centered on the iris
    m = np.array([[factor, 0, size / 2 - factor * center[0]],
                  [0, factor, size / 2 - factor * center[1]]], dtype=np.float64)
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    crop = cv2.warpAffine(frame, m, (size, size), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    return crop, factor


def eye_region(geom: EyeGeometry, factor: float, size: int = CROP_SIZE) -> np.ndarray | None:
    """Bool mask of the eye opening (inside the eyelid contour) in crop coordinates."""
    if geom.contour is None:
        return None
    pts = (geom.contour - np.array(geom.center)) * factor + size / 2
    region = np.zeros((size, size), np.uint8)
    cv2.fillPoly(region, [np.round(pts).astype(np.int32)], 1)
    k = max(1, round(2 * LID_MARGIN * geom.radius * factor)) | 1
    region = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return region.astype(bool)


def to_gray(bgr: np.ndarray, mode: str = GRAY_MODE) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    if mode == "red":
        return bgr[:, :, 2].copy()
    if mode == "luma":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unknown gray mode {mode!r}")


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class EyeCapture:
    eye: str
    geometry: EyeGeometry
    crop: np.ndarray                  # BGR, CROP_SIZE square
    gray: np.ndarray
    seed: tuple[float, float, float]  # iris circle in crop coordinates
    scores: dict
    failed: list[str]                 # quality checks that failed (empty = passed the gate)
    seg: object = None                # Segmentation when the gate passed
    strip: np.ndarray | None = None
    template: object = None           # Template when segmentation and encoding worked

    @property
    def good(self) -> bool:
        from .database import is_good
        return not self.failed and self.template is not None and is_good(self.template)


def native_sharpness(frame: np.ndarray, geom: EyeGeometry, gray_mode: str = GRAY_MODE) -> float:
    """Laplacian variance of the eye crop at the frame's own resolution.

    Measured before resizing, since upscaling a small crop smooths it and would make
    every webcam eye look blurred."""
    side = max(16, round(CROP_SCALE * geom.radius))
    crop, _ = crop_eye(frame, geom.center, geom.radius, size=side)
    return sharpness(to_gray(crop, gray_mode))


def quality(geom: EyeGeometry, sharp: float, previous: EyeGeometry | None,
            check_motion: bool = True) -> tuple[dict, list[str]]:
    """Gate scores and the list of failed checks.

    check_motion=False skips the motion check: recorded frames are a quarter second
    apart, so their frame-to-frame movement says nothing about motion blur."""
    motion = (float(np.hypot(geom.center[0] - previous.center[0], geom.center[1] - previous.center[1]))
              / max(geom.radius, 1e-6)) if previous is not None else None
    scores = {"iris_px": geom.radius, "sharpness": sharp, "openness": geom.openness, "motion": motion}
    failed = []
    if geom.radius < MIN_IRIS_PX:
        failed.append("too_far")
    if scores["sharpness"] < MIN_SHARPNESS:
        failed.append("blurry")
    if geom.openness < MIN_OPENNESS:
        failed.append("eye_closed")
    if check_motion and (motion is None or motion > MAX_MOTION):
        failed.append("moving")
    return scores, failed


def process_frame(frame: np.ndarray, landmarks: np.ndarray, previous: dict[str, EyeGeometry] | None = None,
                  gray_mode: str = GRAY_MODE, encode: bool = True,
                  check_motion: bool = True) -> dict[str, EyeCapture]:
    """Both eyes of one frame: crop, gate and (if the gate passes) segment + encode."""
    from .pipeline import make_template

    out = {}
    for eye, geom in eye_geometry(landmarks).items():
        crop, factor = crop_eye(frame, geom.center, geom.radius)
        gray = to_gray(crop, gray_mode)
        seed = (CROP_SIZE / 2, CROP_SIZE / 2, geom.radius * factor)
        scores, failed = quality(geom, native_sharpness(frame, geom, gray_mode), (previous or {}).get(eye),
                                 check_motion)
        cap = EyeCapture(eye, geom, crop, gray, seed, scores, failed)
        if not failed and encode:
            cap.seg, cap.strip, _, cap.template = make_template(gray, seed=seed, region=eye_region(geom, factor))
            if cap.template is None:
                cap.failed.append(f"seg:{cap.seg.reason}")
        out[eye] = cap
    return out


# ----------------------------------------------------------------------------- voting

@dataclass
class Decision:
    user: object | None   # User, or None for "unknown"
    distance: float
    votes: int


@dataclass
class Voter:
    """Decide only after K consecutive good frames agree on the same user (or on unknown).

    add() takes a database Identification for one good frame and returns a Decision once
    the last K agree, else None. Frames without a good eye do not vote; reset() clears
    the history (call it when the face is lost for a while).
    """
    k: int = 3
    history: deque = field(default_factory=deque)

    def add(self, ident) -> Decision | None:
        key = ident.user.id if ident.user is not None else None
        self.history.append((key, ident))
        while len(self.history) > self.k:
            self.history.popleft()
        if len(self.history) < self.k or any(h[0] != key for h in self.history):
            return None
        dists = [h[1].distance for h in self.history if np.isfinite(h[1].distance)]
        return Decision(ident.user, float(np.mean(dists)) if dists else float("inf"), self.k)

    def reset(self) -> None:
        self.history.clear()


# ----------------------------------------------------------------------------- live loop

FACE_LOST_S = 2.0   # the vote is cleared when no face was seen for this long
HINT_ORDER = ("too_far", "eye_closed", "blurry", "moving")


def guidance(caps: dict[str, EyeCapture]) -> str | None:
    """The one thing the person should change, or None when an eye passed the gate."""
    if not caps:
        return "no_face"
    if any(not c.failed for c in caps.values()):
        return None
    if min(c.scores["iris_px"] for c in caps.values()) < MIN_IRIS_PX:
        return "too_far"
    failed = {r for c in caps.values() for r in c.failed}
    return next((r for r in HINT_ORDER if r in failed), "hold_still")


@dataclass
class Step:
    """What one face in one camera frame produced."""
    landmarks: np.ndarray | None
    caps: dict[str, EyeCapture]
    good: dict[str, EyeCapture]
    ident: object = None          # database Identification for this frame (good frames only)
    decision: Decision | None = None
    hint: str | None = None
    face_lost: bool = False       # True once no face was seen for FACE_LOST_S
    track: int = 0                # which tracked face (Tracks) this is


def face_extent(landmarks: np.ndarray) -> tuple[float, float, float]:
    """Center x, center y and width of a face's landmarks."""
    (x0, y0), (x1, y1) = landmarks.min(axis=0), landmarks.max(axis=0)
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 1.0)


@dataclass
class Track:
    """One face followed from frame to frame, with its own vote."""
    id: int
    center: tuple[float, float]
    width: float
    last_seen: float
    voter: Voter
    previous: dict[str, EyeGeometry] | None = None   # eye geometry of its last frame (motion check)


class Tracks:
    """Follows several faces: each face of a frame joins the nearest track whose face center
    moved less than MAX_JUMP face widths, else it starts a new one. A track unseen for
    FACE_LOST_S is dropped (with its vote)."""
    MAX_JUMP = 0.6

    def __init__(self, votes: int = 3, lost_s: float = FACE_LOST_S):
        self.votes, self.lost_s = votes, lost_s
        self.tracks: dict[int, Track] = {}
        self._next = 1

    def update(self, faces: list[np.ndarray], now: float) -> list[tuple[Track, np.ndarray]]:
        """(track, landmarks) for each face, in the order given; expires lost tracks."""
        ext = [face_extent(lm) for lm in faces]
        pairs = sorted(((np.hypot(cx - t.center[0], cy - t.center[1]) / max(t.width, w), i, t.id)
                        for i, (cx, cy, w) in enumerate(ext) for t in self.tracks.values()), key=lambda p: p[0])
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for d, i, tid in pairs:
            if d <= self.MAX_JUMP and i not in assigned and tid not in used:
                assigned[i] = tid
                used.add(tid)
        out = []
        for i, lm in enumerate(faces):
            cx, cy, w = ext[i]
            if i in assigned:
                t = self.tracks[assigned[i]]
                t.center, t.width = (cx, cy), w
            else:
                t = Track(self._next, (cx, cy), w, now, Voter(self.votes))
                self.tracks[t.id] = t
                self._next += 1
            t.last_seen = now
            out.append((t, lm))
        seen = {t.id for t, _ in out}
        for tid in [tid for tid, t in self.tracks.items() if tid not in seen]:
            self.tracks[tid].previous = None
            if now - self.tracks[tid].last_seen > self.lost_s:
                del self.tracks[tid]
        return out

    def reset_votes(self) -> None:
        for t in self.tracks.values():
            t.voter.reset()


class LivePipeline:
    """Frame -> every face's landmarks -> gated eye captures -> identification -> per-face K-frame vote.

    Shared by `run()` (CLI) and the web app. Not thread-safe: keep one per thread.
    """

    def __init__(self, db=None, votes: int = 3, gray_mode: str = GRAY_MODE, tracker=None):
        self.db = db
        self.gray_mode = gray_mode
        self.tracker = tracker or FaceTracker()
        self.tracks = Tracks(votes)

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        if hasattr(self.tracker, "detect_all"):
            return self.tracker.detect_all(frame)
        lm = self.tracker.detect(frame)
        return [] if lm is None else [lm]

    def captures(self, frame: np.ndarray, landmarks: np.ndarray, previous) -> dict[str, EyeCapture]:
        return process_frame(frame, landmarks, previous, self.gray_mode)

    def steps(self, frame: np.ndarray, now: float | None = None, identify: bool = True) -> list[Step]:
        """One Step per face in view, largest first ([] when there is none)."""
        now = time.monotonic() if now is None else now
        out = []
        for track, landmarks in self.tracks.update(self.detect(frame), now):
            caps = self.captures(frame, landmarks, track.previous)
            track.previous = {e: c.geometry for e, c in caps.items()}
            good = {e: c for e, c in caps.items() if c.good}
            st = Step(landmarks, caps, good, hint=guidance(caps), track=track.id)
            if identify:
                self.vote(st)
            out.append(st)
        return out

    def step(self, frame: np.ndarray, now: float | None = None, identify: bool = True) -> Step:
        """The largest face only (the CLI)."""
        steps = self.steps(frame, now, identify)
        return steps[0] if steps else Step(None, {}, {}, hint="no_face", face_lost=not self.tracks.tracks)

    def voter(self, track: int) -> Voter | None:
        t = self.tracks.tracks.get(track)
        return t.voter if t is not None else None

    def vote(self, step: Step) -> Step:
        """Identify the good eyes of a step and add the result to its face's vote (no-op without good eyes)."""
        voter = self.voter(step.track)
        if step.good and self.db is not None and voter is not None:
            step.ident = self.db.identify({e: c.template for e, c in step.good.items()})
            step.decision = voter.add(step.ident)
        return step

    def close(self) -> None:
        self.tracker.close()


# ----------------------------------------------------------------------------- debug / benchmark

def _panel(cap: EyeCapture | None, size: int = 220) -> np.ndarray:
    """One eye: crop, segmentation overlay, strip and scores, stacked."""
    from .segment import draw_overlay

    tile = np.zeros((size * 2 + 70, size, 3), np.uint8)
    if cap is None:
        return tile
    tile[:size] = cv2.resize(cap.crop, (size, size))
    over = draw_overlay(cap.gray, cap.seg) if cap.seg is not None else cv2.cvtColor(cap.gray, cv2.COLOR_GRAY2BGR)
    if cap.seg is None:
        sx, sy, sr = cap.seed
        cv2.circle(over, (round(sx), round(sy)), round(sr), (0, 200, 255), 1, cv2.LINE_AA)
    tile[size:2 * size] = cv2.resize(over, (size, size))
    if cap.strip is not None:
        strip = np.clip(cap.strip, 0, 255).astype(np.uint8)
        tile[2 * size:2 * size + 28] = cv2.cvtColor(cv2.resize(strip, (size, 28)), cv2.COLOR_GRAY2BGR)
    s = cap.scores
    motion = "-" if s["motion"] is None else f"{s['motion']:.2f}"
    lines = [f"{cap.eye}  r={s['iris_px']:.0f}px  sharp={s['sharpness']:.0f}",
             f"open={s['openness']:.2f}  move={motion}"]
    color = (0, 220, 0) if cap.good else (0, 0, 255)
    lines.append("GOOD" if cap.good else ",".join(cap.failed)[:34])
    for i, text in enumerate(lines):
        cv2.putText(tile, text, (4, 2 * size + 42 + 13 * i - 10 * (i == 0)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, color if i == 2 else (230, 230, 230), 1, cv2.LINE_AA)
    return tile


def run(index: int | None = None, debug: bool = False, seconds: float = 0, save: bool = False,
        gray_mode: str = GRAY_MODE, votes: int = 3) -> dict:
    from .database import Database
    from .io import write_image

    idx = camera_index(index)
    if idx is None:
        raise SystemExit("no working camera found (set --camera or IRIS_CAMERA)")
    db = Database()
    live = LivePipeline(db, votes, gray_mode)
    stats = {"camera": idx, "frames": 0, "faces": 0, "good_frames": 0, "good_eyes": 0, "fail": {}}
    good_times: deque = deque()
    score_log: dict[str, list[float]] = {}
    last_n = -1
    decision_text = ""
    save_dir = CAPTURES_DIR / time.strftime("%Y%m%d-%H%M%S")
    print(f"camera {idx}; {len(db.users)} enrolled users; press q to quit" if debug else f"camera {idx}")
    t0 = time.monotonic()
    with Camera(idx) as cam:
        while True:
            now = time.monotonic()
            if seconds and now - t0 > seconds:
                break
            frame, n = cam.latest()
            if frame is None or n == last_n:
                time.sleep(0.002)
                continue
            last_n = n
            stats["frames"] += 1
            st = live.step(frame, now)
            landmarks, caps, good = st.landmarks, st.caps, st.good
            if st.face_lost:
                decision_text = ""
            if landmarks is not None:
                stats["faces"] += 1
                for c in caps.values():
                    for key in ("iris_px", "sharpness", "openness", "motion"):
                        if c.scores[key] is not None:
                            score_log.setdefault(key, []).append(c.scores[key])
                    for reason in c.failed:
                        stats["fail"][reason] = stats["fail"].get(reason, 0) + 1
                if good:
                    stats["good_frames"] += 1
                    stats["good_eyes"] += len(good)
                    good_times.append(now)
                    if st.decision is not None:
                        decision_text = (f"{st.decision.user.name}  d={st.decision.distance:.3f}"
                                         if st.decision.user else "Not registered")
                    if save:
                        save_dir.mkdir(parents=True, exist_ok=True)
                        for e, c in good.items():
                            stem = f"{stats['frames']:05d}_{e}"
                            write_image(save_dir / f"{stem}.png", c.crop)
                            write_image(save_dir / f"{stem}_seg.png", _overlay_for_save(c))
            while good_times and now - good_times[0] > 1.0:
                good_times.popleft()

            if debug:
                view = frame.copy()
                if landmarks is not None:
                    for c in caps.values():
                        g = c.geometry
                        cv2.circle(view, (round(g.center[0]), round(g.center[1])), round(g.radius),
                                   (0, 220, 0) if c.good else (0, 0, 255), 2, cv2.LINE_AA)
                scale = 720 / view.shape[0]
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                hint = {"too_far": "move closer", "no_face": "no face"}.get(st.hint, "")
                cv2.putText(view, f"good captures/s: {len(good_times)}   {hint}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                if decision_text:
                    cv2.putText(view, decision_text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 255, 0), 2, cv2.LINE_AA)
                side = np.hstack([_panel(caps.get("R")), _panel(caps.get("L"))])
                pad = np.zeros((view.shape[0], side.shape[1], 3), np.uint8)
                pad[: side.shape[0]] = side[: view.shape[0]]
                cv2.imshow("iris camera (q to quit)", np.hstack([view, pad]))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    live.close()
    if debug:
        cv2.destroyAllWindows()
    elapsed = time.monotonic() - t0
    stats["seconds"] = round(elapsed, 1)
    stats["fps"] = round(stats["frames"] / elapsed, 1)
    stats["good_frames_per_s"] = round(stats["good_frames"] / elapsed, 2)
    stats["score_p10_p50_p90"] = {k: [round(float(x), 3) for x in np.percentile(v, [10, 50, 90])]
                                  for k, v in score_log.items()}
    if save and save_dir.exists():
        stats["saved_to"] = str(save_dir)
    return stats


def _overlay_for_save(cap: EyeCapture) -> np.ndarray:
    from .segment import draw_overlay
    return draw_overlay(cap.gray, cap.seg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: auto-detect)")
    ap.add_argument("--debug", action="store_true", help="show the live window")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until q)")
    ap.add_argument("--save", action="store_true", help="save good crops + overlays to captures/")
    ap.add_argument("--gray", choices=("red", "luma"), default=GRAY_MODE)
    ap.add_argument("--votes", type=int, default=3, help="K consistent good frames for a decision")
    args = ap.parse_args(argv)
    if not args.debug and not args.seconds:
        args.seconds = 20
    stats = run(args.camera, args.debug, args.seconds, args.save, args.gray, args.votes)
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
