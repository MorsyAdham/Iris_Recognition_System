"""Upload mode: identify or register people from photos and videos instead of the camera.

A photo is one frame. A video is sampled at VIDEO_RATE frames a second (spread over
the whole clip when it is longer than VIDEO_MAX_FRAMES allow). Every frame goes through
the same steps as a camera frame: face landmarks, eye crops, the quality gate (without
the motion check, which needs consecutive frames), segmentation and encoding, then
every matcher. Every face in a frame is handled; in a video the faces are followed from
frame to frame (iris.camera.Tracks) and each person is decided by the same K-frame vote
as the live camera.

Frames are scaled so their long side is at most MAX_SIDE (the 1080p webcam's), the
scale the gate thresholds were set on.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import camera as cam
from . import matchers as M
from . import record as rec

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_TYPES = (".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v")
MAX_PHOTO_MB = 20
MAX_VIDEO_MB = 200
MAX_SIDE = 1920
VIDEO_RATE = 4.0          # frames sampled per second of video (the recording rate)
VIDEO_MAX_FRAMES = 40     # a longer video is sampled evenly over its whole length
KEEP_RAW = 40             # raw shots kept per upload for registration (the Settings maximum)


def limits() -> dict:
    """What the page shows beside the file field; the server enforces the same values."""
    return {"photo_types": PHOTO_TYPES, "video_types": VIDEO_TYPES, "max_photo_mb": MAX_PHOTO_MB,
            "max_video_mb": MAX_VIDEO_MB, "video_rate": VIDEO_RATE, "video_max_frames": VIDEO_MAX_FRAMES}


def kind_of(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in PHOTO_TYPES:
        return "photo"
    if ext in VIDEO_TYPES:
        return "video"
    raise ValueError(f"unsupported file type '{ext or filename}': photos {', '.join(PHOTO_TYPES)}; "
                     f"videos {', '.join(VIDEO_TYPES)}")


def check_size(kind: str, n_bytes: int) -> None:
    mb = MAX_PHOTO_MB if kind == "photo" else MAX_VIDEO_MB
    if n_bytes > mb * 1024 * 1024:
        raise ValueError(f"the {kind} is {n_bytes / 2**20:.1f} MB; the limit is {mb} MB")
    if n_bytes == 0:
        raise ValueError("the file is empty")


def fit(frame: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    scale = max_side / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def decode_photo(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode the photo")
    return fit(img)


def video_frames(path: Path | str, rate: float = VIDEO_RATE, max_frames: int = VIDEO_MAX_FRAMES
                 ) -> list[tuple[float, np.ndarray]]:
    """(time in s, frame) sampled at `rate`, or evenly over the clip when it is long."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open the video (unsupported codec?)")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 30.0
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = count / fps if count > 0 else 0.0
        period = max(1.0 / rate, duration / max_frames if duration else 0.0)
        out, i, next_t = [], 0, 0.0
        while len(out) < max_frames and cap.grab():
            t = i / fps
            i += 1
            if t + 1e-6 < next_t:
                continue
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                out.append((round(t, 2), fit(frame)))
                next_t += period
    finally:
        cap.release()
    if not out:
        raise ValueError("the video has no readable frame")
    return out


def read_upload(filename: str, data: bytes) -> tuple[str, list[tuple[float, np.ndarray]]]:
    """(kind, frames) of an uploaded file. Raises ValueError with a readable message."""
    kind = kind_of(filename)
    check_size(kind, len(data))
    if kind == "photo":
        return kind, [(0.0, decode_photo(data))]
    fd, tmp = tempfile.mkstemp(suffix=Path(filename).suffix.lower())   # VideoCapture needs a file
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return kind, video_frames(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


# ----------------------------------------------------------------------------- one frame

@dataclass
class Shot:
    """What one face in one uploaded frame produced."""
    t: float
    landmarks: np.ndarray | None
    caps: dict[str, cam.EyeCapture] = field(default_factory=dict)
    face: tuple | None = None        # (face-box crop, landmarks in it): what the eye/face matchers read
    usable: bool = False             # both eyes open: the face crop can be a raw enrollment shot
    thumb: np.ndarray | None = None
    person: int = 0                  # which person of the upload (numbered from 1)
    box: tuple | None = None         # landmark extent x0, y0, x1, y1 in the frame

    @property
    def good(self) -> dict[str, cam.EyeCapture]:
        return {e: c for e, c in self.caps.items() if c.good}

    def reasons(self) -> list[str]:
        """Why this frame gives nothing to an iris enrollment ([] when it gives something)."""
        if self.landmarks is None:
            return ["no_face"]
        return sorted({r for c in self.caps.values() for r in c.failed})


def capture_with(detect_all, gray_mode: str = cam.GRAY_MODE):
    """frame -> [(landmarks, eye captures)] for every face, with the gate's motion check off
    (uploaded frames are not consecutive)."""
    def capture(frame: np.ndarray):
        return [(lm, cam.process_frame(frame, lm, None, gray_mode, check_motion=False))
                for lm in detect_all(frame)]
    return capture


def analyze_frame(capture, frame: np.ndarray, t: float = 0.0) -> list[Shot]:
    """One Shot per face in the frame ([] when there is none)."""
    from .app import face_thumbnail

    out = []
    for landmarks, caps in capture(frame):
        shot = Shot(t, landmarks, caps)
        x0, y0, x1, y1 = rec.face_box(landmarks, frame.shape)
        shot.face = (frame[y0:y1, x0:x1].copy(), landmarks - np.array([x0, y0], np.float32))
        shot.usable = rec.usable(landmarks)
        shot.thumb = face_thumbnail(frame, landmarks)
        shot.box = tuple(float(v) for v in (*landmarks.min(axis=0), *landmarks.max(axis=0)))
        out.append(shot)
    return out


def people(frames_shots: list[list[Shot]], times: list[float]) -> dict[int, list[Shot]]:
    """Group the faces of a photo or video into people, numbered 1, 2, ... in order of appearance.
    In a video a face joins the person whose face was nearest in an earlier frame (iris.camera.Tracks)."""
    tracks = cam.Tracks(lost_s=float("inf"))
    out: dict[int, list[Shot]] = {}
    for shots, t in zip(frames_shots, times):
        for (track, _), shot in zip(tracks.update([s.landmarks for s in shots], t), shots):
            shot.person = track.id
            out.setdefault(track.id, []).append(shot)
    return out


def identify(shot: Shot, db, names, thresholds: dict[str, float]) -> dict[str, dict]:
    """Every matcher's answer for one shot (the caller holds the database lock)."""
    out = {}
    for name in names:
        if name == "iris":
            good = shot.good
            if not good:
                continue
            ident = db.identify({e: c.template for e, c in good.items()}, thresholds["iris"])
        else:
            if shot.face is None:
                continue
            m = M.get(name)
            probe = m.extract(*shot.face)
            if not probe:
                continue
            ident = db.identify_with(m, probe, thresholds[name])
        cand = ident.candidate
        out[name] = {"known": ident.user is not None,
                     "user_id": ident.user.id if ident.user else None,
                     "name": ident.user.name if ident.user else None,
                     "distance": round(float(ident.distance), 4) if np.isfinite(ident.distance) else None,
                     "candidate": cand.name if cand is not None else None,
                     "candidate_id": cand.id if cand is not None else None,
                     "eyes": {p: round(float(d), 4) for p, d in ident.eyes.items()}}
    return out


def vote(answers: list[dict | None], k: int = 3) -> dict:
    """The live K-frame vote over a video's frames: a decision each time the last K usable frames
    agree; the final answer is the most frequent decision (None when none was reached)."""
    run, decided = [], []
    for a in answers:
        if a is None:
            continue
        run = (run + [a])[-k:]
        if len(run) == k and len({r["user_id"] for r in run}) == 1:
            decided.append(a["user_id"])
    usable = sum(a is not None for a in answers)
    if not decided:
        return {"decided": 0, "usable": usable, "user_id": None, "final": False}
    final = max(set(decided), key=decided.count)
    return {"decided": len(decided), "agree": decided.count(final), "usable": usable,
            "user_id": final, "final": True}
