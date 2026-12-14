"""Pluggable webcam matchers: iris code, eye region (periocular) and face embedding.

Every matcher works on one *shot*: a BGR image and the 478 MediaPipe landmarks in
that image's coordinates (a live frame, a recorded face crop or an enrolled raw shot).

    m = get("eye")
    probe = m.extract(image, landmarks)        # {part: feature}, {} when nothing usable
    gallery = Gallery(m, {user_id: [features of each enrolled shot]})
    fused, per_part = gallery.scores(probe)    # per-user distance (lower = more alike)

Parts are "L"/"R" for the eye matchers and "face" for the face matcher. A user's
distance for a part is the best (lowest) over that user's shots; parts the probe and
the user share are averaged, as in `iris.database`.

- iris: the masked iris code (CASIA pipeline, seeded by the landmarks), Hamming
  distance over +-8 code columns.
- eye: aligned eye region with the eye opening masked out, uniform-LBP grid
  histograms + HOG (`iris.periocular`), 1 - cosine similarity.
- face: OpenCV's SFace embedding of the face aligned by the YuNet detector, 1 - cosine
  similarity. Both ONNX models are downloaded into models/ on first use.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from . import camera as cam
from . import periocular
from .config import MODELS_DIR
from .match import hamming_packed, pack_code

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
YUNET_URL = ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# MediaPipe indices of YuNet's five points: right eye, left eye (subject's), nose tip,
# right and left mouth corners. Used when YuNet finds no face in the shot.
FIVE_POINTS = ((468,), (473,), (1,), (61,), (291,))


class Matcher:
    name = ""
    title = ""
    version = "1"      # bump when the features change: cached session features are then recomputed
    default_threshold = 0.5
    threshold_range = (0.0, 1.0)     # allowed in the settings
    chart_range = (0.0, 1.0)         # y axis of the live distance chart
    chance = None                    # typical distance between strangers, when known

    def extract(self, image: np.ndarray, landmarks: np.ndarray, previous=None) -> dict:
        raise NotImplementedError

    def stack(self, feats: list):
        """Gallery form of a list of features of one part."""
        return np.stack(feats).astype(np.float32)

    def batch_distance(self, probe, stacked) -> np.ndarray:
        """Distance from one probe feature to every stacked gallery feature."""
        return 1.0 - stacked @ probe.astype(np.float32)


class IrisMatcher(Matcher):
    name, title = "iris", "Iris code"
    version = "1-gate-red"
    default_threshold = 0.40
    threshold_range = (0.20, 0.50)
    chart_range = (0.15, 0.55)
    chance = 0.5

    def __init__(self, gray_mode: str = cam.GRAY_MODE):
        self.gray_mode = gray_mode

    def captures(self, image, landmarks, previous=None) -> dict[str, cam.EyeCapture]:
        """Eye captures; the motion check runs only when the previous frame's geometry is given."""
        return cam.process_frame(image, landmarks, previous, self.gray_mode, check_motion=previous is not None)

    def extract(self, image, landmarks, previous=None) -> dict:
        return {e: c.template for e, c in self.captures(image, landmarks, previous).items() if c.good}

    def stack(self, feats):
        return (np.stack([pack_code(t.code) for t in feats]), np.stack([pack_code(t.mask) for t in feats]))

    def batch_distance(self, probe, stacked):
        from .database import MAX_SHIFT
        codes, masks = stacked
        pc = np.broadcast_to(pack_code(probe.code), codes.shape)
        pm = np.broadcast_to(pack_code(probe.mask), masks.shape)
        return hamming_packed(pc, pm, codes, masks, MAX_SHIFT)[0]


class EyeRegionMatcher(Matcher):
    name, title = "eye", "Eye region"
    version = "1-lbp-hog-masked"
    default_threshold = 0.13   # EER point on webcam sessions of two people (EER 35%: shown, not deciding)
    threshold_range = (0.01, 0.60)
    chart_range = (0.0, 0.5)

    def extract(self, image, landmarks, previous=None) -> dict:
        geoms = cam.eye_geometry(landmarks)
        return {e: periocular.descriptor(image, landmarks, e) for e, g in geoms.items()
                if g.openness >= cam.MIN_OPENNESS}


def _fetch(url: str, path: Path) -> Path:
    import urllib.request
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"downloading {url} -> {path}")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


class FaceMatcher(Matcher):
    name, title = "face", "Face (SFace)"
    version = "1-sface-2021dec"
    default_threshold = 0.68   # fitted on webcam sessions of two people (folds 0.66 / 0.70, EER 2.4%)
    threshold_range = (0.05, 0.95)
    chart_range = (0.0, 1.0)
    MIN_SCORE = 0.6

    def __init__(self):
        self._lock = threading.Lock()   # OpenCV dnn objects are not shared across threads safely
        self._det = cv2.FaceDetectorYN.create(str(_fetch(YUNET_URL, YUNET_PATH)), "", (320, 320), self.MIN_SCORE)
        self._rec = cv2.FaceRecognizerSF.create(str(_fetch(SFACE_URL, SFACE_PATH)), "")

    def face_row(self, image, landmarks) -> np.ndarray:
        """YuNet's detection closest to the landmarks' face, else a row built from the landmarks."""
        h, w = image.shape[:2]
        self._det.setInputSize((w, h))
        _, faces = self._det.detect(image)
        nose = landmarks[1]
        if faces is not None and len(faces):
            k = int(np.argmin([np.hypot(*(f[8:10] - nose)) for f in faces]))
            return faces[k]
        (x0, y0), (x1, y1) = landmarks.min(axis=0), landmarks.max(axis=0)
        pts = [landmarks[list(i)].mean(axis=0) for i in FIVE_POINTS]
        return np.array([x0, y0, x1 - x0, y1 - y0, *np.concatenate(pts), 1.0], np.float32)

    def aligned(self, image, landmarks) -> np.ndarray:
        with self._lock:
            return self._rec.alignCrop(image, self.face_row(image, landmarks))

    def extract(self, image, landmarks, previous=None) -> dict:
        with self._lock:
            crop = self._rec.alignCrop(image, self.face_row(image, landmarks))
            f = self._rec.feature(crop).ravel().astype(np.float32)
        return {"face": f / (np.linalg.norm(f) + 1e-9)}


CLASSES = {"iris": IrisMatcher, "eye": EyeRegionMatcher, "face": FaceMatcher}
NAMES = tuple(CLASSES)
_instances: dict[str, Matcher] = {}
_instances_lock = threading.Lock()


def get(name: str) -> Matcher:
    """Shared matcher instance (the face matcher loads its models once)."""
    with _instances_lock:
        if name not in _instances:
            _instances[name] = CLASSES[name]()
        return _instances[name]


def describe(name: str) -> dict:
    """What the settings page and the live chart need, without loading any model."""
    c = CLASSES[name]
    return {"name": name, "title": c.title, "default_threshold": c.default_threshold,
            "threshold_range": c.threshold_range, "chart_range": c.chart_range, "chance": c.chance}


class Gallery:
    """Enrolled features of one matcher: per part, the stacked features and their owners."""

    def __init__(self, matcher: Matcher, feats_by_user: dict[str, list[dict]]):
        self.matcher = matcher
        self.users = list(feats_by_user)
        self.parts: dict[str, tuple[object, np.ndarray]] = {}
        per_part: dict[str, tuple[list, list]] = {}
        for ui, uid in enumerate(self.users):
            for shot in feats_by_user[uid]:
                for part, f in shot.items():
                    fs, owners = per_part.setdefault(part, ([], []))
                    fs.append(f)
                    owners.append(ui)
        for part, (fs, owners) in per_part.items():
            self.parts[part] = (matcher.stack(fs), np.array(owners))

    def __len__(self) -> int:
        return len(self.users)

    def scores(self, probe: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Per-user fused distance (inf with no part in common) and per-part distance (nan when missing)."""
        n = len(self.users)
        per_part: dict[str, np.ndarray] = {}
        for part, f in probe.items():
            if f is None or part not in self.parts:
                continue
            stacked, owners = self.parts[part]
            d = self.matcher.batch_distance(f, stacked)
            best = np.full(n, np.inf)
            np.minimum.at(best, owners, d)
            per_part[part] = np.where(np.isinf(best), np.nan, best)
        if not per_part:
            return np.full(n, np.inf), per_part
        stack = np.stack(list(per_part.values()))
        have = ~np.isnan(stack)
        count = have.sum(axis=0)
        fused = np.where(count > 0, np.where(have, stack, 0).sum(axis=0) / np.maximum(count, 1), np.inf)
        return fused, per_part
