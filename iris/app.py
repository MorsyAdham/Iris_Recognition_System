"""Local web app: live identification, guided registration, session analysis, users, settings.

    python -m iris.app                      # serves http://127.0.0.1:8000 and opens the browser
    options: --camera N, --port P, --host H, --no-browser

One worker thread owns the camera, the face tracker and the K-frame vote. It turns
each new frame into eye captures (iris.camera.LivePipeline), identifies the good
ones against the enrollment database and publishes a snapshot of its state. The
HTTP handlers only read that snapshot or change a few flags under a lock; database
writes (register, delete) take a separate lock that is also held for each
identification, so the gallery never changes under a running match.

The video (MJPEG) is drawn from the camera's newest frame at its own rate, so it
stays smooth while segmentation runs at 2-6 frames per second. It is mirrored for
display only; every computation uses the unmirrored frame, where L/R are the
subject's anatomical eyes.

The live decision uses one matcher, chosen in Settings (iris code, eye region or
face; see iris.matchers). The Analysis page records a session through the running
camera and scores it with all three matchers in a background thread.

Upload mode (iris.upload) runs uploaded photos and videos through the same steps
with its own face tracker, so it works without a camera and never touches the
worker's pipeline. Uploaded files can also be registered as a user.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import camera as cam
from . import matchers as M
from . import record as rec
from . import session as sess
from . import upload as up
from .config import DB_DIR
from .database import DEFAULT_THRESHOLD, EYES, MIN_CAPTURES, MIN_RAW, Database

WEB_DIR = Path(__file__).parent / "web"
ENROLL_TARGET = 5          # default shots per eye a registration aims for (>= MIN_CAPTURES; see Settings)
ENROLL_RANGE = (MIN_CAPTURES, 20)
ENROLL_SPACING_S = 0.4     # minimum time between two shots of the same eye, so they are not one frame
PROMPT_COOLDOWN_S = 30.0
IDLE_RELEASE_S = 10.0     # the camera is released when no page has polled for this long
HISTORY_S = 60.0          # per-frame match distances kept for the chart
DECISION_LOG = 8          # decision changes kept for the log
DECISION_REPEAT_S = 10.0  # an unchanged decision is logged again after this long   # "Not now" or cancel silences the register prompt for this long
VIDEO_WIDTH = 960
VIDEO_FPS = 25
JPEG_QUALITY = 82
THRESHOLD_RANGE = (0.20, 0.50)  # iris code
RAW_TARGET = 10           # default raw shots (face crop + landmarks) a registration collects
RAW_RANGE = (MIN_RAW, up.KEEP_RAW)
UPLOAD_KEEP = 24          # analysed uploads kept in memory (for their images and for registering)
RAW_SPACING_S = 0.5
LIVE_VOTES = 3            # frames that must agree, per face and per matcher
STALE_FRAMES = 2          # a decision is dropped after this many frames in a row disagree with it
REACQUIRE_S = 1.0         # a face unseen this long may be someone else: its votes start over
OTHER_INTERVAL_S = 0.5    # the matchers that do not decide score at most this often (keeps the video fast)
VOTE_INTERVAL_S = 0.25    # eye-region and face matchers vote at most this often (recordings use 4/s too)
REC_RATE = 4.0            # frames saved per second while recording a session
REC_SECONDS = (5, 120)
# Confidence shown on the result card: a linear map of the fused Hamming distance,
# 0.50 (what two unrelated irises give: half the bits disagree) -> 0% and 0.25 -> 100%.
CHANCE_DISTANCE, STRONG_DISTANCE = 0.50, 0.25


def confidence(distance: float, matcher: str = "iris", threshold: float | None = None) -> float:
    """0-1 display value. Iris: 0 at chance (0.50), 1 at 0.25. Others: 0 at 1.5x, 1 at 0.5x the threshold."""
    if not np.isfinite(distance):
        return 0.0
    if matcher == "iris":
        chance, strong = CHANCE_DISTANCE, STRONG_DISTANCE
    else:
        chance, strong = 1.5 * threshold, 0.5 * threshold
    return float(np.clip((chance - distance) / (chance - strong), 0.0, 1.0))


# ----------------------------------------------------------------------------- settings

@dataclass
class Settings:
    camera: int | None = None          # None = auto-detect
    threshold: float = DEFAULT_THRESHOLD   # iris code threshold
    matcher: str = "face"              # the matcher that decides live (the only one that separates people on a webcam)
    thresholds: dict = field(default_factory=dict)   # thresholds of the other matchers
    enroll_shots: int = ENROLL_TARGET  # iris shots per eye a registration takes (live and upload)
    raw_shots: int = RAW_TARGET        # raw face shots a registration takes

    def threshold_for(self, name: str) -> float:
        if name == "iris":
            return self.threshold
        return float(self.thresholds.get(name, M.CLASSES[name].default_threshold))

    @property
    def active_threshold(self) -> float:
        return self.threshold_for(self.matcher)

    @classmethod
    def load(cls, path: Path) -> "Settings":
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                s = cls(**{k: v for k, v in data.items() if k in ("camera", "threshold", "matcher", "thresholds", "enroll_shots", "raw_shots")})
                if s.matcher not in M.NAMES:
                    s.matcher = "face"
                s.enroll_shots = int(np.clip(s.enroll_shots, *ENROLL_RANGE))
                s.raw_shots = int(np.clip(s.raw_shots, *RAW_RANGE))
                return s
            except (ValueError, TypeError):
                pass
        return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- images

def jpeg(img: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def eye_images(c: cam.EyeCapture) -> dict[str, bytes]:
    """JPEGs for the side panel: the colour crop, the segmentation overlay and the unwrapped strip."""
    from .segment import draw_overlay

    out = {"crop": jpeg(c.crop)}
    if c.seg is not None:
        over = draw_overlay(c.gray, c.seg)
    else:  # gate failed: show the landmark seed circle the segmentation would have started from
        over = cv2.cvtColor(c.gray, cv2.COLOR_GRAY2BGR)
        sx, sy, sr = c.seed
        cv2.circle(over, (round(sx), round(sy)), round(sr), (0, 200, 255), 1, cv2.LINE_AA)
    out["overlay"] = jpeg(over)
    if c.strip is not None:
        out["strip"] = jpeg(np.clip(c.strip, 0, 255).astype(np.uint8))
    return out


def face_thumbnail(frame: np.ndarray, landmarks: np.ndarray, size: int = 160) -> np.ndarray:
    """Square crop around the face landmarks (15% margin), resized to size x size."""
    (x0, y0), (x1, y1) = landmarks.min(axis=0), landmarks.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * 1.3
    crop, _ = cam.crop_eye(frame, (cx, cy), side / 2, scale=2.0, size=size)
    return crop


LABEL_COLORS = {"known": (88, 209, 48), "unknown": (10, 159, 255), "pending": (200, 200, 200),
                "register": (255, 132, 10)}   # BGR: green, orange, grey, blue


def display_frame(frame: np.ndarray, circles: list[tuple[float, float, float, bool]],
                  width: int = VIDEO_WIDTH, faces: list[tuple] = (), mirror: bool = True) -> np.ndarray:
    """Downscaled (mirrored) frame with the iris circles (green = passed the gate) and, for each
    face in `faces` = [(box x0 y0 x1 y1, label, kind, selected)], a labelled box."""
    scale = width / frame.shape[1]
    view = cv2.resize(frame, (width, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    if mirror:
        view = cv2.flip(view, 1)
    fx = (lambda x: round(width - x * scale)) if mirror else (lambda x: round(x * scale))
    for x, y, r, good in circles:
        cv2.circle(view, (fx(x), round(y * scale)), max(2, round(r * scale)),
                   (120, 200, 90) if good else (80, 170, 235), 2, cv2.LINE_AA)
    for (x0, y0, x1, y1), label, kind, selected in faces:
        a, b = sorted((fx(x0), fx(x1)))
        top, bottom = round(y0 * scale), round(y1 * scale)
        color = LABEL_COLORS.get(kind, LABEL_COLORS["pending"])
        cv2.rectangle(view, (a, top), (b, bottom), color, 3 if selected else 1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(th + 8, top)
        cv2.rectangle(view, (a, ty - th - 8), (a + tw + 10, ty), color, -1)
        cv2.putText(view, label, (a + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    return view


def face_label(result: dict | None, tentative: dict | None = None) -> tuple[str, str]:
    """Text and kind of a face's box on the video: the decision, its confidence and the matcher that
    decided; before the vote, the latest frame's answer with a question mark."""
    if result is None:
        if tentative is None:
            return "Identifying...", "pending"
        who = tentative["name"] if tentative["known"] else "Not registered"
        pct = f" {round(100 * tentative['confidence'])}%" if tentative["known"] else ""
        return f"{who}?{pct}", "pending"
    by = M.CLASSES[result["matcher"]].title.split(" (")[0] if result.get("matcher") in M.CLASSES else ""
    if result["known"]:
        return f"{result['name']} {round(100 * result['confidence'])}% - {by}", "known"
    return f"Not registered - {by}", "unknown"


# ----------------------------------------------------------------------------- engine

@dataclass
class Enrollment:
    shots: dict[str, list] = field(default_factory=lambda: {e: [] for e in EYES})
    last: dict[str, float] = field(default_factory=lambda: {e: 0.0 for e in EYES})
    thumb: np.ndarray | None = None
    previews: dict[str, list] = field(default_factory=lambda: {e: [] for e in EYES})  # JPEG per shot
    raw: list = field(default_factory=list)   # (face crop, landmarks) for the eye-region and face matchers
    raw_last: float = 0.0
    track: int | None = None                  # the face being registered (None: click one)
    lost: bool = False                        # that face is not in view
    target: int = ENROLL_TARGET               # from Settings
    raw_target: int = RAW_TARGET

    def progress(self) -> dict:
        counts = {e: len(v) for e, v in self.shots.items()}
        return {"counts": counts, "target": self.target, "min": MIN_CAPTURES, "track": self.track, "lost": self.lost,
                "raw": len(self.raw), "raw_target": self.raw_target,
                "ready": any(n >= MIN_CAPTURES for n in counts.values()) or len(self.raw) >= MIN_RAW,
                "complete": all(n >= self.target for n in counts.values()) and len(self.raw) >= self.raw_target}

    def add_raw(self, shot, now: float) -> bool:
        if shot is None or len(self.raw) >= self.raw_target or now - self.raw_last < RAW_SPACING_S:
            return False
        self.raw.append(shot)
        self.raw_last = now
        return True

    def add(self, good: dict[str, cam.EyeCapture], now: float) -> bool:
        took = False
        for e, c in good.items():
            if len(self.shots[e]) < self.target and now - self.last[e] >= ENROLL_SPACING_S:
                self.shots[e].append(c.template)
                self.previews[e].append(jpeg(cv2.resize(c.crop, (96, 96), interpolation=cv2.INTER_AREA)))
                self.last[e] = now
                took = True
        return took

    def captures(self) -> dict[str, list]:
        """Eyes with enough shots; an eye that fell short is dropped rather than failing the save."""
        return {e: ts for e, ts in self.shots.items() if len(ts) >= MIN_CAPTURES}


class Engine:
    """Camera worker plus the state the web page polls.

    open_source(index) -> object with latest() -> (frame, seq) and stop();
    make_pipeline(db) -> object with step(frame, now, identify) and vote(step), like
    iris.camera.LivePipeline. Both are injectable so the tests run without a camera
    or the MediaPipe model.
    """

    def __init__(self, db_root: Path | str = DB_DIR, camera: int | None = None,
                 open_source=None, make_pipeline=None, rec_root: Path | str = sess.REC_DIR,
                 demo: Path | str | None = None, make_capture=None):
        self.db_root = Path(db_root)
        self.demo = demo                                    # photo or clip played instead of the camera
        if demo is not None and open_source is None:
            open_source = lambda idx: cam.DemoSource(demo)  # noqa: E731
        self.rec_root = Path(rec_root)
        self.settings_path = self.db_root / "settings.json"
        self.settings = Settings.load(self.settings_path)
        self.camera_override = camera                       # --camera: used, not saved
        self.db = Database(self.db_root, self.settings.threshold)
        self._open_source = open_source or (lambda idx: cam.Camera(idx).start())
        self._make_pipeline = make_pipeline or (lambda db: cam.LivePipeline(db))
        # upload mode: frame -> (landmarks, eye captures), with its own face tracker in image mode
        self._make_capture = make_capture or (lambda: up.capture_with(cam.FaceTracker(video=False).detect_all))
        self._upload_capture = None
        self.upload_lock = threading.Lock()   # one upload is analysed at a time
        self.uploads: OrderedDict[str, dict] = OrderedDict()

        self.lock = threading.Lock()       # the published state below
        self.db_lock = threading.Lock()    # database reads during a match, and every write
        self._stop = threading.Event()
        self._reconnect = threading.Event()
        self._reset_vote = threading.Event()
        self._thread: threading.Thread | None = None
        self.source = None
        self.last_client = time.monotonic()   # last /api/state or video request

        self.status, self.message = "starting", ""
        self.camera_index: int | None = None
        self.frame_size: tuple[int, int] | None = None
        self.circles: list[tuple[float, float, float, bool]] = []
        self.eyes: dict[str, dict] = {}            # eye -> scores, failed checks, image seq
        self.images: dict[tuple[str, str], bytes] = {}   # last capture of each eye that passed the gate
        self.image_seq: dict[str, int] = {}
        self.snapshot: bytes | None = None
        self.snapshot_at: float | None = None
        self.seq = 0
        self.hint: str | None = "no_face"
        self.result: dict | None = None
        self.prompt = False
        self.cooldown_until = 0.0
        self.mode = "identify"
        self.enrollment: Enrollment | None = None
        self._good_times: list[float] = []
        self.history: deque = deque()             # (wall time, distance, eye distances) per identified frame
        self.decisions: deque = deque(maxlen=DECISION_LOG)   # decision changes, newest last
        self._last_vote: dict[tuple[int, str], float] = {}   # (face, matcher): eye-region / face rate limit
        self.faces: dict[int, dict] = {}          # track -> {track, box, result}: every face in view
        self.focus: int | None = None             # the face the side panels follow (None: the largest)
        self.recording: dict | None = None        # session being recorded (worker thread only)
        self.job: dict | None = None              # published: recording or analysis progress
        self._job_thread: threading.Thread | None = None
        self.analysis_matchers = M.NAMES          # matchers a session analysis runs (tests drop "face")
        self.live_matchers = M.NAMES              # matchers scored live on every face (tests drop "face")
        self.unavailable: dict[str, str] = {}     # matcher -> why it cannot run (face model not downloaded)
        self._voters: dict[tuple[int, str], cam.Voter] = {}   # (face track, matcher) -> its vote
        self._seen: dict[int, float] = {}         # face track -> when it was last in a frame
        self.calibrated = sess.calibrated(self.rec_root)

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "Engine":
        self._thread = threading.Thread(target=self._run, name="iris-engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._close_source()

    def _close_source(self) -> None:
        if self.source is not None:
            try:
                self.source.stop()
            finally:
                self.source = None

    def _set_status(self, status: str, message: str = "") -> None:
        with self.lock:
            self.status, self.message = status, message

    def _connect(self) -> None:
        self._set_status("searching", "looking for a camera")
        requested = self.camera_override if self.camera_override is not None else self.settings.camera
        idx = 0 if self.demo is not None else cam.camera_index(requested)
        if idx is not None:
            try:
                self.source = self._open_source(idx)
                with self.lock:
                    self.camera_index, self.status, self.message = idx, "running", ""
                return
            except RuntimeError as exc:
                self._set_status("no_camera", str(exc))
        else:
            self._set_status("no_camera", "no working camera found")
        self._stop.wait(3.0)

    def _run(self) -> None:
        pipeline, last_n = None, -1
        while not self._stop.is_set():
            if self._reconnect.is_set():
                self._reconnect.clear()
                self._close_source()
                with self.lock:
                    self.camera_index, self.frame_size, self.circles = None, None, []
            idle = time.monotonic() - self.last_client > IDLE_RELEASE_S
            if idle:
                if self.source is not None:   # no page open: let go of the camera (and its light)
                    self._close_source()
                    with self.lock:
                        self.camera_index, self.frame_size, self.circles = None, None, []
                        self.status, self.message = "idle", "camera released: no page open"
                self._stop.wait(0.2)
                continue
            if self.source is None:
                self._connect()
                last_n = -1
                continue
            if pipeline is None:
                try:
                    pipeline = self._make_pipeline(self.db)
                except Exception as exc:  # model download failed, for example
                    self._set_status("error", f"face tracker: {exc}")
                    self._stop.wait(5.0)
                    continue
            frame, n = self.source.latest()
            if frame is None or n == last_n:
                time.sleep(0.003)
                continue
            last_n = n
            if self._reset_vote.is_set():
                self._reset_vote.clear()
                pipeline.tracks.reset_votes()
                self._voters.clear()
                with self.lock:
                    for f in self.faces.values():
                        f["matchers"], f["result"] = {}, None
            try:
                self._process(pipeline, frame, time.monotonic())
            except Exception as exc:  # keep the worker alive; show the error on the page
                self._set_status("error", f"{type(exc).__name__}: {exc}")
                time.sleep(0.2)
        if pipeline is not None and hasattr(pipeline, "close"):
            pipeline.close()

    # ------------------------------------------------------------ one frame

    def _process(self, pipeline, frame: np.ndarray, now: float) -> None:
        """Every face in view is identified and voted on; the side panels follow one of them
        (the face clicked in the video, else the largest; while registering, the one being registered)."""
        with self.lock:
            mode, focus = self.mode, self.focus
            enrollment = self.enrollment if mode == "register" else None
        steps = pipeline.steps(frame, now, identify=False)
        ids = [s.track for s in steps]
        if enrollment is not None and enrollment.track not in ids and len(steps) == 1:
            enrollment.track = ids[0]          # the registered face was lost: one face in view takes over
        for s in steps:     # a face back after a gap may be someone else: its votes start over
            if now - self._seen.get(s.track, now) > REACQUIRE_S:
                self._voters = {k: v for k, v in self._voters.items() if k[0] != s.track}
                with self.lock:
                    self.faces.pop(s.track, None)
            self._seen[s.track] = now
        scores = {s.track: self._score_face(s, frame, now) for s in steps} if mode == "identify" else {}
        main = enrollment.track if enrollment is not None else (focus if focus in ids else (ids[0] if ids else None))
        st = next((s for s in steps if s.track == main), None) or cam.Step(None, {}, {}, hint="no_face")
        if self.recording is not None:
            self._record(frame, st, now)
        raw = None
        if enrollment is not None and st.landmarks is not None and rec.usable(st.landmarks) \
                and not any("moving" in c.failed for c in st.caps.values()):
            x0, y0, x1, y1 = rec.face_box(st.landmarks, frame.shape)
            raw = (frame[y0:y1, x0:x1].copy(), st.landmarks - np.array([x0, y0], np.float32))
        images = {(e, k): v for e, c in st.good.items() for k, v in eye_images(c).items()}
        snapshot = jpeg(display_frame(frame, [], 480)) if st.good else None
        thumb = (face_thumbnail(frame, st.landmarks)
                 if st.good and enrollment is not None and enrollment.thumb is None else None)
        alive = set(pipeline.tracks.tracks)

        with self.lock:
            self.seq += 1
            self.frame_size = (frame.shape[1], frame.shape[0])
            self.circles = [(*c.geometry.center, c.geometry.radius, c.good) for s in steps for c in s.caps.values()]
            self.hint = st.hint
            self.images.update(images)
            for e in st.good:
                self.image_seq[e] = self.seq
            self.eyes = {e: {"eye": e, "seq": self.image_seq.get(e, -1), "good": c.good, "failed": list(c.failed),
                             "scores": {k: (None if v is None else round(float(v), 3)) for k, v in c.scores.items()},
                             "has_strip": (e, "strip") in self.images}
                         for e, c in st.caps.items()}
            if st.good:
                self.snapshot, self.snapshot_at = snapshot, time.time()
                self._good_times = [t for t in self._good_times if now - t < 1.0] + [now]
            if self.status == "error":
                self.status, self.message = "running", ""
            if mode == "identify" and self.focus == focus:   # unless a click changed it meanwhile
                self.focus = main
            elif mode == "identify":
                main = self.focus
            # per-face answers (drawn on the video), kept while the face's track lives
            self.faces = {tid: f for tid, f in self.faces.items() if tid in alive}
            self._voters = {k: v for k, v in self._voters.items() if k[0] in alive}
            for s in steps:
                f = self.faces.setdefault(s.track, {"track": s.track, "result": None, "matchers": {}})
                f["box"] = [round(float(v), 1) for v in (*s.landmarks.min(axis=0), *s.landmarks.max(axis=0))]
                for n, (ident, d) in scores.get(s.track, {}).items():
                    f["matchers"][n] = self._matcher_entry(n, f["matchers"].get(n), ident, d)
                if s.decision is not None and mode == "identify":
                    f["result"] = self._result_of(s)
                elif f["matchers"].get(self.settings.matcher, {}).get("state") == "waiting":
                    f["result"] = None          # the deciding vote went stale
            if not alive:       # nobody in view any more: the next person is offered registration again
                self.cooldown_until = 0.0
            if st.ident is not None and st.ident.candidate is not None:
                wall = time.time()
                self.history.append((wall, round(st.ident.distance, 4),
                                     {e: round(v, 4) for e, v in st.ident.eyes.items()}))
                while self.history and wall - self.history[0][0] > HISTORY_S:
                    self.history.popleft()
            if enrollment is not None:
                enrollment.lost = st.landmarks is None
                if st.landmarks is not None:
                    if thumb is not None:
                        enrollment.thumb = thumb
                    enrollment.add(st.good, now)
                    enrollment.add_raw(raw, now)
            else:
                self.result = self.faces.get(main, {}).get("result")
                if st.decision is not None and self.result is not None:
                    self._log_decision(self.result)
                self.prompt = bool(self.result and not self.result["known"] and now >= self.cooldown_until)

    def _result_of(self, st) -> dict:
        """Result card of a face's latest decision."""
        d, ident = st.decision, st.ident
        cand = ident.candidate if ident is not None else None
        return {
            "track": st.track,
            "known": d.user is not None,
            "user_id": d.user.id if d.user else None,
            "name": d.user.name if d.user else None,
            "distance": round(d.distance, 4) if np.isfinite(d.distance) else None,
            "confidence": round(confidence(d.distance, self.settings.matcher, self.settings.active_threshold), 3),
            "threshold": self.settings.active_threshold,
            "matcher": self.settings.matcher,
            "eyes": {e: round(v, 4) for e, v in (ident.eyes if ident else {}).items()},
            "candidate": cand.name if cand is not None else None,
            "has_thumb": bool(d.user) and (self.db.root / "users" / d.user.id / "thumb.png").exists(),
            "votes": d.votes,
            "matcher_title": M.CLASSES[self.settings.matcher].title,
            "at": time.time(),
        }

    def _score_face(self, s, frame: np.ndarray, now: float) -> dict:
        """Every live matcher on one face, each with its own K-frame vote.

        The iris code scores every frame with a good eye; the eye-region and face matchers
        score at most every VOTE_INTERVAL_S when they decide, else every OTHER_INTERVAL_S. The Settings matcher's answer becomes the
        face's decision (s.ident, s.decision). Returns name -> (Identification, Decision | None)."""
        names = [n for n in self.live_matchers if n not in self.unavailable]
        models = {}
        for n in names:
            gap = VOTE_INTERVAL_S if n == self.settings.matcher else OTHER_INTERVAL_S
            if n == "iris" or s.landmarks is None or now - self._last_vote.get((s.track, n), 0.0) < gap:
                continue
            self._last_vote[(s.track, n)] = now
            try:
                models[n] = M.get(n)
            except Exception as exc:   # face model download failed (offline): show it as unavailable
                self.unavailable[n] = f"{type(exc).__name__}: {exc}"
        if models:
            x0, y0, x1, y1 = rec.face_box(s.landmarks, frame.shape)
            crop, lm = frame[y0:y1, x0:x1], s.landmarks - np.array([x0, y0], np.float32)
            probes = {n: m.extract(crop, lm) for n, m in models.items()}
        idents = {}
        with self.db_lock:
            if "iris" in names and s.good:
                idents["iris"] = self.db.identify({e: c.template for e, c in s.good.items()},
                                                  self.settings.threshold_for("iris"))
            for n, m in models.items():
                if probes[n]:
                    idents[n] = self.db.identify_with(m, probes[n], self.settings.threshold_for(n))
        out = {}
        for n, ident in idents.items():
            d = self._voters.setdefault((s.track, n), cam.Voter(LIVE_VOTES)).add(ident)
            out[n] = (ident, d)
            if n == self.settings.matcher:
                s.ident, s.decision = ident, d
        return out

    def _matcher_entry(self, name: str, old: dict | None, ident, d) -> dict:
        """One matcher's answer for one face: its last vote decision, plus the latest frame's distance."""
        thr = self.settings.threshold_for(name)
        e = dict(old or {"matcher": name, "title": M.CLASSES[name].title, "state": "waiting", "name": None,
                         "user_id": None, "distance": None, "confidence": None, "candidate": None})
        e["threshold"], e["decides"] = thr, name == self.settings.matcher
        if ident is not None:
            e["latest"] = round(float(ident.distance), 4) if np.isfinite(ident.distance) else None
            e["latest_name"] = ident.user.name if ident.user else None
            e["latest_known"] = ident.user is not None
            e["latest_confidence"] = round(confidence(ident.distance, name, thr), 3)
            latest = ident.user.id if ident.user else None
            if d is None and e["state"] in ("known", "unknown"):
                # the frames no longer agree with the vote: after STALE_FRAMES of them, stop showing it
                e["disagree"] = e.get("disagree", 0) + 1 if latest != e["user_id"] else 0
                if e["disagree"] >= STALE_FRAMES:
                    e.update(state="waiting", name=None, user_id=None, distance=None, confidence=None, disagree=0)
        if d is not None:
            e["disagree"] = 0
            e.update(state="known" if d.user is not None else "unknown",
                     name=d.user.name if d.user else None, user_id=d.user.id if d.user else None,
                     distance=round(d.distance, 4) if np.isfinite(d.distance) else None,
                     confidence=round(confidence(d.distance, name, thr), 3),
                     candidate=ident.candidate.name if ident is not None and ident.candidate else None)
        return e

    def _tentative(self, f: dict) -> dict | None:
        """The deciding matcher's answer for the latest frame, shown until the vote decides."""
        e = f.get("matchers", {}).get(self.settings.matcher)
        if not e or "latest_known" not in e:
            return None
        return {"known": e["latest_known"], "name": e["latest_name"], "confidence": e["latest_confidence"]}

    def face_matchers(self, f: dict) -> list[dict]:
        """A face's per-matcher answers in a fixed order, unavailable ones included (caller holds the lock)."""
        out = []
        for n in self.live_matchers:
            if n in self.unavailable:
                out.append({"matcher": n, "title": M.CLASSES[n].title, "state": "unavailable",
                            "decides": n == self.settings.matcher, "message": self.unavailable[n]})
            else:
                out.append(f.get("matchers", {}).get(n) or self._matcher_entry(n, None, None, None))
        return out

    # ------------------------------------------------------------ sessions

    def _record(self, frame: np.ndarray, st, now: float) -> None:
        r = self.recording
        if st.landmarks is not None and now - r["last"] >= 1.0 / REC_RATE and rec.usable(st.landmarks):
            rec.save_frame(r["folder"], r["saved"], frame, st.landmarks, now - r["t0"])
            r["saved"] += 1
            r["last"] = now
        done = now - r["t0"] >= r["seconds"]
        with self.lock:
            self.job.update(saved=r["saved"], progress=min(1.0, (now - r["t0"]) / r["seconds"]))
        if done:
            self.recording = None
            if r["saved"]:
                self.calibrated = sess.calibrated(self.rec_root)
                self._start_job("analyze", r["session"])
            else:
                with self.lock:
                    self.job.update(status="error", message="no usable frame: was a face in view with the eyes open?")

    def session_folder(self, session_id: str) -> Path:
        label, _, stamp = session_id.partition("/")
        if not (rec.check_label(label) and stamp and stamp.replace("-", "").isalnum()):
            raise ValueError("bad session id")
        folder = self.rec_root / label / stamp
        if not folder.is_dir():
            raise KeyError(session_id)
        return folder

    def busy(self) -> bool:
        with self.lock:
            return self.job is not None and self.job["status"] == "running"

    def start_recording(self, label: str, seconds: float) -> dict:
        rec.check_label(label)
        lo, hi = REC_SECONDS
        if not lo <= seconds <= hi:
            raise ValueError(f"seconds must be between {lo} and {hi}")
        if self.busy():
            raise ValueError("a recording or analysis is already running")
        if self.status != "running":
            raise ValueError("the camera is not running")
        folder = self.rec_root / label / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        session = f"{label}/{folder.name}"
        with self.lock:
            self.job = {"kind": "record", "session": session, "status": "running", "progress": 0.0,
                        "saved": 0, "seconds": seconds, "message": "recording"}
        self.recording = {"folder": folder, "session": session, "t0": time.monotonic(), "last": 0.0,
                          "seconds": float(seconds), "saved": 0}
        return dict(self.job)

    def start_analysis(self, session_id: str) -> dict:
        self.session_folder(session_id)
        if self.busy():
            raise ValueError("a recording or analysis is already running")
        self._start_job("analyze", session_id)
        return dict(self.job)

    def _start_job(self, kind: str, session_id: str) -> None:
        with self.lock:
            self.job = {"kind": kind, "session": session_id, "status": "running", "progress": 0.0,
                        "message": "starting"}

        def progress(msg: str, frac: float) -> None:
            with self.lock:
                self.job.update(message=msg, progress=round(frac, 3))

        def work() -> None:
            try:
                db = Database(self.db_root)   # its own copy: the live matcher keeps running meanwhile
                thresholds = {n: self.settings.threshold_for(n) for n in M.NAMES}
                sess.analyze(self.session_folder(session_id), db, thresholds, self.analysis_matchers,
                             progress=progress)
                with self.lock:
                    self.job.update(status="done", progress=1.0, message="done")
            except Exception as exc:
                with self.lock:
                    self.job.update(status="error", message=f"{type(exc).__name__}: {exc}")

        self._job_thread = threading.Thread(target=work, name="iris-analysis", daemon=True)
        self._job_thread.start()

    def sessions(self) -> list[dict]:
        out = []
        for folder in reversed(sess.find_sessions(self.rec_root)):
            item = {"id": f"{sess.label_of(folder)}/{folder.name}", "label": sess.label_of(folder),
                    "stamp": folder.name, "frames": len(list(folder.glob("[0-9][0-9][0-9][0-9].npz"))),
                    "analyzed": (folder / sess.ANALYSIS_JSON).exists(), "votes": None}
            if item["analyzed"]:
                try:
                    a = json.loads((folder / sess.ANALYSIS_JSON).read_text(encoding="utf-8"))
                    item["votes"] = {n: r["vote"]["name"] for n, r in a["matchers"].items()}
                except (ValueError, KeyError):
                    item["analyzed"] = False
            out.append(item)
        return out

    def analysis(self, session_id: str) -> dict | None:
        path = self.session_folder(session_id) / sess.ANALYSIS_JSON
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def enroll_session(self, session_id: str, name: str):
        folder = self.session_folder(session_id)
        if self.busy():
            raise ValueError("wait for the running recording or analysis to finish")
        with self.db_lock:
            user = sess.enroll(folder, self.db, name, self.settings.raw_shots, self.settings.enroll_shots)
        self._reset_vote.set()
        return user

    def _log_decision(self, r: dict) -> None:
        """Append to the decision log when the answer changes, or repeats after DECISION_REPEAT_S."""
        last = self.decisions[-1] if self.decisions else None
        if last and last["user_id"] == r["user_id"] and last["known"] == r["known"] \
                and r["at"] - last["at"] < DECISION_REPEAT_S:
            return
        self.decisions.append({k: r[k] for k in ("known", "user_id", "name", "distance", "candidate", "at")})

    # ------------------------------------------------------------ read side

    def state(self) -> dict:
        with self.lock:
            now = time.monotonic()
            return {
                "status": self.status, "message": self.message,
                "camera": self.camera_index, "frame_size": self.frame_size,
                "seq": self.seq, "hint": self.hint,
                "min_iris_px": cam.MIN_IRIS_PX,
                "gate": {"min_iris_px": cam.MIN_IRIS_PX, "min_sharpness": cam.MIN_SHARPNESS,
                         "min_openness": cam.MIN_OPENNESS, "max_motion": cam.MAX_MOTION},
                "eyes": self.eyes,
                "good_per_s": len([t for t in self._good_times if now - t < 1.0]),
                "snapshot_at": self.snapshot_at,
                "result": self.result,
                "faces": [{"track": t, "box": f["box"], "focused": t == self.focus,
                           "known": bool(f["result"] and f["result"]["known"]),
                           "name": f["result"]["name"] if f["result"] else None,
                           "confidence": f["result"]["confidence"] if f["result"] else None,
                           "decided": f["result"] is not None,
                           "tentative": self._tentative(f)}
                          for t, f in self.faces.items() if "box" in f],
                "matchers": self.face_matchers(self.faces.get(self.focus, {})),
                "deciding": self.settings.matcher,
                "focus": self.focus,
                "prompt": self.prompt,
                "mode": self.mode,
                "enrollment": self.enrollment.progress() if self.enrollment else None,
                "users": len(self.db.users),
                "history": [{"t": t, "d": d, "eyes": eyes} for t, d, eyes in self.history],
                "decisions": list(self.decisions),
                "threshold": self.settings.active_threshold,
                "matcher": M.describe(self.settings.matcher),
                "unavailable": dict(self.unavailable),
                "job": dict(self.job) if self.job else None,
                "calibrated": self.calibrated,
            }

    def touch(self) -> None:
        """A page is open; keeps (or brings back) the camera."""
        self.last_client = time.monotonic()

    def image(self, eye: str, kind: str) -> bytes | None:
        with self.lock:
            return self.images.get((eye, kind))

    def video_frame(self) -> bytes | None:
        source = self.source
        if source is None:
            return None
        frame, _ = source.latest()
        if frame is None:
            return None
        with self.lock:
            circles = list(self.circles)
            reg = self.enrollment.track if self.mode == "register" and self.enrollment else None
            faces = []
            for t, f in self.faces.items():
                if "box" not in f:
                    continue
                label, kind = ("Registering", "register") if t == reg else face_label(f["result"], self._tentative(f))
                faces.append((f["box"], label, kind, t == (reg if reg is not None else self.focus)))
        return jpeg(display_frame(frame, circles, faces=faces), 75)

    def focus_track(self, track: int) -> int | None:
        """focus_at() for a face given by its track id."""
        with self.lock:
            f = self.faces.get(track)
            if not f or "box" not in f or not self.frame_size:
                return None
            x0, y0, x1, y1 = f["box"]
            x, y = (x0 + x1) / 2 / self.frame_size[0], (y0 + y1) / 2 / self.frame_size[1]
        return self.focus_at(x, y)

    def focus_at(self, x: float, y: float) -> int | None:
        """Follow the face at (x, y), fractions of the unmirrored frame; while registering, register it.
        Returns the chosen track, or None when no face is there."""
        with self.lock:
            if not self.frame_size:
                return None
            px, py = x * self.frame_size[0], y * self.frame_size[1]
            best, best_d = None, float("inf")
            for t, f in self.faces.items():
                if "box" not in f:
                    continue
                x0, y0, x1, y1 = f["box"]
                d = np.hypot(px - (x0 + x1) / 2, py - (y0 + y1) / 2) / max(x1 - x0, 1.0)
                inside = x0 <= px <= x1 and y0 <= py <= y1
                if (inside or d < 0.8) and d < best_d:
                    best, best_d = t, d
            if best is None:
                return None
            if self.mode == "register" and self.enrollment is not None:
                if self.enrollment.track != best:
                    keep = (self.enrollment.target, self.enrollment.raw_target)
                    self.enrollment = Enrollment(track=best, target=keep[0], raw_target=keep[1])
            else:
                self.focus = best
                self.result = r = self.faces[best]["result"]
                self.prompt = bool(r and not r["known"] and time.monotonic() >= self.cooldown_until)
            return best

    # ------------------------------------------------------------ commands

    def dismiss_prompt(self) -> None:
        with self.lock:
            self.prompt = False
            self.cooldown_until = time.monotonic() + PROMPT_COOLDOWN_S

    def start_registration(self) -> None:
        with self.lock:
            # the face the panels follow is the one registered; with no face yet, the first one to appear
            track = self.focus if self.focus in self.faces else None
            self.mode, self.prompt, self.result = "register", False, None
            self.enrollment = Enrollment(track=track, target=self.settings.enroll_shots,
                                         raw_target=self.settings.raw_shots)

    def cancel_registration(self) -> None:
        with self.lock:
            self.mode, self.enrollment = "identify", None
            self.cooldown_until = time.monotonic() + PROMPT_COOLDOWN_S
        self._reset_vote.set()

    def save_registration(self, name: str):
        """Enroll the collected shots under name. Raises ValueError with a readable message."""
        with self.lock:
            enrollment = self.enrollment
        if self.mode != "register" or enrollment is None:
            raise ValueError("no registration in progress")
        captures = enrollment.captures()
        if not captures and len(enrollment.raw) < MIN_RAW:
            raise ValueError(f"need {MIN_CAPTURES} good shots of at least one eye, or {MIN_RAW} face shots")
        with self.db_lock:
            user = self.db.enroll(name, captures, enrollment.thumb, enrollment.raw)
        with self.lock:
            self.mode, self.enrollment, self.prompt, self.result = "identify", None, False, None
        self._reset_vote.set()
        return user

    def delete_user(self, user_id: str) -> bool:
        with self.db_lock:
            ok = self.db.delete(user_id)
        if ok:
            with self.lock:
                if self.result and self.result.get("user_id") == user_id:
                    self.result = None
            self._reset_vote.set()
        return ok

    def users(self) -> list[dict]:
        with self.db_lock:
            return [{**asdict(u), "has_thumb": (self.db.root / "users" / u.id / "thumb.png").exists()}
                    for u in self.db.users]

    def thumbnail(self, user_id: str) -> bytes | None:
        with self.db_lock:
            img = self.db.thumbnail(user_id)
        return jpeg(img) if img is not None else None

    def update_settings(self, camera: int | None, threshold: float, matcher: str | None = None,
                        enroll_shots: int | None = None, raw_shots: int | None = None) -> dict:
        """threshold applies to matcher (default: the current one), which becomes the live matcher.
        enroll_shots / raw_shots: None keeps the current value."""
        matcher = matcher or self.settings.matcher
        enroll_shots = self.settings.enroll_shots if enroll_shots is None else enroll_shots
        raw_shots = self.settings.raw_shots if raw_shots is None else raw_shots
        for label, v, (lo, hi) in (("iris shots per eye", enroll_shots, ENROLL_RANGE),
                                   ("face shots", raw_shots, RAW_RANGE)):
            if not lo <= v <= hi:
                raise ValueError(f"{label} must be between {lo} and {hi}")
        if matcher not in M.NAMES:
            raise ValueError(f"matcher must be one of {', '.join(M.NAMES)}")
        lo, hi = M.CLASSES[matcher].threshold_range
        if not lo <= threshold <= hi:
            raise ValueError(f"threshold must be between {lo} and {hi}")
        if camera is not None and not 0 <= camera <= 9:
            raise ValueError("camera index must be 0-9, or empty for auto-detect")
        changed_camera = camera != self.settings.camera
        thr = round(float(threshold), 3)
        thresholds = {k: v for k, v in self.settings.thresholds.items() if k != matcher}
        if matcher != "iris":
            thresholds[matcher] = thr
        self.settings = Settings(camera, thr if matcher == "iris" else self.settings.threshold, matcher, thresholds,
                                 int(enroll_shots), int(raw_shots))
        self.settings.save(self.settings_path)
        with self.db_lock:
            self.db.threshold = self.settings.threshold
        self._reset_vote.set()
        if changed_camera:
            self.camera_override = None
            self._reconnect.set()
        return asdict(self.settings)

    # ------------------------------------------------------------ upload mode

    def upload(self, filename: str, data: bytes) -> dict:
        """Analyse an uploaded photo or video: for each person in it, the gate report, every
        matcher's answer and the result card.

        Raises ValueError (bad type, size, unreadable file). The analysis is kept under the
        returned id for its images and for register_upload()."""
        kind, frames = up.read_upload(filename, data)
        with self.upload_lock:
            if self._upload_capture is None:
                self._upload_capture = self._make_capture()
            per_frame = [up.analyze_frame(self._upload_capture, f, t) for t, f in frames]
        groups = up.people(per_frame, [t for t, _ in frames])
        active = self.settings.matcher
        names = tuple(dict.fromkeys((*self.analysis_matchers, active)))
        thresholds = {n: self.settings.threshold_for(n) for n in M.NAMES}
        uid = uuid.uuid4().hex[:12]
        images, materials, persons = {}, {}, []
        with self.db_lock:
            n_users = len(self.db.users)
            for pid, shots in groups.items():
                answers = [up.identify(s, self.db, names, thresholds) for s in shots]
                result = self._upload_result(kind, answers, active)
                want = result["user_id"] if result else None
                show = max(range(len(shots)), key=lambda i: (len(shots[i].good),
                           (answers[i].get(active) or {}).get("user_id") == want, -i))
                shot = shots[show]
                for e, c in shot.caps.items():
                    for k, v in eye_images(c).items():
                        images[(f"{pid}{e}", k)] = v
                usable = [i for i, s in enumerate(shots) if s.usable and s.face is not None]
                materials[pid] = {
                    "iris": {e: [s.caps[e].template for s in shots if e in s.good] for e in EYES},
                    "raw": [shots[i].face for i in sess.spread(usable, up.KEEP_RAW)],
                    "thumb": next((s.thumb for s in shots if s.good), shots[0].thumb),
                }
                persons.append({
                    "person": pid, "frames": len(shots), "label": None,
                    "eyes": {e: {"good": c.good, "failed": list(c.failed),
                                 "scores": {k: (None if v is None else round(float(v), 3)) for k, v in c.scores.items()},
                                 "images": [k for (part, k) in images if part == f"{pid}{e}"]}
                             for e, c in shot.caps.items()},
                    "frame_list": [{"t": s.t, "usable": s.usable, "reasons": s.reasons(),
                                    "eyes": {e: {"good": c.good, "failed": list(c.failed)} for e, c in s.caps.items()}}
                                   for s in shots],
                    "material": {"L": len(materials[pid]["iris"]["L"]), "R": len(materials[pid]["iris"]["R"]),
                                 "raw": len(materials[pid]["raw"])},
                    "matchers": {n: self._with_confidence(n, self._summary(kind, answers, n)) for n in names},
                    "result": result,
                })
        # the frame shown: the one with the most people, each boxed with their number and answer
        best = max(range(len(frames)), key=lambda i: (len(per_frame[i]), -i))
        by_pid = {p["person"]: p for p in persons}
        boxes = []
        for s in per_frame[best]:
            r = by_pid[s.person]["result"]
            text, kind_ = face_label(r)
            boxes.append((s.box, f"{s.person}: {text}" if len(persons) > 1 else text,
                          kind_ if r is not None else "pending", False))
        circles = [(*c.geometry.center, c.geometry.radius, c.good) for s in per_frame[best] for c in s.caps.values()]
        images[("frame", "frame")] = jpeg(display_frame(frames[best][1], circles, 480, boxes, mirror=False))
        report = {
            "id": uid, "file": filename, "kind": kind, "frames": len(frames),
            "seconds": frames[-1][0] if kind == "video" else None,
            "faces": sum(bool(x) for x in per_frame),
            "no_face": [t for (t, _), x in zip(frames, per_frame) if not x],
            "people": persons, "matcher": active, "threshold": self.settings.active_threshold,
            "users": n_users, "calibrated": self.calibrated,
        }
        with self.lock:
            self.uploads[uid] = {"images": images, "material": materials, "file": filename}
            while len(self.uploads) > UPLOAD_KEEP:
                self.uploads.popitem(last=False)
        return report

    def _with_confidence(self, name: str, a: dict | None) -> dict | None:
        """Adds the matcher's threshold and the display confidence of its distance."""
        if a is None:
            return None
        thr = self.settings.threshold_for(name)
        d = a.get("distance")
        return {**a, "threshold": thr, "title": M.CLASSES[name].title,
                "confidence": round(confidence(d, name, thr), 3) if d is not None else None}

    @staticmethod
    def _summary(kind: str, answers: list[dict], name: str) -> dict | None:
        """One matcher's answer for one person of an upload: the photo's, or the video's vote."""
        per = [a.get(name) for a in answers]
        if kind == "photo":
            return per[0]
        v = up.vote(per)
        if not v["final"]:
            return {**v, "known": False}
        hits = [a for a in per if a is not None and a["user_id"] == v["user_id"]]
        dists = [a["distance"] for a in hits if a["distance"] is not None]
        return {**v, "known": v["user_id"] is not None,
                "name": hits[0]["name"] if hits and v["user_id"] else None,
                "distance": round(float(np.mean(dists)), 4) if dists else None,
                "candidate": hits[0]["candidate"] if hits else None}

    def _upload_result(self, kind: str, answers: list[dict], matcher: str) -> dict | None:
        """The result card for the active matcher, in the live card's format (None: no decision)."""
        s = self._summary(kind, answers, matcher)
        if s is None or (kind == "video" and not s["final"]):
            return None
        thr = self.settings.active_threshold
        dist = s["distance"] if s["distance"] is not None else float("inf")
        user = self.db.get(s["user_id"]) if s["user_id"] else None
        hits = [a[matcher] for a in answers if matcher in a and a[matcher]["user_id"] == s["user_id"]]
        eyes = {}
        for a in hits:
            for p, d in a["eyes"].items():
                eyes.setdefault(p, []).append(d)
        return {"known": user is not None, "user_id": user.id if user else None,
                "name": user.name if user else None,
                "distance": s["distance"], "confidence": round(confidence(dist, matcher, thr), 3),
                "threshold": thr, "matcher": matcher,
                "eyes": {p: round(float(np.mean(v)), 4) for p, v in eyes.items()},
                "candidate": s["candidate"],
                "has_thumb": bool(user) and (self.db.root / "users" / user.id / "thumb.png").exists(),
                "votes": s.get("agree", 1), "at": time.time()}

    def upload_image(self, upload_id: str, part: str, kind: str) -> bytes | None:
        with self.lock:
            u = self.uploads.get(upload_id)
            return u["images"].get((part, kind)) if u else None

    def register_upload(self, name: str, ids: list[str]):
        """Enroll people of analysed uploads under name, with the Settings shot counts.

        ids are "<upload id>:<person>", or a bare upload id when the file shows one person."""
        items = []
        with self.lock:
            for ref in ids:
                uid, _, person = ref.partition(":")
                u = self.uploads.get(uid)
                if u is None:
                    raise ValueError("some uploads are no longer in memory: upload the files again")
                mats = u["material"]
                if not person:
                    if len(mats) != 1:
                        raise ValueError(f"{u['file']} shows {len(mats)} people: pick the face to register")
                    person = str(next(iter(mats)))
                if not person.isdigit() or int(person) not in mats:
                    raise ValueError(f"{u['file']} has no person {person}")
                items.append(mats[int(person)])
        if not items:
            raise ValueError("no face picked")
        captures = {}
        for e in EYES:
            pool = [t for m in items for t in m["iris"][e]]
            if len(pool) >= MIN_CAPTURES:
                captures[e] = [pool[i] for i in sess.spread(list(range(len(pool))), self.settings.enroll_shots)]
        raw_pool = [r for m in items for r in m["raw"]]
        raw = [raw_pool[i] for i in sess.spread(list(range(len(raw_pool))), self.settings.raw_shots)]
        if not captures and len(raw) < MIN_RAW:
            counts = ", ".join(f"{e} {sum(len(m['iris'][e]) for m in items)}" for e in EYES)
            raise ValueError(f"not enough material: good iris shots {counts} (need {MIN_CAPTURES} of one eye), "
                             f"face shots {len(raw_pool)} (need {MIN_RAW})")
        thumb = next((m["thumb"] for m in items if m["thumb"] is not None), None)
        with self.db_lock:
            user = self.db.enroll(name, captures, thumb, raw)
        self._reset_vote.set()
        return user


# ----------------------------------------------------------------------------- HTTP

class NameBody(BaseModel):
    name: str


class SettingsBody(BaseModel):
    camera: int | None = None
    threshold: float
    matcher: str | None = None
    enroll_shots: int | None = None
    raw_shots: int | None = None


class FocusBody(BaseModel):
    x: float | None = None   # fractions of the unmirrored frame
    y: float | None = None
    track: int | None = None  # or a face by its track (the "people in view" chips)


class UploadRegisterBody(BaseModel):
    name: str
    ids: list[str]


class RecordBody(BaseModel):
    label: str
    seconds: float = 30


def create_app(engine: Engine | None = None, start_engine: bool = True):
    engine = engine or Engine()

    @asynccontextmanager
    async def lifespan(app):
        if start_engine:
            engine.start()
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(title="Iris recognition", lifespan=lifespan)
    app.state.engine = engine
    no_store = {"Cache-Control": "no-store"}

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next):
        # the page's own CSS/JS: always revalidate, so an updated app is never mixed with a cached file
        response = await call_next(request)
        if request.url.path.startswith(("/static/", "/explain/")):
            response.headers["Cache-Control"] = "no-cache"
        elif request.url.path.startswith("/api/") and "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"   # state, sessions and reports change
        return response

    def jpg(data: bytes | None) -> Response:
        if not data:
            raise HTTPException(404, "no image yet")
        return Response(data, media_type="image/jpeg", headers=no_store)

    @app.get("/api/state")
    def get_state(touch: int = 1):
        if touch:   # upload mode polls with touch=0, so the camera is released
            engine.touch()
        return engine.state()

    @app.get("/api/eye/{eye}/{kind}.jpg")
    def get_eye(eye: str, kind: str):
        if eye not in EYES or kind not in ("crop", "overlay", "strip"):
            raise HTTPException(404)
        return jpg(engine.image(eye, kind))

    @app.get("/api/register/shot/{eye}/{i}.jpg")
    def get_shot(eye: str, i: int):
        enrollment = engine.enrollment
        if enrollment is None or eye not in EYES or not 0 <= i < len(enrollment.previews[eye]):
            raise HTTPException(404)
        return jpg(enrollment.previews[eye][i])

    @app.get("/api/snapshot.jpg")
    def get_snapshot():
        return jpg(engine.snapshot)

    @app.get("/video.mjpg")
    async def video(request: Request):
        async def frames():
            boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            while not engine._stop.is_set():
                if await request.is_disconnected():
                    break
                engine.touch()
                data = await asyncio.to_thread(engine.video_frame)
                if data:
                    yield boundary + data + b"\r\n"
                await asyncio.sleep(1 / VIDEO_FPS)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers=no_store)

    @app.post("/api/focus")
    def post_focus(body: FocusBody):
        if body.track is not None:
            track = engine.focus_track(body.track)
        elif body.x is not None and body.y is not None:
            track = engine.focus_at(body.x, body.y)
        else:
            raise HTTPException(400, "give x and y, or track")
        if track is None:
            raise HTTPException(404, "no face there")
        return {"track": track}

    @app.post("/api/prompt/dismiss")
    def post_dismiss():
        engine.dismiss_prompt()
        return {"ok": True}

    @app.post("/api/register/start")
    def post_register_start():
        engine.start_registration()
        return {"ok": True}

    @app.post("/api/register/cancel")
    def post_register_cancel():
        engine.cancel_registration()
        return {"ok": True}

    @app.post("/api/register/save")
    def post_register_save(body: NameBody):
        try:
            user = engine.save_registration(body.name)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return asdict(user)

    @app.get("/api/users")
    def get_users():
        return engine.users()

    @app.delete("/api/users/{user_id}")
    def delete_user(user_id: str):
        if not engine.delete_user(user_id):
            raise HTTPException(404, "no such user")
        return {"ok": True}

    @app.get("/api/users/{user_id}/thumb.jpg")
    def get_thumb(user_id: str):
        return jpg(engine.thumbnail(user_id))

    @app.get("/api/settings")
    def get_settings():
        return {**asdict(engine.settings), "threshold_range": THRESHOLD_RANGE,
                "default_threshold": DEFAULT_THRESHOLD, "camera_in_use": engine.camera_index,
                "enroll_range": ENROLL_RANGE, "raw_range": RAW_RANGE,
                "matchers": [{**M.describe(n), "threshold": engine.settings.threshold_for(n)} for n in M.NAMES]}

    @app.post("/api/settings")
    def post_settings(body: SettingsBody):
        try:
            return engine.update_settings(body.camera, body.threshold, body.matcher,
                                          body.enroll_shots, body.raw_shots)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    def folder_of(label: str, stamp: str) -> Path:
        try:
            return engine.session_folder(f"{label}/{stamp}")
        except (ValueError, KeyError):
            raise HTTPException(404, "no such session")

    @app.get("/api/sessions")
    def get_sessions():
        return {"sessions": engine.sessions(), "job": engine.state()["job"],
                "rec_seconds": REC_SECONDS}

    @app.post("/api/sessions/record")
    def post_record(body: RecordBody):
        try:
            return engine.start_recording(body.label, body.seconds)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/sessions/{label}/{stamp}/analyze")
    def post_analyze(label: str, stamp: str):
        folder_of(label, stamp)
        try:
            return engine.start_analysis(f"{label}/{stamp}")
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/api/sessions/{label}/{stamp}/analysis")
    def get_analysis(label: str, stamp: str):
        folder_of(label, stamp)
        a = engine.analysis(f"{label}/{stamp}")
        if a is None:
            raise HTTPException(404, "not analysed yet")
        return a

    @app.get("/api/sessions/{label}/{stamp}/img/{name}")
    def get_session_image(label: str, stamp: str, name: str):
        folder = folder_of(label, stamp)
        if not (name.endswith(".jpg") and name[:-4].replace("_", "").replace("-", "").isalnum()):
            raise HTTPException(404)
        path = folder / sess.ANALYSIS_DIR / name
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/sessions/{label}/{stamp}/enroll")
    def post_enroll_session(label: str, stamp: str, body: NameBody):
        folder_of(label, stamp)
        try:
            return asdict(engine.enroll_session(f"{label}/{stamp}", body.name))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    # ---------------------------------------------------------------- upload mode
    @app.get("/api/upload/limits")
    def get_upload_limits():
        return {**up.limits(), "enroll_shots": engine.settings.enroll_shots,
                "raw_shots": engine.settings.raw_shots, "min_captures": MIN_CAPTURES, "min_raw": MIN_RAW}

    @app.post("/api/upload")
    async def post_upload(request: Request, filename: str):
        # the file is the raw request body (no multipart parser needed); its name is a query parameter
        try:
            kind = up.kind_of(filename)
            size = int(request.headers.get("content-length") or 0)
            if size:
                up.check_size(kind, size)
        except ValueError as exc:
            raise HTTPException(413 if "limit" in str(exc) else 415, str(exc))
        data = await request.body()
        try:
            return await asyncio.to_thread(engine.upload, filename, data)
        except ValueError as exc:
            raise HTTPException(413 if "limit" in str(exc) else 400, str(exc))

    @app.get("/api/upload/{upload_id}/{part}/{kind}.jpg")
    def get_upload_image(upload_id: str, part: str, kind: str):
        # part: "frame", or a person number and an eye ("1L")
        if kind not in ("crop", "overlay", "strip", "frame"):
            raise HTTPException(404)
        return jpg(engine.upload_image(upload_id, part, kind))

    @app.post("/api/upload/register")
    def post_upload_register(body: UploadRegisterBody):
        try:
            return asdict(engine.register_upload(body.name, body.ids))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html", headers=no_store)

    # "How it works": a static page built by `python -m iris.explain`; it also opens straight from the file
    app.mount("/explain", StaticFiles(directory=WEB_DIR / "explain", html=True), name="explain")
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def already_running(url: str) -> bool:
    """True when this app already answers on url (a second launch then only opens the browser)."""
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}/api/settings", timeout=1) as r:
            return "threshold" in json.loads(r.read())
    except (OSError, ValueError):
        return False


def main(argv=None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: settings, then auto-detect)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--demo", type=Path, default=None, metavar="FILE",
                    help="play this photo or video instead of the camera (demonstrations, screenshots)")
    ap.add_argument("--db", type=Path, default=DB_DIR, help="database folder (default: db/)")
    ap.add_argument("--rec", type=Path, default=sess.REC_DIR, help="recorded sessions folder")
    args = ap.parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    if already_running(url):
        print(f"the app is already running on {url}; opening it")
        if not args.no_browser:
            webbrowser.open(url)
        return
    app = create_app(Engine(db_root=args.db, camera=args.camera, rec_root=args.rec, demo=args.demo))
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    print(f"iris app on {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
