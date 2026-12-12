"""Local web app: live identification, guided registration, users and settings.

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
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import webbrowser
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
from .config import DB_DIR
from .database import DEFAULT_THRESHOLD, EYES, MIN_CAPTURES, Database

WEB_DIR = Path(__file__).parent / "web"
ENROLL_TARGET = 5          # shots per eye the guided capture aims for (>= MIN_CAPTURES)
ENROLL_SPACING_S = 0.4     # minimum time between two shots of the same eye, so they are not one frame
PROMPT_COOLDOWN_S = 30.0
IDLE_RELEASE_S = 10.0     # the camera is released when no page has polled for this long
HISTORY_S = 60.0          # per-frame match distances kept for the chart
DECISION_LOG = 8          # decision changes kept for the log
DECISION_REPEAT_S = 10.0  # an unchanged decision is logged again after this long   # "Not now" or cancel silences the register prompt for this long
VIDEO_WIDTH = 960
VIDEO_FPS = 25
JPEG_QUALITY = 82
THRESHOLD_RANGE = (0.20, 0.50)
# Confidence shown on the result card: a linear map of the fused Hamming distance,
# 0.50 (what two unrelated irises give: half the bits disagree) -> 0% and 0.25 -> 100%.
CHANCE_DISTANCE, STRONG_DISTANCE = 0.50, 0.25


def confidence(distance: float) -> float:
    if not np.isfinite(distance):
        return 0.0
    return float(np.clip((CHANCE_DISTANCE - distance) / (CHANCE_DISTANCE - STRONG_DISTANCE), 0.0, 1.0))


# ----------------------------------------------------------------------------- settings

@dataclass
class Settings:
    camera: int | None = None          # None = auto-detect
    threshold: float = DEFAULT_THRESHOLD

    @classmethod
    def load(cls, path: Path) -> "Settings":
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return cls(**{k: v for k, v in data.items() if k in ("camera", "threshold")})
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


def display_frame(frame: np.ndarray, circles: list[tuple[float, float, float, bool]],
                  width: int = VIDEO_WIDTH) -> np.ndarray:
    """Downscaled, mirrored frame with the iris circles drawn (green = passed the gate)."""
    scale = width / frame.shape[1]
    view = cv2.resize(frame, (width, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    view = cv2.flip(view, 1)
    for x, y, r, good in circles:
        center = (round(width - x * scale), round(y * scale))
        cv2.circle(view, center, max(2, round(r * scale)), (120, 200, 90) if good else (80, 170, 235),
                   2, cv2.LINE_AA)
    return view


# ----------------------------------------------------------------------------- engine

@dataclass
class Enrollment:
    shots: dict[str, list] = field(default_factory=lambda: {e: [] for e in EYES})
    last: dict[str, float] = field(default_factory=lambda: {e: 0.0 for e in EYES})
    thumb: np.ndarray | None = None
    previews: dict[str, list] = field(default_factory=lambda: {e: [] for e in EYES})  # JPEG per shot

    def progress(self) -> dict:
        counts = {e: len(v) for e, v in self.shots.items()}
        return {"counts": counts, "target": ENROLL_TARGET, "min": MIN_CAPTURES,
                "ready": any(n >= MIN_CAPTURES for n in counts.values()),
                "complete": all(n >= ENROLL_TARGET for n in counts.values())}

    def add(self, good: dict[str, cam.EyeCapture], now: float) -> bool:
        took = False
        for e, c in good.items():
            if len(self.shots[e]) < ENROLL_TARGET and now - self.last[e] >= ENROLL_SPACING_S:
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
                 open_source=None, make_pipeline=None):
        self.db_root = Path(db_root)
        self.settings_path = self.db_root / "settings.json"
        self.settings = Settings.load(self.settings_path)
        self.camera_override = camera                       # --camera: used, not saved
        self.db = Database(self.db_root, self.settings.threshold)
        self._open_source = open_source or (lambda idx: cam.Camera(idx).start())
        self._make_pipeline = make_pipeline or (lambda db: cam.LivePipeline(db))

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
        idx = cam.camera_index(requested)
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
                pipeline.voter.reset()
            try:
                self._process(pipeline, frame, time.monotonic())
            except Exception as exc:  # keep the worker alive; show the error on the page
                self._set_status("error", f"{type(exc).__name__}: {exc}")
                time.sleep(0.2)
        if pipeline is not None and hasattr(pipeline, "close"):
            pipeline.close()

    # ------------------------------------------------------------ one frame

    def _process(self, pipeline, frame: np.ndarray, now: float) -> None:
        with self.lock:
            mode = self.mode
        st = pipeline.step(frame, now, identify=False)
        if mode == "identify":
            with self.db_lock:
                pipeline.vote(st)
        images = {(e, k): v for e, c in st.good.items() for k, v in eye_images(c).items()}
        snapshot = jpeg(display_frame(frame, [], 480)) if st.good else None
        thumb = (face_thumbnail(frame, st.landmarks)
                 if st.good and mode == "register" and self.enrollment is not None
                 and self.enrollment.thumb is None else None)

        with self.lock:
            self.seq += 1
            self.frame_size = (frame.shape[1], frame.shape[0])
            self.circles = [(*c.geometry.center, c.geometry.radius, c.good) for c in st.caps.values()]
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
            if st.face_lost:
                self.result, self.prompt, self.cooldown_until = None, False, 0.0
            if st.ident is not None and st.ident.candidate is not None:
                wall = time.time()
                self.history.append((wall, round(st.ident.distance, 4),
                                     {e: round(v, 4) for e, v in st.ident.eyes.items()}))
                while self.history and wall - self.history[0][0] > HISTORY_S:
                    self.history.popleft()
            if mode == "register" and self.enrollment is not None:
                if thumb is not None:
                    self.enrollment.thumb = thumb
                self.enrollment.add(st.good, now)
            elif st.decision is not None:
                d = st.decision
                ident = st.ident
                cand = ident.candidate if ident is not None else None
                self.result = {
                    "known": d.user is not None,
                    "user_id": d.user.id if d.user else None,
                    "name": d.user.name if d.user else None,
                    "distance": round(d.distance, 4) if np.isfinite(d.distance) else None,
                    "confidence": round(confidence(d.distance), 3),
                    "threshold": self.db.threshold,
                    "eyes": {e: round(v, 4) for e, v in (ident.eyes if ident else {}).items()},
                    "candidate": cand.name if cand is not None else None,
                    "has_thumb": bool(d.user) and (self.db.root / "users" / d.user.id / "thumb.png").exists(),
                    "votes": d.votes,
                    "at": time.time(),
                }
                self._log_decision(self.result)
                if d.user is not None:
                    self.prompt = False
                elif now >= self.cooldown_until:
                    self.prompt = True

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
                "prompt": self.prompt,
                "mode": self.mode,
                "enrollment": self.enrollment.progress() if self.enrollment else None,
                "users": len(self.db.users),
                "history": [{"t": t, "d": d, "eyes": eyes} for t, d, eyes in self.history],
                "decisions": list(self.decisions),
                "threshold": self.db.threshold,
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
        return jpeg(display_frame(frame, circles), 75)

    # ------------------------------------------------------------ commands

    def dismiss_prompt(self) -> None:
        with self.lock:
            self.prompt = False
            self.cooldown_until = time.monotonic() + PROMPT_COOLDOWN_S

    def start_registration(self) -> None:
        with self.lock:
            self.mode, self.enrollment, self.prompt, self.result = "register", Enrollment(), False, None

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
        if not captures:
            raise ValueError(f"need {MIN_CAPTURES} good shots of at least one eye")
        with self.db_lock:
            user = self.db.enroll(name, captures, enrollment.thumb)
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

    def update_settings(self, camera: int | None, threshold: float) -> dict:
        lo, hi = THRESHOLD_RANGE
        if not lo <= threshold <= hi:
            raise ValueError(f"threshold must be between {lo} and {hi}")
        if camera is not None and not 0 <= camera <= 9:
            raise ValueError("camera index must be 0-9, or empty for auto-detect")
        changed_camera = camera != self.settings.camera
        self.settings = Settings(camera, round(float(threshold), 3))
        self.settings.save(self.settings_path)
        with self.db_lock:
            self.db.threshold = self.settings.threshold
        self._reset_vote.set()
        if changed_camera:
            self.camera_override = None
            self._reconnect.set()
        return asdict(self.settings)


# ----------------------------------------------------------------------------- HTTP

class NameBody(BaseModel):
    name: str


class SettingsBody(BaseModel):
    camera: int | None = None
    threshold: float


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
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def jpg(data: bytes | None) -> Response:
        if not data:
            raise HTTPException(404, "no image yet")
        return Response(data, media_type="image/jpeg", headers=no_store)

    @app.get("/api/state")
    def get_state():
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
                "default_threshold": DEFAULT_THRESHOLD, "camera_in_use": engine.camera_index}

    @app.post("/api/settings")
    def post_settings(body: SettingsBody):
        try:
            return engine.update_settings(body.camera, body.threshold)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html", headers=no_store)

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
    args = ap.parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    if already_running(url):
        print(f"the app is already running on {url}; opening it")
        if not args.no_browser:
            webbrowser.open(url)
        return
    app = create_app(Engine(camera=args.camera))
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, (url,)).start()
    print(f"iris app on {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
