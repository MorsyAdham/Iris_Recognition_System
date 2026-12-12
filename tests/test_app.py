"""Web app: engine state machine and HTTP API, with a fake camera and a fake face pipeline."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from iris import camera as cam
from iris.app import ENROLL_TARGET, Engine, confidence, create_app
from iris.encode import Template

RNG = np.random.default_rng(3)
SHAPE = (16, 256, 2)


def iris_code():
    return RNG.random(SHAPE) < 0.5


def capture(code, flip=0.1):
    return Template(code ^ (RNG.random(SHAPE) < flip), RNG.random(SHAPE) < 0.9)


class FakeSource:
    def __init__(self, index):
        self.index, self.n = index, 0
        self.frame = np.full((360, 640, 3), 90, np.uint8)
        self.stopped = False

    def latest(self):
        self.n += 1
        return self.frame, self.n

    def stop(self):
        self.stopped = True


class FakePipeline(cam.LivePipeline):
    """LivePipeline whose 'camera' shows `person` (eye -> iris code), or no face when None."""

    def __init__(self, db):
        super().__init__(db, tracker=object())
        self.person = None

    def close(self):
        pass

    def step(self, frame, now=None, identify=True):
        now = time.monotonic() if now is None else now
        if self.person is None:
            lost = now - self.last_face > cam.FACE_LOST_S
            if lost:
                self.voter.reset()
            return cam.Step(None, {}, {}, hint="no_face", face_lost=lost)
        self.last_face = now
        caps = {}
        for eye, code in self.person.items():
            geom = cam.EyeGeometry(eye, (200.0 if eye == "R" else 440.0, 180.0), 20.0, 0.3)
            crop = np.full((cam.CROP_SIZE, cam.CROP_SIZE, 3), 120, np.uint8)
            scores = {"iris_px": 20.0, "sharpness": 150.0, "openness": 0.3, "motion": 0.01}
            caps[eye] = cam.EyeCapture(eye, geom, crop, crop[:, :, 2].copy(), (140.0, 140.0, 54.0),
                                       scores, [], strip=np.full((64, 512), 128.0), template=capture(code))
        landmarks = np.array([[150.0, 100.0], [500.0, 300.0]])
        out = cam.Step(landmarks, caps, dict(caps), hint=None)
        if identify:
            self.vote(out)
        return out


@pytest.fixture
def setup(tmp_path):
    pipe = {}

    def make(db):
        pipe["p"] = FakePipeline(db)
        return pipe["p"]

    engine = Engine(tmp_path / "db", camera=0, open_source=FakeSource, make_pipeline=make)
    engine.source = FakeSource(0)
    pipeline = make(engine.db)
    client = TestClient(create_app(engine, start_engine=False))
    clock = {"t": time.monotonic()}

    def frames(person, n=1, dt=0.5):
        pipeline.person = person
        for _ in range(n):
            clock["t"] += dt
            engine._process(pipeline, engine.source.frame, clock["t"])
        return engine.state()

    return engine, pipeline, client, frames


ANN = {"L": iris_code(), "R": iris_code()}
BOB = {"L": iris_code(), "R": iris_code()}


def test_confidence_scale():
    assert confidence(0.5) == 0.0 and confidence(0.25) == 1.0 and confidence(float("inf")) == 0.0
    assert 0.3 < confidence(0.40) < 0.5


def test_unknown_person_is_prompted_once(setup):
    engine, _, client, frames = setup
    s = frames(ANN, 2)
    assert s["result"] is None and not s["prompt"]            # fewer than K votes
    s = frames(ANN, 1)
    assert s["result"]["known"] is False and s["prompt"] is True
    assert client.post("/api/prompt/dismiss").status_code == 200
    engine.cooldown_until = float("inf")                       # cooldown in force
    s = frames(ANN, 3)
    assert s["result"]["known"] is False and s["prompt"] is False


def test_register_then_identify(setup):
    engine, _, client, frames = setup
    frames(ANN, 3)
    assert client.post("/api/register/start").status_code == 200
    s = frames(ANN, 2)
    assert s["mode"] == "register" and s["enrollment"]["counts"] == {"L": 2, "R": 2}
    assert not s["enrollment"]["ready"]
    assert client.post("/api/register/save", json={"name": "Ann"}).status_code == 400   # too few shots
    s = frames(ANN, ENROLL_TARGET + 2)
    assert s["enrollment"]["counts"] == {"L": ENROLL_TARGET, "R": ENROLL_TARGET} and s["enrollment"]["complete"]
    r = client.post("/api/register/save", json={"name": "  Ann  "})
    assert r.status_code == 200 and r.json()["name"] == "Ann" and r.json()["eyes"] == {"L": 5, "R": 5}
    s = engine.state()
    assert s["mode"] == "identify" and s["users"] == 1

    s = frames(ANN, 3)
    assert s["result"]["known"] and s["result"]["name"] == "Ann" and s["result"]["distance"] < 0.3
    assert not s["prompt"]
    s = frames(BOB, 3)
    assert s["result"]["known"] is False and s["result"]["candidate"] == "Ann" and s["prompt"]

    users = client.get("/api/users").json()
    assert [u["name"] for u in users] == ["Ann"] and users[0]["has_thumb"]
    assert client.get(f"/api/users/{users[0]['id']}/thumb.jpg").content[:2] == b"\xff\xd8"


def test_shots_are_spaced_in_time(setup):
    engine, _, client, frames = setup
    client.post("/api/register/start")
    s = frames(ANN, 6, dt=0.05)        # six frames within 0.3 s give one shot per eye
    assert s["enrollment"]["counts"] == {"L": 1, "R": 1}


def test_one_eye_registration(setup):
    engine, _, client, frames = setup
    client.post("/api/register/start")
    frames({"L": ANN["L"]}, 4)
    r = client.post("/api/register/save", json={"name": "Left only"})
    assert r.status_code == 200 and r.json()["eyes"] == {"L": 4}


def test_cancel_and_empty_name(setup):
    engine, _, client, frames = setup
    client.post("/api/register/start")
    frames(ANN, 4)
    assert client.post("/api/register/save", json={"name": "   "}).status_code == 400
    client.post("/api/register/cancel")
    s = engine.state()
    assert s["mode"] == "identify" and s["enrollment"] is None and s["users"] == 0
    assert client.post("/api/register/save", json={"name": "Ann"}).status_code == 400


def test_face_lost_clears_result(setup):
    engine, _, client, frames = setup
    frames(ANN, 3)
    assert engine.state()["result"] is not None
    s = frames(None, 1, dt=cam.FACE_LOST_S + 0.5)
    assert s["result"] is None and not s["prompt"] and s["hint"] == "no_face"


def test_delete_user(setup):
    engine, _, client, frames = setup
    client.post("/api/register/start")
    frames(ANN, 4)
    uid = client.post("/api/register/save", json={"name": "Ann"}).json()["id"]
    assert client.delete(f"/api/users/{uid}").status_code == 200
    assert client.delete(f"/api/users/{uid}").status_code == 404
    assert client.get("/api/users").json() == []


def test_settings_validate_and_persist(setup, tmp_path):
    engine, _, client, _ = setup
    assert client.post("/api/settings", json={"camera": None, "threshold": 0.9}).status_code == 400
    assert client.post("/api/settings", json={"camera": 42, "threshold": 0.4}).status_code == 400
    r = client.post("/api/settings", json={"camera": 1, "threshold": 0.37})
    assert r.status_code == 200 and r.json() == {"camera": 1, "threshold": 0.37}
    assert engine.db.threshold == 0.37 and engine._reconnect.is_set()
    again = Engine(tmp_path / "db", open_source=FakeSource, make_pipeline=lambda db: None)
    assert again.settings.camera == 1 and again.db.threshold == 0.37
    assert client.get("/api/settings").json()["threshold"] == 0.37


def test_images_video_and_page(setup):
    engine, _, client, frames = setup
    assert client.get("/api/eye/L/crop.jpg").status_code == 404
    frames(ANN, 1)
    for kind in ("crop", "overlay", "strip"):
        r = client.get(f"/api/eye/L/{kind}.jpg")
        assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert client.get("/api/eye/X/crop.jpg").status_code == 404
    assert client.get("/api/snapshot.jpg").status_code == 200
    assert engine.video_frame()[:2] == b"\xff\xd8"
    page = client.get("/")
    assert page.status_code == 200 and "Live identification" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_engine_reports_no_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(cam, "find_camera", lambda *a, **k: None)
    monkeypatch.delenv("IRIS_CAMERA", raising=False)
    engine = Engine(tmp_path / "db", open_source=FakeSource, make_pipeline=lambda db: None)
    engine._stop.set()          # _connect waits on this; set so it returns at once
    engine._connect()
    assert engine.state()["status"] == "no_camera" and engine.source is None


def test_camera_released_when_no_page_is_open(tmp_path, monkeypatch):
    import iris.app as app_mod
    monkeypatch.setattr(app_mod, "IDLE_RELEASE_S", 0.3)
    sources = []

    def open_source(idx):
        sources.append(FakeSource(idx))
        return sources[-1]

    engine = Engine(tmp_path / "db", camera=0, open_source=open_source,
                    make_pipeline=lambda db: FakePipeline(db)).start()
    try:
        deadline = time.monotonic() + 3
        while engine.state()["status"] != "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine.source is not None
        time.sleep(0.8)                       # nobody polls
        assert engine.source is None and sources[0].stopped and engine.state()["status"] == "idle"
        engine.touch()                        # a page comes back
        deadline = time.monotonic() + 3
        while engine.source is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine.source is not None and len(sources) == 2
    finally:
        engine.stop()
    assert sources[-1].stopped
