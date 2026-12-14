"""Web app: engine state machine and HTTP API, with a fake camera and a fake face pipeline."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from iris import camera as cam
from iris.app import ENROLL_TARGET, RAW_TARGET, Engine, confidence, create_app
from iris.encode import Template

RNG = np.random.default_rng(3)
SHAPE = (16, 256, 2)


def iris_code():
    return RNG.random(SHAPE) < 0.5


def capture(code, flip=0.1):
    return Template(code ^ (RNG.random(SHAPE) < flip), RNG.random(SHAPE) < 0.9)


FACE_STEP = 600   # x offset between the fake faces of a frame


def fake_landmarks(dx: float = 0.0) -> np.ndarray:
    """478 points in a face box (150-500, 100-300), shifted by dx, with both eyes open (openness 0.33)."""
    lm = np.random.default_rng(0).uniform((150, 100), (500, 300), (478, 2)).astype(np.float32)
    for eye, cx in (("R", 200.0), ("L", 440.0)):
        idx = cam.EYE_LANDMARKS[eye]
        lm[list(idx["iris"])] = [(cx, 180), (cx + 20, 180), (cx, 160), (cx - 20, 180), (cx, 200)]
        lm[list(idx["corners"])] = [(cx - 30, 180), (cx + 30, 180)]
        ang = np.linspace(np.pi, -np.pi, len(idx["contour"]), endpoint=False)   # eye opening: an ellipse
        lm[list(idx["contour"])] = np.stack([cx + 30 * np.cos(ang), 180 + 10 * np.sin(ang)], axis=1)
        lm[list(idx["lids"])] = [(cx, 170), (cx, 190)]
    lm[:, 0] += dx
    return lm


class FakeSource:
    def __init__(self, index):
        self.index, self.n = index, 0
        self.frame = np.random.default_rng(1).integers(60, 120, (360, 1280, 3), dtype=np.uint8)  # textured, two faces wide
        self.stopped = False

    def latest(self):
        self.n += 1
        return self.frame, self.n

    def stop(self):
        self.stopped = True


def fake_caps(person, failed=()):
    """Eye captures of `person` (eye -> iris code) as the gate and encoder would give them."""
    caps = {}
    for eye, code in person.items():
        geom = cam.EyeGeometry(eye, (200.0 if eye == "R" else 440.0, 180.0), 20.0, 0.3)
        crop = np.full((cam.CROP_SIZE, cam.CROP_SIZE, 3), 120, np.uint8)
        scores = {"iris_px": 20.0, "sharpness": 150.0, "openness": 0.3, "motion": None}
        caps[eye] = cam.EyeCapture(eye, geom, crop, crop[:, :, 2].copy(), (140.0, 140.0, 54.0), scores,
                                   list(failed), strip=None if failed else np.full((64, 512), 128.0),
                                   template=None if failed else capture(code))
    return caps


class FakePipeline(cam.LivePipeline):
    """LivePipeline whose 'camera' shows `person` (eye -> iris code), or `people` side by side,
    or no face when both are None."""

    def __init__(self, db):
        super().__init__(db, tracker=object())
        self.person, self.people, self._shown = None, None, []

    def close(self):
        pass

    def detect(self, frame):
        self._shown = self.people if self.people is not None else ([self.person] if self.person else [])
        return [fake_landmarks(FACE_STEP * i) for i in range(len(self._shown))]

    def captures(self, frame, landmarks, previous):
        return fake_caps(self._shown[int(landmarks[:, 0].min() // FACE_STEP)])


@pytest.fixture
def setup(tmp_path):
    pipe = {}

    def make(db):
        pipe["p"] = FakePipeline(db)
        return pipe["p"]

    # the fake pipeline produces iris captures, so these tests decide by the iris code (the app's default is face)
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "settings.json").write_text('{"matcher": "iris"}', encoding="utf-8")
    engine = Engine(tmp_path / "db", camera=0, open_source=FakeSource, make_pipeline=make)
    engine.live_matchers = ("iris", "eye")      # the face matcher would download its models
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
    s = frames(ANN, RAW_TARGET)
    assert s["enrollment"]["counts"] == {"L": ENROLL_TARGET, "R": ENROLL_TARGET} and s["enrollment"]["complete"]
    assert s["enrollment"]["raw"] == RAW_TARGET
    r = client.post("/api/register/save", json={"name": "  Ann  "})
    assert r.status_code == 200 and r.json()["name"] == "Ann" and r.json()["eyes"] == {"L": 5, "R": 5}
    assert r.json()["raw"] == RAW_TARGET and len(engine.db.raw_shots(r.json()["id"])) == RAW_TARGET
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


def test_default_settings_decide_by_the_face(tmp_path):
    # calibrated on webcam sessions of two people: only the face matcher separates them
    engine = Engine(tmp_path / "fresh", open_source=FakeSource, make_pipeline=lambda db: None)
    assert engine.settings.matcher == "face" and engine.settings.active_threshold == 0.68
    assert engine.settings.threshold_for("eye") == 0.13


def test_settings_validate_and_persist(setup, tmp_path):
    engine, _, client, _ = setup
    assert client.post("/api/settings", json={"camera": None, "threshold": 0.9}).status_code == 400
    assert client.post("/api/settings", json={"camera": 42, "threshold": 0.4}).status_code == 400
    r = client.post("/api/settings", json={"camera": 1, "threshold": 0.37})
    assert r.status_code == 200 and r.json() == {"camera": 1, "threshold": 0.37, "matcher": "iris", "thresholds": {},
                                        "enroll_shots": ENROLL_TARGET, "raw_shots": RAW_TARGET}
    assert engine.db.threshold == 0.37 and engine._reconnect.is_set()
    again = Engine(tmp_path / "db", open_source=FakeSource, make_pipeline=lambda db: None)
    assert again.settings.camera == 1 and again.db.threshold == 0.37
    assert client.get("/api/settings").json()["threshold"] == 0.37
    # another matcher: its own range and threshold; the iris threshold is kept
    assert client.post("/api/settings", json={"camera": 1, "threshold": 0.9, "matcher": "eye"}).status_code == 400
    assert client.post("/api/settings", json={"camera": 1, "threshold": 0.2, "matcher": "nose"}).status_code == 400
    r = client.post("/api/settings", json={"camera": 1, "threshold": 0.2, "matcher": "eye"})
    assert r.json() == {"camera": 1, "threshold": 0.37, "matcher": "eye", "thresholds": {"eye": 0.2},
                        "enroll_shots": ENROLL_TARGET, "raw_shots": RAW_TARGET}
    again = Engine(tmp_path / "db", open_source=FakeSource, make_pipeline=lambda db: None)
    assert again.settings.matcher == "eye" and again.settings.active_threshold == 0.2
    assert engine.state()["matcher"]["name"] == "eye" and engine.state()["threshold"] == 0.2


def test_eye_region_matcher_live(setup):
    engine, _, client, frames = setup
    client.post("/api/register/start")
    frames(ANN, RAW_TARGET)
    assert client.post("/api/register/save", json={"name": "Ann"}).status_code == 200
    assert client.post("/api/settings", json={"camera": 0, "threshold": 0.2, "matcher": "eye"}).status_code == 200
    engine._reset_vote.clear()
    s = frames(ANN, 3)
    assert s["result"]["known"] and s["result"]["name"] == "Ann" and s["result"]["matcher"] == "eye"


def test_record_analyse_and_enroll_session(setup, tmp_path):
    engine, _, client, frames = setup
    engine.rec_root = tmp_path / "rec"
    engine.analysis_matchers = ("iris", "eye")      # the face matcher would download its models
    engine.status = "running"
    assert client.post("/api/sessions/record", json={"label": "a b", "seconds": 5}).status_code == 400
    assert client.post("/api/sessions/record", json={"label": "ann", "seconds": 500}).status_code == 400
    r = client.post("/api/sessions/record", json={"label": "ann", "seconds": 5})
    assert r.status_code == 200
    sid = r.json()["session"]
    assert client.post("/api/sessions/record", json={"label": "ann", "seconds": 5}).status_code == 400  # busy
    frames(ANN, 12)                                   # 6 s at 2 frames/s: every frame is saved
    engine._job_thread.join(timeout=60)
    job = engine.state()["job"]
    assert job["status"] == "done", job
    assert not engine.state()["calibrated"]             # one person recorded
    listed = client.get("/api/sessions").json()["sessions"]
    assert listed[0]["id"] == sid and listed[0]["frames"] >= 10 and listed[0]["analyzed"]
    label, stamp = sid.split("/")
    a = client.get(f"/api/sessions/{label}/{stamp}/analysis").json()
    assert set(a["matchers"]) == {"iris", "eye"} and a["matchers"]["eye"]["usable"] == a["frames"]
    img = a["samples"][0]["eyes"]["L"]["region"]
    assert client.get(f"/api/sessions/{label}/{stamp}/img/{img}").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/sessions/{label}/{stamp}/img/..%2Fx.jpg").status_code == 404
    assert client.get("/api/sessions/ann/..%2F..%2Fdb/analysis").status_code == 404
    assert a["calibrated"] is False
    other = tmp_path / "rec" / "bob" / "20260101-000000"         # a second person's session
    other.mkdir(parents=True)
    for f in (engine.rec_root / sid).glob("0000.*"):
        (other / f.name).write_bytes(f.read_bytes())
    engine.start_analysis(sid)
    engine._job_thread.join(timeout=60)
    assert client.get(f"/api/sessions/{label}/{stamp}/analysis").json()["calibrated"] is True
    r = client.post(f"/api/sessions/{label}/{stamp}/enroll", json={"name": "Ann"})
    assert r.status_code == 200 and r.json()["raw"] == 10
    assert [u["name"] for u in client.get("/api/users").json()] == ["Ann"]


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


# ----------------------------------------------------------------------------- upload mode
# Uploaded files carry up to two people in 16x16 marker blocks (they survive JPEG), the first at
# x 0-16, the second at x 16-32: 10 Ann, 20 Bob, 30 Cid, 40 a face whose eyes fail the gate, 0 nobody.
CID = {"L": iris_code(), "R": iris_code()}
MARKS = {10: ANN, 20: BOB, 30: CID}


def marked_frame(mark: int, mark2: int = 0) -> np.ndarray:
    frame = np.random.default_rng(1).integers(60, 120, (360, 1280, 3), dtype=np.uint8)
    frame[:16, :16] = mark
    frame[:16, 16:32] = mark2
    return frame


def fake_capture(frame):
    out = []
    for i, x in enumerate((0, 16)):
        mark = int(round(float(frame[2:14, x + 2:x + 14].mean()) / 10) * 10)
        if mark == 40:
            out.append((fake_landmarks(FACE_STEP * i), fake_caps(ANN, failed=["too_far", "blurry"])))
        elif mark in MARKS:
            out.append((fake_landmarks(FACE_STEP * i), fake_caps(MARKS[mark])))
    return out


def photo(mark: int, mark2: int = 0) -> bytes:
    import cv2
    return cv2.imencode(".png", marked_frame(mark, mark2))[1].tobytes()


def video(tmp_path, mark: int, n: int = 16, name: str = "v.avi", mark2: int = 0) -> bytes:
    import cv2
    path = tmp_path / name
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (1280, 360))
    assert w.isOpened()
    for _ in range(n):
        w.write(marked_frame(mark, mark2))
    w.release()
    return path.read_bytes()


@pytest.fixture
def uploads(setup):
    engine, pipeline, client, frames = setup
    engine._make_capture = lambda: fake_capture
    engine.analysis_matchers = ("iris", "eye")      # the face matcher would download its models
    return engine, client


def send(client, name: str, data: bytes):
    return client.post(f"/api/upload?filename={name}", content=data)


def register(client, name: str, files: list[tuple[str, bytes]]):
    ids = []
    for fname, data in files:
        r = send(client, fname, data)
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
    return client.post("/api/upload/register", json={"name": name, "ids": ids})


def answer(r: dict, k: int = 0) -> dict | None:
    return r["people"][k]["result"]


def test_upload_limits_and_rejections(uploads):
    engine, client = uploads
    lim = client.get("/api/upload/limits").json()
    assert ".jpg" in lim["photo_types"] and ".mp4" in lim["video_types"] and lim["enroll_shots"] == ENROLL_TARGET
    assert send(client, "notes.txt", b"hello").status_code == 415
    assert send(client, "x.heic", b"....").status_code == 415
    assert send(client, "broken.jpg", b"not an image").status_code == 400
    assert send(client, "empty.png", b"").status_code == 400
    big = b"\0" * (lim["max_photo_mb"] * 2**20 + 1)
    assert send(client, "big.jpg", big).status_code == 413


def test_upload_photo_identify_and_gate_reasons(uploads):
    engine, client = uploads
    r = send(client, "ann.png", photo(10)).json()
    assert r["kind"] == "photo" and r["users"] == 0 and answer(r)["known"] is False   # no one registered
    assert register(client, "Ann", [(f"a{i}.png", photo(10)) for i in range(3)]).status_code == 200
    r = send(client, "ann2.png", photo(10)).json()
    p = r["people"][0]
    assert answer(r)["known"] and answer(r)["name"] == "Ann" and p["matchers"]["iris"]["name"] == "Ann"
    assert p["eyes"]["L"]["good"] and set(p["eyes"]["L"]["images"]) == {"crop", "overlay", "strip"}
    for kind in ("crop", "overlay", "strip"):
        assert client.get(f"/api/upload/{r['id']}/1L/{kind}.jpg").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/upload/{r['id']}/frame/frame.jpg").status_code == 200
    assert client.get("/api/upload/nope/1L/crop.jpg").status_code == 404
    r = send(client, "bob.png", photo(20)).json()                    # someone else
    assert answer(r)["known"] is False and answer(r)["candidate"] == "Ann"
    r = send(client, "closed.png", photo(40)).json()                 # gate fails: reasons listed
    assert answer(r) is None and r["people"][0]["frame_list"][0]["reasons"] == ["blurry", "too_far"]
    assert r["people"][0]["material"] == {"L": 0, "R": 0, "raw": 1}
    r = send(client, "wall.png", photo(0)).json()                    # no face
    assert r["people"] == [] and r["faces"] == 0 and r["no_face"] == [0.0]
    # too little material: one photo gives one shot per eye and one face shot
    one = send(client, "b.png", photo(20)).json()["id"]
    r = client.post("/api/upload/register", json={"name": "Bob", "ids": [one]})
    assert r.status_code == 400 and "not enough" in r.json()["detail"]
    assert client.post("/api/upload/register", json={"name": "Bob", "ids": ["gone"]}).status_code == 400


def test_upload_group_photo_and_video(uploads, tmp_path):
    engine, client = uploads
    register(client, "Ann", [(f"a{i}.png", photo(10)) for i in range(3)])
    r = send(client, "group.png", photo(10, 20)).json()               # Ann and an unregistered Bob
    assert [p["person"] for p in r["people"]] == [1, 2]
    assert answer(r, 0)["name"] == "Ann" and answer(r, 1)["known"] is False
    assert client.get(f"/api/upload/{r['id']}/2L/crop.jpg").status_code == 200
    v = send(client, "group.avi", video(tmp_path, 20, n=12, mark2=10)).json()
    assert len(v["people"]) == 2 and answer(v, 0)["known"] is False and answer(v, 1)["name"] == "Ann"
    # registering from a group file needs the face picked
    ids = [send(client, f"g{i}.png", photo(20, 10)).json()["id"] for i in range(3)]
    r = client.post("/api/upload/register", json={"name": "Bob", "ids": ids})
    assert r.status_code == 400 and "pick the face" in r.json()["detail"]
    r = client.post("/api/upload/register", json={"name": "Bob", "ids": [f"{i}:1" for i in ids]})
    assert r.status_code == 200
    r = send(client, "bob.png", photo(20)).json()
    assert answer(r)["name"] == "Bob"


def test_upload_video_register_and_identify(uploads, tmp_path):
    engine, client = uploads
    r = register(client, "Bob", [("bob.avi", video(tmp_path, 20, n=24))])   # 3 s: 12 frames
    assert r.status_code == 200 and r.json()["eyes"] == {"L": ENROLL_TARGET, "R": ENROLL_TARGET}
    assert r.json()["raw"] == RAW_TARGET
    register(client, "Ann", [(f"a{i}.png", photo(10)) for i in range(3)])
    v = send(client, "bob2.avi", video(tmp_path, 20, n=12, name="w.avi")).json()
    assert v["kind"] == "video" and v["frames"] == 6                 # 1.5 s at 4 frames/s
    assert answer(v)["known"] and answer(v)["name"] == "Bob" and v["people"][0]["matchers"]["iris"]["decided"] >= 1
    v = send(client, "ann.avi", video(tmp_path, 10, n=12, name="x.avi")).json()
    assert answer(v)["name"] == "Ann"
    v = send(client, "cid.avi", video(tmp_path, 30, n=12, name="y.avi")).json()
    assert answer(v)["known"] is False
    p = send(client, "bob.png", photo(20)).json()                    # a photo of the video-registered person
    assert answer(p)["name"] == "Bob"


def test_settings_shot_counts_drive_registration(uploads, tmp_path):
    engine, client = uploads
    assert client.post("/api/settings", json={"camera": 0, "threshold": 0.4, "enroll_shots": 2}).status_code == 400
    assert client.post("/api/settings", json={"camera": 0, "threshold": 0.4, "raw_shots": 99}).status_code == 400
    r = client.post("/api/settings", json={"camera": 0, "threshold": 0.4, "enroll_shots": 8, "raw_shots": 12})
    assert r.status_code == 200 and r.json()["enroll_shots"] == 8
    client.post("/api/register/start")                               # live registration uses them
    assert engine.state()["enrollment"]["target"] == 8 and engine.state()["enrollment"]["raw_target"] == 12
    client.post("/api/register/cancel")
    r = register(client, "Bob", [("bob.avi", video(tmp_path, 20, n=48))])   # upload registration too
    assert r.json()["eyes"] == {"L": 8, "R": 8} and r.json()["raw"] == 12


# ----------------------------------------------------------------------------- several faces live

def test_live_identifies_several_faces(setup):
    engine, pipeline, client, frames = setup
    client.post("/api/register/start")
    frames(ANN, RAW_TARGET)
    assert client.post("/api/register/save", json={"name": "Ann"}).status_code == 200
    engine._reset_vote.clear()
    pipeline.people = [BOB, ANN]                                   # Bob is the first (largest) face
    s = frames(None, 3)
    faces = sorted(s["faces"], key=lambda f: f["box"][0])
    assert len(faces) == 2 and faces[0]["decided"] and not faces[0]["known"] and faces[1]["name"] == "Ann"
    assert s["result"]["known"] is False and s["prompt"]           # panels follow the first face
    # click Ann (right half of the frame): the panels follow her
    assert client.post("/api/focus", json={"x": 0.75, "y": 0.5}).json()["track"] == faces[1]["track"]
    assert engine.state()["result"]["name"] == "Ann" and not engine.state()["prompt"]
    frames(None, 3)
    ms = {m["matcher"]: m for m in engine.state()["matchers"]}        # every matcher, for the followed face
    assert set(ms) == {"iris", "eye"} and ms["iris"]["decides"] and not ms["eye"]["decides"]
    assert ms["iris"]["state"] == "known" and ms["iris"]["name"] == "Ann" and 0 < ms["iris"]["confidence"] <= 1
    assert ms["eye"]["state"] in ("known", "unknown") and ms["eye"]["latest"] is not None
    assert client.post("/api/focus", json={"x": 0.45, "y": 0.95}).status_code == 404   # no face there
    assert engine.video_frame()[:2] == b"\xff\xd8"                  # labelled boxes drawn
    # register Bob while Ann stays in view: only Bob's shots are taken
    client.post("/api/focus", json={"x": 0.25, "y": 0.5})
    client.post("/api/register/start")
    frames(None, RAW_TARGET)
    assert engine.state()["enrollment"]["track"] == faces[0]["track"]
    r = client.post("/api/register/save", json={"name": "Bob"})
    assert r.status_code == 200
    bob_id = r.json()["id"]
    from iris.database import Database
    db = Database(engine.db_root)
    assert db.identify({e: capture(BOB[e]) for e in "LR"}).user.id == bob_id


def test_unavailable_matcher_is_reported(setup, monkeypatch):
    engine, _, client, frames = setup
    import iris.matchers as M
    real = M.get
    monkeypatch.setattr(M, "get", lambda n: (_ for _ in ()).throw(OSError("offline")) if n == "face" else real(n))
    engine.live_matchers = ("iris", "eye", "face")
    s = frames(ANN, 2)
    face = [m for m in s["matchers"] if m["matcher"] == "face"][0]
    assert face["state"] == "unavailable" and "offline" in face["message"] and "face" in s["unavailable"]


def test_label_follows_a_change_of_person(setup):
    """Someone else steps into the same place: the old name is dropped after STALE_FRAMES frames,
    the latest frame's answer shows meanwhile, and the vote then decides the new person."""
    engine, _, client, frames = setup
    client.post("/api/register/start")
    frames(ANN, RAW_TARGET)
    client.post("/api/register/save", json={"name": "Ann"})
    engine._reset_vote.clear()
    s = frames(ANN, 3)
    assert s["faces"][0]["name"] == "Ann"
    s = frames(BOB, 1)                                   # one disagreeing frame: the decision holds
    assert s["faces"][0]["name"] == "Ann" and s["faces"][0]["tentative"]["known"] is False
    s = frames(BOB, 1)                                   # two: it is dropped, the tentative answer shows
    assert not s["faces"][0]["decided"] and s["result"] is None
    from iris.app import face_label
    assert face_label(None, s["faces"][0]["tentative"]) == ("Not registered?", "pending")
    s = frames(BOB, 1)                                   # three agreeing frames: decided
    assert s["faces"][0]["decided"] and s["result"]["known"] is False
    assert client.post("/api/focus", json={"track": s["faces"][0]["track"]}).status_code == 200
    assert client.post("/api/focus", json={}).status_code == 400
