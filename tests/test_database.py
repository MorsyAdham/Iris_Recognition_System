import numpy as np
import pytest

from iris.config import RESULTS_DIR
from iris.database import MIN_CAPTURES, Database, simulate
from iris.encode import Template

RNG = np.random.default_rng(7)
SHAPE = (16, 256, 2)


def iris_code():
    return RNG.random(SHAPE) < 0.5


def noisy(code, flip=0.2, shift=0, valid=0.9):
    """A capture of the same iris: some bits flipped, optional rotation, some bits masked."""
    c = np.roll(code ^ (RNG.random(SHAPE) < flip), shift, axis=1)
    return Template(c, RNG.random(SHAPE) < valid)


def captures(code, n=MIN_CAPTURES):
    return [noisy(code) for _ in range(n)]


@pytest.fixture
def people():
    return {name: {"L": iris_code(), "R": iris_code()} for name in ("ann", "bob", "cyd", "dee")}


@pytest.fixture
def db(tmp_path, people):
    d = Database(tmp_path / "db")
    for name, eyes in people.items():
        d.enroll(name, {eye: captures(c) for eye, c in eyes.items()})
    return d


def test_empty_database_is_unknown(tmp_path):
    res = Database(tmp_path).identify({"L": noisy(iris_code())})
    assert res.user is None and res.candidate is None


def test_enrolled_person_is_identified(db, people):
    res = db.identify({"L": noisy(people["bob"]["L"], shift=-3), "R": noisy(people["bob"]["R"], shift=2)})
    assert res.user.name == "bob"
    assert res.distance < 0.35 and set(res.eyes) == {"L", "R"}


def test_single_eye_probe(db, people):
    assert db.identify({"R": noisy(people["cyd"]["R"])}).user.name == "cyd"


def test_stranger_is_unknown_but_reports_distance(db):
    res = db.identify({"L": noisy(iris_code()), "R": noisy(iris_code())})
    assert res.user is None
    assert res.candidate is not None and res.distance > db.threshold


def test_fusion_strong_eye_carries_weak_eye(db, people):
    # left eye badly degraded (40% flips), right eye clean
    res = db.identify({"L": noisy(people["dee"]["L"], flip=0.4), "R": noisy(people["dee"]["R"], flip=0.1)})
    assert res.user.name == "dee"
    assert res.eyes["L"] > res.eyes["R"]


def test_eyes_are_not_crossed(db, people):
    # ann's left iris presented as a right eye must not match ann
    res = db.identify({"R": noisy(people["ann"]["L"])})
    assert res.user is None


def test_enroll_needs_three_good_captures(tmp_path):
    d = Database(tmp_path)
    code = iris_code()
    with pytest.raises(ValueError):
        d.enroll("x", {"L": captures(code, 2)})
    bad = [noisy(code, valid=0.1) for _ in range(3)]  # mostly masked: not good captures
    with pytest.raises(ValueError):
        d.enroll("x", {"L": captures(code, 2) + bad})
    with pytest.raises(ValueError):
        d.enroll("x", {"L": captures(code), "R": captures(iris_code(), 1)})  # every supplied eye needs 3
    with pytest.raises(ValueError):
        d.enroll("  ", {"L": captures(code)})
    assert d.users == []


def test_persistence_and_delete(tmp_path, db, people):
    probe = {"L": noisy(people["ann"]["L"])}
    first = db.identify(probe)
    reopened = Database(db.root)
    again = reopened.identify(probe)
    assert again.user.id == first.user.id and again.distance == pytest.approx(first.distance)
    assert reopened.delete(first.user.id)
    assert not reopened.delete(first.user.id)
    assert Database(db.root).identify(probe).user is None
    assert len(Database(db.root).users) == 3


def test_unicode_name_and_thumbnail(tmp_path):
    d = Database(tmp_path / "قاعدة")
    thumb = RNG.integers(0, 255, (40, 30, 3), dtype=np.uint8)
    u = d.enroll("أدهم مرسي", {"R": captures(iris_code())}, thumbnail=thumb)
    reopened = Database(d.root)
    assert reopened.get(u.id).name == "أدهم مرسي"
    assert u.eyes == {"R": 3}
    assert np.array_equal(reopened.thumbnail(u.id), thumb)
    assert "أدهم" in (d.root / "users.json").read_text(encoding="utf-8")


@pytest.mark.skipif(not (RESULTS_DIR / "templates" / "index.csv").exists(),
                    reason="CASIA templates not present (run python -m iris.pipeline)")
def test_casia_simulation():
    res = simulate(seed=0)
    r = res["results"][f"{res['default_threshold']:.3f}"]
    assert r["single"]["rank1"] > 0.98 and r["fused"]["rank1"] > 0.98
    assert r["single"]["correct_identify"] > 0.95
    assert r["single"]["false_accept"] < 0.01 and r["fused"]["false_accept"] < 0.01
