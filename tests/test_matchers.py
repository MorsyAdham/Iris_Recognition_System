"""Webcam matchers, galleries and the cross-session evaluation (synthetic data, no models)."""
import numpy as np

from iris import matchers as M
from iris import periocular
from iris import session as S
from tests.test_app import fake_landmarks

RNG = np.random.default_rng(5)


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_gallery_takes_best_shot_and_averages_parts():
    m = M.EyeRegionMatcher()
    a, b = unit(RNG.normal(size=32)), unit(RNG.normal(size=32))
    gal = M.Gallery(m, {"ann": [{"L": a, "R": a}, {"L": -a}], "bob": [{"L": b}]})
    fused, parts = gal.scores({"L": a, "R": a})
    assert gal.users == ["ann", "bob"]
    assert abs(fused[0]) < 1e-5                         # identical shot, both eyes
    assert np.isclose(fused[1], 1 - a @ b)              # bob has only L: R is ignored
    assert np.isnan(parts["R"][1])
    fused, _ = gal.scores({"X": a})                     # no part in common
    assert np.isinf(fused).all()


def test_iris_gallery_matches_database_distance():
    from iris.encode import Template
    shape = (16, 256, 2)
    code = RNG.random(shape) < 0.5
    t = Template(code, np.ones(shape, bool))
    noisy = Template(code ^ (RNG.random(shape) < 0.1), np.ones(shape, bool))
    gal = M.Gallery(M.IrisMatcher(), {"ann": [{"L": t}]})
    d = gal.scores({"L": noisy})[0][0]
    assert 0.05 < d < 0.15


def test_eye_region_mask_and_descriptor():
    frame = RNG.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    lm = fake_landmarks()
    crop, mask = periocular.align(frame, lm, "L", with_mask=True)
    assert crop.shape == mask.shape == (periocular.CROP_H, periocular.CROP_W)
    assert 0.02 < mask.mean() < 0.4 and mask[int(periocular.EYE_Y * periocular.CROP_H), periocular.CROP_W // 2]
    feats = M.EyeRegionMatcher().extract(frame, lm)
    assert set(feats) == {"L", "R"} and np.isclose(np.linalg.norm(feats["L"]), 1, atol=1e-4)
    # the masked eye opening does not change the descriptor
    other = frame.copy()
    other[175:186, 430:451] = 0
    assert M.EyeRegionMatcher().batch_distance(M.EyeRegionMatcher().extract(other, lm)["L"], feats["L"][None])[0] < 0.02


def test_cross_session_evaluation_folds():
    m = M.EyeRegionMatcher()
    people = {p: unit(RNG.normal(size=64)) for p in ("ann", "bob")}

    def session(p, n=20):
        return [{"L": unit(people[p] + 0.3 * unit(RNG.normal(size=64)))} for _ in range(n)]

    units = [S.Unit("ann/1", "ann", session("ann")), S.Unit("ann/2", "ann", session("ann")),
             S.Unit("bob/1", "bob", session("bob"))]
    r = S.evaluate_matcher(m, units, n_enroll=5)
    assert r["genuine"]["n"] == 40 and r["impostor"]["n"] == 80
    assert r["eer"] == 0 and r["dprime"] > 3
    # fold A: galleries ann/1 and bob/1; fold B: gallery ann/2 (genuine ann/1, impostor bob/1)
    assert {(f["fit"], f["test"]) for f in r["folds"]} == {("A", "B"), ("B", "A")}
    assert all(f["far"] == 0 and f["frr"] == 0 for f in r["folds"])


def test_fit_threshold_middle_of_gap():
    assert np.isclose(S.fit_threshold(np.array([0.1, 0.2]), np.array([0.6, 0.7])), 0.4)
    assert 0.3 <= S.fit_threshold(np.array([0.1, 0.3, 0.5]), np.array([0.3, 0.6, 0.7])) <= 0.5


def test_spread_picks_evenly():
    assert S.spread([1, 2, 3], 5) == [1, 2, 3]
    assert S.spread(list(range(10)), 3) == [0, 4, 9] or S.spread(list(range(10)), 3) == [0, 5, 9]
