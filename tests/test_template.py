import cv2
import numpy as np
import pytest

from iris.config import DATASET_DIR
from iris.dataset import iter_samples
from iris.encode import Template, encode
from iris.io import read_gray
from iris.match import hamming_distance, hamming_packed, pack_code
from iris.normalize import STRIP_SHAPE, normalize
from iris.pipeline import make_template
from tests.test_segment import IRIS, PUPIL, synthetic_eye


def textured_eye(seed, angle=0.0):
    """Synthetic eye with a seed-specific iris texture, optionally rotated about the iris centre."""
    rng = np.random.default_rng(seed)
    img = synthetic_eye().astype(np.float32)
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - IRIS[0], yy - IRIS[1])
    ring = (d < IRIS[2] - 3) & (np.hypot(xx - PUPIL[0], yy - PUPIL[1]) > PUPIL[2] + 3)
    tex = cv2.GaussianBlur(rng.normal(0, 25, (h, w)).astype(np.float32), (0, 0), 2.5)
    img[ring] += tex[ring]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if angle:
        rot = cv2.getRotationMatrix2D((IRIS[0], IRIS[1]), angle, 1.0)
        img = cv2.warpAffine(img, rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img


def test_strip_shape_and_mask():
    img = synthetic_eye()
    mask = np.ones_like(img, bool)
    mask[:, :150] = False  # left half of the iris unusable
    strip, smask = normalize(img, PUPIL, IRIS, mask)
    assert strip.shape == smask.shape == STRIP_SHAPE
    assert 0.3 < smask.mean() < 0.7
    # theta = pi (pointing left, column 256) is masked, theta = 0 (right) is valid
    assert not smask[:, STRIP_SHAPE[1] // 2].any()
    assert smask[:, 0].all()


def test_rotation_is_column_shift():
    img = textured_eye(1)
    mask = np.ones_like(img, bool)
    strip, _ = normalize(img, (IRIS[0], IRIS[1], 40.0), (IRIS[0], IRIS[1], IRIS[2] - 5), mask)
    rotated = textured_eye(1, angle=360 / STRIP_SHAPE[1] * 16)  # 16 columns counter-clockwise
    strip_r, _ = normalize(rotated, (IRIS[0], IRIS[1], 40.0), (IRIS[0], IRIS[1], IRIS[2] - 5), mask)
    errs = [np.abs(np.roll(strip, s, axis=1) - strip_r)[:, 20:-20].mean() for s in range(-24, 25)]
    assert int(np.argmin(errs)) - 24 == 16


def test_same_eye_matches_and_different_eyes_do_not():
    t_a = make_template(textured_eye(1))[3]
    t_rot = make_template(textured_eye(1, angle=10))[3]
    t_b = make_template(textured_eye(2))[3]
    assert t_a is not None and t_rot is not None and t_b is not None
    assert hamming_distance(t_a.code, t_a.mask, t_a.code, t_a.mask)[0] == 0.0
    hd_rot, shift = hamming_distance(t_a.code, t_a.mask, t_rot.code, t_rot.mask, max_shift=12)
    # 10 degrees = 7.1 code columns; the code is stored with column 0 at theta = 0, so b shifts back
    assert hd_rot < 0.25 and abs(abs(shift) - 7) <= 1
    hd_diff, _ = hamming_distance(t_a.code, t_a.mask, t_b.code, t_b.mask, max_shift=12)
    assert hd_diff > 0.38


def test_encode_masks_invalid_samples():
    rng = np.random.default_rng(0)
    strip = rng.normal(128, 20, STRIP_SHAPE)
    smask = np.ones(STRIP_SHAPE, bool)
    smask[:16] = False
    t = encode(strip, smask)
    assert t.code.shape == t.mask.shape and t.code.shape[-1] == 2
    assert not t.mask[:4].any()
    assert t.mask[4:].mean() > 0.8


def test_packed_hamming_equals_reference():
    rng = np.random.default_rng(0)
    shape = (16, 256, 2)
    a = rng.random((6, *shape)) < 0.5
    b = rng.random((6, *shape)) < 0.5
    b[0] = np.roll(a[0], 5, axis=1) ^ (rng.random(shape) < 0.05)
    ma = rng.random((6, *shape)) < 0.8
    mb = rng.random((6, *shape)) < 0.8
    mb[5] = False  # no overlap -> 1.0
    pa, pma = np.stack([pack_code(x) for x in a]), np.stack([pack_code(x) for x in ma])
    pb, pmb = np.stack([pack_code(x) for x in b]), np.stack([pack_code(x) for x in mb])
    hd, shift = hamming_packed(pa, pma, pb, pmb, max_shift=8)
    for k in range(6):
        ref_hd, ref_shift = hamming_distance(a[k], ma[k], b[k], mb[k], max_shift=8)
        assert hd[k] == pytest.approx(ref_hd) and shift[k] == ref_shift
    assert shift[0] == -5 and hd[5] == 1.0


def test_template_roundtrip(tmp_path):
    t = encode(np.random.default_rng(0).normal(128, 20, STRIP_SHAPE), np.ones(STRIP_SHAPE, bool))
    t.save(tmp_path / "x" / "t.npz")
    u = Template.load(tmp_path / "x" / "t.npz")
    assert np.array_equal(t.code, u.code) and np.array_equal(t.mask, u.mask)


@pytest.mark.skipif(not DATASET_DIR.exists(), reason="CASIA dataset not present")
def test_casia_genuine_closer_than_impostor():
    samples = iter_samples()
    by_id = {}
    for s in samples:
        by_id.setdefault(s.identity, []).append(s)
    ids = [i for i, v in by_id.items() if len(v) >= 2][:2]
    t = {k: [make_template(read_gray(s.path))[3] for s in by_id[k][:2]] for k in ids}
    g = hamming_distance(t[ids[0]][0].code, t[ids[0]][0].mask, t[ids[0]][1].code, t[ids[0]][1].mask, 8)[0]
    i = hamming_distance(t[ids[0]][0].code, t[ids[0]][0].mask, t[ids[1]][0].code, t[ids[1]][0].mask, 8)[0]
    assert g < 0.35 < i
