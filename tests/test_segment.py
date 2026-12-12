import cv2
import numpy as np
import pytest

from iris.config import DATASET_DIR
from iris.dataset import iter_samples
from iris.io import read_gray
from iris.segment import segment

PUPIL = (160.0, 138.0, 35.0)
IRIS = (166.0, 142.0, 100.0)


def synthetic_eye(scale=1.0, lid_y=None):
    """Bright sclera, textured mid-grey iris, offset dark pupil with an LED ring of reflections."""
    rng = np.random.default_rng(0)
    h, w = int(280 * scale), int(320 * scale)
    img = np.full((h, w), 200, np.float32)
    s = lambda v: int(round(v * scale))
    cv2.circle(img, (s(IRIS[0]), s(IRIS[1])), s(IRIS[2]), 130, -1)
    texture = cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 2 * scale)
    yy, xx = np.mgrid[0:h, 0:w]
    in_iris = (xx - IRIS[0] * scale) ** 2 + (yy - IRIS[1] * scale) ** 2 <= (IRIS[2] * scale) ** 2
    img[in_iris] += texture[in_iris]
    cv2.circle(img, (s(PUPIL[0]), s(PUPIL[1])), s(PUPIL[2]), 30, -1)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        c = (s(PUPIL[0] + 12 * np.cos(a)), s(PUPIL[1] + 12 * np.sin(a)))
        cv2.circle(img, c, max(1, s(2.5)), 255, -1)
    if lid_y is not None:  # bright upper eyelid skin covering the top of the iris
        img[: s(lid_y)] = 215
    img = cv2.GaussianBlur(img, (0, 0), scale)
    return np.clip(img, 0, 255).astype(np.uint8)


def assert_circle(found, expected, scale, tol):
    assert found is not None
    assert np.hypot(found[0] - expected[0] * scale, found[1] - expected[1] * scale) <= tol * scale
    assert abs(found[2] - expected[2] * scale) <= tol * scale


@pytest.mark.parametrize("scale", [1.0, 0.5, 2.0])
def test_synthetic_eye_circles_any_scale(scale):
    seg = segment(synthetic_eye(scale))
    assert seg.ok, seg.reason
    assert_circle(seg.pupil, PUPIL, scale, tol=2)
    assert_circle(seg.iris, IRIS, scale, tol=3)


def test_mask_excludes_pupil_reflections_and_eyelid():
    lid_y = 75
    img = synthetic_eye(lid_y=lid_y)
    seg = segment(img)
    assert seg.ok, seg.reason
    m = seg.mask
    yy, xx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
    in_pupil = (xx - PUPIL[0]) ** 2 + (yy - PUPIL[1]) ** 2 <= PUPIL[2] ** 2
    outside_iris = (xx - IRIS[0]) ** 2 + (yy - IRIS[1]) ** 2 > (IRIS[2] + 2) ** 2
    assert not (m & in_pupil).any()
    assert not (m & outside_iris).any()
    assert not m[: lid_y - 3].any()  # under the eyelid
    assert m[int(IRIS[1]) : int(IRIS[1]) + 60].any()  # the open lower iris is kept
    assert 0.3 < seg.valid_fraction < 1.0


@pytest.mark.parametrize("img", [np.full((280, 320), 128, np.uint8), np.zeros((10, 10), np.uint8)])
def test_featureless_image_fails(img):
    seg = segment(img)
    assert not seg.ok
    assert seg.reason


@pytest.mark.skipif(not DATASET_DIR.exists(), reason="CASIA dataset not present")
def test_casia_sample_segments():
    samples = iter_samples()
    rng = np.random.default_rng(1)
    picks = rng.choice(len(samples), 20, replace=False)
    results = [segment(read_gray(samples[i].path)) for i in picks]
    assert sum(r.ok for r in results) >= 19
    for r in results:
        if r.ok:
            assert 0.15 <= r.pupil[2] / r.iris[2] <= 0.75
