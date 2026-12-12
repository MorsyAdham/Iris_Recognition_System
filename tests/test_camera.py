"""Live camera pipeline pieces that run without a camera or the landmark model."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from iris import camera
from iris.camera import (CROP_SIZE, EYE_LANDMARKS, EyeGeometry, Voter, crop_eye, eye_geometry, eye_region,
                         is_live_frame, quality, to_gray)
from iris.segment import segment


def fake_landmarks(r_center=(700.0, 400.0), l_center=(1000.0, 400.0), iris_r=18.0, gap=20.0):
    """478 landmarks with two eyes: R on the image left (unmirrored frame), L on the right."""
    lm = np.zeros((478, 2), np.float32)
    for eye, (cx, cy) in (("R", r_center), ("L", l_center)):
        idx = EYE_LANDMARKS[eye]
        lm[idx["iris"][0]] = (cx, cy)
        for k, (dx, dy) in zip(idx["iris"][1:], ((1, 0), (0, -1), (-1, 0), (0, 1))):
            lm[k] = (cx + iris_r * dx, cy + iris_r * dy)
        # contour: lower lid then upper lid, an ellipse through the corners that
        # covers the top and bottom of the iris
        n = len(idx["contour"])
        for j, k in enumerate(idx["contour"]):
            a = np.pi * j / (n / 2)
            lm[k] = (cx - 50 * np.cos(a), cy + 0.9 * iris_r * np.sin(a))
        lm[idx["corners"][0]] = (cx - 50, cy)
        lm[idx["corners"][1]] = (cx + 50, cy)
        lm[idx["lids"][0]] = (cx, cy - gap / 2)
        lm[idx["lids"][1]] = (cx, cy + gap / 2)
    return lm


def test_eye_geometry_labels_and_sizes():
    geo = eye_geometry(fake_landmarks())
    assert set(geo) == {"L", "R"}
    # the subject's right eye is on the image left in an unmirrored frame
    assert geo["R"].center[0] < geo["L"].center[0]
    assert geo["R"].center == pytest.approx((700, 400))
    assert geo["R"].radius == pytest.approx(18, abs=1e-4)
    assert geo["L"].openness == pytest.approx(20 / 100)


def test_crop_puts_iris_where_segment_expects_it():
    frame = np.full((1080, 1920, 3), 200, np.uint8)
    cv2.circle(frame, (1500, 200), 20, (60, 60, 60), -1)
    crop, factor = crop_eye(frame, (1500, 200), 20)
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    gray = to_gray(crop, "luma")
    ys, xs = np.nonzero(gray < 130)
    assert xs.mean() == pytest.approx(CROP_SIZE / 2, abs=1.5)
    assert ys.mean() == pytest.approx(CROP_SIZE / 2, abs=1.5)
    r = np.sqrt(len(xs) / np.pi)
    assert r == pytest.approx(20 * factor, rel=0.05)
    assert 0.25 <= r / CROP_SIZE <= 0.52  # inside segment()'s iris radius range
    # crops reaching past the frame edge still have the full size
    edge, _ = crop_eye(frame, (5, 5), 20)
    assert edge.shape == (CROP_SIZE, CROP_SIZE, 3)


def test_gray_modes():
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[..., 2] = 200
    assert (to_gray(bgr, "red") == 200).all()
    assert (to_gray(bgr, "luma") < 100).all()
    with pytest.raises(ValueError):
        to_gray(bgr, "blue")


def test_blank_frames_are_not_live():
    assert not is_live_frame(None)
    assert not is_live_frame(np.zeros((720, 1280, 3), np.uint8))
    assert not is_live_frame(np.full((720, 1280, 3), 128, np.uint8))
    scene = np.full((720, 1280, 3), 120, np.uint8)
    scene[:, :640] = 40
    cv2.circle(scene, (900, 300), 150, (230, 200, 180), -1)
    assert is_live_frame(scene)


def test_camera_index_precedence(monkeypatch):
    monkeypatch.setattr(camera, "find_camera", lambda: 7)
    monkeypatch.delenv("IRIS_CAMERA", raising=False)
    assert camera.camera_index(None) == 7
    monkeypatch.setenv("IRIS_CAMERA", "2")
    assert camera.camera_index(None) == 2
    assert camera.camera_index(0) == 0


def test_quality_gate():
    geom = EyeGeometry("L", (100.0, 100.0), 18.0, 0.3)
    still = EyeGeometry("L", (100.5, 100.0), 18.0, 0.3)
    scores, failed = quality(geom, 300.0, still)
    assert failed == [] and scores["motion"] == pytest.approx(0.5 / 18)
    assert quality(geom, 300.0, None)[1] == ["moving"]  # no previous frame: motion unknown
    assert "moving" in quality(geom, 300.0, EyeGeometry("L", (110.0, 100.0), 18.0, 0.3))[1]
    assert "blurry" in quality(geom, 5.0, still)[1]
    assert "too_far" in quality(EyeGeometry("L", (100.0, 100.0), 6.0, 0.3), 300.0, still)[1]
    assert "eye_closed" in quality(EyeGeometry("L", (100.0, 100.0), 18.0, 0.05), 300.0, still)[1]


def test_eye_region_follows_the_lid_contour():
    geo = eye_geometry(fake_landmarks())["R"]
    region = eye_region(geo, factor=CROP_SIZE / (camera.CROP_SCALE * geo.radius))
    c = CROP_SIZE // 2
    assert region[c, c]                    # iris center is inside the eye opening
    assert not region[5, c] and not region[-5, c]  # above / below the lids
    assert eye_region(EyeGeometry("R", (0.0, 0.0), 10.0, 0.3), 1.0) is None  # no contour


def ident(user_id):
    user = SimpleNamespace(id=user_id, name=user_id) if user_id else None
    return SimpleNamespace(user=user, distance=0.3)


def test_voter_needs_k_consistent_frames():
    v = Voter(k=3)
    assert v.add(ident("a")) is None
    assert v.add(ident("a")) is None
    d = v.add(ident("a"))
    assert d is not None and d.user.id == "a" and d.votes == 3
    assert v.add(ident("b")) is None       # disagreement: no decision
    assert v.add(ident("b")) is None
    assert v.add(ident("b")).user.id == "b"
    v.reset()
    assert v.add(ident(None)) is None
    assert v.add(ident(None)) is None
    d = v.add(ident(None))
    assert d is not None and d.user is None  # K unknowns -> "unknown"


def test_seeded_segment_with_invisible_pupil():
    """Dark iris in visible light: no pupil edge, only the iris/sclera boundary."""
    rng = np.random.default_rng(0)
    img = np.full((CROP_SIZE, CROP_SIZE), 190, np.float32)
    c, r = CROP_SIZE / 2, 0.38 * CROP_SIZE
    yy, xx = np.mgrid[:CROP_SIZE, :CROP_SIZE]
    inside = (xx - c) ** 2 + (yy - c) ** 2 <= r * r
    texture = cv2.GaussianBlur(rng.normal(0, 6, img.shape).astype(np.float32), (0, 0), 2)
    img[inside] = 100 + texture[inside]
    gray = np.clip(cv2.GaussianBlur(img, (0, 0), 1.5), 0, 255).astype(np.uint8)
    seg = segment(gray, seed=(c + 4, c - 3, r * 1.08))
    assert seg.ok, seg.reason
    assert seg.pupil_assumed
    assert np.hypot(seg.iris[0] - c, seg.iris[1] - c) <= 3
    assert abs(seg.iris[2] - r) <= 3
