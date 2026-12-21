"""Unit tests on a few digital-twin frames (read-only; located by data_paths, skipped if absent)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from data_paths import intrinsics_file, renders_dir
from payload_vision import CameraModel, Detection, Tracker, decode_id, detect

RENDERS = renders_dir() or Path("missing")
INTRINSICS = intrinsics_file() or Path("missing")


def load(rel: str) -> tuple[np.ndarray, np.ndarray]:
    p = RENDERS / rel
    if not (p / "3_mjpeg.png").is_file():
        pytest.skip(f"render missing: {p}")
    img = cv2.imread(str(p / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE)
    return img, np.array(json.loads((p / "payload_eval.json").read_text())["truth_px"])


CODED = [("payload_id_A5/h02.00_u+0.00_v+0.00", 5), ("payload_id_A7/h05.00_u+0.00_v+0.00", 7),
         ("payload_id_A9/h10.00_u+0.00_v+0.00", 9), ("payload_id_A7/h03.00_u+0.50_v+0.00", 7)]


@pytest.mark.parametrize("rel,k", CODED)
def test_detect_and_decode_coded(rel, k):
    img, truth = load(rel)
    det = detect(img)
    assert det is not None and det.confident
    assert np.hypot(*(np.array(det.centre) - truth)) < 3.0
    assert det.n_sizes >= 2 and det.ellipses[0].a >= det.ellipses[-1].a
    res = decode_id(img, det)
    assert res.accepted and res.k == k
    assert res.margin >= 2.0


@pytest.mark.parametrize("rel", ["payload_grass/h02.00_u+0.00_v+0.00", "payload_grass/h05.00_u+0.00_v+0.00",
                                 "payload_grass/h10.00_u+0.00_v+0.00"])
def test_plain_rings_detected_but_no_id(rel):
    img, truth = load(rel)
    det = detect(img)
    assert det is not None and np.hypot(*(np.array(det.centre) - truth)) < 3.0
    res = decode_id(img, det)
    assert not res.accepted and res.k is None


def test_empty_and_flat_frames():
    assert detect(np.zeros((800, 1280), np.uint8)) is None
    rng = np.random.default_rng(0)
    noise = rng.integers(90, 110, (800, 1280), dtype=np.uint8)
    d = detect(noise)
    assert d is None or not d.confident


def test_grass_without_payload_is_not_found():
    img, truth = load("payload_grass/h05.00_u+0.00_v+0.00")
    x0 = 0 if truth[0] > 640 else 640                              # the half without the payload
    d = detect(img[:, x0:x0 + 640])
    assert d is None or not d.confident


def test_rejects_non_8bit():
    with pytest.raises(TypeError):
        detect(np.zeros((100, 100), np.uint16))


def test_bgr_input_equals_mono():
    img, _ = load("payload_id_A7/h05.00_u+0.00_v+0.00")
    a, b = detect(img), detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert a.centre == b.centre


def test_roi_matches_full_frame():
    img, truth = load("payload_id_A9/h05.00_u+0.00_v+0.00")
    full = detect(img)
    cx, cy = (int(v) for v in full.centre)
    roi = detect(img, roi=(cx - 100, cy - 100, 200, 200))
    assert roi is not None and roi.roi == (cx - 100, cy - 100, 200, 200)
    assert np.hypot(*(np.array(roi.centre) - truth)) < 3.0


def test_tracker_follows_shift():
    img, truth = load("payload_id_A7/h03.00_u+0.00_v+0.00")
    trk = Tracker()
    assert trk.update(img) is not None and trk.last_mode == "full"
    M = np.float32([[1, 0, 7.5], [0, 1, -4.0]])
    moved = cv2.warpAffine(img, M, img.shape[::-1], borderMode=cv2.BORDER_REFLECT)
    d = trk.update(moved)
    assert trk.last_mode == "roi"
    assert np.hypot(*(np.array(d.centre) - truth - (7.5, -4.0))) < 3.0


def test_tracker_reacquires_after_loss():
    img, _ = load("payload_id_A7/h05.00_u+0.00_v+0.00")
    trk = Tracker()
    trk.update(img)
    assert trk.update(np.zeros_like(img)) is None
    assert trk.update(img) is not None and trk.last_mode == "full"


def test_undistorted_centre():
    if not INTRINSICS.is_file():
        pytest.skip("no intrinsics")
    cam = CameraModel.from_json(INTRINSICS)
    img, truth = load("payload_id_A5/h03.00_u+0.50_v+0.00")
    det = detect(img, camera=cam)
    assert isinstance(det, Detection) and det.centre_undistorted is not None
    tu = cam.undistort_points(truth[None])[0]
    assert np.hypot(*(np.array(det.centre_undistorted) - tu)) < 3.0


@pytest.mark.parametrize("scale", [2, 3])
def test_downscaled_roi_independent_of_crop_size(scale):
    # crops that are not a multiple of the factor used to stretch the image: the centre moved with the
    # crop width by up to 1.1 px at 2 m (2026-12-14)
    img, _ = load("payload_id_A5/h02.00_u+0.00_v+0.00")
    cx, cy = (int(v) for v in detect(img).centre)
    c = np.array([detect(img, roi=(cx - 140, cy - 140, w, w), downscale=scale).centre for w in (300, 301, 302, 304)])
    assert np.ptp(c, axis=0).max() < 0.05


def _shaded_rings(cx=150.3, cy=149.6, ss=8, sigma=0.7):
    """Two white bands (r 8-13, 18-27 px) on black whose white level varies with azimuth (sun shading
    on the funnel cone), area-sampled at ss x ss and blurred: the exact edge circles are known."""
    n = 300 * ss
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / ss - 0.5
    r = np.hypot(x - cx, y - cy)
    white = 170 + 60 * np.cos(np.arctan2(y - cy, x - cx) - np.radians(225))
    img = np.full((n, n), 25.0)
    for r0, r1 in ((8, 13), (18, 27)):
        m = (r >= r0) & (r < r1)
        img[m] = white[m]
    img = cv2.GaussianBlur(cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA), (0, 0), sigma)
    return np.clip(np.round(img), 0, 255).astype(np.uint8), np.array([cx, cy])


def _edge_centre_offsets(det, c, radii=(8, 13, 18, 27)):
    return [np.hypot(e.cx - c[0], e.cy - c[1]) for e in det.ellipses if min(abs(e.a - r) for r in radii) < 1.5]


def test_subpixel_edges_remove_shading_bias():
    # threshold contours of a shaded band shift its inner and outer edge centres in opposite directions
    # (0.2-0.4 px on the descent renders, 2026-12-14); gradient-maximum refits are brightness-independent
    from payload_vision import DetectorConfig
    img, c = _shaded_rings()
    off = _edge_centre_offsets(detect(img, DetectorConfig(subpixel_edges=False)), c)
    on = _edge_centre_offsets(detect(img), c)
    assert len(on) >= 4 and len(off) >= 4
    assert max(off) > 0.1                     # the bias exists without the refit ...
    assert max(on) < 0.06                     # ... and is gone with it


@pytest.mark.parametrize("rel", ["payload_id_A7/h05.00_u+0.00_v+0.00", "payload_grass/h07.00_u+0.97_v+0.00"])
def test_decoder_input_unchanged_by_subpixel_refit(rel):
    # the no-code ceilings were measured on the threshold-contour fits; on this plain-ring pose the refit
    # tipped the reference ellipse (a 17.6 -> 7.0 px) and raised the null margin 0.20 -> 1.95 (2026-12-14)
    from payload_vision import DetectorConfig
    img, _ = load(rel)
    on, off = detect(img), detect(img, DetectorConfig(subpixel_edges=False))
    assert on.ellipses_contour is not None and off.ellipses_contour is None
    r_on, r_off = decode_id(img, on), decode_id(img, off)
    assert r_on.scores == pytest.approx(r_off.scores, rel=1e-9) and r_on.k == r_off.k


def _half_shadowed_rings(cx=160.3, cy=120.7, ss=8, seed=0):
    """Concentric bands whose far 160 deg fall to one dark level, as the funnel cone's shaded side does at
    low sun: in the threshold image the bands become crescents merged with the shadow."""
    big = np.full((240 * ss, 320 * ss), 110, np.float32)
    for r, v in [(40, 220), (32, 50), (26, 220), (20, 50), (14, 220), (8, 50)]:
        cv2.circle(big, (int(cx * ss), int(cy * ss)), r * ss, v, -1, cv2.LINE_AA)
    yy, xx = np.mgrid[:240 * ss, :320 * ss]
    ang = np.degrees(np.arctan2(yy - cy * ss, xx - cx * ss))
    big[(np.abs(ang) > 100) & (np.hypot(yy - cy * ss, xx - cx * ss) < 41 * ss)] = 45
    img = cv2.GaussianBlur(cv2.resize(big, (320, 240), interpolation=cv2.INTER_AREA), (0, 0), 0.8)
    img = img + np.random.default_rng(seed).normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), (cx, cy)


def test_partial_arcs_find_half_shadowed_rings():
    from dataclasses import replace
    from payload_vision import DetectorConfig
    img, c = _half_shadowed_rings()
    assert detect(img) is None                      # default: no closed ellipses survive
    det = detect(img, replace(DetectorConfig(), partial_arcs=True))
    assert det is not None and det.confident and det.n_sizes >= 3
    assert np.hypot(*(np.array(det.centre) - c)) < 1.5
