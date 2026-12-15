"""Ring labelling (DetectorConfig.label_rings, payload_vision.rings): synthetic geometry with known
labels and centre, plus plumbing on a twin frame."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from data_paths import intrinsics_file, renders_dir
from payload_vision import CameraModel, DetectorConfig, Ellipse, Tracker, detect, rings
from payload_vision.marker import DBVF_RINGS_V1 as G

F, PP = 914.5, np.array([650.0, 405.0])
CAM0 = CameraModel(np.array([[F, 0, PP[0]], [0, F, PP[1]], [0, 0, 1]]), np.zeros(5))
CFG = DetectorConfig(label_rings=True)


def _nadir(depth_ref, offset_m=(0.6, -0.3), edges=("code_out", "b2_out", "b2_in", "b1_out", "b1_in", "hole"),
           bias_px=0.2, dup=True):
    """Undistorted ellipses of the named edges for a nadir camera depth_ref above the z_ref plane, the
    payload axis offset_m sideways: each centre on the axis image at the edge's own height (parallax),
    inner edges biased +bias_px in x and outer edges -bias_px (the threshold/shading bias). dup: every
    edge twice (the two contours of one edge after the sub-pixel refit, 0.3 % apart)."""
    ells, pol, names = [], [], []
    for n in edges:
        e = G.edge(n)
        d = depth_ref - (e.z_m - G.z_ref_m)
        c = PP + F * np.array(offset_m) / d + (bias_px * (e.polarity or 1), 0)
        for s in ((1.0, 0.997) if dup else (1.0,)):
            a = F * e.r_m / d * s
            ells.append(Ellipse(c[0], c[1], a, a, 0.0, 1, 1.0))
            pol.append(e.polarity or -1)
            names.append(n)
    order = sorted(range(len(ells)), key=lambda i: -ells[i].a)
    truth = PP + F * np.array(offset_m) / depth_ref
    return [ells[i] for i in order], [pol[i] for i in order], [names[i] for i in order], truth


@pytest.mark.parametrize("depth", [1.6, 2.5, 3.5, 6.0, 9.5])
def test_labels_from_sizes_and_polarity(depth):
    ells, pol, names, _ = _nadir(depth)
    assert rings.label_edges(tuple(ells), pol, F, G, CFG) == names
    assert rings.plane_depth(tuple(ells), names, F, G) == pytest.approx(depth, rel=0.01)


def test_b2_out_and_code_in_told_apart():
    # radii 12.5 and 13 cm (4 % apart) are within the size tolerance; order and polarity decide
    ells, pol, names, _ = _nadir(2.2, edges=("code_in", "b2_out", "b2_in", "b1_out", "b1_in"))
    assert rings.label_edges(tuple(ells), pol, F, G, CFG) == names


def test_depth_prior_rejects_contradicting_hypotheses():
    ells, pol, names, _ = _nadir(2.5)
    assert rings.label_edges(tuple(ells), pol, F, G, CFG, depth_prior_m=2.6) == names
    # 1.0 m is > 15 % from every alias depth (2.5 m x r_edge / r_code_out for the polarity-compatible edges)
    assert rings.label_edges(tuple(ells), pol, F, G, CFG, depth_prior_m=1.0) == [None] * len(ells)


def test_labelled_centre_removes_parallax_and_edge_bias():
    ells, pol, names, truth = _nadir(2.5)
    c, method = rings.labelled_centre(tuple(ells), names, CAM0, G)
    assert method == "pair" and math.dist(c, truth) < 0.01
    spread = max(math.dist((e.cx, e.cy), truth) for e in ells)
    assert spread > 0.3                            # the input edges really are 0.3+ px apart
    # no band pair: the inner edges, moved to the reference plane (their bias stays)
    ells, pol, names, truth = _nadir(8.0, edges=("code_out", "b1_in", "hole"), bias_px=0.0)
    c, method = rings.labelled_centre(tuple(ells), names, CAM0, G)
    assert method == "inner" and math.dist(c, truth) < 0.01


def test_edge_polarity():
    img = np.full((200, 200), 30, np.uint8)
    cv2.circle(img, (100, 100), 40, 200, -1)
    cv2.circle(img, (100, 100), 25, 30, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    ells = (Ellipse(100, 100, 40, 40, 0, 1, 1), Ellipse(100, 100, 25, 25, 0, 1, 1))
    assert rings.edge_polarity(img, ells) == [-1, 1]


def test_distort_points_inverts_undistort():
    if not (intrinsics_file() and intrinsics_file().is_file()):
        pytest.skip("no intrinsics")
    cam = CameraModel.from_json(intrinsics_file())
    pts = np.array([[20.0, 30.0], [640.0, 400.0], [1250.0, 780.0]])
    assert np.abs(cam.distort_points(cam.undistort_points(pts)) - pts).max() < 1e-4


def _frame(rel):
    p = (renders_dir() or Path_missing()) / rel
    if not (p / "3_mjpeg.png").is_file() or not (intrinsics_file() and intrinsics_file().is_file()):
        pytest.skip(f"render or intrinsics missing: {p}")
    return cv2.imread(str(p / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE), CameraModel.from_json(intrinsics_file())


class Path_missing:
    def __truediv__(self, other):
        from pathlib import Path
        return Path("missing") / other


def test_labelling_off_by_default_and_centre_unchanged():
    img, cam = _frame("payload_id_A7/h03.00_u+0.50_v+0.00")
    off = detect(img, camera=cam)
    assert off.labels is None and off.centre_labelled is None and off.centre_plane_z is None
    on = detect(img, CFG, camera=cam)
    assert on.centre == off.centre and on.ellipses == off.ellipses
    assert on.centre_plane_z == G.z_ref_m and len(on.labels) == len(on.ellipses)
    # 3 m, 0.5 m off nadir: the group holds code_in, b2_in, b1_out, b1_in (sizes at the true depth);
    # b1 is paired; the labelled centre moves < label_max_shift_px
    assert on.centre_labelled_method == "pair"
    assert set(on.labels) - {None} == {"code_in", "b2_in", "b1_out", "b1_in"}
    assert 0 < math.dist(on.centre_labelled, on.centre) <= CFG.label_max_shift_px
    assert detect(img, CFG).labels is None           # no CameraModel: no labelling


def test_tracker_carries_depth_prior():
    img, cam = _frame("payload_id_A7/h03.00_u+0.50_v+0.00")
    trk = Tracker(CFG, camera=cam)
    d1 = trk.update(img)
    assert trk.last_mode == "full" and trk.depth_prior == pytest.approx(3.0 - G.z_ref_m, rel=0.03)
    d2 = trk.update(img)
    assert trk.last_mode == "roi" and d2.labels == d1.labels
    trk.reset()
    assert trk.depth_prior is None


def test_beyond_max_depth_falls_back_to_centre():
    img, cam = _frame("payload_id_A7/h03.00_u+0.50_v+0.00")
    d = detect(img, replace(CFG, label_max_depth_m=2.0), camera=cam)
    assert d.centre_labelled == d.centre and d.centre_labelled_method == "none"


def test_labelled_centre_used_at_every_height():
    # the 4 m limit was lifted (2026-12-14): above it, too, the labelled centre beat `centre` on every
    # sequence (descent100_full p95 0.514 -> 0.253 px); 5 m nadir: b1 is paired
    img, cam = _frame("payload_id_A7/h05.00_u+0.00_v+0.00")
    d = detect(img, CFG, camera=cam)
    assert d.centre_labelled_method == "pair" and d.centre_labelled != d.centre


def test_unlabelled_group_falls_back_to_centre():
    # 7 m, payload at the image edge: no label survives, so centre_labelled is `centre`
    img, cam = _frame("payload_grass/h07.00_u+0.97_v+0.00")
    d = detect(img, CFG, camera=cam)
    assert d.centre_labelled_method == "none" and d.centre_labelled == d.centre
