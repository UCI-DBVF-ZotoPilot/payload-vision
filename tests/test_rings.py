"""Ring labelling (DetectorConfig.label_rings, payload_vision.rings): synthetic geometry with known
labels and centre, plus plumbing on a twin frame."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from data_paths import intrinsics_file, renders_dir, tilted_renders_dir
from payload_vision import CameraModel, DetectorConfig, Ellipse, Tracker, detect, rings
from payload_vision.marker import DBVF_RINGS_V1 as G

F, PP = 914.5, np.array([650.0, 405.0])
CAM0 = CameraModel(np.array([[F, 0, PP[0]], [0, F, PP[1]], [0, 0, 1]]), np.zeros(5))
# the synthetic assignment tests check sizes / polarity / prior with every edge exact; the post-step that drops
# an edge merged with the code band (label_merged_gap_px) is tested on its own below
CFG = DetectorConfig(label_rings=True, label_merged_gap_px=0.0)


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


def test_two_sizes_without_prior_are_not_labelled():
    # validation_07 research pass 1: two ring sizes alone fit several alias depths (f357-358 of the moderate
    # flight-noise descent were mislabelled that way, 0.68-0.71 px). Without a depth prior, fewer than
    # label_min_sizes_no_prior distinct sizes are left unlabelled; with a prior they are still labelled.
    ells, pol, names, _ = _nadir(5.0, edges=("code_out", "hole"))
    assert rings.label_edges(tuple(ells), pol, F, G, CFG) == [None] * len(ells)
    assert rings.label_edges(tuple(ells), pol, F, G, CFG, depth_prior_m=5.0) == names
    off = replace(CFG, label_min_sizes_no_prior=0)            # 0: the old behaviour
    assert rings.label_edges(tuple(ells), pol, F, G, off) == names
    ells3, pol3, names3, _ = _nadir(5.0, edges=("code_out", "b2_out", "hole"))
    assert rings.label_edges(tuple(ells3), pol3, F, G, CFG) == names3


def test_spurious_largest_ellipse_does_not_block_labels():
    # validation_07 research pass 2: at f599 of the moderate flight-noise descent the ROI group's largest
    # ellipse was a payload/shadow outline (1.45 x b2_out), every depth hypothesis was anchored on it and the
    # prior rejected them all (no labels, 0.99 px). Hypotheses may anchor on any of the largest
    # label_anchor_clusters sizes; the outline itself stays unlabelled.
    ells, pol, names, _ = _nadir(1.5, edges=("b2_out", "b2_in", "b1_out", "b1_in"))
    big = Ellipse(ells[0].cx, ells[0].cy, ells[0].a * 1.45, ells[0].a * 1.45, 0.0, 1, 1.0)
    ells, pol, names = [big] + ells, [-1] + pol, [None] + names
    assert rings.label_edges(tuple(ells), pol, F, G, CFG, depth_prior_m=1.5) == names
    old = replace(CFG, label_anchor_clusters=1)                # 1: anchor on the largest only (before)
    assert rings.label_edges(tuple(ells), pol, F, G, old, depth_prior_m=1.5) == [None] * len(ells)


def test_edge_merged_with_code_band_is_not_labelled():
    # validation_07 research pass 3: b2_out (12.5 cm) sits 5 mm inside code_in (13.0 cm, the sectored code
    # band); where that gap images under label_merged_gap_px the blurred b2_out edge is pulled towards the code
    # band and the b2 midline is biased (moderate descent 2.5-3 m: p95 0.31 px). Such an edge stays unlabelled.
    edges = ("b2_out", "b2_in", "b1_out", "b1_in")
    on = DetectorConfig(label_rings=True)                      # the default, label_merged_gap_px 2.0
    assert on.label_merged_gap_px == 2.0
    ells, pol, names, _ = _nadir(2.5, edges=edges)            # gap 914.5 x 0.005 / 2.5 = 1.83 px < 2
    assert rings.label_edges(tuple(ells), pol, F, G, on) == [None if n == "b2_out" else n for n in names]
    assert rings.label_edges(tuple(ells), pol, F, G, CFG) == names   # 0: the old behaviour
    ells, pol, names, _ = _nadir(1.5, edges=edges)            # 3.05 px: kept
    assert rings.label_edges(tuple(ells), pol, F, G, on) == names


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



# --- tilted camera (gravity_cam, 2026-12-15) -------------------------------------------------------------

def _rot(roll_deg, pitch_deg):
    """World (z up) -> camera (x right, y down, z forward) for a camera looking down, rolled and pitched."""
    nadir = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    return Ry @ Rx @ nadir


def _tilted(height_m, roll_deg, pitch_deg, offset_m=(0.3, -0.2), edges=("b2_out", "b2_in", "b1_out", "b1_in")):
    """Exact undistorted ellipses (fitted to the projected circles) of the named edges, the truth (payload
    axis point in the z_ref plane, px) and gravity in camera coordinates; camera height_m above the
    payload's bottom face."""
    R = _rot(roll_deg, pitch_deg)
    cam_w = np.array([0.0, 0.0, height_m])
    K = CAM0.K

    def px(Xw):
        c = (np.atleast_2d(Xw) - cam_w) @ R.T
        p = c @ K.T
        return p[:, :2] / p[:, 2:]

    t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ells, names = [], []
    for n in edges:
        e = G.edge(n)
        pts = np.c_[offset_m[0] + e.r_m * np.cos(t), offset_m[1] + e.r_m * np.sin(t), np.full_like(t, e.z_m)]
        (cx, cy), (A, B), ang = cv2.fitEllipse(px(pts).astype(np.float32))
        ells.append(Ellipse(cx, cy, max(A, B) / 2, min(A, B) / 2, ang if A >= B else ang + 90.0, 1, 1.0))
        names.append(n)
    truth = px([offset_m[0], offset_m[1], G.z_ref_m])[0]
    return tuple(ells), names, truth, R @ np.array([0.0, 0.0, -1.0])


def test_tilted_camera_centre_from_attitude():
    # 2 m, 15 deg roll / -10 deg pitch: the edges' ellipse centres sit up to ~1 px apart; the nadir
    # formula is off by > 0.3 px, the attitude-aware centre lands on the axis point
    ells, names, truth, g = _tilted(2.0, 15.0, -10.0)
    assert max(math.dist((e.cx, e.cy), truth) for e in ells) > 0.5
    c_nadir, _ = rings.labelled_centre(ells, names, CAM0, G)
    assert math.dist(c_nadir, truth) > 0.3
    c, method = rings.labelled_centre(ells, names, CAM0, G, gravity_cam=g)
    assert method == "pair" and math.dist(c, truth) < 0.01
    # inner edges only, 8 m, 20 deg roll
    ells, names, truth, g = _tilted(8.0, 20.0, 0.0, edges=("b2_in", "b1_in", "hole"))
    c, method = rings.labelled_centre(ells, names, CAM0, G, gravity_cam=g)
    assert method == "inner" and math.dist(c, truth) < 0.01


def test_nadir_gravity_reduces_to_the_nadir_formula():
    ells, pol, names, truth = _nadir(2.5)
    c0, m0 = rings.labelled_centre(tuple(ells), names, CAM0, G)
    c1, m1 = rings.labelled_centre(tuple(ells), names, CAM0, G, gravity_cam=(0, 0, 2.0))   # any length
    assert m1 == m0 and math.dist(c0, c1) < 1e-6


def test_gravity_must_be_a_direction():
    with pytest.raises(ValueError):
        rings.gravity_unit((0, 0, 0))


def _pose_truth(pose, cam):
    """Ring centre (raw px) from tracking_tests' pose.json: PBRT LookAt (x right, y down, z forward), the
    axis point ring_z_m + lift_m above the soil; renders since sim2real ab9e40d are unmagnified."""
    frm, to, up = (np.asarray(pose[k], float) for k in ("camera_from_m", "camera_to_m", "camera_up"))
    z = (to - frm) / np.linalg.norm(to - frm)
    y = -(up - up @ z * z)
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, z), y, z])
    Xw = np.array([*pose["payload_at_m"], pose["ring_z_m"] + pose["lift_m"]])
    uv, _ = cv2.projectPoints(Xw[None], cv2.Rodrigues(R)[0], -R @ frm, cam.K, cam.dist)
    return uv.reshape(2), R @ np.array([0.0, 0.0, -1.0])


def test_tilted_render_frame():
    # flight-noise moderate descent, f0600: 1.95 m, 9 deg roll / -13 deg pitch (tracking_tests 95dc910)
    d0 = tilted_renders_dir()
    p = d0 / "f0600" if d0 else None
    if not (p and (p / "3_mjpeg.png").is_file() and intrinsics_file() and intrinsics_file().is_file()):
        pytest.skip("tilted render or intrinsics missing")
    img = cv2.imread(str(p / "3_mjpeg.png"), cv2.IMREAD_GRAYSCALE)
    cam = CameraModel.from_json(intrinsics_file())
    pose = json.loads((p / "pose.json").read_text())
    assert pose.get("optics_image_scale", 0) == 1
    truth, g = _pose_truth(pose, cam)
    d = detect(img, CFG, camera=cam, gravity_cam=g)
    assert math.dist(d.centre, truth) > 0.5                      # cone parallax under tilt
    assert d.centre_labelled_method == "pair" and math.dist(d.centre_labelled, truth) < 0.15
    # without the attitude the same labels get the nadir correction: 0.81 px off (unchanged behaviour)
    n = detect(img, CFG, camera=cam)
    assert n.labels == d.labels and math.dist(n.centre_labelled, truth) > 0.5
    assert n.centre == d.centre and n.ellipses == d.ellipses


def test_tracker_with_attitude_drops_a_prior_that_labels_nothing():
    img, cam = _frame("payload_id_A7/h03.00_u+0.50_v+0.00")
    old = Tracker(CFG, camera=cam)
    old.depth_prior = 10.0                                       # wrong (true 2.6 m)
    old.update(img)
    assert set(old.last.labels) == {None} and old.depth_prior == 10.0     # no attitude: kept, as before
    trk = Tracker(CFG, camera=cam)
    trk.depth_prior = 10.0
    d1 = trk.update(img, gravity_cam=(0, 0, 1))
    assert set(d1.labels) == {None} and trk.depth_prior is None
    d2 = trk.update(img, gravity_cam=(0, 0, 1))
    assert d2.centre_labelled_method == "pair" and trk.depth_prior == pytest.approx(3.0 - G.z_ref_m, rel=0.03)
