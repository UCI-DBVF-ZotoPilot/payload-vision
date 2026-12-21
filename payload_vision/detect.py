"""Prior-free concentric-ring detector (port of scene/evaluate_payload.py, detector part only).

1. Adaptive threshold, both polarities: pixel vs its window mean +/- sd_margin x window std.
2. Contours -> cv2.fitEllipse; keep closed, ellipse-shaped ones (size, axis ratio, area agreement).
3. Group ellipses with agreeing centres; best group = (most distinct ring sizes, largest total edge
   strength). Centre = median (default) or mean (research script) of the group's ellipse centres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import rings
from .camera import CameraModel
from .config import DetectorConfig
from .types import Detection, Ellipse

Roi = tuple[int, int, int, int]  # x, y, w, h


@dataclass
class _Candidate:
    ellipse: Ellipse
    contour: np.ndarray          # Nx2 int32 points in the processed (cropped, scaled) image


def _as_gray_u8(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.dtype != np.uint8:
        raise TypeError(f"expected an 8-bit frame, got {frame.dtype}")
    return frame


def find_ellipses(img: np.ndarray, cfg: DetectorConfig = DetectorConfig()) -> list[_Candidate]:
    """All ellipse-shaped closed contours of the locally thresholded image (both polarities)."""
    g = img.astype(np.float32)
    win = (cfg.window_px, cfg.window_px)
    mu = cv2.blur(g, win)
    var = cv2.subtract(cv2.sqrBoxFilter(g, -1, win), cv2.multiply(mu, mu))
    margin = cv2.sqrt(cv2.max(var, 0.0)) * cfg.sd_margin
    diff = cv2.subtract(g, mu)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(gx, gy)
    s = cfg.gradient_median_stride
    gscale = float(np.median(grad[::s, ::s])) + 1e-3

    out: list[_Candidate] = []
    min_area_px = np.pi * cfg.min_semi_major_px ** 2 * cfg.min_axis_ratio * (1 - cfg.max_area_mismatch)
    for pol in (1, -1):
        bw = ((diff > margin) if pol > 0 else (diff < -margin)).astype(np.uint8)
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) < cfg.min_contour_points:
                continue
            # cheap pre-gates before fitEllipse: bounding box must allow a semi-major in range
            _, _, w, h = cv2.boundingRect(c)
            if max(w, h) < 2 * cfg.min_semi_major_px - 2 or min(w, h) > 2 * cfg.max_semi_major_px + 2:
                continue
            area = cv2.contourArea(c)
            if area < min_area_px:
                continue
            (cx, cy), (A, B), ang = cv2.fitEllipse(c)
            a, b = max(A, B) / 2, min(A, B) / 2
            if not (cfg.min_semi_major_px <= a <= cfg.max_semi_major_px) or b / a < cfg.min_axis_ratio:
                continue
            ell_area = np.pi * a * b
            if abs(area - ell_area) > cfg.max_area_mismatch * ell_area:
                continue
            pts = c[:, 0, :]
            strength = float(grad[pts[:, 1], pts[:, 0]].mean() / gscale)
            out.append(_Candidate(Ellipse(cx, cy, a, b, ang if A >= B else ang + 90.0, pol, strength), pts))
    if cfg.partial_arcs:
        # an edge chain beside a threshold contour of the same ring (or another chain) is a duplicate: it
        # would count one ring as two sizes (and a grass blob as a two-size group)
        for c in sorted(_edge_arcs(img, grad, gscale, cfg), key=lambda c: -c.ellipse.strength):
            e = c.ellipse
            tol = cfg.arc_dup_tol_px + cfg.arc_dup_tol_rel * e.a
            if not any(abs(o.ellipse.a - e.a) < tol and math.hypot(o.ellipse.cx - e.cx, o.ellipse.cy - e.cy) < tol for o in out):
                out.append(c)
    return out


def _edge_arcs(img: np.ndarray, grad: np.ndarray, gscale: float, cfg: DetectorConfig) -> list[_Candidate]:
    """Ellipses fitted to Canny edge chains and their pieces (partial_arcs). Edges stay where the threshold
    merges a half-shadowed band with its neighbours: a ring edge is still an edge on its lit side."""
    lo = cfg.arc_canny_lo * gscale
    edges = cv2.Canny(cv2.GaussianBlur(img, (3, 3), 0), lo, cfg.arc_canny_hi * gscale, L2gradient=True)
    contours, hier = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out: list[_Candidate] = []
    if hier is None:
        return out
    for c, h in zip(contours, hier[0]):
        if h[3] != -1 or len(c) < cfg.arc_min_points:   # a closed 1 px chain also has a hole contour: skip it
            continue
        _, _, w, hh = cv2.boundingRect(c)
        if max(w, hh) < cfg.min_semi_major_px or min(w, hh) > 2 * cfg.max_semi_major_px + 2:
            continue
        for seg in _arc_pieces(c[:, 0, :], cfg):
            e = _fit_arc(seg, cfg)
            if e is not None:
                strength = float(grad[seg[:, 1], seg[:, 0]].mean() / gscale)
                out.append(_Candidate(Ellipse(*e, 0, strength), seg))
    return out


def _arc_pieces(pts: np.ndarray, cfg: DetectorConfig) -> list[np.ndarray]:
    """A closed contour cut at its sharp corners (the tips of a crescent, a shadow edge's ends)."""
    n = len(pts)
    k = max(2, n // cfg.arc_corner_win)
    p = pts.astype(np.float64)
    v1 = p - np.roll(p, k, 0)
    v2 = np.roll(p, -k, 0) - p
    turn = np.degrees(np.abs(np.angle((v2[:, 0] + 1j * v2[:, 1]) * np.conj(v1[:, 0] + 1j * v1[:, 1]))))
    corner = turn > cfg.arc_corner_deg
    if not corner.any():
        return [pts] if n >= cfg.arc_min_points else []
    # cut in the middle of each run of corner points; rotate so the contour starts at a cut
    idx = np.flatnonzero(corner)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1:
        runs = [np.r_[runs[-1], runs[0] + n]] + runs[1:-1]
    cuts = sorted({int(r[len(r) // 2]) % n for r in runs})
    pieces = []
    for i, c0 in enumerate(cuts):
        c1 = cuts[(i + 1) % len(cuts)] + (n if i + 1 == len(cuts) else 0)
        seg = np.take(pts, np.arange(c0 + k, c1 - k + 1), axis=0, mode="wrap")
        if len(seg) >= cfg.arc_min_points:
            pieces.append(seg)
    return pieces


def _fit_arc(seg: np.ndarray, cfg: DetectorConfig):
    """(cx, cy, a, b, angle) of an ellipse fitted to an open arc, or None when the arc fails the gates."""
    (cx, cy), (A, B), ang = cv2.fitEllipse(seg.astype(np.float32))
    a, b = max(A, B) / 2, min(A, B) / 2
    if not np.isfinite([cx, cy, a, b]).all() or b <= 0:
        return None
    if not (cfg.min_semi_major_px <= a <= cfg.max_semi_major_px) or b / a < cfg.min_axis_ratio:
        return None
    th = np.radians(ang if A >= B else ang + 90.0)
    d = seg.astype(np.float64) - (cx, cy)
    x = d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th)
    y = -d[:, 0] * np.sin(th) + d[:, 1] * np.cos(th)
    r = np.hypot(x / a, y / b)
    if np.median(np.abs(r - 1)) * b > cfg.arc_max_resid_px + cfg.arc_max_resid_rel * a:
        return None
    t = np.arctan2(y / b, x / a)
    bins = np.unique(np.floor((t + np.pi) / (2 * np.pi) * 36).astype(int) % 36)
    if len(bins) * 10 < cfg.arc_min_span_deg:
        return None
    return cx, cy, a, b, float(np.degrees(th))


def best_group(cands: list[_Candidate], cfg: DetectorConfig = DetectorConfig()) -> list[_Candidate] | None:
    """The concentric group with the most distinct ring sizes, then the largest total edge strength."""
    if len(cands) < cfg.min_distinct_sizes:
        return None
    cx = np.array([c.ellipse.cx for c in cands])
    cy = np.array([c.ellipse.cy for c in cands])
    a = np.array([c.ellipse.a for c in cands])
    st = np.array([c.ellipse.strength for c in cands])
    size = np.round(a)
    d = np.hypot(cx[:, None] - cx[None], cy[:, None] - cy[None])
    member = d < cfg.group_tol_abs_px + cfg.group_tol_rel * np.maximum(a[:, None], a[None])
    best_key, best_i = None, -1
    for i in range(len(cands)):
        m = member[i]
        n_sizes = len(np.unique(size[m]))
        if n_sizes < cfg.min_distinct_sizes:
            continue
        key = (n_sizes, float(st[m].sum()))
        if best_key is None or key > best_key:
            best_key, best_i = key, i
    if best_i < 0:
        return None
    return [cands[j] for j in np.flatnonzero(member[best_i])]


def _gradient_window(img: np.ndarray, cands: list[_Candidate], cfg: DetectorConfig):
    """Sobel x/y over the bounding box of the candidates' ellipses (+ margin), and its origin."""
    m = cfg.subpixel_half_max_px + 3
    x0 = max(int(min(c.ellipse.cx - c.ellipse.a for c in cands) - m), 0)
    y0 = max(int(min(c.ellipse.cy - c.ellipse.a for c in cands) - m), 0)
    x1 = min(int(max(c.ellipse.cx + c.ellipse.a for c in cands) + m) + 1, img.shape[1])
    y1 = min(int(max(c.ellipse.cy + c.ellipse.a for c in cands) + m) + 1, img.shape[0])
    g = img[y0:max(y1, y0 + 3), x0:max(x1, x0 + 3)].astype(np.float32)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1), x0, y0


def refine_subpixel(img: np.ndarray, cands: list[_Candidate], cfg: DetectorConfig = DetectorConfig()) -> list[_Candidate]:
    """Refit each candidate's ellipse on sub-pixel gradient-maximum points along its normals.

    img: the processed (cropped, scaled) image the candidates were found in. All ellipses are sampled in
    one remap. A candidate is returned unchanged when too few edge points are found, or when the refit
    moved further than the search allows. Refined candidates hold the float edge points as their contour.
    """
    if not cands:
        return cands
    gx, gy, bx0, by0 = _gradient_window(img, cands, cfg)
    E = np.array([(c.ellipse.cx - bx0, c.ellipse.cy - by0, c.ellipse.a, c.ellipse.b, np.radians(c.ellipse.angle_deg))
                  for c in cands])
    cx, cy, ea, eb, th = (E[:, j:j + 1] for j in range(5))                        # (n, 1) each
    half = np.clip(cfg.subpixel_half_frac * eb, cfg.subpixel_half_min_px, cfg.subpixel_half_max_px)
    t = np.linspace(0, 2 * np.pi, cfg.subpixel_samples, endpoint=False)[None]     # (1, T)
    ca, sa = np.cos(th), np.sin(th)
    lx, ly = ea * np.cos(t), eb * np.sin(t)
    px, py = cx + ca * lx - sa * ly, cy + sa * lx + ca * ly                       # (n, T)
    nlx, nly = np.cos(t) / ea, np.sin(t) / eb                                     # outward normal, ellipse frame
    nx, ny = ca * nlx - sa * nly, sa * nlx + ca * nly
    nn = np.hypot(nx, ny)
    nx, ny = nx / nn, ny / nn
    step = cfg.subpixel_step_px
    s = np.arange(-cfg.subpixel_half_max_px, cfg.subpixel_half_max_px + 1e-9, step)  # (S,)
    X = (px[..., None] + nx[..., None] * s).astype(np.float32)                     # (n, T, S)
    Y = (py[..., None] + ny[..., None] * s).astype(np.float32)
    n, T, S = X.shape
    Xf, Yf = X.reshape(n * T, S), Y.reshape(n * T, S)
    gn = (cv2.remap(gx, Xf, Yf, cv2.INTER_LINEAR).reshape(n, T, S) * nx[..., None]
          + cv2.remap(gy, Xf, Yf, cv2.INTER_LINEAR).reshape(n, T, S) * ny[..., None])
    inside = np.abs(s)[None, None] <= half[..., None] + 1e-9                      # (n, 1, S)
    gn = np.where(inside, gn, 0.0)
    sign = np.sign(np.median(gn.sum(2), axis=1))                                  # dark->bright outward = +
    gn = gn * np.where(sign == 0, 1.0, sign)[:, None, None]
    gn = np.where(inside, gn, -np.inf)
    k = np.argmax(gn, axis=2)                                                     # (n, T)
    peak = np.take_along_axis(gn, k[..., None], 2)[..., 0]
    kin = np.ceil((cfg.subpixel_half_max_px - half) / step - 1e-6).astype(int)    # first index inside +/- half
    ok = (k > kin) & (k < S - 1 - kin) & (peak > cfg.subpixel_min_rel * np.maximum(np.median(peak, axis=1, keepdims=True), 1e-6))
    kc = np.clip(k, 1, S - 2)
    g0 = np.take_along_axis(gn, (kc - 1)[..., None], 2)[..., 0]
    g2 = np.take_along_axis(gn, (kc + 1)[..., None], 2)[..., 0]
    den = g0 - 2 * peak + g2
    with np.errstate(invalid="ignore", divide="ignore"):
        off = np.where(np.abs(den) > 1e-9, 0.5 * (g0 - g2) / den, 0.0)
    sk = s[kc] + np.clip(np.nan_to_num(off), -0.5, 0.5) * step
    qx, qy = px + nx * sk + bx0, py + ny * sk + by0
    out = []
    for j, c in enumerate(cands):
        e = c.ellipse
        if ok[j].sum() < cfg.subpixel_min_points:
            out.append(c)
            continue
        pts = np.c_[qx[j, ok[j]], qy[j, ok[j]]].astype(np.float32)
        (fx, fy), (A, B), ang = cv2.fitEllipse(pts)
        a, b = max(A, B) / 2, min(A, B) / 2
        # every point moved at most `half` along its normal, so a true refit moves the centre and axes by
        # less; more means the points latched onto other edges (e.g. a payload+shadow blob contour)
        lim = float(half[j, 0]) + 0.5
        if not np.isfinite([fx, fy, a, b]).all() or abs(a - e.a) > lim or abs(b - e.b) > lim or math.hypot(fx - e.cx, fy - e.cy) > lim:
            out.append(c)
            continue
        out.append(_Candidate(Ellipse(fx, fy, a, b, ang if A >= B else ang + 90.0, e.polarity, e.strength), pts))
    return out


def _map_back(e: Ellipse, x0: float, y0: float, scale: int) -> Ellipse:
    """Processed-image ellipse -> full-frame coordinates (crop offset, integer INTER_AREA downscale)."""
    if scale == 1:
        return Ellipse(e.cx + x0, e.cy + y0, e.a, e.b, e.angle_deg, e.polarity, e.strength)
    return Ellipse((e.cx + 0.5) * scale - 0.5 + x0, (e.cy + 0.5) * scale - 0.5 + y0,
                   e.a * scale, e.b * scale, e.angle_deg, e.polarity, e.strength)


def _refit_undistorted(c: _Candidate, x0: float, y0: float, scale: int, cam: CameraModel) -> Ellipse:
    pts = (c.contour.astype(np.float64) + 0.5) * scale - 0.5 + (x0, y0)
    u = cam.undistort_points(pts).astype(np.float32)
    (cx, cy), (A, B), ang = cv2.fitEllipse(u)
    e = c.ellipse
    return Ellipse(cx, cy, max(A, B) / 2, min(A, B) / 2, ang if A >= B else ang + 90.0, e.polarity, e.strength)


def _centre(ells: tuple[Ellipse, ...], method: str) -> tuple[float, float]:
    f = {"median": np.median, "mean": np.mean}[method]
    return float(f([e.cx for e in ells])), float(f([e.cy for e in ells]))


def clip_roi(roi: Roi, shape: tuple[int, ...]) -> Roi:
    x, y, w, h = roi
    x0, y0 = max(int(x), 0), max(int(y), 0)
    x1, y1 = min(int(x + w), shape[1]), min(int(y + h), shape[0])
    return x0, y0, max(x1 - x0, 0), max(y1 - y0, 0)


def detect(frame: np.ndarray, cfg: DetectorConfig = DetectorConfig(), *, roi: Roi | None = None,
           downscale: int = 1, camera: CameraModel | None = None,
           depth_prior_m: float | None = None, gravity_cam=None) -> Detection | None:
    """Find the concentric-ring payload marker.

    frame: 8-bit mono (BGR is converted). roi: optional (x, y, w, h) search window in frame px.
    downscale: integer factor applied to the searched image (for big rings at low altitude).
    camera: optional intrinsics; adds centre/ellipses refit on undistorted contour points.
    depth_prior_m: with cfg.label_rings, the expected camera-to-ring-plane depth (the Tracker passes the
    previous frame's); None = label without a prior.
    gravity_cam: with cfg.label_rings, the gravity direction in camera coordinates (x right, y down, z along
    the optical axis; nadir = (0, 0, 1)): centre_labelled is then corrected for a tilted camera. None = nadir.
    Returns None when no group with >= cfg.min_distinct_sizes ring sizes is found. Otherwise the best group,
    with `confident` set by the confidence gate: treat non-confident detections as "maybe" (they include
    the best noise group of a payload-free frame).
    """
    img = _as_gray_u8(frame)
    x0 = y0 = 0
    if roi is not None:
        x0, y0, w, h = clip_roi(roi, img.shape)
        if w < cfg.window_px or h < cfg.window_px:
            return None
        img = img[y0:y0 + h, x0:x0 + w]
    if downscale > 1:
        # trim to a multiple of the factor: resizing w px to w // downscale stretches by w / (w // downscale),
        # not downscale, and _map_back assumes exactly downscale (up to 1.8 px centre error at 2 m, 2026-12-14)
        img = img[:img.shape[0] - img.shape[0] % downscale, :img.shape[1] - img.shape[1] % downscale]
        img = cv2.resize(img, (img.shape[1] // downscale, img.shape[0] // downscale), interpolation=cv2.INTER_AREA)
    grp = best_group(find_ellipses(img, cfg), cfg)
    if grp is None:
        return None
    n_sizes = len({round(c.ellipse.a) for c in grp})
    strength = float(sum(c.ellipse.strength for c in grp))
    confident = strength >= cfg.confident_strength or (
        n_sizes >= cfg.confident_min_sizes and strength >= cfg.confident_strength_multi)
    raw = grp
    if cfg.subpixel_edges:
        grp = refine_subpixel(img, grp, cfg)
    order = sorted(range(len(grp)), key=lambda i: -grp[i].ellipse.a)
    grp, raw = [grp[i] for i in order], [raw[i] for i in order]
    ells = tuple(_map_back(c.ellipse, x0, y0, downscale) for c in grp)
    ells_contour = tuple(_map_back(c.ellipse, x0, y0, downscale) for c in raw) if cfg.subpixel_edges else None
    centre = _centre(ells, cfg.centre_method)
    cu = eu = None
    if camera is not None:
        eu = tuple(_refit_undistorted(c, x0, y0, downscale, camera) for c in grp)
        cu = _centre(eu, cfg.centre_method)
    lab = {}
    if cfg.label_rings and camera is not None:
        lab = _label(_as_gray_u8(frame), ells, eu, centre, camera, cfg, depth_prior_m, gravity_cam, cu)
    return Detection(centre=centre, ellipses=ells, strength=strength, n_sizes=n_sizes, confident=confident,
                     centre_undistorted=cu,
                     ellipses_undistorted=eu, roi=None if roi is None else (x0, y0, *clip_roi(roi, frame.shape)[2:]),
                     ellipses_contour=ells_contour, **lab)


def _label(full: np.ndarray, ells, eu, centre, camera: CameraModel, cfg: DetectorConfig, depth_prior_m,
           gravity_cam=None, cu=None) -> dict:
    """Detection fields of ring labelling (payload_vision.rings)."""
    geom = cfg.ring_geometry
    f = float(camera.K[0, 0] + camera.K[1, 1]) / 2
    pol = rings.edge_polarity(full, ells, cfg.label_polarity_offset_px, cfg.label_polarity_samples)
    labels = rings.label_edges(eu, pol, f, geom, cfg, depth_prior_m)
    if gravity_cam is None:
        c, method = rings.labelled_centre(eu, labels, camera, geom)
    else:
        pts = rings.tilted_axis_points(eu, labels, camera, geom, gravity_cam)
        by = {}
        for n, _, p in pts:
            by.setdefault(n, []).append(p)
        c, method = rings.combine_axis_points(by, geom)
    depth = rings.plane_depth(eu, labels, f, geom)
    cl = centre
    if c is not None:
        craw = camera.distort_points(np.array([c]))[0]
        if gravity_cam is None:
            shift = math.dist(craw, centre)
        else:
            # under tilt the edges' centres legitimately sit up to ~1 px from the axis point (parallax and the
            # shifted centre of a tilted circle's ellipse): compare with `centre` after the model's own
            # offset (median ellipse centre - axis point over the labelled edges), undistorted px
            off = np.median([ec - p for _, ec, p in pts], axis=0)
            shift = math.dist(c, np.asarray(cu) - off)
        if shift > cfg.label_max_shift_px:     # inconsistent: distrust the labels
            labels, c = [None] * len(labels), None
        elif depth is not None and depth <= cfg.label_max_depth_m:
            cl = (float(craw[0]), float(craw[1]))
            return dict(labels=tuple(labels), centre_labelled=cl, centre_plane_z=geom.z_ref_m,
                        centre_labelled_method=method)
    return dict(labels=tuple(labels), centre_labelled=cl, centre_plane_z=geom.z_ref_m, centre_labelled_method="none")
