"""Ring labelling: which physical edge (payload_vision.marker) each group ellipse is, and a centre that
uses it (DetectorConfig.label_rings; 2026-12-14, tracking_tests accuracy_pass_2/labelling_plan.md).

Why: the painted edges sit at different heights on the funnel cone, so off nadir their ellipse centres
differ by up to 2 px (parallax), and the inner (dark->bright) and outer (bright->dark) edges of a white
band are biased in opposite directions by 0.1-0.3 px. Today's centre (median of all ellipse centres)
mixes both. With labels:
  1. every labelled edge centre is moved to the reference plane z_ref along the image of the payload
     axis (depth from its own size: D_e = f r / a);
  2. "pair": a band's inner and outer edge centres are averaged (the edge biases cancel); median over bands;
  3. "inner": with no band pair, the median of the corrected inner-edge centres;
  4. otherwise (and beyond cfg.label_max_depth_m, unlimited by default), `centre` is used.
Step 1 for a nadir camera: the axis images as the line through the principal point, so each centre is
scaled about it. With the camera attitude (gravity_cam, 2026-12-15) the plane of every edge is known: the
ellipse is back-projected onto that plane, which gives the circle's 3D centre (exact under tilt, including
the shift of a tilted circle's ellipse centre), and that centre is moved up the vertical to z_ref and
projected. For gravity_cam = (0, 0, 1) this reduces to the nadir formula.

Labelling (all in undistorted px): near-equal ellipses (the two threshold contours of one edge after the
sub-pixel refit) are merged; each cluster gets its polarity, sampled across the ellipse; for every
hypothesis "the largest cluster is edge h", the other clusters take the polarity-compatible edge of
smaller radius whose predicted size is closest within cfg.label_size_tol (+ label_size_tol_px / a); the
plane depth is refitted from
all labelled clusters and the assignment repeated. A depth prior (the tracker's previous frame) rejects
hypotheses more than cfg.label_prior_tol off. Best hypothesis: most labelled clusters, then lowest rms.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .camera import CameraModel
from .config import DetectorConfig
from .marker import RingGeometry
from .types import Ellipse


def edge_polarity(img: np.ndarray, ells: tuple[Ellipse, ...], offset_px: float = 1.5, n: int = 48) -> list[int]:
    """+1 where the image gets brighter going outward across each ellipse, -1 where darker (median over
    n points, sampled offset_px outside vs inside along the ellipse's radial direction)."""
    if not ells:
        return []
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(t), np.sin(t)
    xs, ys = [], []
    for s in (offset_px, -offset_px):
        for e in ells:
            th = math.radians(e.angle_deg)
            x, y = (e.a + s) * ct, (e.b + s) * st
            xs.append(e.cx + x * math.cos(th) - y * math.sin(th))
            ys.append(e.cy + x * math.sin(th) + y * math.cos(th))
    xs, ys = np.asarray(xs), np.asarray(ys)
    h, w = img.shape[:2]                                  # sample a float crop of the group only
    x0, y0 = max(int(xs.min()) - 2, 0), max(int(ys.min()) - 2, 0)
    x1, y1 = min(int(xs.max()) + 3, w), min(int(ys.max()) + 3, h)
    crop = img[y0:y1, x0:x1].astype(np.float32)
    v = cv2.remap(crop, (xs - x0).astype(np.float32), (ys - y0).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    k = len(ells)
    return [1 if np.median(v[i] - v[k + i]) > 0 else -1 for i in range(k)]


def _compatible(edge_pol: int, p: int) -> bool:
    return edge_pol == 0 or edge_pol == p


def label_edges(ells_u: tuple[Ellipse, ...], pol: list[int], f_px: float, geom: RingGeometry,
                cfg: DetectorConfig = DetectorConfig(), depth_prior_m: float | None = None) -> list[str | None]:
    """Edge name (or None) for each undistorted ellipse. depth_prior_m: camera-to-z_ref-plane depth."""
    if not ells_u:
        return []
    order = sorted(range(len(ells_u)), key=lambda i: -ells_u[i].a)
    clusters: list[list[int]] = []
    for i in order:
        if clusters and abs(math.log(ells_u[clusters[-1][0]].a / ells_u[i].a)) < cfg.label_dup_tol:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    if depth_prior_m is None and len(clusters) < cfg.label_min_sizes_no_prior:
        return [None] * len(ells_u)                      # too few sizes to pin the depth without a prior
    ca = [float(np.mean([ells_u[i].a for i in c])) for c in clusters]
    cp = [1 if sum(pol[i] for i in c) > 0 else -1 for c in clusters]
    edges = sorted(geom.edges, key=lambda e: -e.r_m)
    zr = geom.z_ref_m

    def assign(d_ref):
        labs, res, last = [], [], math.inf
        for a, p in zip(ca, cp):
            best = None
            for e in edges:
                d = d_ref + zr - e.z_m                       # depth of the edge's plane
                if e.r_m < last and d > 0.2 and _compatible(e.polarity, p):
                    r = abs(math.log(a / (f_px * e.r_m / d)))
                    if best is None or r < best[0]:
                        best = (r, e)
            # + an absolute slack: blur pushes a narrow band's two gradient maxima apart (outer edges read
            # up to ~1 px large, inner edges small), 4 % of a 25 px ring at 3 m
            if best is not None and best[0] < cfg.label_size_tol + cfg.label_size_tol_px / a:
                labs.append(best[1].name)
                res.append(best[0])
                last = best[1].r_m
            else:
                labs.append(None)
        return labs, res

    best = None
    # depth hypotheses: the largest size taken as each compatible edge. If none survives, fall back to the
    # next sizes as anchors (up to label_anchor_clusters; a spurious payload/shadow outline can be the largest
    # ellipse of a group, f599 of the moderate flight-noise descent), but then only a hypothesis that labels
    # >= 3 sizes counts (a wrong prior otherwise finds one-size aliases). 1 = the largest only (before 2026-12-15).
    for j in range(min(len(ca), max(1, cfg.label_anchor_clusters))):
        if j > 0 and best is not None:
            break
        for h in edges:
            if not _compatible(h.polarity, cp[j]):
                continue
            labs, _ = assign(f_px * h.r_m / ca[j] - zr + h.z_m)
            if labs[j] is None:
                continue
            ds = [f_px * geom.edge(n).r_m / a - zr + geom.edge(n).z_m for n, a in zip(labs, ca) if n]
            d_fit = float(np.median(ds))
            if depth_prior_m is not None and abs(math.log(d_fit / depth_prior_m)) > cfg.label_prior_tol:
                continue
            labs, res = assign(d_fit)
            if not res or (j > 0 and len(res) < 3):
                continue
            score = (len(res), -math.sqrt(float(np.mean(np.square(res)))))
            if best is None or score > best[0]:
                best = (score, labs)
    out: list[str | None] = [None] * len(ells_u)
    if best is not None:
        for c, n in zip(clusters, best[1]):
            for i in c:
                out[i] = n
    if cfg.label_merged_gap_px > 0 and any(out):
        # an edge whose next edge outward is a sectored (polarity 0) code edge imaged closer than
        # label_merged_gap_px: blur pulls it towards the code band, so it is not used (2026-12-15)
        d = plane_depth(ells_u, out, f_px, geom)
        by_r = sorted(geom.edges, key=lambda e: e.r_m)
        drop = {e.name for e, nxt in zip(by_r, by_r[1:])
                if nxt.polarity == 0 and d and f_px * (nxt.r_m - e.r_m) / (d + zr - e.z_m) < cfg.label_merged_gap_px}
        out = [None if n in drop else n for n in out]
    return out


def plane_depth(ells_u: tuple[Ellipse, ...], labels, f_px: float, geom: RingGeometry) -> float | None:
    """Camera-to-z_ref-plane depth (m) from the labelled ellipses' sizes, or None."""
    ds = [f_px * geom.edge(n).r_m / e.a - geom.z_ref_m + geom.edge(n).z_m for e, n in zip(ells_u, labels) if n]
    return float(np.median(ds)) if ds else None


def gravity_unit(gravity_cam) -> np.ndarray:
    """Unit gravity direction in camera coordinates (x right, y down, z along the optical axis)."""
    g = np.asarray(gravity_cam, np.float64).reshape(3)
    n = float(np.linalg.norm(g))
    if not n > 0:
        raise ValueError(f"gravity_cam must be a non-zero 3-vector, got {gravity_cam!r}")
    return g / n


def _circle_centres_3d(ells: list[Ellipse], r_m: np.ndarray, g: np.ndarray, Kinv: np.ndarray, n: int = 16
                       ) -> np.ndarray:
    """3D centres (camera frame, m; NaN rows where it fails) of circles of radii r_m in planes with unit
    normal g (pointing away from the camera) that image as the undistorted ellipses: each ellipse's rays
    meet the plane g.X = 1 in a conic (a circle when g is right); its centre, scaled so its semi-major
    axis is r_m (for a nadir g the image semi-major axis, as in the nadir formula). n exact points per
    ellipse define the conic (5 would do)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    E = np.array([(e.cx, e.cy, e.a, e.b, math.radians(e.angle_deg)) for e in ells])
    cx, cy, a, b, th = (E[:, k:k + 1] for k in range(5))
    x, y = a * np.cos(t), b * np.sin(t)                                # (m, n)
    u = cx + x * np.cos(th) - y * np.sin(th)
    v = cy + x * np.sin(th) + y * np.cos(th)
    rays = np.einsum("ij,mjn->min", Kinv, np.stack([u, v, np.ones_like(u)], axis=1))   # (m, 3, n)
    den = np.einsum("i,min->mn", g, rays)
    ok = np.all(den > 1e-9, axis=1)                                    # plane in front along every ray
    X = rays / np.where(den > 1e-9, den, 1.0)[:, None, :]
    e1 = np.cross(g, (1.0, 0.0, 0.0) if abs(g[0]) < 0.9 else (0.0, 1.0, 0.0))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(g, e1)
    s, q = np.einsum("i,min->mn", e1, X), np.einsum("i,min->mn", e2, X)
    s0, q0 = s.mean(axis=1, keepdims=True), q.mean(axis=1, keepdims=True)
    k = 1.0 / np.maximum(np.ptp(s, axis=1), np.ptp(q, axis=1))[:, None]   # conditioning
    uu, vv = (s - s0) * k, (q - q0) * k
    _, _, vt = np.linalg.svd(np.stack([uu * uu, uu * vv, vv * vv, uu, vv, np.ones_like(uu)], axis=2))
    A, B, C, D, Ee, F = vt[:, -1, :].T
    det = 4 * A * C - B * B
    det = np.where(det != 0, det, np.nan)
    cu, cv = (B * Ee - 2 * C * D) / det, (B * D - 2 * A * Ee) / det      # solve [[2A, B], [B, 2C]] c = (-D, -E)
    Fc = F + (D * cu + Ee * cv) / 2
    tr, dd = A + C, np.sqrt((A - C) ** 2 + B * B)
    lam_small = np.where(np.abs(tr - dd) < np.abs(tr + dd), (tr - dd) / 2, (tr + dd) / 2)   # eigenvalue of the long axis
    with np.errstate(invalid="ignore", divide="ignore"):
        semi_major = np.sqrt(-Fc / lam_small) / k[:, 0]
    good = ok & (det > 0) & np.isfinite(semi_major) & (semi_major > 0)
    h = r_m / np.where(good, semi_major, np.nan)                         # distance of each edge's plane along g
    s_c, q_c = s0[:, 0] + cu / k[:, 0], q0[:, 0] + cv / k[:, 0]
    return h[:, None] * (g[None, :] + s_c[:, None] * e1[None, :] + q_c[:, None] * e2[None, :])


def tilted_axis_points(ells_u: tuple[Ellipse, ...], labels, camera: CameraModel, geom: RingGeometry,
                       gravity_cam) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """For each labelled ellipse: (edge name, its centre, the payload axis point in the z_ref plane from
    it), undistorted px, for a camera whose gravity direction is gravity_cam."""
    g = gravity_unit(gravity_cam)
    K = camera.K.astype(np.float64)
    Kinv = np.linalg.inv(K)
    sel = [(e, geom.edge(n)) for e, n in zip(ells_u, labels) if n]
    if not sel:
        return []
    c3 = _circle_centres_3d([e for e, _ in sel], np.array([ed.r_m for _, ed in sel]), g, Kinv)
    c3 = c3 - np.array([geom.z_ref_m - ed.z_m for _, ed in sel])[:, None] * g   # up the vertical to z_ref
    p = c3 @ K.T
    return [(ed.name, np.array([e.cx, e.cy]), pi[:2] / pi[2]) for (e, ed), pi in zip(sel, p)
            if np.all(np.isfinite(pi)) and pi[2] > 0]


def labelled_centre(ells_u: tuple[Ellipse, ...], labels, camera: CameraModel, geom: RingGeometry,
                    gravity_cam=None) -> tuple[tuple[float, float] | None, str]:
    """(centre in the z_ref plane, undistorted px, or None; which estimate: "pair", "inner" or "none").
    gravity_cam: gravity direction in camera coordinates (None: nadir camera)."""
    by = {}
    if gravity_cam is not None:
        for n, _, p in tilted_axis_points(ells_u, labels, camera, geom, gravity_cam):
            by.setdefault(n, []).append(p)
        return combine_axis_points(by, geom)
    f = float(camera.K[0, 0] + camera.K[1, 1]) / 2
    pp = camera.K[:2, 2]

    def at_ref(e: Ellipse, name: str) -> np.ndarray:
        g = geom.edge(name)
        d = f * g.r_m / e.a
        return pp + (np.array([e.cx, e.cy]) - pp) * d / (d + g.z_m - geom.z_ref_m)

    for e, n in zip(ells_u, labels):
        if n:
            by.setdefault(n, []).append(at_ref(e, n))
    return combine_axis_points(by, geom)


def combine_axis_points(by: dict, geom: RingGeometry) -> tuple[tuple[float, float] | None, str]:
    """Band midlines ("pair"), else inner edges ("inner"), from per-edge axis points."""
    mids = [(np.mean(by[i], axis=0) + np.mean(by[o], axis=0)) / 2 for i, o in geom.bands if i in by and o in by]
    if mids:
        c = np.median(mids, axis=0)
        return (float(c[0]), float(c[1])), "pair"
    inner = [p for n in geom.inner if n in by for p in by[n]]
    if inner:
        c = np.median(inner, axis=0)
        return (float(c[0]), float(c[1])), "inner"
    return None, "none"
