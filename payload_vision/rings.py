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
    for h in edges:
        if not _compatible(h.polarity, cp[0]):
            continue
        labs, _ = assign(f_px * h.r_m / ca[0] - zr + h.z_m)
        if labs[0] is None:
            continue
        ds = [f_px * geom.edge(n).r_m / a - zr + geom.edge(n).z_m for n, a in zip(labs, ca) if n]
        d_fit = float(np.median(ds))
        if depth_prior_m is not None and abs(math.log(d_fit / depth_prior_m)) > cfg.label_prior_tol:
            continue
        labs, res = assign(d_fit)
        if not res:
            continue
        score = (len(res), -math.sqrt(float(np.mean(np.square(res)))))
        if best is None or score > best[0]:
            best = (score, labs)
    out: list[str | None] = [None] * len(ells_u)
    if best is not None:
        for c, n in zip(clusters, best[1]):
            for i in c:
                out[i] = n
    return out


def plane_depth(ells_u: tuple[Ellipse, ...], labels, f_px: float, geom: RingGeometry) -> float | None:
    """Camera-to-z_ref-plane depth (m) from the labelled ellipses' sizes, or None."""
    ds = [f_px * geom.edge(n).r_m / e.a - geom.z_ref_m + geom.edge(n).z_m for e, n in zip(ells_u, labels) if n]
    return float(np.median(ds)) if ds else None


def labelled_centre(ells_u: tuple[Ellipse, ...], labels, camera: CameraModel, geom: RingGeometry
                    ) -> tuple[tuple[float, float] | None, str]:
    """(centre in the z_ref plane, undistorted px, or None; which estimate: "pair", "inner" or "none")."""
    f = float(camera.K[0, 0] + camera.K[1, 1]) / 2
    pp = camera.K[:2, 2]

    def at_ref(e: Ellipse, name: str) -> np.ndarray:
        g = geom.edge(name)
        d = f * g.r_m / e.a
        return pp + (np.array([e.cx, e.cy]) - pp) * d / (d + g.z_m - geom.z_ref_m)

    by = {}
    for e, n in zip(ells_u, labels):
        if n:
            by.setdefault(n, []).append(at_ref(e, n))
    mids = [(np.mean(by[i], axis=0) + np.mean(by[o], axis=0)) / 2 for i, o in geom.bands if i in by and o in by]
    if mids:
        c = np.median(mids, axis=0)
        return (float(c[0]), float(c[1])), "pair"
    inner = [p for n in geom.inner if n in by for p in by[n]]
    if inner:
        c = np.median(inner, axis=0)
        return (float(c[0]), float(c[1])), "inner"
    return None, "none"
