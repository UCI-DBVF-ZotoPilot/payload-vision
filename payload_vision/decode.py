"""Payload ID decoder (port of scene/decode_id2.py): k white sectors on the rim, k in cfg.ks.

The frame is unwrapped on the reference ellipse (polar, rho x reference axes), each row is normalised
(mean 0, std 1), and the angular FFT is summed coherently across a window of rows: radial sectors keep
their phase from row to row, grass texture does not. A radial shadow edge is coherent too, but has a
smooth spectrum, so the score also needs a peak at k vs k-1 and k+1:

    score_k = max over (centre offset, row window) of coh_k * min(coh_k / mean(coh_k-1, coh_k+1) / cap, 1)
    coh_k   = |sum_rows F_k|^2 / sum_rows sum_{j=1}^{N/4-1} |F_j|^2

The unwrap centre is refined on a small grid: a centre off by d px at radius R leaks power into k +/- 1.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import DecoderConfig
from .detect import _as_gray_u8
from .types import Detection, Ellipse, IdResult


def reference_ellipse(det: Detection, cfg: DecoderConfig = DecoderConfig()) -> Ellipse:
    """Largest group ellipse consistent with the median centre and axis ratio (on the threshold-contour
    fits the no-code ceilings were measured on: Detection.decoder_ellipses)."""
    G = det.decoder_ellipses
    mcx = float(np.median([e.cx for e in G]))
    mcy = float(np.median([e.cy for e in G]))
    mq = float(np.median([e.axis_ratio for e in G]))
    ok = [e for e in G if np.hypot(e.cx - mcx, e.cy - mcy) < cfg.ref_centre_tol_abs_px + cfg.ref_centre_tol_rel * e.a
          and e.axis_ratio > cfg.ref_axis_ratio_frac * mq]
    return max(ok or G, key=lambda e: e.a)


def decode_id(frame: np.ndarray, det: Detection, cfg: DecoderConfig = DecoderConfig()) -> IdResult:
    img = _as_gray_u8(frame).astype(np.float32)
    ref = reference_ellipse(det, cfg)
    na, nr = cfg.n_angles, cfg.n_radii
    phi = np.arange(na) * 2 * np.pi / na
    rho = np.linspace(cfg.rho_min, cfg.rho_max, nr)
    t = np.radians(ref.angle_deg)
    ex = rho[:, None] * ref.a * np.cos(phi)[None]
    ey = rho[:, None] * ref.b * np.sin(phi)[None]
    ux = ex * np.cos(t) - ey * np.sin(t)               # ellipse offsets from the centre, nr x na
    uy = ex * np.sin(t) + ey * np.cos(t)

    step = max(cfg.centre_step_min_px, ref.a / cfg.centre_step_div)
    offs = np.arange(-cfg.centre_grid, cfg.centre_grid + 1) * step
    dxy = np.array([(dx, dy) for dx in offs for dy in offs])            # same order as the reference loop
    n_off = len(dxy)
    # unwrap start = group mean centre (as the research decoder; the grid search refines it), not det.centre,
    # which may be the median: starting from the median lowered the worst correct-ID margin 4.6 -> 2.9
    cx0 = float(np.mean([e.cx for e in det.decoder_ellipses]))
    cy0 = float(np.mean([e.cy for e in det.decoder_ellipses]))
    mx = (cx0 + dxy[:, 0, None, None] + ux[None]).astype(np.float32).reshape(n_off * nr, na)
    my = (cy0 + dxy[:, 1, None, None] + uy[None]).astype(np.float32).reshape(n_off * nr, na)
    P = cv2.remap(img, mx, my, cv2.INTER_LINEAR).reshape(n_off, nr, na)
    P = (P - P.mean(2, keepdims=True)) / (P.std(2, keepdims=True) + 1e-3)
    F = np.fft.rfft(P, axis=2)                                           # n_off x nr x (na/2+1)
    pw = (np.abs(F[:, :, 1:na // 4]) ** 2).sum(2)                        # n_off x nr
    zc = np.zeros((n_off, 1, F.shape[2]), F.dtype)
    CF = np.concatenate([zc, np.cumsum(F, 1)], 1)
    CP = np.concatenate([np.zeros((n_off, 1)), np.cumsum(pw, 1)], 1)
    ks = np.array(cfg.ks)

    # candidates in the reference order: offset, then window width, then window start
    scores, meta = [], []
    for w in cfg.window_rows:
        i0 = np.arange(0, nr - w + 1, cfg.window_step)
        S = CF[:, i0 + w] - CF[:, i0]                                    # n_off x n_win x nf
        inc = CP[:, i0 + w] - CP[:, i0]
        coh = np.abs(S) ** 2 / (inc[..., None] + 1e-9)
        ck = coh[..., ks]
        peak = np.minimum(ck / (0.5 * (coh[..., ks - 1] + coh[..., ks + 1]) + 1e-9) / cfg.peak_ratio_cap, 1.0)
        scores.append(ck * peak)                                         # n_off x n_win x n_k
        meta.append((w, i0))
    # flatten keeping offset-major order
    flat = np.concatenate([s.reshape(n_off, -1, len(ks)) for s in scores], 1)          # n_off x total_win x n_k
    win_info = [(w, int(i)) for w, i0 in meta for i in i0]
    best = int(np.argmax(flat.max(2).ravel()))
    oi, wi = divmod(best, flat.shape[1])
    sc = flat[oi, wi]
    w, i0 = win_info[wi]

    j = int(np.argmax(sc))
    best_k = int(ks[j])
    score = float(sc[j])
    margin = score / cfg.null_ceiling.get(best_k, 1.0)
    accepted = margin >= cfg.accept_margin
    # partial-arc fits (DetectorConfig.partial_arcs, polarity 0): the no-code ceilings were measured on
    # threshold-contour fits, so no ID from a group of arcs only, nor from an arc reference ellipse in a
    # two-size group (2026-12-21 time-of-day renders: 4 wrong IDs of 20 from arc-only groups, margins 2.2-3.5;
    # 1 from a two-size group with an arc reference, margin 2.35; arc references in >= 3-size groups: 0 of 73)
    if any(e.polarity == 0 for e in det.decoder_ellipses):
        accepted = accepted and any(e.polarity != 0 for e in det.decoder_ellipses) and (ref.polarity != 0 or det.n_sizes >= 3)
    return IdResult(k=best_k if accepted else None, best_k=best_k, score=score, margin=margin, accepted=accepted,
                    scores={int(k): float(v) for k, v in zip(ks, sc)}, band_rho=float(rho[i0 + w // 2]),
                    centre=(float(cx0 + dxy[oi, 0]), float(cy0 + dxy[oi, 1])))
