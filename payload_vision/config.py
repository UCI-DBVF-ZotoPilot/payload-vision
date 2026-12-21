"""Tunable parameters. Defaults reproduce the research scripts (scene/evaluate_payload.py, decode_id2.py)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .marker import DBVF_RINGS_V1, RingGeometry


@dataclass(frozen=True)
class DetectorConfig:
    # Adaptive threshold: pixel vs the mean of its window, with a margin of `sd_margin` x the window's std.
    # Both polarities are thresholded, so only local contrast matters (no absolute DN anywhere).
    window_px: int = 41
    sd_margin: float = 0.5
    # Contour -> ellipse acceptance.
    min_contour_points: int = 10
    min_semi_major_px: float = 3.0
    max_semi_major_px: float = 150.0
    min_axis_ratio: float = 0.6            # b / a
    max_area_mismatch: float = 0.25        # |contour area - ellipse area| / ellipse area
    # Grouping: centres agree within abs + rel x the larger semi-major axis (cone parallax and the
    # payload's side wall shift the outer ring's centre off the inner rings' centre).
    group_tol_abs_px: float = 2.0
    group_tol_rel: float = 0.15
    min_distinct_sizes: int = 2            # a group needs >= this many ring sizes (rounded semi-major, px)
    # Partial arcs (2026-12-21, off by default): at low sun the funnel cone's shaded facets merge the white
    # bands with the rim and the dark bands with shadows in the threshold image, so the bands' blobs are
    # crescents and fail the gates above, while their edges are still edges. With partial_arcs, Canny edge
    # chains (thresholds arc_canny_lo / hi x the frame's median gradient) are added as candidates: each
    # chain is cut at its sharp corners (turning > arc_corner_deg over a window of 1 / arc_corner_win of the
    # chain) and each piece with >= arc_min_points points is fitted on its own; a piece is kept when the fit
    # is in the size / axis-ratio range, its points span >= arc_min_span_deg around the ellipse, and their
    # median distance to it is <= arc_max_resid_px + arc_max_resid_rel x a.
    partial_arcs: bool = False
    arc_canny_lo: float = 2.0
    arc_canny_hi: float = 4.0
    arc_corner_deg: float = 70.0
    arc_corner_win: int = 24
    arc_min_points: int = 12
    arc_min_span_deg: float = 140.0
    arc_max_resid_px: float = 0.5
    arc_max_resid_rel: float = 0.02
    arc_dup_tol_px: float = 1.5            # an arc within this + arc_dup_tol_rel x a (centre and size) of a
    arc_dup_tol_rel: float = 0.1           # candidate already found is dropped
    # Centre = "median" or "mean" of the group's ellipse centres. The research script used the mean; the
    # median is robust to the floor ring / outer rim parallax off nadir (max error 2.0 vs 3.2 px over the
    # ID + null sets, see README).
    centre_method: str = "median"
    # Confidence gate (not in the research script, which always returned its best group). A detection is
    # `confident` when its total strength >= confident_strength, or it has >= confident_min_sizes ring sizes
    # and strength >= confident_strength_multi. Measured (vision/run_eval.py data): payload-free grass
    # crops reach (3 sizes, 5.8) and (2 sizes, 4.9); wrong-spot groups on the expected failures (2, <= 8.6);
    # real payloads at nominal exposure >= 22, high-gain noise frames at 10 m (3, 5.9-7.1).
    confident_strength: float = 12.0
    confident_min_sizes: int = 3
    confident_strength_multi: float = 6.0
    # Reported edge strength is normalised by the frame's median gradient, estimated on a subsampled
    # grid (ranking is unaffected: it is one scale factor per frame).
    gradient_median_stride: int = 4
    # Sub-pixel refit of the group's ellipses (2026-12-14, accuracy pass 2). The threshold contour sits
    # where the blurred edge crosses local mean +/- sd_margin x sd, which moves with the paint's local
    # brightness: sun shading on the funnel cone made the inner band edges' centres shift one way and the
    # outer edges' the other (0.2-0.4 px). Each ellipse is refit on the gradient maximum along its
    # normals (brightness-independent for a symmetric blur), sampled at subpixel_samples angles within
    # +/- clip(subpixel_half_frac x b, subpixel_half_min_px, subpixel_half_max_px) px; samples whose peak
    # is below subpixel_min_rel x the median peak (code-sector gaps) are dropped; with fewer than
    # subpixel_min_points left, the threshold fit is kept.
    subpixel_edges: bool = True
    subpixel_samples: int = 96
    subpixel_step_px: float = 0.25
    subpixel_half_frac: float = 0.25
    subpixel_half_min_px: float = 0.75
    subpixel_half_max_px: float = 2.0
    subpixel_min_rel: float = 0.3
    subpixel_min_points: int = 12
    # Ring labelling (payload_vision.rings; 2026-12-14, off by default): label each ellipse with its
    # physical edge (ring_geometry) and report Detection.labels, centre_labelled (band midlines, or inner
    # edges, moved to the ring_geometry.z_ref_m plane) and centre_plane_z. Needs a CameraModel.
    label_rings: bool = False
    ring_geometry: RingGeometry = DBVF_RINGS_V1
    label_size_tol: float = 0.05           # |log(a / predicted a)| accepted for a label ...
    label_size_tol_px: float = 1.0         # ... + this / a (blur moves narrow bands' edges apart by ~1 px)
    label_dup_tol: float = 0.015           # ellipses closer in size share a label (two contours of one edge)
    label_prior_tol: float = 0.15          # |log(fitted / prior depth)| beyond which a hypothesis is rejected
    # without a depth prior, a group with fewer distinct ring sizes than this is not labelled: two sizes
    # fit several alias depths (2026-12-15, tracking_tests validation_07 pass 1: f357-358 of the moderate
    # flight-noise descent were mislabelled from two sizes). 0 = label any group (before 2026-12-15).
    label_min_sizes_no_prior: int = 3
    # depth hypotheses are anchored on each of this many largest sizes (2026-12-15, validation_07 pass 2: at
    # f599 of the moderate descent a payload/shadow outline was the largest ellipse and blocked every
    # hypothesis). 1 = the largest only (before 2026-12-15).
    label_anchor_clusters: int = 3
    # an edge whose next edge outward is the sectored code band (polarity 0) is left unlabelled where that gap
    # images narrower than this (px): blur pulls the edge towards the bright code (2026-12-15, validation_07
    # pass 3: b2_out 5 mm inside code_in; moderate descent 2.5-3 m p95 0.306 -> 0.046 px). 0 = off.
    label_merged_gap_px: float = 2.0
    label_polarity_offset_px: float = 1.5  # edge polarity: image sampled this far outside vs inside
    label_polarity_samples: int = 48
    # centre_labelled falls back to `centre` beyond this camera-to-ring-plane depth. No limit by default
    # (user, 2026-12-14): the first default, 3.57 m (~4 m height), was set before the renders' 0.3 %
    # magnification was found; against the corrected truth the labelled centre was better at every
    # height (descent100_full p95 0.514 -> 0.253 px, tracking_tests labelling_result.md) ...
    label_max_depth_m: float = math.inf
    # ... or when it lies further than this from `centre` (wrong labels moved it 1-2 px in the study); the
    # labels are then discarded too, so the tracker's depth prior is not taken from them
    label_max_shift_px: float = 0.75


@dataclass(frozen=True)
class DecoderConfig:
    ks: tuple[int, ...] = (5, 7, 9)        # payload IDs = number of white rim sectors (layout A)
    n_angles: int = 256
    n_radii: int = 66
    rho_min: float = 0.30                  # unwrap radii, as fractions of the reference ellipse
    rho_max: float = 1.60
    window_rows: tuple[int, ...] = (4, 8, 12)
    window_step: int = 2
    centre_grid: int = 2                   # refine the unwrap centre on (2n+1)^2 offsets ...
    centre_step_min_px: float = 0.5        # ... of max(this, a_ref / centre_step_div) px
    centre_step_div: float = 50.0
    peak_ratio_cap: float = 20.0           # peak(k) = min(coh_k / mean(coh_k-1, coh_k+1) / cap, 1)
    # Reference ellipse = largest group ellipse within 2 px + 3% of a of the median centre and with
    # axis ratio >= 95% of the median (rejects payload+shadow blobs the loose group tolerance admits).
    ref_centre_tol_abs_px: float = 2.0
    ref_centre_tol_rel: float = 0.03
    ref_axis_ratio_frac: float = 0.95
    # No-code score ceilings measured on the 66 plain-ring renders (payload_grass); true codes score
    # >= 5x these. Accept when score / ceiling >= accept_margin.
    null_ceiling: dict[int, float] = field(default_factory=lambda: {5: 0.80, 7: 1.07, 9: 0.63})
    accept_margin: float = 2.0


@dataclass(frozen=True)
class TrackerConfig:
    roi_scale: float = 1.6                 # ROI half-size = roi_scale x largest ring semi-major + window
    roi_min_half_px: int = 48
    max_jump_frac: float = 0.5             # reject a ROI hit further than this x a_max from the last centre
    target_semi_major_px: float = 40.0     # downscale the ROI so the largest ring is at least this big
    # 20 -> 40 (2026-12-14): downscaling a 40-80 px ring cost precision near the ground (2-3.6 m: median
    # 0.29-0.83 vs 0.11-0.21 px full-res); 40 keeps full resolution to a_max 80 px (~1.7 m) at <= 8 ms
    max_lost_frames: int = 0               # ROI misses tolerated before the next frame is full-frame
