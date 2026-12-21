"""Result types. All pixel coordinates are in the full input frame (x right, y down, pixel centres at
integers, as OpenCV)."""
from __future__ import annotations

from dataclasses import dataclass, field

MARKER_NAME = "dbvf_concentric_rings_v1"


@dataclass(frozen=True)
class Ellipse:
    cx: float
    cy: float
    a: float                    # semi-major axis, px
    b: float                    # semi-minor axis, px
    angle_deg: float            # major-axis angle from +x towards +y (OpenCV convention)
    polarity: int               # +1: brighter-than-surroundings blob boundary, -1: darker; 0: partial-arc edge fit (DetectorConfig.partial_arcs)
    strength: float             # mean Sobel magnitude on the contour / frame median gradient

    @property
    def axis_ratio(self) -> float:
        return self.b / self.a

    def as_cv(self) -> tuple[tuple[float, float], tuple[float, float], float]:
        """RotatedRect form for cv2.ellipse / cv2.ellipse2Poly."""
        return (self.cx, self.cy), (2 * self.a, 2 * self.b), self.angle_deg


@dataclass(frozen=True)
class Detection:
    centre: tuple[float, float]          # median (or mean, see config) of the group's ellipse centres, raw px
    ellipses: tuple[Ellipse, ...]        # the concentric group, largest first
    strength: float                      # total edge strength of the group
    n_sizes: int                         # distinct ring sizes in the group
    confident: bool                      # passed the confidence gate (DetectorConfig.confident_*)
    centre_undistorted: tuple[float, float] | None = None   # set when a CameraModel was given
    ellipses_undistorted: tuple[Ellipse, ...] | None = None # group refit on undistorted contour points
    marker: str = MARKER_NAME
    roi: tuple[int, int, int, int] | None = None            # (x, y, w, h) searched; None = full frame
    # the group's threshold-contour fits before the sub-pixel refit (DetectorConfig.subpixel_edges), same
    # order as `ellipses`; None when no refit ran. decode_id unwraps on these: its no-code ceilings were
    # measured on them, and a refit can tip the reference-ellipse choice (2026-12-14, accuracy pass 2)
    ellipses_contour: tuple[Ellipse, ...] | None = None
    # ring labelling (DetectorConfig.label_rings; None when off or without a CameraModel): the physical
    # edge of each ellipse (payload_vision.marker names, same order as `ellipses`, None = unlabelled);
    # the payload axis point in the plane centre_plane_z (m above the payload's bottom face), raw px, from
    # the labelled edges; equal to `centre` when labelling cannot be used (centre_labelled_method "none":
    # no usable label, beyond label_max_depth_m (default: no limit), or further than label_max_shift_px from `centre`, in which
    # case the labels are all None)
    labels: tuple[str | None, ...] | None = None
    centre_labelled: tuple[float, float] | None = None
    centre_plane_z: float | None = None
    centre_labelled_method: str | None = None    # "pair", "inner" or "none"

    @property
    def decoder_ellipses(self) -> tuple[Ellipse, ...]:
        return self.ellipses_contour if self.ellipses_contour is not None else self.ellipses

    @property
    def largest(self) -> Ellipse:
        return self.ellipses[0]


@dataclass(frozen=True)
class IdResult:
    k: int | None                        # accepted payload ID (sector count), or None
    best_k: int                          # best-scoring candidate regardless of acceptance
    score: float
    margin: float                        # score / no-code ceiling for best_k; >= accept_margin -> accepted
    accepted: bool
    scores: dict[int, float] = field(default_factory=dict)
    band_rho: float = 0.0                # band centre, fraction of the reference ellipse
    centre: tuple[float, float] = (0.0, 0.0)  # refined unwrap centre (px)
