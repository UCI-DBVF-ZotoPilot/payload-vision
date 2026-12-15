"""ROI tracker: full-frame acquisition, then search a window around the last centre.

The ROI is sized from the last detection's largest ring and downscaled (integer factor) so that ring is
about cfg.target_semi_major_px, which keeps ROI cost roughly constant from 10 m down to 2 m.
"""
from __future__ import annotations

import math

import numpy as np

from .camera import CameraModel
from .config import DetectorConfig, TrackerConfig
from . import rings
from .detect import detect
from .types import Detection


class Tracker:
    """Acquires on a confident full-frame detection, then tracks in a ROI. ROI hits are accepted on the
    jump gate alone (the ROI's strength normalisation differs from the full frame's)."""

    def __init__(self, det_cfg: DetectorConfig = DetectorConfig(), cfg: TrackerConfig = TrackerConfig(),
                 camera: CameraModel | None = None):
        self.det_cfg, self.cfg, self.camera = det_cfg, cfg, camera
        self.last: Detection | None = None
        self.lost = 0
        self.last_mode = "none"           # "roi", "full" or "none" for the most recent update()
        self.depth_prior: float | None = None   # ring-plane depth from the last labelled detection (label_rings)

    def reset(self) -> None:
        self.last, self.lost, self.last_mode, self.depth_prior = None, 0, "none", None

    def roi_for(self, det: Detection) -> tuple[tuple[int, int, int, int], int]:
        a = det.largest.a
        scale = max(1, int(a // self.cfg.target_semi_major_px))
        half = max(self.cfg.roi_min_half_px, int(math.ceil(self.cfg.roi_scale * a + self.det_cfg.window_px * scale / 2)))
        cx, cy = det.centre
        return (int(round(cx)) - half, int(round(cy)) - half, 2 * half, 2 * half), scale

    def update(self, frame: np.ndarray, gravity_cam=None) -> Detection | None:
        """gravity_cam: optional gravity direction in camera coordinates (x right, y down, z along the
        optical axis; nadir = (0, 0, 1)), e.g. from the IMU attitude and the camera mount. With label_rings
        it makes centre_labelled correct for a tilted camera (payload_vision.rings). None: as before."""
        if self.last is not None:
            roi, scale = self.roi_for(self.last)
            d = detect(frame, self.det_cfg, roi=roi, downscale=scale, camera=self.camera, depth_prior_m=self.depth_prior,
                       gravity_cam=gravity_cam)
            if d is not None and math.dist(d.centre, self.last.centre) <= self.cfg.max_jump_frac * self.last.largest.a + 2:
                self.last, self.lost, self.last_mode = d, 0, "roi"
                self._update_prior(d, gravity_cam)
                return d
            self.lost += 1
            if self.lost <= self.cfg.max_lost_frames:
                self.last_mode = "none"
                return None
        d = detect(frame, self.det_cfg, camera=self.camera, depth_prior_m=self.depth_prior, gravity_cam=gravity_cam)
        if d is None or not d.confident:          # acquire only on confident detections
            self.reset()
            return None
        self.last, self.lost, self.last_mode = d, 0, "full"
        self._update_prior(d, gravity_cam)
        return d

    def _update_prior(self, d: Detection, gravity_cam=None) -> None:
        """Next frame's ring-plane depth prior: this frame's labelled depth. With no label: kept, or, when
        an attitude is given, dropped, so the next frame labels without one (a wrong prior, e.g. from two
        ring sizes mislabelled while the ring re-enters the image, otherwise rejects every later frame)."""
        if d.labels is None or self.camera is None:
            return
        f = float(self.camera.K[0, 0] + self.camera.K[1, 1]) / 2
        depth = rings.plane_depth(d.ellipses_undistorted, d.labels, f, self.det_cfg.ring_geometry)
        if depth is not None:
            self.depth_prior = depth
        elif gravity_cam is not None:
            self.depth_prior = None
