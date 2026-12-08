"""ROI tracker: full-frame acquisition, then search a window around the last centre.

The ROI is sized from the last detection's largest ring and downscaled (integer factor) so that ring is
about cfg.target_semi_major_px, which keeps ROI cost roughly constant from 10 m down to 2 m.
"""
from __future__ import annotations

import math

import numpy as np

from .camera import CameraModel
from .config import DetectorConfig, TrackerConfig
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

    def reset(self) -> None:
        self.last, self.lost, self.last_mode = None, 0, "none"

    def roi_for(self, det: Detection) -> tuple[tuple[int, int, int, int], int]:
        a = det.largest.a
        scale = max(1, int(a // self.cfg.target_semi_major_px))
        half = max(self.cfg.roi_min_half_px, int(math.ceil(self.cfg.roi_scale * a + self.det_cfg.window_px * scale / 2)))
        cx, cy = det.centre
        return (int(round(cx)) - half, int(round(cy)) - half, 2 * half, 2 * half), scale

    def update(self, frame: np.ndarray) -> Detection | None:
        if self.last is not None:
            roi, scale = self.roi_for(self.last)
            d = detect(frame, self.det_cfg, roi=roi, downscale=scale, camera=self.camera)
            if d is not None and math.dist(d.centre, self.last.centre) <= self.cfg.max_jump_frac * self.last.largest.a + 2:
                self.last, self.lost, self.last_mode = d, 0, "roi"
                return d
            self.lost += 1
            if self.lost <= self.cfg.max_lost_frames:
                self.last_mode = "none"
                return None
        d = detect(frame, self.det_cfg, camera=self.camera)
        if d is None or not d.confident:          # acquire only on confident detections
            self.last, self.lost, self.last_mode = None, 0, "none"
            return None
        self.last, self.lost, self.last_mode = d, 0, "full"
        return d
