"""Optional pinhole + distortion model (OpenCV convention) used to report undistorted geometry."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    K: np.ndarray                 # 3x3 camera matrix for the frame resolution being processed
    dist: np.ndarray              # OpenCV distortion coefficients (k1, k2, p1, p2[, k3, ...])

    @classmethod
    def from_json(cls, path: str | Path) -> "CameraModel":
        """Reads {"camera_matrix": 3x3, "dist_coeffs": [...]} (calibration/results/*/intrinsics.json)."""
        d = json.loads(Path(path).read_text())
        return cls(np.asarray(d["camera_matrix"], np.float64), np.asarray(d["dist_coeffs"], np.float64).ravel())

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        """Nx2 raw pixel points -> Nx2 undistorted pixel points (same K)."""
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(p, self.K, self.dist, P=self.K).reshape(-1, 2)

    def distort_points(self, pts: np.ndarray) -> np.ndarray:
        """Nx2 undistorted pixel points -> Nx2 raw pixel points (inverse of undistort_points)."""
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        n = (p - self.K[:2, 2]) / np.diag(self.K)[:2]
        obj = np.c_[n, np.ones(len(n))]
        uv, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
        return uv.reshape(-1, 2)
