# Copyright (c) 2026 the authors (see CITATION.cff). All rights reserved.
# Terms of use: see the "License" section of README.md.
"""Pinhole camera geometry shared by every module that reads the depth map.

Frames
------
Body frame: x forward, y left, z up. The camera looks along body +x, so image
right is body -y and image down is body -z. Bearings are positive toward image
right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Forward camera rigidly mounted on the vehicle."""

    fov_v_deg: float = 48.0
    aspect: float = 640.0 / 480.0
    forward_offset_m: float = 0.08
    up_offset_m: float = 0.06

    @property
    def fov_h_deg(self) -> float:
        half_v = math.radians(self.fov_v_deg) / 2.0
        return 2.0 * math.degrees(math.atan(self.aspect * math.tan(half_v)))

    def intrinsics(self, h: int, w: int) -> Tuple[float, float, float, float]:
        """(fx, fy, cx, cy) for an image of shape (h, w)."""
        fy = (h / 2.0) / math.tan(math.radians(self.fov_v_deg) / 2.0)
        fx = (w / 2.0) / math.tan(math.radians(self.fov_h_deg) / 2.0)
        return fx, fy, w / 2.0, h / 2.0

    def project(self, points_body: np.ndarray, h: int, w: int):
        """Project (N, 3) body-frame points to pixels.

        Returns (u, v, z), with z the depth along the optical axis. Points with
        z <= 0 are behind the camera.
        """
        p = np.atleast_2d(np.asarray(points_body, dtype=np.float64))
        fx, fy, cx, cy = self.intrinsics(h, w)
        z = p[:, 0] - self.forward_offset_m
        safe_z = np.where(z > 1e-3, z, 1e-3)
        u = cx - p[:, 1] * fx / safe_z
        v = cy - (p[:, 2] - self.up_offset_m) * fy / safe_z
        return u, v, z

    @staticmethod
    def in_view(u, v, z, h: int, w: int) -> np.ndarray:
        """True for projected points that are in front of the camera and in the image."""
        return (z > 1e-3) & (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)


def sector_bearings(
    camera: CameraModel = CameraModel(),
    n_sectors: int = 5,
    band: Tuple[float, float] = (0.15, 0.85),
) -> List[float]:
    """Bearing (rad) of each sector centre across the central image band.

    Uses the exact pinhole mapping, theta = atan((x - 1/2) * 2 * tan(fov_h / 2)),
    rather than a linear-in-pixel approximation.
    """
    half = math.radians(camera.fov_h_deg) / 2.0
    lo, hi = band
    centres = [lo + (i + 0.5) * (hi - lo) / n_sectors for i in range(n_sectors)]
    return [math.atan((x - 0.5) * 2.0 * math.tan(half)) for x in centres]
