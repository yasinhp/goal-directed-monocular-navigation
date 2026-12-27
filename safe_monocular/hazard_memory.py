# Copyright (c) 2026 the authors (see CITATION.cff). All rights reserved.
# Terms of use: see the "License" section of README.md.
"""Short body-frame memory of obstacles that have left the camera view.

A forward camera loses an obstacle exactly when it matters most: at about half a
metre the obstacle fills the image or slides out of it, and the live ranges then
read clear. This module keeps a small set of body-frame points, moves them with
the vehicle's own motion, and removes them in two ways:

* by age, so dead-reckoning drift stays small;
* by evidence, when a point is back in view and the live depth is clearly
  farther than the point.

A point that is out of view is never removed by evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .camera import CameraModel, sector_bearings


@dataclass(frozen=True)
class HazardMemoryConfig:
    insert_range_m: float = 1.60     # only near readings are stored
    max_age_s: float = 1.20          # lifetime of a stored point
    merge_dist_m: float = 0.22       # points closer than this are one obstacle
    max_points: int = 24
    clear_tolerance_m: float = 0.45  # live depth must exceed the point by this
    min_range_m: float = 0.06
    max_range_m: float = 3.50        # reported when nothing is stored


class HazardMemory:
    """Remembers near obstacles for about one second after they leave the view."""

    def __init__(
        self,
        config: HazardMemoryConfig = HazardMemoryConfig(),
        camera: CameraModel = CameraModel(),
        n_sectors: int = 5,
        dt_s: float = 1.0 / 48.0,
    ):
        self.config = config
        self.camera = camera
        self.dt_s = float(dt_s)
        self.bearings = sector_bearings(camera, n_sectors)
        self._max_age = max(1, int(round(config.max_age_s / self.dt_s)))
        self.reset()

    def reset(self) -> None:
        self._xy = np.zeros((0, 2))
        self._age = np.zeros(0, dtype=int)

    def __len__(self) -> int:
        return len(self._xy)

    @property
    def points(self) -> np.ndarray:
        """(N, 2) stored points in the body frame (x forward, y left)."""
        return self._xy.copy()

    @property
    def nearest_m(self) -> float:
        """Range to the closest stored point, in view or not."""
        if len(self) == 0:
            return self.config.max_range_m
        return float(min(np.linalg.norm(self._xy, axis=1).min(), self.config.max_range_m))

    def step(
        self,
        sector_ranges_m: Sequence[float],
        velocity_body: Tuple[float, float],
        yaw_rate: float,
        depth_map: Optional[np.ndarray] = None,
    ) -> None:
        """Advance one control step: propagate, expire, clear, insert, merge."""
        self._propagate(velocity_body, yaw_rate)
        keep = self._age <= self._max_age
        self._xy, self._age = self._xy[keep], self._age[keep]
        if depth_map is not None:
            self._clear_contradicted(np.asarray(depth_map))
        self._insert(sector_ranges_m)
        self._merge()

    def fuse(self, sector_ranges_m: Sequence[float]) -> List[float]:
        """Live sector ranges, each lowered to any remembered point in that sector.

        Points beside or behind the vehicle belong to no forward sector. They are
        reported only through :attr:`nearest_m`.
        """
        out = [float(r) for r in sector_ranges_m]
        half_width = 0.5 * abs(self.bearings[1] - self.bearings[0])
        for x, y in self._xy:
            bearing = math.atan2(-y, x)
            i = int(np.argmin([abs(bearing - b) for b in self.bearings]))
            if abs(bearing - self.bearings[i]) <= 1.5 * half_width:
                out[i] = min(out[i], math.hypot(x, y))
        return out

    # ------------------------------------------------------------------
    def _propagate(self, velocity_body, yaw_rate) -> None:
        """xi <- R(-w dt) (xi - v dt): a world-fixed point seen from a moving body."""
        if len(self) == 0:
            return
        p = self._xy - np.asarray(velocity_body, dtype=float) * self.dt_s
        c, s = math.cos(-yaw_rate * self.dt_s), math.sin(-yaw_rate * self.dt_s)
        p = p @ np.array([[c, -s], [s, c]]).T
        r = np.linalg.norm(p, axis=1)
        near = r < self.config.min_range_m
        if near.any():
            unit = np.where(r[:, None] > 1e-9, p / np.maximum(r, 1e-9)[:, None], [[1.0, 0.0]])
            p[near] = unit[near] * self.config.min_range_m
        self._xy = p
        self._age = self._age + 1

    def _clear_contradicted(self, depth: np.ndarray) -> None:
        if len(self) == 0 or depth.size == 0:
            return
        h, w = depth.shape[:2]
        u, v, z = self.camera.project(np.column_stack([self._xy, np.zeros(len(self))]), h, w)
        visible = self.camera.in_view(u, v, z, h, w)
        ui = np.clip(u.astype(int), 0, w - 1)
        vi = np.clip(v.astype(int), 0, h - 1)
        farther = depth[vi, ui] > np.linalg.norm(self._xy, axis=1) + self.config.clear_tolerance_m
        keep = ~(visible & farther)
        self._xy, self._age = self._xy[keep], self._age[keep]

    def _insert(self, ranges: Sequence[float]) -> None:
        if len(ranges) != len(self.bearings):
            raise ValueError(f"expected {len(self.bearings)} sector ranges, got {len(ranges)}")
        new = [
            (max(r, self.config.min_range_m) * math.cos(b), -max(r, self.config.min_range_m) * math.sin(b))
            for r, b in zip(ranges, self.bearings)
            if math.isfinite(r) and r < self.config.insert_range_m
        ]
        if new:
            self._xy = np.vstack([self._xy, new])
            self._age = np.concatenate([self._age, np.zeros(len(new), dtype=int)])

    def _merge(self) -> None:
        """Greedy merge, freshest point first, then cap the count."""
        order = np.argsort(self._age, kind="stable")
        kept: List[int] = []
        for i in order:
            if all(np.linalg.norm(self._xy[i] - self._xy[j]) >= self.config.merge_dist_m for j in kept):
                kept.append(int(i))
            if len(kept) >= self.config.max_points:
                break
        self._xy, self._age = self._xy[kept], self._age[kept]
