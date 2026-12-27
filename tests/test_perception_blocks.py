"""Run from the repository root:  python -m unittest discover tests"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from safe_monocular import CameraModel, DepthErrorModel, HazardMemory, sector_bearings  # noqa: E402

CLEAR = [3.5] * 5
AHEAD = [3.5, 3.5, 0.6, 3.5, 3.5]


class CameraTest(unittest.TestCase):
    def test_geometry(self):
        cam = CameraModel()
        self.assertAlmostEqual(cam.fov_h_deg, 61.4, delta=0.1)
        u, v, z = cam.project([[2.0, 0.0, cam.up_offset_m]], 480, 640)
        np.testing.assert_allclose([u[0], v[0], z[0]], [320.0, 240.0, 2.0 - cam.forward_offset_m])

    def test_sector_bearings_are_symmetric(self):
        b = np.array(sector_bearings())
        np.testing.assert_allclose(b, -b[::-1], atol=1e-12)


class DepthErrorTest(unittest.TestCase):
    def test_fit_recovers_coefficients(self):
        rng, truth = np.random.default_rng(0), DepthErrorModel()
        z = rng.uniform(0.4, 3.4, 200_000)
        fit = DepthErrorModel.fit(z, z + truth.bias(z) + truth.sigma(z) * rng.standard_normal(z.size))
        probe = np.linspace(0.5, 3.3, 10)
        np.testing.assert_allclose(fit.sigma(probe), truth.sigma(probe), atol=0.02)
        np.testing.assert_allclose(fit.bias(probe), truth.bias(probe), atol=0.02)


class HazardMemoryTest(unittest.TestCase):
    def setUp(self):
        self.mem = HazardMemory()
        self.mem.step(AHEAD, (0.0, 0.0), 0.0)

    def test_obstacle_is_remembered_after_it_leaves_the_view(self):
        far = np.full((48, 64), 3.5)
        self.mem.step(CLEAR, (0.0, 0.0), 0.0)            # no depth yet: point is kept
        turn = math.radians(90) / 0.5                     # 90 degrees left in 0.5 s
        for k in range(24):
            in_view = k < 12
            self.mem.step(CLEAR, (0.0, 0.0), turn, depth_map=None if in_view else far)
        np.testing.assert_allclose(self.mem.points, [[0.0, -0.6]], atol=1e-9)  # now on the right
        self.assertEqual(self.mem.fuse(CLEAR), CLEAR)     # beside us, so in no forward sector
        self.assertAlmostEqual(self.mem.nearest_m, 0.6)

    def test_point_ahead_lowers_its_sector(self):
        self.assertAlmostEqual(self.mem.fuse(CLEAR)[2], 0.6)

    def test_point_expires_with_age(self):
        for _ in range(int(1.3 * 48)):
            self.mem.step(CLEAR, (0.0, 0.0), 0.0)
        self.assertEqual(len(self.mem), 0)

    def test_visible_point_is_cleared_only_by_farther_depth(self):
        self.mem.step(CLEAR, (0.0, 0.0), 0.0, depth_map=np.full((48, 64), 0.7))
        self.assertEqual(len(self.mem), 1)
        self.mem.step(CLEAR, (0.0, 0.0), 0.0, depth_map=np.full((48, 64), 3.5))
        self.assertEqual(len(self.mem), 0)


if __name__ == "__main__":
    unittest.main()
