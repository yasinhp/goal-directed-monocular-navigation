"""A vehicle flies past a pillar. The live ranges lose it; the memory does not.

Run from the repository root:  python examples/hazard_memory_demo.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from safe_monocular import CameraModel, HazardMemory, sector_bearings  # noqa: E402

DT = 1.0 / 48.0
SPEED = 0.5                       # m/s, straight along +x
PILLAR = (1.5, -0.35, 0.10)       # x, y, radius (m)
MAX_RANGE = 3.5


def live_ranges(x, bearings, half_width):
    """Ideal five-sector ranges to the pillar from (x, 0), heading +x."""
    dx, dy = PILLAR[0] - x, PILLAR[1]
    dist, bearing = math.hypot(dx, dy), math.atan2(-dy, dx)
    half_angle = math.asin(min(1.0, PILLAR[2] / dist))
    return [
        dist - PILLAR[2] if abs(b - bearing) < half_width + half_angle else MAX_RANGE
        for b in bearings
    ]


def main():
    bearings = sector_bearings(CameraModel())
    half_width = (bearings[1] - bearings[0]) / 2.0
    memory = HazardMemory(dt_s=DT)
    print(" time   true gap   live ranges   with memory")
    for k in range(int(4.0 / DT)):
        x = SPEED * k * DT
        ranges = live_ranges(x, bearings, half_width)
        memory.step(ranges, velocity_body=(SPEED, 0.0), yaw_rate=0.0)
        if k % 12 == 0:
            gap = math.hypot(PILLAR[0] - x, PILLAR[1]) - PILLAR[2]
            print(f"{k * DT:4.2f} s   {gap:5.2f} m      {min(ranges):5.2f} m       "
                  f"{min(min(ranges), memory.nearest_m):5.2f} m")


if __name__ == "__main__":
    main()
