"""Axis conventions of the iPhone recording reader (deployment/ios/recording.py); no data or device needed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deployment" / "ios"))
import recording  # noqa: E402


def test_canonical_intrinsics_follow_the_clockwise_rotation():
    # Sensor 1920 x 1440 with fx 1500, fy 1510, cx 955, cy 725 -> canonical 1440 x 1920
    row = {"K": [1500.0, 1510.0, 955.0, 725.0], "sensor_height": 1440}
    K = recording.canonical_intrinsics(row)
    assert K.tolist() == [[1510.0, 0, 1440 - 725.0], [0, 1500.0, 955.0], [0, 0, 1.0]]
    # A point projected in the sensor image, rotated 90 degrees clockwise (x' = H - y, y' = x), equals its
    # projection with the canonical K after the axis change (X, Y, Z) -> (-Y, X, Z)
    X = np.array([0.4, -0.3, 2.0])
    u, v = 1500 * X[0] / X[2] + 955, 1510 * X[1] / X[2] + 725
    Xc = np.array([-X[1], X[0], X[2]])
    assert np.allclose(K @ Xc / Xc[2], [1440 - v, u, 1])


def test_coremotion_gravity_in_canonical_camera_axes():
    motion = np.array([(0.0, -1.0, 0.0), (0.0, 0.0, -1.0)],
                      dtype=[("gravity_x", float), ("gravity_y", float), ("gravity_z", float)])
    g = recording.motion_gravity_canonical(motion)
    assert np.allclose(g[0], [0, 1, 0])   # portrait upright: gravity points down the image
    assert np.allclose(g[1], [0, 0, 1])   # flat, screen up: the rear camera looks along gravity
