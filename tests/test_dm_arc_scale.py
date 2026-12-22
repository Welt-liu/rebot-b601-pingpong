"""Synthetic stereo replay for the optional near-face camera geometry."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

from dm_arc import Arc, near_face_radius_range


def fixture(radius=12.5):
    # A side-looking camera sees the ball centre on the optical axis.
    fx = 423.35
    rot = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    tr = np.array([0., 0., fx * 0.02 / radius])
    loc = SimpleNamespace(
        fx=fx, fy=fx, cx=160., cy=96., B=0.05,
        c0=np.array([0., 0., -0.02]), pose=(rot, tr, -rot.T @ tr),
        inside=lambda p: np.linalg.norm(p) < 0.02,
    )
    y, x = np.mgrid[:192, :320]

    def image(u):
        # Soft edge and a brightness gradient across the ball interior.
        alpha = np.clip(radius + 0.5 - np.hypot(x - u, y - loc.cy), 0, 1)
        return (30 + alpha * (160 - 3 * (y - loc.cy))).astype(np.uint8)

    return loc, image(loc.cx), image(loc.cx - fx * loc.B / tr[2])


def replay(detector, loc, left, right):
    for k in range(4):
        detector.detect(loc, k / 90, left, right, [(np.zeros(3),)])
    return detector.detect(loc, 4 / 90, left, right, [])


class ArcScaleTest(unittest.TestCase):
    def test_new_pose_opt_in(self):
        loc, left, right = fixture()
        old = Arc(loc)
        self.assertIsNone(replay(old, loc, left, right))
        self.assertEqual(old.status["reason"], "radius")
        bounds = near_face_radius_range(loc)
        self.assertEqual(bounds, (10., 15.))
        new = Arc(loc, radius_range=bounds)
        xyz, uv = replay(new, loc, left, right)
        self.assertEqual(new.status["reason"], "arc_candidate")
        np.testing.assert_allclose(uv, [[160, 96], [128.75, 96]], atol=0.25)
        np.testing.assert_allclose(xyz, 0, atol=0.004)

    def test_old_pose_and_missing_eye(self):
        loc, left, right = fixture(9.)
        old = Arc(loc)
        new = Arc(loc, radius_range=near_face_radius_range(loc))
        _, expected = replay(old, loc, left, right)
        _, found = replay(new, loc, left, right)
        np.testing.assert_array_equal(expected, found)
        loc, left, right = fixture(14.5)
        new = Arc(loc, radius_range=near_face_radius_range(loc))
        self.assertIsNone(replay(new, loc, left, np.zeros_like(right)))
        self.assertEqual(new.status["reason"], "right_arc")


if __name__ == "__main__":
    unittest.main()
