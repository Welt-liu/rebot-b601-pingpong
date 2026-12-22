"""Regression checks on the offline MuJoCo adapter. No hardware backend."""
import unittest
from unittest.mock import Mock

import mujoco
import numpy as np
import holdout as h


class HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = h.cl.conditions(2, 557912)
        with np.load(h.PROFILE) as profile:
            cls.profile = dict(profile)

    def test_j2_action_window_differs_from_travel(self):
        # Starting the passive link below 0.24 detects the old artificial stop
        # without requiring the policy to request an out-of-window target.
        s = self.setup
        q = s["q0"][:1].copy()
        q[0, 1] = .2
        target = q.copy()
        target[0, 1] = .24
        for bound, expect in [(h.cl.B.JOINT_LIMITS[1], True), (h.cl.spec.URDF_JOINT_LIMITS[1], False)]:
            arm = h.mj.Arm(True, q, s["kp"], s["kd"], s["params"])
            arm.m.jnt_range[1] = bound
            arm.step(target)
            d = arm.data[0]
            self.assertEqual(d.ncon, 0)
            limit = d.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
            self.assertEqual(np.any(limit & (d.efc_id == 1)), expect)

    def test_missing_exposures_do_not_start_policy(self):
        camera = h.Camera(self.profile, 0, 557912)
        camera.steps += int(2*h.WAIT/h.cl.H)
        actor = Mock(side_effect=AssertionError("Unexpected control before trigger"))
        sim, result = h.episode(self.setup, 0, camera, actor)
        self.assertIsNone(result)
        self.assertFalse(sim.samples)
        self.assertFalse(actor.called)
        np.testing.assert_allclose(sim.arm.m.joint("joint2").range, [0., 3.14])
        np.testing.assert_allclose(sim.arm.m.geom("ball").solref, [-1.e6, -185.])

    def test_camera_pairing_and_delivery(self):
        for lane in range(2):
            a, b = [h.Camera(self.profile, lane, 557912) for _ in range(2)]
            for values in ("steps", "error", "bands"):
                np.testing.assert_array_equal(getattr(a, values), getattr(b, values))
            times = a.frames["stamp"]
            arrive = a.frames["arrival"]
            self.assertTrue((arrive > times).all())
            self.assertTrue(times[-1] > h.WAIT + h.RUN)
            self.assertGreaterEqual(times[0], .065 if lane else 0.)
            self.assertLess(times[0], .122 if lane else .012)
            np.testing.assert_array_equal(arrive, b.frames["arrival"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
