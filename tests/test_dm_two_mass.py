"""CPU-only checks for the Isaac Lab DM actuator, no scene or hardware."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT/'deploy/policies/scratch120_20261220/parameters.json'
HAS_TORCH = importlib.util.find_spec('torch') is not None
if HAS_TORCH and os.environ.get('REBOT_ARM') == 'dm':
    sys.path.insert(0, str(ROOT/'source'))
    import torch
    from rebot_lab.dm_two_mass import TwoMass, link_parameters


@unittest.skipUnless(HAS_TORCH and os.environ.get('REBOT_ARM') == 'dm' and FILE.is_file(),
                     'use REBOT_ARM=dm and Isaac Lab interpreter with the frozen local fit')
class TestTwoMass(unittest.TestCase):
    def setUp(self):
        self.par = json.loads(FILE.read_text())['parameters']
        self.model = TwoMass(self.par, [50,150,150,30,40,40], [3,5,5,2,3,3],
                             [27,27,27,7,7,7], device='cpu', dtype=torch.float64)
        self.zero = torch.zeros((2,6), dtype=torch.float64)

    def test_preload_and_coordinates(self):
        q = self.zero + 0.2
        gravity = self.zero.clone()
        gravity[0,1:3] = torch.tensor([-2.10743,7.83086])
        v = self.zero + .01
        link = self.model.reset(q, v, gravity)
        self.assertGreater(link[0,1], q[0,1])
        self.assertLess(link[0,2], q[0,2])
        motor_q, motor_v = self.model.feedback(link, v)
        torch.testing.assert_close(motor_q, q)
        torch.testing.assert_close(motor_v, v)
        force, _ = self.model.advance(link, v, q, q, 0., .0005)
        torch.testing.assert_close(force[:,1:3], gravity[:,1:3])
        torch.testing.assert_close(link[1], q[1])
        self.assertEqual(link_parameters(self.par)['armature'][1:3], [0.,0.])

    def test_delay_and_saturation_are_motor_side_only(self):
        m, z = self.model, self.zero
        q = m.reset(z, z, z)
        target = z.clone()
        target[0] = 1.
        target[1] = -1.
        # An interface held for the whole first substep. Rigid J1,5,6 see it immediately.
        force, u = m.advance(q, z, target, z, 0., .0005)
        torch.testing.assert_close(u[:,1:4], z[:,1:4])
        torch.testing.assert_close(u[0,[0,4,5]], m.limit[[0,4,5]])
        # The next step straddles the delay. Blend *clipped torques*.
        f, u = m.advance(q, z, target, z, .0005, .0005)
        w = (.001-m.delay)/.0005
        torch.testing.assert_close(u[0,1:4], w*m.limit[1:4])
        torch.testing.assert_close(u[0], -u[1])
        torch.testing.assert_close(f[:,1:3], z[:,1:3])
        torch.testing.assert_close(f[:,3], u[:,3])
        torch.testing.assert_close(m.omega, .0005*u[:,1:3]/m.inertia)
        torch.testing.assert_close(m.theta, .0005*m.omega)

    def test_load_damps_relative_motion_and_reset_clears_history(self):
        m, z = self.model, self.zero
        q = m.reset(z,z,z)
        v = z.clone()
        v[1,1:3] = -.4
        force, _ = m.advance(q,v,z,z,0.,.0005)
        torch.testing.assert_close(force[1,1:3], .4*m.damping)
        torch.testing.assert_close(m.omega[0], z[0,:2])
        m.reset(z,z,z)
        torch.testing.assert_close(m.omega, z[:,:2])
        torch.testing.assert_close(m.theta, z[:,:2])


if __name__ == '__main__':
    unittest.main()
