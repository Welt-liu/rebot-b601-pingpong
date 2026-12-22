"""Compare the training estimator to deployment's encoder A, without any devices."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace, ModuleType
import os
import sys
import unittest

import numpy as np

os.environ["REBOT_ARM"] = "dm"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.dm_scratch import camera as cam

# The Isaac Lab interpreter has Numba but not OpenCV. Load the original EKF
# submodule without importing the unused IR detector package initializer.
if "rebot_lab.perception" not in sys.modules:
    package = ModuleType("rebot_lab.perception")
    package.__path__ = [str(ROOT / "source/rebot_lab/perception")]
    sys.modules["rebot_lab.perception"] = package
from real import deploy_bounce as dm


class Replay:
    def __init__(self):
        self.pending = deque()

    def messages(self, now):
        while self.pending and self.pending[0][1] <= now:
            row = self.pending.popleft()
            ray = row[2:] - self.eye
            yield dict(t=row[0],ball_base=row[2:],ray=np.round(ray/np.linalg.norm(ray),4))


def ref():
    source = Replay()
    a = SimpleNamespace(policy_arm="dm", ekf_restitution=.82, ekf_gravity=9.59,
                        meas_sigma_mm=4., ray_sigma_mm=20.)
    cal = dict(yaw_deg=0.,t=[0.]*3,level_offset_deg=[0.]*6)
    return dm.Bouncer(None,source,None,None,dm.Model(),cal,a)


class TestCamera(unittest.TestCase):
    def test_parity(self):
        b = ref()
        np.testing.assert_allclose(b.model.paddle(dm.HOME)[0], cam.HOME, atol=1e-10)
        c = cam.Camera(2,16429,visibility_s=.018)
        b.src.eye = c.eye
        q0 = dm.HOME.copy()
        q0[2] -= .04
        q0[3] -= .03
        q = q0.copy()
        b.paddle_now(q,0.)
        ready = False
        worst = 0.
        impacts = 0
        checked = 0
        # Exercise ascent, near-face blindness, missing spans, abrupt turns,
        # geometry gates, repeated rejects, recovery, and timeout.
        for step in range(1, 421):
            t = step*cam.DT
            q[2] = q0[2] + .05*np.sin(17*t)
            q[3] = q0[3] - .07*np.sin(26*t)
            if step == 1:
                q[:] = q0
            center,normal = b.model.paddle(q)
            half = .19
            s = (t + half) % (2*half) - half
            z = .52 - 4.8*s*s
            offset = .1 if .58 <= t < .69 else .0
            x = .408 + offset
            if t > 1.67:
                x = 1.
            ball = np.array([x, .001, z, 0., 0., -9.6*s])
            b.q_hist.append((t,q.copy()))
            state, fired, fresh = c.step(np.tile(ball,(2,1)), np.tile(center,(2,1)),
                                         np.tile(normal,(2,1)),np.ones(2,dtype=bool))
            frame = c.packets[0,step%8].copy()
            if frame[0] >= 0.:
                b.src.pending.append(frame)
            if step%4:
                continue
            pad = b.paddle_now(q,t)
            est = b.sense(t,pad,q)
            if est is None:
                self.assertFalse(fresh[0])
                continue
            if len(b.recent)>=4 and t - b.last_meas < .1:
                rel = est[0]-center
                if np.linalg.norm(rel[:2])<.06 and .02<rel[2]<.6 and est[1][2]<-.4:
                    ready = True
            self.assertEqual(fired[0],ready)
            self.assertEqual(fresh[0],t-b.last_meas<=.30)
            self.assertEqual(b.n_meas,c.info[0,cam.N_ACCEPT])
            diff = np.max(abs(state[0]-np.concatenate(est)))
            worst = max(worst,diff)
            np.testing.assert_allclose(state[0],np.concatenate(est),rtol=1e-8,atol=1e-9)
            np.testing.assert_allclose(c.P[0],b.ekf.P,rtol=1e-8,atol=1e-9)
            checked += 1
            if b.ekf.t_impact >= t-.020:
                impacts += 1
        print("deployment parity polls",checked,"max difference",worst,"accepted, rejected, resets",
              c.info[0,cam.N_ACCEPT:],"impacts",impacts)
        self.assertGreater(checked,95)
        self.assertGreater(impacts,0)
        self.assertGreater(c.info[0,cam.N_REJECT],0)
        self.assertGreater(c.info[0,cam.N_RESET],1)
        self.assertTrue(ready)
        self.assertFalse(fresh[0])

    def test_pair_streams(self):
        n = 64
        c = cam.Camera(n,13)
        ball = np.tile([.401,0.,.54,0.,0.,0.],(n,1))
        ctr = np.tile([.404,.002,.297],(n,1))
        normal = np.tile([.0,.0,1.],(n,1))
        all_lanes = np.ones(n,dtype=bool)
        first = []
        started = np.zeros(n,dtype=bool)
        for k in range(1,41):
            t = k*cam.DT
            ball[:,2] = .54-4.8*t*t
            ball[:,5] = -9.6*t
            y,ok,fresh = c.step(ball,ctr,normal,all_lanes)
            np.testing.assert_array_equal(y[:n//2],y[n//2:])
            np.testing.assert_array_equal(ok[:n//2],ok[n//2:])
            if k==1:
                self.assertFalse(fresh.any())
            first.extend(y[ok & ~started,5])
            started |= ok
        self.assertGreater(len(first),n*.9)
        self.assertLess(min(first),-1.36)
        self.assertGreater(max(first),-.9)
        # The two lanes have different previous histories but must reproduce
        # the same exposure sequence after asynchronous resets.
        c.reset([0],[9])
        self.assertFalse(c.ready[0])
        self.assertTrue(c.ready[n//2])
        later = np.arange(n)!=0
        for _ in range(10):
            c.step(ball,ctr,normal,later)
        c.reset([n//2],[9])
        for _ in range(32):
            states,*_ = c.step(ball,ctr,normal,all_lanes)
            np.testing.assert_array_equal(states[0],states[n//2])

    def test_apex_does_not_shift_sensor_noise(self):
        c = cam.Camera(2,11,visibility_s=0.)
        ctr = np.tile(cam.HOME,(2,1))
        axis = np.tile([0.,0.,1.],(2,1))
        balls = np.tile([.40,0.,.52,0.,0.,-1.],(2,1))
        for k in range(25):
            # The synthetic speed channel crosses zero in one lane only.
            balls[0,5] = 1. if k<8 else -1.
            c.step(balls,ctr,axis,[True,True])
            np.testing.assert_array_equal(c.packets[0],c.packets[1])
        self.assertNotEqual(c.band_keys[0],c.band_keys[1])

    def test_contact_and_overlap(self):
        c = cam.Camera(1,2)
        pose = np.r_[cam.HOME,[0.,0.,1.,0.,0.,0.]]
        c.history[0,:] = pose
        paddle = dm.Paddle(pose[:3], pose[3:6], pose[6:])
        for h, vz in [(-.041,-1.), (.002,-.025), (.008,-1.6)]:
            ekf = dm.BallEKF(restitution=.82,gravity=9.59,require_overlap=True)
            x = np.r_[cam.HOME + [0.,0.,h+.020], [.001,.015,vz]]
            P = np.eye(6)*.0001
            expected, cov, on = ekf._propagate(x.copy(),P.copy(),0.,.04,paddle,False)
            rolling,_ = cam._predict(x,P,.0,.04,c.history[0],2,False,-1e9,True)
            np.testing.assert_allclose(x,expected,atol=1e-10)
            np.testing.assert_allclose(P,cov,atol=1e-10)
            self.assertEqual(rolling,on)


if __name__ == "__main__":
    unittest.main()
