"""Offline fixed-camera tests. Native FK uses the separately installed SDK URDF."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'tools'), *sys.path]):
    import dm_aruco as ar
    import dm_eye_fit as eye

K = np.array([[1350., 0., 959.], [0., 1350., 535.], [0., 0., 1.]])
DIST = np.array([.04, -.01, .0003, -.0002, .001])
Q = np.array([0., -.83, -.60, -.23, 0., 0.])
CORNERS = .015 * np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])


def sdk_child(code, data=None):
    paths = [ROOT/'tools', ROOT/'source']
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               REBOT_ARM='dm', OPENBLAS_NUM_THREADS='1')
    if not (ROOT/'external/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf').exists():
        raise unittest.SkipTest("SDK URDF not installed")
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, env=env,
                            input=json.dumps(data), text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


class ArucoTests(unittest.TestCase):
    def test_tracking_defaults_and_old_print(self):
        self.assertIsNone(ar.parse_args(['preview']).id)
        for argv in (['collect'], ['collect','--marker-id','1','--marker-mm','37.5']):
            a = ar.parse_args(argv)
            self.assertEqual((a.id, a.side_mm), (1, 37.5))
        a = ar.parse_args(['collect','--id','0','--side-mm','30'])
        self.assertEqual((a.id,a.side_mm), (0,30.))

    def test_dictionary_order_and_size(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        det = ar.detector()
        image = np.full((320, 480), 255, dtype=np.uint8)
        self.assertIsNone(ar.find(det, image)[0])
        image[90:210, 60:180] = cv2.aruco.generateImageMarker(dictionary, 1, 120)
        self.assertIsNotNone(ar.find(det, image)[0])
        self.assertIn('Seen 1', ar.find(det, image, 0)[1])
        for marker_id in (None, 1):
            detected, label = ar.find(det, image, marker_id)
            self.assertIsNotNone(detected)
            self.assertTrue(label.startswith('ID 1 '))
        marker = cv2.aruco.generateImageMarker(dictionary, 0, 120)
        image[90:210, 60:180] = np.rot90(marker)
        uv, _ = ar.find(det, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), 0)
        # Rotation changes the image position of the physical top-left corner.
        np.testing.assert_allclose(uv, [[59.5,209.5], [59.5,89.5], [179.5,89.5], [179.5,209.5]], atol=.25)
        np.testing.assert_allclose(eye.square(.030), CORNERS)
        T = eye.marker_pose(eye.square(.030), uv, np.array([[1200.,0,119.5],[0,1200.,149.5],[0,0,1.]]), np.zeros(5))
        self.assertAlmostEqual(T[2,3], .300, delta=.002)
        image[90:210, 270:390] = marker
        self.assertIsNone(ar.find(det, image, 0)[0])
        self.assertIsNone(ar.find(det, image, None)[0])

    def test_paddle_marker_at_preview_angle(self):
        # Synthetic patch at approximately the size and tilt in the user's preview.
        src = np.array([[0,0],[179,0],[179,179],[0,179]], np.float32)
        dst = np.array([[323,395],[355,410],[337,442],[305,427]], np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        det = ar.detector()
        for marker_id in (0, 1):
            code = np.rot90(cv2.aruco.generateImageMarker(dictionary, marker_id, 180))
            rgb = cv2.warpPerspective(code, H, (812,456), borderValue=240)
            rgb = cv2.GaussianBlur(rgb, (3,3), .65)
            for chosen in (None, marker_id):
                found, label = ar.find(det, rgb, chosen)
                self.assertIsNotNone(found, label)
                self.assertIn(f'ID {marker_id} ', label)
            self.assertIsNone(ar.find(det, rgb, 1-marker_id)[0])

    def test_locked_packet_history(self):
        # Match the one-way '<d6d?' monitor wire format. No socket is opened.
        sdk_child("""
import json, sys, numpy as np
from dm_probe_drag import PACKET, CHAIN
from dm_aruco import check_samples, BURST
from unittest import TestCase
q = np.array(json.load(sys.stdin))
t = TestCase()
def packet(i, locked=True, shift=0.):
    v = q.copy()
    v[3] += shift
    return PACKET.unpack(PACKET.pack(10.+i/100., *v, locked))
history = [packet(i) for i in range(-14,24)]
uv = np.array([[100.,100.],[160.,100.],[160.,160.],[100.,160.]])
batch = [dict(frame=i,host_s=10.+i/30.,uv=(uv+(-1)**i*.2).tolist()) for i in range(BURST)]
pose, row = check_samples(batch, history, [])
np.testing.assert_allclose(row['q_rad'], q)
np.testing.assert_allclose(pose, CHAIN.fk(q))
np.testing.assert_allclose(row['uv'], uv)
t.assertEqual(row['tool'], 'paddle_aruco')
for problem in (history[:-8], history[:16] + history[25:],
                history[:-1]+[packet(23,False)], history[:-1]+[packet(23,shift=.005)]):
    with t.assertRaises(ValueError):
        check_samples(batch,problem,[])
for change in (dict(uv=None), dict(uv=(uv+3.).tolist()), dict(frame=0)):
    with t.assertRaises(ValueError):
        check_samples(batch[:-1]+[dict(batch[-1],**change)],history,[])
with t.assertRaisesRegex(ValueError,'重复'):
    check_samples(batch,history,[pose])
""", Q.tolist())


class EyeFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(433)
        cls.q = Q + rng.uniform(-1.,1.,(28,6))*[.32,.16,.25,.24,.35,.49]
        result = sdk_child("""
import json, sys, numpy as np
from dm_probe_drag import CHAIN
from dm_aruco import sdk_digest
print(json.dumps([sdk_digest(), [CHAIN.fk(np.array(q)).tolist() for q in json.load(sys.stdin)]]))
""", [Q.tolist(), *cls.q.tolist()])
        digest, poses = json.loads(result)
        cls.G = np.array(poses[1:])
        R = np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        cls.Y = eye.transform(R, -R @ [.24,-.74,.445])
        cls.X = np.linalg.inv(poses[0]) @ eye.transform(
            R.T @ eye.rotation(np.array([np.pi,.1,.3])), [.4,0,.29])
        cls.IR = eye.transform(eye.rotation(np.array([.02,-.01,.03])), [-.014,.001,.002])
        cls.meta = dict(K=K.tolist(), dist=DIST.tolist(), serial='synthetic', side_mm=30,
                        marker_id=0, marker='DICT_4X4_50', T_ir1_from_color=cls.IR.tolist(),
                        intrinsics=[423,423,429,236,.05], urdf_sha256=digest)
        cls.roles = ['fit']*22 + ['check']*6
        # Generate distorted corners independently of eye.project.
        cls.uv = np.array([cv2.projectPoints(CORNERS, T[:3,:3], T[:3,3], K, DIST)[0].reshape(4,2)
                           for T in cls.Y @ cls.G @ cls.X])

    def test_noise_and_independent_holdout(self):
        obs = self.uv + np.random.default_rng(99).normal(0,.15,self.uv.shape)
        solved = eye.solve(self.G, obs, self.roles, self.meta)
        self.assertLess(solved['check_rms_px'], .5)
        np.testing.assert_allclose(solved['T_color_from_base'], self.Y, atol=.003)
        np.testing.assert_allclose(solved['T_end_from_tag'], self.X, atol=.003)
        obs[-6:] += [8.,-5.]
        shifted = eye.solve(self.G, obs, self.roles, self.meta)
        self.assertGreater(shifted['check_rms_px'], 8.)
        for name in ('T_color_from_base','T_end_from_tag','fit_rms_px'):
            np.testing.assert_allclose(shifted[name], solved[name], atol=1.e-10, rtol=0.)

    def test_repeated_and_degenerate(self):
        duplicate = self.G.copy()
        duplicate[-1] = self.G[0]
        with self.assertRaisesRegex(ValueError, '重复'):
            eye.solve(duplicate, self.uv, self.roles, self.meta)
        single_axis = self.G.copy()
        for i,g in enumerate(single_axis):
            g[:3,:3] = eye.rotation(np.array([0.,0.,.04*i]))
        with self.assertRaisesRegex(ValueError, '姿态分布'):
            eye.solve(single_axis, self.uv, self.roles, self.meta)
        with self.assertRaises(ValueError):
            eye.solve(self.G[:-2], self.uv[:-2], self.roles[:-2], self.meta)

    def test_offline_shell_and_urdf_check(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for i,(q,uv,role) in enumerate(zip(self.q,self.uv,self.roles)):
                ar.write_json(folder/f'pose{i+1:03d}.json', dict(q_rad=q.tolist(),uv=uv.tolist(),role=role))
            cmd = ['bash', str(ROOT/'tools/dm_aruco.sh'), 'solve', str(folder)]
            ar.write_json(folder/'camera.json', dict(self.meta, urdf_sha256='different'))
            bad = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('URDF', bad.stderr)
            self.assertFalse((folder/'candidate.json').exists())
            ar.write_json(folder/'camera.json', self.meta)
            result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            data = json.loads((folder/'candidate.json').read_text())
            self.assertLess(data['check_rms_px'], 1.e-5)
            np.testing.assert_allclose(data['T_ir1_from_base'], self.IR @ self.Y, atol=1.e-7)
            np.testing.assert_allclose(data['ir1_in_base_m'], np.linalg.inv(self.IR @ self.Y)[:3,3], atol=1.e-7)
            self.assertEqual([row['role'] for row in data['poses']], self.roles)

    def test_left_right_holdout_projection(self):
        # A front-facing 30 mm square, depth .5 m, baseline 50 mm.
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            A = eye.transform(np.diag([1., -1., -1.]), [0., 0., .5])
            marker = cv2.aruco.generateImageMarker(
                cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 1, 60)
            for key, u in [('ir1', 300), ('ir2', 200)]:
                im = np.full((480,848), 255, np.uint8)
                im[210:270, u-30:u+30] = marker
                self.assertTrue(cv2.imwrite(str(folder/f'pose001_{key}.png'), im))
            result = dict(T_ir1_from_base=np.eye(4).tolist(), T_end_from_tag=np.eye(4).tolist(),
                          intrinsics=[1000., 1000., 299.5,239.5,.05], marker_id=1, side_mm=30, poses=[{}])
            ar.check_ir(folder, [folder/'pose001.json'], [{'role':'check'}], A[None], result)
            for key in ['ir1', 'ir2']:
                self.assertLess(result['poses'][0][key+'_rms_px'], .3)


if __name__ == '__main__':
    unittest.main()
