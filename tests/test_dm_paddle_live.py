"""Exercise production paddle state paths without cameras, sockets or motor SDK."""
from collections import deque
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'real'))
import deploy_bounce as db
from dm_telemetry import LiveTrace
from dm_paddle import LinkObserver, PaddleUnavailable
from dm_recorder import Recorder


@unittest.skipUnless(db.spec.ARM == 'dm', 'DM only')
class LivePaddle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.link = LinkObserver(*db.dm_experiment_gains(j56_p40_d3=True))
        self.trace = SimpleNamespace(paddle_rows=deque(maxlen=64), meta=dict(started=10., monotonic=2.))
        self.d = np.radians([0., 0., 0., -4.033, 0., 1.0543])

    def row(self, i):
        r = np.zeros(75)
        r[0] = 2.+i*.005
        r[1:7] = db.HOME-self.d
        r[7:13] = db.HOME-self.d
        r[55:61] = 1
        r[68] = i+1
        return r

    def test_committed_only_and_no_carryover(self):
        r, future = self.row(0), self.row(1)
        future[43] = np.nan
        self.trace.paddle_rows.extend([tuple(r), tuple(future)])
        pose = self.link.sample(self.trace, r[0], self.d)
        self.assertEqual(pose[0], 10.)
        np.testing.assert_allclose(self.link.sent, db.HOME)
        self.assertEqual(self.link.seq, 1)
        self.assertEqual(self.link.sample(self.trace,r[0],self.d)[0], pose[0])
        with self.assertRaises(PaddleUnavailable):
            self.link.sample(self.trace, future[0], self.d)
        self.trace.paddle_rows.append(tuple(self.row(10)))
        self.link.begin()
        self.link.sample(self.trace, self.row(10)[0], self.d)
        self.assertEqual(self.link.seq, 11)
        self.assertIsNone(self.link.previous)

    def test_gap_and_incompatible_feedback(self):
        for col, value in [(68,4), (55,0), (31,.04), (38,.5), (5,np.inf)]:
            self.link.begin()
            r = self.row(1)
            r[col] = value
            self.trace.paddle_rows = [tuple(self.row(0)), tuple(r)]
            self.link.sample(self.trace, 2., self.d)
            with self.assertRaises(PaddleUnavailable):
                self.link.sample(self.trace, r[0], self.d)

    def test_ring_matches_disk(self):
        for state in ('encoder','compare','observer'):
            path = self.path/(state+'.bin')
            trace = LiveTrace(path, dict(paddle_state=state))
            try:
                for i in range(67):
                    trace.push('run', self.row(i)[:67], np.zeros(6))
            finally:
                trace.close()
            if state == 'encoder':
                self.assertIsNone(trace.paddle_rows)
            else:
                disk = np.fromfile(path,'<f8').reshape(-1,75)
                np.testing.assert_array_equal(disk[-64:], list(trace.paddle_rows))

    def bouncer(self, state):
        arg = SimpleNamespace(ekf_gravity=9.59, ekf_restitution=.82, policy_arm='dm',
                              meas_sigma_mm=4., ray_sigma_mm=20., paddle_state=state)
        arm = SimpleNamespace(trace=self.trace, state=lambda:(2., db.HOME-self.d, np.zeros(6)))
        b = db.Bouncer(arm, SimpleNamespace(messages=lambda now:[]), lambda:10., None,
                       db.Model(), dict(yaw_deg=0.,t=[0.]*3,level_offset_deg=np.degrees(self.d)),arg)
        if state != 'encoder':
            self.link.begin()
            b.link_observer = self.link
        return b

    def test_bounce_branch_uses_observer_only_when_selected(self):
        self.trace.paddle_rows.append(tuple(self.row(0)))
        results = {}
        for mode in ('encoder','observer','compare'):
            b = self.bouncer(mode)
            with Recorder(self.path, mode) as log:
                b.paddle_log = log
                q, _ = b.state_q()
                pad = b.paddle_now(q,10.)
                np.testing.assert_allclose(pad.center, b.model.paddle(db.HOME)[0])
                # D estimates a lower face at rest. The same descending ball
                # reaches the A plane during this poll but has not reached D.
                for ekf in (b.ekf, b.compare_ekf):
                    if ekf is not None:
                        ekf.reset(10., pad.center + .023*pad.normal, np.eye(3)*.000016)
                        ekf.x[3:] = -pad.normal
                results[mode] = b.sense(10.006, pad, q)
            self.assertIsNone(log.error)
        self.assertGreater(results['encoder'][1][2], .3)
        self.assertLess(results['observer'][1][2], -.3)
        np.testing.assert_array_equal(results['compare'], results['encoder'])
        record = json.loads((self.path/'compare.jsonl').read_text().splitlines()[-1])
        np.testing.assert_array_equal(record['observer'], results['observer'])
        np.testing.assert_array_equal(record['encoder'], results['encoder'])

    def test_same_packets_independent_innovations(self):
        b = self.bouncer('compare')
        b.paddle_log = Mock()
        self.trace.paddle_rows.append(tuple(self.row(0)))
        q,_ = b.state_q()
        pad = b.paddle_now(q,10.)
        b.src.messages = Mock(return_value=[dict(t=10.,ball_base=pad.center+pad.normal*.10)])
        b.compare_ekf.update = Mock(return_value=False)
        b.sense(10.001,pad,q)
        b.src.messages.assert_called_once()
        b.compare_ekf.update.assert_called_once()
        self.assertEqual(b.n_meas,1)
        self.assertEqual(b.last_meas,10.)
        self.assertIsNone(b.compare_ekf.x)

    def test_long_compare_gap_yields_without_changing_the_two_filters(self):
        self.trace.paddle_rows.append(tuple(self.row(0)))
        for mode in ('encoder', 'observer', 'compare'):
            b = self.bouncer(mode)
            b.paddle_log = Mock()
            q, _ = b.state_q()
            pad = b.paddle_now(q, 10.)
            b.src.messages = Mock(return_value=[dict(t=10., ball_base=pad.center + .3*pad.normal)])
            b.sense(10.001, pad, q)
            b.src.messages.return_value = []
            ordinary = Mock()
            ordinary.perf_counter.return_value = 0.
            with patch.object(db, 'time', ordinary):
                reference = b.sense(10.370, pad, q)
            ordinary.sleep.assert_not_called()
            if mode == 'compare':
                other = b.paddle_log.emit.call_args.kwargs['observer']
            # Allow an artificial 50 us per paddle lookup. Both query() and
            # the later measurement update traverse the gap in small steps.
            clock = Mock()
            clock.perf_counter.side_effect = (n * 5e-5 for n in range(5000))
            with patch.object(db, 'time', clock):
                np.testing.assert_array_equal(b.sense(10.370, pad, q), reference)
                if mode == 'compare':
                    np.testing.assert_array_equal(b.paddle_log.emit.call_args.kwargs['observer'], other)
                    self.assertGreater(clock.sleep.call_count, 1)
                else:
                    clock.sleep.assert_not_called()
                self.assertEqual(b.ekf.last_meas_t, 10.)
                yields = clock.sleep.call_count
                b.src.messages.return_value = [dict(t=10.371, ball_base=reference[0])]
                b.sense(10.372, pad, q)
                if mode == 'compare':
                    self.assertGreater(clock.sleep.call_count, yields + 1)
                    self.assertTrue(all(c.args == (0,) for c in clock.sleep.call_args_list))
                    self.assertEqual(b.compare_ekf.t, 10.371)
                else:
                    clock.sleep.assert_not_called()
                self.assertEqual(b.ekf.t, 10.371)

    def test_wrapper_uses_dummy_executable(self):
        # Copy the wrapper into a new root with no executable control code.
        script = self.path/'tools/dm_ball.sh'
        script.parent.mkdir()
        shutil.copyfile(ROOT/'tools/dm_ball.sh', script)
        py = self.path/'.venv/bin/python'
        py.parent.mkdir(parents=True)
        py.write_text('#!/bin/sh\necho "$@"\n')
        py.chmod(0o700)
        shadow = ['bash', str(script), 'shadow']
        cmd = subprocess.check_output([*shadow,'arm'],text=True).splitlines()[-1].split()
        self.assertEqual(cmd[cmd.index('--mode')+1], 'shadow')
        self.assertEqual(cmd[cmd.index('--paddle-state')+1], 'compare')
        self.assertTrue({'--continuous','--no-wrist','--j56-p40-d3','--servo-log'} <= set(cmd))
        self.assertFalse({'--empty-paddle','--single-ball','--yes','run'} & set(cmd))
        ix = cmd.index('--policy') + 1
        self.assertEqual(cmd[ix], 'deploy/policies/bounce_dm_v1_it9995.npz')
        scratch = 'deploy/policies/scratch120_20261220/scratch.npz'
        candidate = self.path/scratch
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(b'wrong checkpoint')
        selected = [*shadow,'arm','scratch120']
        self.assertNotEqual(subprocess.run(selected,capture_output=True).returncode,0)
        shutil.copyfile(ROOT/scratch, candidate)
        scratch_cmd = subprocess.check_output(selected,text=True).splitlines()[-1].split()
        self.assertEqual(scratch_cmd, cmd[:ix]+[scratch]+cmd[ix+1:]+['--drop-vxy-max','0.60'])
        trial = ['bash', str(script), 'trial', 'arm', 'scratch120']
        active = subprocess.check_output(trial,text=True).splitlines()[-1].split()
        self.assertEqual(active[active.index('--mode')+1], 'run')
        self.assertEqual(active[active.index('--policy')+1], scratch)
        self.assertEqual(active[active.index('--drop-vxy-max')+1], '0.60')
        self.assertTrue({'--continuous','--single-ball','--servo-log','--j56-p40-d3','--no-wrist'} <= set(active))
        self.assertFalse({'--paddle-state','--yes','--empty-paddle','shadow'} & set(active))
        self.assertEqual(subprocess.run(trial+['observer'],capture_output=True).returncode,2)
        continuous = ['bash', str(script), 'continuous']
        multi = subprocess.check_output([*continuous,'arm','scratch120'],text=True).splitlines()[-1].split()
        self.assertEqual(multi, [arg for arg in active if arg != '--single-ball'])
        self.assertFalse({'--max-s','--episodes','--single-ball'} & set(multi))
        self.assertEqual(subprocess.run([*continuous,'arm'],capture_output=True).returncode,2)
        self.assertIn('white_continuous_',subprocess.check_output([*continuous,'camera'],text=True))
        self.assertIn('--stage continuous',subprocess.check_output([*continuous,'report'],text=True))
        self.assertIn('--passive-s 300',subprocess.check_output([*continuous,'usb'],text=True))
        self.assertEqual(subprocess.run(['bash',str(script),'A','arm','scratch120'],
                                         capture_output=True).returncode,2)
        self.assertEqual(subprocess.run([*shadow,'arm','observer'],capture_output=True).returncode,2)
        camera = subprocess.check_output([*shadow,'camera'],text=True)
        self.assertIn('white_shadow_',camera)
        self.assertIn('--calibration joint',camera)
        self.assertIn('--passive-s 180',subprocess.check_output([*shadow,'usb'],text=True))
        self.assertIn('--stage shadow',subprocess.check_output([*shadow,'report'],text=True))
        for state in ('encoder','compare','observer'):
            args = ['bash', str(script), 'trial', 'arm']
            if state != 'encoder':
                args.append(state)
            cmd = subprocess.check_output(args, text=True).split()
            self.assertEqual(cmd[cmd.index('--mode')+1], 'run')
            self.assertNotIn('--drop-vxy-max',cmd)
            self.assertEqual(cmd[cmd.index('--policy')+1], 'deploy/policies/bounce_dm_v1_it9995.npz')
            self.assertIn('--single-ball', cmd)
            self.assertIn('--j56-p40-d3', cmd)
            if state == 'encoder':
                self.assertNotIn('--paddle-state', cmd)
            else:
                self.assertEqual(cmd[cmd.index('--paddle-state')+1],state)


if __name__ == '__main__':
    unittest.main()
