"""Virtual arm, real Bouncer and EKF, synthetic observations. No USB, UDP or motor commands."""
import io
import json
import os
import sys
import tempfile
import termios
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
import deploy_bounce as bounce
from bounce_session import BounceSession, quit_key

D = np.radians([0, 0, 0, -4.033, 0, 1.0543])
GOAL = bounce.HOME - D
# Measured steady hold at 23:44:16 with J4 Kp=30 and Kd=2.
SAG = np.radians([.382, .85, -3.673, -4.133, .011, .191])


class VirtualArm:
    def __init__(self):
        self.elapsed = 0.
        self._target = GOAL.copy()
        self.commands = []
        self.marks = []
        self.mark = self.marks.append
        self.sag = SAG.copy()
        self.dq = np.zeros(6)
        self.phase = lambda: "wait"

    def now(self):
        return self.elapsed

    def state(self):
        return self.now(), self._target + self.sag, self.dq

    def command(self, q):
        self._target = q.copy()
        self.commands.append((self.phase(), q.copy()))

    def tick(self):
        self.elapsed += .02
        if self.elapsed > 45:
            raise AssertionError("test session did not stop")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.log = self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.arm = VirtualArm()
        self.args = SimpleNamespace(ekf_restitution=.82, ekf_gravity=9.59, meas_sigma_mm=4, ray_sigma_mm=20,
                                    policy_arm=bounce.spec.ARM, wait_s=.14, max_s=None)
        self.tracker = Mock()
        self.tracker.messages.side_effect = self.messages
        self.policy = Mock(return_value=np.zeros(6))
        self.b = bounce.Bouncer(self.arm, self.tracker, self.arm.now, self.policy, bounce.Model(),
                                dict(yaw_deg=0, t=[0, 0, 0], level_offset_deg=np.degrees(D)), self.args)
        self.arm.phase = lambda: self.b.phase
        self.mode = "drop"
        self.start_times = {}
        self.stop = lambda: False
        self.b.session = BounceSession(lambda: self.stop(), self.arm.now)

    def messages(self, now):
        if self.b.phase != "wait" or self.b.ready_since == -np.inf or self.mode == "empty":
            return []
        dt = now - self.start_times.setdefault(self.b.session.number, now)
        if dt > .061:
            return []
        if self.mode == "old":
            stamp = self.b.ready_since - .08 + dt
        else:
            stamp = now
        return [dict(t=stamp, ball_base=[.405, 0, .56 - 1.4 * dt])]

    def play(self, shadow=False):
        bounce.run_continuous(self.b, self.args, shadow, [])

    def test_horizontal_speed_uses_both_axes_and_only_on_drop(self):
        rel = np.array([.0324, .0495, .1441])
        cross = np.array([-1.419, .961, -1.469])
        self.assertTrue(bounce.falling_start(rel, cross))
        self.assertFalse(bounce.falling_start(rel, cross, .60))
        self.assertFalse(bounce.falling_start(rel, [-.44, .44, -1.], .60))
        self.assertTrue(bounce.falling_start(rel, [0., -.60, -1.], .60))
        self.assertFalse(bounce.falling_start(rel, [0., 0., -.4], .60))

    def test_crossing_does_not_consume_single_ball(self):
        self.args.single_ball = True
        self.args.drop_vxy_max = .60
        decisions = []

        def sense(now, pad, q):
            self.b.last_meas = now
            self.b.recent = [now]*4
            decisions.append(self.b.phase)
            if len(decisions) < 5:
                return pad.center + [.0324,.0495,.1441], np.array([-1.419,.961,-1.469])
            if self.b.phase == 'wait':
                return pad.center + [0.,0.,.20], np.array([.2,.2,-1.])
            return pad.center + [0.,0.,.17], np.array([.8,0.,-1.])

        self.b.sense = sense
        self.stop = lambda: self.policy.called or len(decisions) > 10
        self.play()
        self.assertEqual(decisions, ['wait']*5+['run'])
        self.policy.assert_called_once()
        self.assertEqual(self.b.session.number, 1)

    def test_single_ball_holds_after_recovery_until_q(self):
        self.args.single_ball = True
        self.stop = lambda: (self.arm.marks.count("wait") == 2 and
                             sum(p == "wait" for p, _ in self.arm.commands[-4:]) == 4)
        self.play()
        self.assertEqual(self.b.session.number, 1)
        self.assertEqual(self.arm.marks, ["settle", "wait", "run", "home", "settle", "wait"])
        self.assertEqual(self.log.getvalue().count("[READY] 第"), 1)
        self.assertTrue(self.b.session.stopping)
        for _, q in self.arm.commands[-4:]:
            np.testing.assert_allclose(q, GOAL)

    def test_policy_record_matches_actual_observation(self):
        self.stop = lambda: self.b.session.number == 1 and self.b.phase == "home"
        with tempfile.TemporaryDirectory() as temp:
            with bounce.Recorder(temp, "policy") as log:
                self.b.policy_log = log
                self.play()
            rows = [json.loads(s) for s in log.path.with_suffix(".jsonl").read_text().splitlines()]
            self.assertTrue(rows)
            self.assertEqual(len(rows), self.policy.call_count)
            self.assertEqual(log.drops, 0)
            for row, call in zip(rows, self.policy.call_args_list):
                self.assertEqual(len(row["obs"]), 24)
                self.assertEqual(row["episode"], 1)
                np.testing.assert_array_equal(row["obs"], call.args[0])
                np.testing.assert_array_equal(row["raw"], self.policy.return_value)
                self.assertAlmostEqual(np.linalg.norm(row["paddle_normal"]), 1.)

    def test_more_than_ten_balls_loss_and_no_ball_timeout(self):
        self.args.drop_vxy_max = .60
        def until_empty():
            if self.b.session.number == 12 and self.b.phase == "home":
                self.mode = "empty"
            return self.b.session.number == 13 and self.b.phase == "wait" and self.arm.now()-self.b.ready_since>.50
        self.stop = until_empty
        self.play(shadow=True)
        self.assertEqual(self.b.session.number, 13)
        self.assertGreaterEqual(self.log.getvalue().count("仍在等第 13 球"), 3)
        self.assertEqual(self.log.getvalue().count("[RUN]"), 12)
        self.assertIn("视觉跟踪中断", self.log.getvalue())
        self.assertIn("影子模式仅计算动作", self.log.getvalue())
        self.assertNotIn("开始主动颠球", self.log.getvalue())
        self.assertIn("估计反弹", self.log.getvalue())
        self.assertEqual(self.log.getvalue().count("[RECOVER]"), 12)
        self.assertGreater(self.policy.call_count, 0)
        np.testing.assert_allclose([q for _, q in self.arm.commands], np.tile(GOAL, (len(self.arm.commands), 1)))

    def test_unlimited_ball_reaches_32_seconds_then_q(self):
        self.args.drop_vxy_max = .60
        sense = self.b.sense

        def tracked(now, pad, q):
            if self.b.phase != "run":
                return sense(now, pad, q)
            self.b.last_meas = now
            return pad.center + [0, 0, .12], np.zeros(3)

        self.b.sense = tracked
        self.stop = lambda: self.policy.call_count >= 1600  # 50 Hz
        self.play()
        self.assertEqual(self.policy.call_count, 1600)
        self.assertEqual(self.b.session.number, 1)
        self.assertIn("32.00 s", self.log.getvalue())
        self.assertIn("[RECOVER] 已按 q 结束", self.log.getvalue())
        self.assertNotIn("[RECOVER] 达到单球时限", self.log.getvalue())
        np.testing.assert_allclose(self.arm._target, GOAL)

    def test_time_limit_is_per_ball(self):
        self.args.max_s = .08
        self.stop = lambda: self.b.session.number == 3 and self.b.phase == "wait"
        self.play()
        self.assertEqual(self.log.getvalue().count("[RECOVER] 达到单球时限"), 2)
        self.assertEqual(self.arm.marks, ["settle", "wait", "run", "home"] * 2 + ["settle", "wait"])
        self.assertTrue(any(not np.allclose(q, GOAL) for p, q in self.arm.commands if p == "run"))
        np.testing.assert_allclose(self.arm.commands[-1][1], GOAL)

    def test_below_and_out_of_reach_each_return_to_ready(self):
        sense = self.b.sense

        def miss(now, pad, q):
            if self.b.phase == "run":
                offset = [0, 0, -.09] if self.b.session.number == 1 else [.35, 0, .12]
                return pad.center + offset, np.zeros(3)
            return sense(now, pad, q)

        self.b.sense = miss
        self.stop = lambda: self.b.session.number == 3 and self.b.phase == "wait"
        self.play()
        self.assertIn("[RECOVER] 球已低于拍面", self.log.getvalue())
        self.assertIn("[RECOVER] 球已超出可达范围", self.log.getvalue())
        self.assertEqual(self.log.getvalue().count("[READY]"), 3)
        self.assertEqual(sum(phase == "home" for phase, _ in self.arm.commands), 100)
        self.policy.assert_not_called()

    def test_q_during_initial_settle(self):
        self.stop = lambda: True
        self.play()
        self.assertEqual(self.b.session.number, 0)
        self.policy.assert_not_called()

    def test_old_camera_packets_after_ready_cannot_trigger(self):
        self.mode = "old"
        self.b.recent = [.3] * 4
        self.b.last_meas = .3
        self.stop = lambda: self.arm.now() > 1.
        self.play()
        self.assertEqual(self.b.n_meas, 0)
        self.assertEqual(self.b.recent, [])
        self.policy.assert_not_called()

    def test_persistent_old_ball_in_start_zone_waits_without_restarting(self):
        self.tracker.messages.side_effect = lambda t: [dict(t=t, ball_base=[.405, 0., .32])]
        self.stop = lambda: self.arm.now() > 3.5
        self.play()
        self.assertIn("启动区仍有目标", self.log.getvalue())
        self.assertEqual(self.b.session.number, 0)
        self.policy.assert_not_called()

    def test_unrelated_target_and_stale_packets_cannot_block_ready(self):
        self.tracker.messages.side_effect = lambda t: [
            dict(t=t, ball_base=[.405, .16, .32]), dict(t=t-.25, ball_base=[.405, 0., .32])]
        self.stop = lambda: self.arm.now() > .9
        self.play()
        self.assertEqual(self.b.session.number, 1)
        self.policy.assert_not_called()

    def test_duplicate_exposures_do_not_provide_four_measurements(self):
        def repeated(t):
            if self.b.phase != "wait":
                return []
            return [dict(t=self.b.ready_since, ball_base=[.405, 0., .45])] * 6
        self.tracker.messages.side_effect = repeated
        self.stop = lambda: self.arm.now() > .9
        self.play()
        self.assertEqual(self.b.n_meas, 1)
        self.policy.assert_not_called()

    def test_q_active_finishes_original_recovery(self):
        self.stop = lambda: self.policy.call_count >= 2
        self.play()
        self.assertEqual(self.policy.call_count, 2)
        self.assertIn("已按 q 结束", self.log.getvalue())
        self.assertEqual(self.b.session.number, 1)
        self.assertEqual(self.log.getvalue().count("[READY]"), 1)
        self.assertEqual(len([q for phase, q in self.arm.commands if phase == "home"]), 50)
        np.testing.assert_allclose(self.arm.commands[-1][1], GOAL)

    def test_q_during_return_is_latched(self):
        self.stop = lambda: self.b.phase == "home" and sum(p == "home" for p, _ in self.arm.commands) == 13
        self.play()
        self.assertEqual(self.b.session.number, 1)
        self.assertIn("[STOP]", self.log.getvalue())
        np.testing.assert_allclose(self.arm._target, GOAL)

    def test_settle_timeout_after_miss_does_not_rearm(self):
        def stuck():
            if self.b.phase == "home":
                self.arm.sag[0] = .23
            return False
        self.stop = stuck
        with self.assertRaisesRegex(RuntimeError, "工作位未收敛.*速度"):
            self.play()
        self.assertEqual(self.b.session.number, 1)
        self.assertEqual(self.log.getvalue().count("[READY]"), 1)

    def test_unsettled_velocity(self):
        self.arm.dq[1] = .3
        with self.assertRaisesRegex(RuntimeError, "工作位未收敛"):
            self.play()
        self.policy.assert_not_called()

    def test_feedback_fault_beats_stop_request(self):
        def fail(_):
            raise RuntimeError("lost device")
        self.arm.command = fail
        self.stop = lambda: True
        with self.assertRaisesRegex(RuntimeError, "lost device"):
            self.play()
        self.policy.assert_not_called()


class KeyTests(unittest.TestCase):
    def test_q_without_enter_and_restore_on_exception(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as terminal, patch.object(sys, "stdin", terminal):
            initial = termios.tcgetattr(slave)
            with self.assertRaisesRegex(RuntimeError, "done"), quit_key() as key:
                self.assertFalse(key())
                os.write(master, b"xyzQ")
                self.assertTrue(key())
                raise RuntimeError("done")
            self.assertEqual(termios.tcgetattr(slave), initial)

    def test_ready_prompt_requires_enter_but_q_stops_on_keypress(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as terminal, patch.object(sys, "stdin", terminal), quit_key() as key, \
                redirect_stdout(io.StringIO()) as output:
            for data, ready, stopped in [(b"no\n", False, False), (b"yes\n", True, False),
                                         (b"yeq", False, True)]:
                session = BounceSession(key)
                os.write(master, data)
                checks = Mock()
                self.assertEqual(session.confirm("准备好了吗？", checks), ready)
                self.assertIn("准备好了吗？ [请输入 yes 确认]", output.getvalue())
                self.assertEqual(session.stopping, stopped)
                self.assertGreaterEqual(checks.call_count, len(data))


if __name__ == "__main__":
    unittest.main()
