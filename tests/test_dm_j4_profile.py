"""Offline DM gain and full-session telemetry tests. No connection to hardware."""
import io
import json
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
import drivers
import dm_monitored as dm
from dm_feedback import DMFeedback, FeedbackFault, MissingDMState


@unittest.skipUnless(drivers.spec.ARM == "dm", "DM driver")
class MonitoredTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "test_live.bin"
        self.bus = Mock()
        self.motors = {name: Mock() for name in drivers.spec.JOINT_NAMES}
        joints = [SimpleNamespace(name=n, motor_id=i) for i, n in enumerate(self.motors, 1)]
        self.sdk = Mock(has_gripper=False, _all_joints=joints, control_loop_active=False,
                        _ctrl_map={"damiao": self.bus}, _motor_map=self.motors)
        self.sdk.start_control_loop.side_effect = lambda *a, **kw: setattr(self.sdk, "control_loop_active", True)
        self.sdk.stop_control_loop.side_effect = lambda: setattr(self.sdk, "control_loop_active", False)
        stack.enter_context(patch.object(drivers, "_load_sdk_rebotarm_class", return_value=lambda _: self.sdk))
        stack.enter_context(patch.object(drivers, "close_readonly"))
        stack.enter_context(patch.object(dm, "require_age_abi", return_value="test-only"))
        self.feedback = object.__new__(DMFeedback)
        self.feedback._joints = joints
        self.feedback._motors = tuple(self.motors.values())
        def counts():
            frames = [m.send_mit.call_count for m in self.motors.values()]
            return (sum(frames)*16, 0, 0, *frames)
        self.feedback.serial_snapshot = counts
        self.feedback.refresh = Mock(side_effect=lambda bus, limit, enabled: self.sample(enabled))
        self.feedback.request = Mock()
        self.feedback.snapshot = Mock(side_effect=self.sample)
        stack.enter_context(patch.object(dm, "DMFeedback", return_value=self.feedback))
        self.ages = np.full(6, .001)
        self.q = np.array([.01, .02, .03, .04, .05, .06])
        kp, kd = drivers.spec.MIT_KP.copy(), drivers.spec.MIT_KD.copy()
        kp[3], kd[3] = 30., 2.
        self.arm = dm.MonitoredDM(kp=kp, kd=kd)
        self.arm.open_trace(self.path)
        stack.callback(self.close_trace)
        self.arm.ramp_to = Mock(side_effect=lambda *a, **kw: self.loop())

    def sample(self, enabled=True, *, since=None):
        states = [SimpleNamespace(status_code=int(enabled), pos=p, torq=i, vel=i/10, t_mos=23, t_rotor=25)
                  for i, p in enumerate(self.q * drivers.spec.JOINT_SIGN, 1)]
        return states, self.ages.copy()

    def start(self, approved=True):
        np.testing.assert_allclose(self.arm.prepare(), self.q)
        self.bus.enable_all.assert_not_called()
        if approved:
            self.arm.note_entry_confirmation()
        self.arm.mark("before_enable")
        self.arm.start(zero_tol=.15)
        self.bus.enable_all.assert_called_once()

    def loop(self):
        self.arm._t = time.perf_counter()
        self.arm._loop(self.sdk, .005)

    def close_trace(self):
        if not self.arm.trace.done.is_set():
            self.arm.close_trace(self.path.with_suffix(".npz"))

    def trace(self):
        self.close_trace()
        return np.fromfile(self.path, dtype="<f8").reshape(-1, len(dm.COLUMNS))

    def test_command_and_shutdown_stages(self):
        with redirect_stdout(io.StringIO()) as output:
            self.start()
        self.assertIn("[driver] 已连接", output.getvalue())
        self.assertIn("初始关节角 q0", output.getvalue())
        phases = ["entry", "setup", "confirm", "wait", "run", "home"]
        for phase in phases:
            self.arm.mark(phase)
            self.loop()
            self.arm.command(self.q)
        self.arm.finish(self.q)
        self.assertTrue(self.arm.disabled_confirmed)
        self.feedback.request.assert_not_called()
        self.assertEqual(self.bus.poll_feedback_once.call_count, 8)
        modes = [call.kwargs["enabled"] for call in self.feedback.refresh.call_args_list]
        self.assertEqual(modes[:2], [False, False])
        self.assertIn(True, modes[2:-1])
        self.assertFalse(modes[-1])
        self.assertEqual(self.arm.ramp_to.call_count, 2)
        self.assertEqual(self.arm.stop_log["safe_home"], "ramp_finished")
        self.sdk.disable_all.assert_called_once()
        rows = self.trace()
        names = [dm.PHASES[int(i)] for i in rows[:, 67]]
        self.assertEqual(names[:3], ["initial", "before_enable", "before_enable"])
        self.assertIn("after_enable", names)
        self.assertEqual(names[-9:], phases + ["exit_home", "fold", "disable"])
        self.assertTrue((rows[-1, 55:61] == 0).all())
        for i, m in enumerate(self.motors.values()):
            self.assertEqual(m.send_mit.call_count, 8)
            for call in m.send_mit.call_args_list:
                self.assertEqual(call.args[2:4], (self.arm.kp[i], self.arm.kd[i]))
        with np.load(self.path.with_suffix(".npz")) as z:
            self.assertEqual(z["loop"].shape, (8, 25))
            self.assertEqual(z["events"][-1, 67], dm.PHASES.index("disable"))
            np.testing.assert_allclose(z["loop"][0, 7:13], self.q)
            np.testing.assert_allclose(z["velocity"][0], drivers.spec.JOINT_SIGN * np.arange(1, 7)/10)
            self.assertEqual(z["phase"][-1], dm.PHASES.index("fold"))

    def test_operator_q_during_partial_entry_does_not_extend_to_home(self):
        from bounce_session import BounceSession, StartupStop
        self.start()
        self.arm.session = BounceSession(lambda: True)
        with self.assertRaises(StartupStop):
            self.arm.command(self.q)
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_called_once()
        np.testing.assert_allclose(self.arm.ramp_to.call_args.args[0], drivers.spec.REST_JOINT_POS)
        self.assertTrue(self.arm.disabled_confirmed)
        self.assertIsNone(self.arm.fault)

    def test_stale_j4_at_ready_is_latched_with_snapshot(self):
        self.start()
        self.loop()

        def stale(*args):
            self.ages[3] = .030
            self.loop()
            return ([], [], [])

        output = io.StringIO()
        with patch.object(dm.select, "select", side_effect=stale), redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, "joint4"):
                self.arm.confirm("准备好了吗？")
        self.assertIn("[请输入 yes 确认]", output.getvalue())
        self.ages[3] = .001
        self.loop()
        with redirect_stdout(output):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        for m in self.motors.values():
            m.send_mit.assert_called_once()
        rows = self.trace()
        self.assertEqual(dm.PHASES[int(rows[-2, 67])], "fault")
        self.assertEqual(rows[-2, 72], .03)
        meta = json.loads(self.path.with_suffix(".json").read_text())
        self.assertEqual(meta["feedback_fault"], "confirm / stale DM feedback: joint4 30.0 ms")
        self.assertIn("[FAULT] 关节反馈超时", output.getvalue())
        self.assertIn(meta["feedback_fault"], output.getvalue())
        self.assertTrue(meta["disabled_confirmed"])
        self.assertEqual(meta["dropped"], 0)
        stop = meta["stop"]
        times = [stop[k] for k in ("fault_mono", "foreground_fault_mono", "finish_mono",
                                  "loop_stop_call_mono", "loop_stop_end_mono", "disable_call_mono")]
        self.assertEqual(times, sorted(times))

    def test_fault_console_failure_does_not_block_disable_or_erase_confirmation(self):
        self.start()
        self.arm.fail("stale DM feedback")
        with patch("builtins.print", side_effect=BrokenPipeError("closed terminal")), \
                self.assertRaises(BrokenPipeError):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()
        self.assertTrue(self.arm.disabled_confirmed)
        self.sdk.disconnect.assert_called_once()

    def test_failed_enable_stops_before_streaming(self):
        self.feedback.refresh.side_effect = [self.sample(False), self.sample(False),
                                             FeedbackFault("missing J4", None), self.sample(False)]
        with self.assertRaisesRegex(RuntimeError, "missing J4"):
            self.arm.start(zero_tol=.15)
        self.sdk.start_control_loop.assert_not_called()
        self.sdk.disable_all.assert_called_once()
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()

    def test_late_control_loop_and_unconfirmed_disable(self):
        self.start()
        self.arm._t -= .1
        with self.assertRaisesRegex(RuntimeError, "overdue"):
            self.arm.state()
        self.feedback.refresh.side_effect = FeedbackFault("offline", None)
        self.feedback.serial_snapshot = Mock(side_effect=[
            [0]*9, [96, 0, 0]+[1]*6, [96, 0, 0]+[1]*6, [96, 0, 0]+[1]*6])
        with self.assertRaisesRegex(RuntimeError, "失能状态未确认"):
            self.arm.finish(self.q)
        self.assertFalse(self.arm.disabled_confirmed)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disconnect.assert_called_once()
        self.close_trace()
        meta = json.loads(self.path.with_suffix(".json").read_text())
        stop = meta["stop"]
        self.assertIn("overdue", meta["feedback_fault"])
        self.assertEqual(stop["confirm_error"], "offline")
        self.assertEqual(stop["safe_home"], "skipped_fault")
        self.assertEqual(stop["cache_status"], [1]*6)
        self.assertEqual(stop["disable_rx"]["rx_bytes"], 96)
        self.assertEqual(stop["confirm_rx"]["parsed_j1_j6"], [0]*6)
        self.assertLessEqual(stop["disable_call_mono"], stop["disable_return_mono"])
        self.assertLessEqual(stop["disable_return_mono"], stop["confirm_start_mono"])
        self.assertLessEqual(stop["confirm_start_mono"], stop["cache_mono"])
        self.assertLessEqual(stop["cache_mono"], stop["confirm_end_mono"])

    def test_stale_before_return_does_not_command_home(self):
        self.start()
        self.ages[:] = [.0212, .0210, .0225, .0222, .0220, .0215]
        with self.assertRaisesRegex(FeedbackFault, "stale DM feedback"):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()
        self.assertEqual(self.arm.stop_log["safe_home"], "aborted")

    def test_no_operator_confirmation_no_return(self):
        self.start(approved=False)
        with self.assertRaisesRegex(RuntimeError, "未取得操作者"):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()

    def test_fresh_but_discontinuous_feedback_blocks_return(self):
        self.start()
        self.q[0] += .30
        with self.assertRaisesRegex(FeedbackFault, "feedback jump"):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()

    def test_out_of_range_after_first_leg_blocks_fold(self):
        self.start()
        self.arm.ramp_to.side_effect = lambda *a, **kw: self.q.fill(10.)
        with self.assertRaisesRegex(RuntimeError, "startup limits"):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_called_once()
        self.sdk.disable_all.assert_called_once()

    def test_partial_round_checks_fault_code_while_waiting(self):
        self.start()
        partial = self.sample()
        partial[0][2].status_code = 13
        self.feedback.snapshot.side_effect = [self.sample(), MissingDMState("J6", partial)]
        self.loop()
        self.assertIn("joint3 DM status 0xD", self.arm.fault)
        self.assertEqual(self.arm.mit_rounds_complete, 0)
        self.bus.poll_feedback_once.assert_called_once()
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()

    def test_stop_during_partial_round_never_publishes_or_resends(self):
        self.start()
        self.arm.mark("fold")
        self.feedback.snapshot.side_effect = [self.sample(), MissingDMState("J6", self.sample())]
        self.bus.poll_feedback_once.side_effect = lambda: setattr(self.arm, "stopping", True)
        self.loop()
        self.assertIsNone(self.arm.fault)
        self.assertEqual(self.arm.mit_rounds_complete, 0)
        self.assertEqual(self.arm.mit_calls_returned, 6)
        self.assertFalse(self.arm.vision_samples())
        self.bus.poll_feedback_once.assert_called_once()
        self.arm._stop_and_disconnect()
        self.assertTrue(self.arm.disabled_confirmed)
        self.sdk.disable_all.assert_called_once()

    def test_mock_20ms_frozen(self):
        self.start()
        old = self.sample()
        old[1][:] = .0201
        self.feedback.snapshot.side_effect = [self.sample(), MissingDMState("J1–J6", old)]
        self.loop()
        self.assertIn("stale DM feedback", self.arm.fault)
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.assertEqual(self.arm.mit_calls_returned, 6)

    def test_interval_expires_even_with_fresh_cache(self):
        self.start()
        now = time.perf_counter()
        with self.assertRaisesRegex(FeedbackFault, "servo interval"):
            self.feedback.wait_mit(self.bus, [now]*6, dm.MAX_AGE_S, now - .001, stopping=lambda: False,
                                   tick=now-.004, before=(0,)*9, expires=[now+.02]*6, queries={})
        self.feedback.request.assert_not_called()
        self.arm.finish(self.q)

    def test_stalled_send_does_not_send_other_joints_using_expired_sample(self):
        self.start()
        self.motors["joint1"].send_mit.side_effect = lambda *args: time.sleep(.021)
        self.loop()
        self.assertIsNotNone(self.arm.fault)
        self.assertEqual(self.arm.mit_calls_returned, 1)
        self.motors["joint2"].send_mit.assert_not_called()
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()

    def snapshot_stall_round(self, extra_send_s):
        """07:58:55 wait round. t0 is the observed check before sending J5."""
        self.start()
        self.arm.mark("wait")
        t0 = self.arm._t + .013829
        decoded = t0 - np.array([15320, 14827, 14562, 14305, 14089, 13842]) * 1e-6
        clock = Mock()
        snapshot_end = t0 - .000926 - .000100
        clock.perf_counter.return_value = snapshot_end - .004687
        clock.sleep.side_effect = AssertionError("unexpected wait for virtual SDK")
        states, _ = self.sample()
        for j, motor in zip(self.feedback._joints, self.feedback._motors):
            j.feedback_id = 16 + j.motor_id
            motor._require_open.return_value = j.motor_id

        def read(axis, state, age):
            now = clock.perf_counter()
            state.__dict__.update(vars(states[axis-1]), can_id=axis, arbitration_id=16+axis, has_value=1)
            if self.arm.mit_calls_returned:
                age.value = 0.  # A new reply for each of the six commands.
            else:
                age.value = now - decoded[axis-1]
                if axis == 3:
                    clock.perf_counter.return_value += .004687
            return 1

        def after_j4(*args):
            clock.perf_counter.return_value += .000926 + extra_send_s

        def validate(sample, *args, **kwargs):
            checked = DMFeedback.validate(self.feedback, sample, *args, **kwargs)
            if not self.arm.mit_calls_returned:
                self.assertAlmostEqual(checked.age_at, snapshot_end)
                np.testing.assert_allclose(checked.age_at - checked[1], decoded, atol=1e-9, rtol=0)
                # Finishing validation later must not extend the original deadlines.
                clock.perf_counter.return_value += .000100
            return checked

        # Exercise the production snapshot, check and wait_mit over a virtual ABI.
        del self.feedback.snapshot
        self.feedback._state = SimpleNamespace
        self.feedback._read = read
        self.feedback.validate = validate
        self.motors["joint4"].send_mit.side_effect = after_j4
        pointers = SimpleNamespace(byref=lambda x: x, c_double=SimpleNamespace)
        with patch("dm_feedback.ctypes", pointers), patch("dm_feedback.time", clock), \
                patch.object(dm, "time", clock), \
                patch.object(self.feedback, "wait_mit", wraps=self.feedback.wait_mit) as wait:
            self.arm._loop(self.sdk, .005)
        return decoded, wait

    def test_snapshot_stall_does_not_count_4687_us_twice(self):
        decoded, wait = self.snapshot_stall_round(0.)
        self.assertIsNone(self.arm.fault)
        self.assertEqual(self.arm.mit_rounds_complete, 1)
        self.assertEqual(self.arm.mit_calls_returned, 6)
        wait.assert_called_once()
        # At J5 the true J1 age is 15.320 ms. Counting the read twice gave 20.007.
        self.assertAlmostEqual(wait.call_args.args[1][4] - decoded[0], .015320)
        np.testing.assert_allclose(wait.call_args.kwargs["expires"], decoded + .020, atol=1e-9, rtol=0)
        self.assertAlmostEqual(wait.call_args.args[3], decoded[0] + .015320 - .013829 + .025)
        self.feedback.request.assert_not_called()

    def test_true_20007_us_age_still_stops_before_j5(self):
        decoded, wait = self.snapshot_stall_round(.004687)
        self.assertIn("J5 发送前", self.arm.fault)
        self.assertAlmostEqual(self.arm.stop_log["fault_mono"] - decoded[0], .020007)
        self.assertEqual(self.arm.mit_calls_returned, 4)
        self.assertEqual(self.arm.mit_rounds_complete, 0)
        for name in ("joint5", "joint6"):
            self.motors[name].send_mit.assert_not_called()
        wait.assert_not_called()
        self.feedback.request.assert_not_called()
        fault = self.trace()[-1]
        self.assertEqual(dm.PHASES[int(fault[67])], "fault")
        np.testing.assert_allclose(fault[-6:], fault[0] - decoded, atol=1e-9, rtol=0)

    def test_late_decode_does_not_restart_feedback_deadline(self):
        self.start()
        old = self.sample()
        old[1][5] = .012
        self.feedback.snapshot.side_effect = [old, self.sample()]
        self.bus.poll_feedback_once.side_effect = lambda: time.sleep(.011)
        self.loop()
        self.assertIsNotNone(self.arm.fault)
        self.assertEqual(self.arm.mit_rounds_complete, 0)
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()

    def test_unresolved_round_cannot_authorize_safe_home(self):
        self.start()
        self.arm._t = time.perf_counter()
        with self.arm._round_lock:
            with self.assertRaisesRegex(RuntimeError, "未在原伺服期限"):
                self.arm.safe_home(self.q)
        self.arm.ramp_to.assert_not_called()
        self.arm.fail("pending")
        self.arm.finish(self.q)

    def test_query_never_resets_either_deadline(self):
        for age_ms, servo_ms, limit, reason in ((12, 25, 8, "原期限"), (0, 7, 7, "servo interval")):
            with self.subTest(age_ms=age_ms, servo_ms=servo_ms):
                clock = Mock()
                clock.perf_counter.return_value = 1.0
                def advance(seconds):
                    clock.perf_counter.return_value += seconds
                clock.sleep.side_effect = advance
                queries = {}
                # The query produces just one reply. It must not restart either timer.
                self.feedback.serial_snapshot = lambda: (96,0,0,*([1]*6)) if queries else (80,0,0,1,1,1,1,1,0)
                self.feedback.snapshot.side_effect = self.sample
                expires = [1.020]*5 + [1.+(.020-age_ms/1000)]
                with patch("dm_feedback.time", clock), self.assertRaisesRegex(FeedbackFault, reason):
                    self.feedback.wait_mit(self.bus, [1.]*6, .020, 1.+servo_ms/1000,
                                           tick=1., before=(0,)*9, expires=expires, queries=queries,
                                           stopping=lambda: False)
                self.assertEqual(list(queries), [5])
                self.assertTrue(3. <= (queries[5]-1)*1000 < 3.2)
                self.assertAlmostEqual((clock.perf_counter()-1)*1000, limit, delta=.11)

    def test_late_mit_arrives_during_final_poll_no_query(self):
        self.feedback.serial_snapshot = Mock(side_effect=[
            (80,0,0,1,1,1,1,1,0), *[(96,0,0,1,1,1,1,1,1)]*3])
        queries = {}
        with patch("dm_feedback.time") as clock:
            clock.perf_counter.side_effect = [1.001, 1.003, 1.004, 1.005, 1.005, 1.005]
            self.feedback.wait_mit(self.bus, [1.]*6, .020, 1.025, tick=1., before=(0,)*9,
                                   expires=[1.020]*6, queries=queries, stopping=lambda: False)
        self.assertFalse(queries)
        self.motors["joint6"].request_feedback.assert_not_called()

    def test_partial_send_error_latches_and_counts_calls(self):
        self.start()
        self.motors["joint4"].send_mit.side_effect = OSError("write failed")
        self.loop()
        self.assertIn("write failed", self.arm.fault)
        self.assertEqual(len(self.arm.stop_log["mit_call_mono"]), 4)
        self.assertEqual(self.arm.stop_log["mit_fault_calls_returned"], 3)
        self.motors["joint5"].send_mit.assert_not_called()
        self.arm.finish(self.q)
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()

    def test_mock_60ms_recovered_before_home(self):
        self.start()
        self.arm.mark("run")
        self.assertIsInstance(self.sdk, Mock)
        with patch.object(dm, "MAX_AGE_S", .060):
            self.ages[:] = .0225
            self.loop()
            self.assertIsNone(self.arm.fault)
            self.ages[:] = .001
            self.loop()
            self.arm.finish(self.q)
        self.assertEqual(self.arm.stop_log["safe_home"], "ramp_finished")
        self.assertEqual(self.arm.ramp_to.call_count, 2)
        self.assertEqual(dm.MAX_AGE_S, .020)

    def test_bad_feedback_during_return_skips_fold(self):
        self.start()

        def ramp(*a, **kw):
            self.ages[1] = .05
            self.loop()
            self.arm.command(self.q)

        self.arm.ramp_to.side_effect = ramp
        with self.assertRaisesRegex(RuntimeError, "joint2"):
            self.arm.finish(self.q)
        self.arm.ramp_to.assert_called_once()
        self.sdk.disable_all.assert_called_once()

    def test_missing_abi_stops_before_sdk_construction(self):
        with patch.object(dm, "require_age_abi", side_effect=RuntimeError("age unavailable")):
            with patch.object(drivers, "_load_sdk_rebotarm_class") as load:
                with self.assertRaisesRegex(RuntimeError, "age unavailable"):
                    dm.MonitoredDM()
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
