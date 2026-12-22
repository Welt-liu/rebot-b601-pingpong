"""Exercise the terminal entry points in memory. No SDK, motor, camera or UDP access."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
import calibrate_cams as cams  # noqa: E402
import deploy_bounce as bounce  # noqa: E402
import drivers  # noqa: E402
import dm_monitored  # noqa: E402
import goto_pose as pose  # noqa: E402
import apply_level_check as apply_level  # noqa: E402

POLICY = ROOT / "deploy/policies/bounce_dm_v1_it9995.npz"


class EntryTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.level = self.tmp / "logs/bounce/camera_to_base.json"
        self.log = stack.enter_context(redirect_stdout(io.StringIO()))
        self.arm = Mock(loop_hz=200, smooth=True)
        self.arm.prepare.return_value = np.zeros(6)
        self.arm.state.return_value = (0., bounce.HOME.copy(), np.zeros(6))
        self.factory = Mock(return_value=self.arm)
        stack.enter_context(patch.object(dm_monitored, "MonitoredDM", self.factory))
        for mod in [drivers, pose]:
            stack.enter_context(patch.object(mod, "RealRebotDriver", self.factory))
        for mod in [bounce, cams, apply_level]:
            stack.enter_context(patch.object(mod, "CAL_FILE", self.level))
        stack.enter_context(patch.object(bounce, "ROOT", self.tmp))
        stack.enter_context(patch.object(bounce.bb, "VisionUDP"))
        stack.enter_context(patch.object(bounce.bb, "tell_tracker"))
        self.learn = stack.enter_context(patch.object(bounce.Bouncer, "learn_static", autospec=True))
        self.episode = stack.enter_context(patch.object(bounce.Bouncer, "episode", autospec=True, return_value=None))
        self.d435 = stack.enter_context(patch.object(cams, "D435Cam")).return_value
        self.top = stack.enter_context(patch.object(cams, "TopCam")).return_value
        self.answer = stack.enter_context(patch("builtins.input"))
        self.answer.return_value = "no"

    def deploy(self, mode="shadow", *extra):
        args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--policy-arm", "dm",
                "--mode", mode, "--no-wrist", "--episodes", "1", *extra]
        with patch.object(sys, "argv", args):
            bounce.main()

    def assert_idle(self):
        self.arm.start.assert_not_called()
        self.arm.ramp_to.assert_not_called()
        self.arm.command.assert_not_called()
        self.arm.shutdown.assert_not_called()
        self.learn.assert_not_called()
        self.episode.assert_not_called()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM profile")
    def test_dm_fixed_count_without_gain_flags_uses_mit_driver(self):
        with patch.object(drivers, "RealRebotDriver") as generic:
            for mode in ("shadow", "run"):
                self.deploy(mode)
                self.assert_idle()
                self.assertEqual(self.arm.open_trace.call_args.kwargs["mode"], mode)
                self.assertTrue(self.factory.call_args.kwargs['supervised_link_stop'])
                np.testing.assert_array_equal(self.factory.call_args.kwargs["kp"], bounce.spec.MIT_KP)
                np.testing.assert_array_equal(self.factory.call_args.kwargs["kd"], bounce.spec.MIT_KD)
            generic.assert_not_called()
        self.assertEqual(self.arm.close_trace.call_count, 2)

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM profile")
    def test_j4_profile_both_modes_and_cancel(self):
        import dm_monitored
        with patch.object(dm_monitored, "MonitoredDM", self.factory):
            self.deploy("shadow", "--j4-p30-d2", "--yes")
            self.assert_idle()
            self.arm.close_trace.assert_called_once()
            self.arm.finish.assert_not_called()
            for mode in ("run", "shadow"):
                self.arm.reset_mock()
                self.answer.return_value = "yes"
                self.arm.confirm.return_value = True
                self.deploy(mode, "--j4-p30-d2")
                kwargs = self.factory.call_args.kwargs
                np.testing.assert_array_equal(kwargs["kp"], [50, 150, 150, 30, 50, 50])
                np.testing.assert_array_equal(kwargs["kd"], [3, 5, 5, 2, 4, 4])
                self.assertEqual(self.arm.set_kd.call_count, 2)
                for call in self.arm.set_kd.call_args_list:
                    self.assertEqual(call.args[0][3], 2.)
                self.arm.confirm.assert_called_once()
                self.arm.save_servo_log.assert_not_called()
                order = [c[0] for c in self.arm.mock_calls if c[0] in {
                    "open_trace", "prepare", "start", "finish", "close_trace"}]
                self.assertEqual(order, ["open_trace", "prepare", "start", "finish", "close_trace"])
            self.assertEqual((bounce.spec.MIT_KP[3], bounce.spec.MIT_KD[3]), (50., 5.))

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_j56_p40_d3_keeps_j4_and_monitored_entry(self):
        import dm_monitored
        with patch.object(dm_monitored, "MonitoredDM", self.factory):
            self.deploy("run", "--j56-p40-d3")
            self.assert_idle()
            self.arm.note_entry_confirmation.assert_not_called()
            self.arm.finish.assert_not_called()
            self.assertIn("_j4p30d2_j56p40d3_live.bin", self.arm.open_trace.call_args.args[0].name)
            self.answer.return_value = "yes"
            self.arm.confirm.return_value = True
            self.arm.reset_mock()
            self.deploy("shadow", "--j4-p30-d2", "--j56-p40-d3")
            self.arm.note_entry_confirmation.assert_called_once_with()
            np.testing.assert_array_equal(self.factory.call_args.kwargs["kp"], [50, 150, 150, 30, 40, 40])
            np.testing.assert_array_equal(self.factory.call_args.kwargs["kd"], [3, 5, 5, 2, 3, 3])
            self.assertEqual(self.arm.set_kd.call_count, 2)
            for call in self.arm.set_kd.call_args_list:
                np.testing.assert_array_equal(call.args[0], [3, 5, 5, 2, 3, 3])
            self.arm.finish.assert_called_once_with(bounce.HOME)
        np.testing.assert_array_equal(bounce.spec.MIT_KP, [50, 150, 150, 50, 50, 50])
        np.testing.assert_array_equal(bounce.spec.MIT_KD, [3, 5, 5, 5, 4, 4])

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_continuous_j56_monitoring(self):
        self.check_continuous_j56("run")

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_continuous_j56_shadow(self):
        self.check_continuous_j56("shadow")

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM single drop")
    def test_drop_speed_logged_and_reaches_bouncer(self):
        for value in ("-1", "0", "nan", "inf"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.deploy("run", "--drop-vxy-max", value)
        self.arm.prepare.assert_not_called()
        with patch.object(sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(bounce, "quit_key", return_value=nullcontext(lambda: False)), \
                patch.object(bounce, "run_continuous") as run:
            self.answer.return_value = "yes"
            self.arm.confirm.return_value = True
            args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--policy-arm", "dm",
                    "--mode", "run", "--j56-p40-d3", "--no-wrist", "--single-ball",
                    "--continuous", "--servo-log", "--drop-vxy-max", "0.60"]
            with patch.object(sys, "argv", args):
                bounce.main()
        self.assertEqual(run.call_args.args[0].a.drop_vxy_max, .60)
        self.assertTrue(run.call_args.args[1].single_ball)
        self.assertFalse(run.call_args.args[2])
        self.assertEqual(self.arm.open_trace.call_args.kwargs["drop_vxy_max"], .60)

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_observer_entry(self):
        self.check_continuous_j56("shadow", "observer")

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_observer_trial_entry(self):
        self.check_continuous_j56("run", "observer")

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_compare_entry(self):
        self.check_continuous_j56("run", "compare")

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_shadow_compare_entry(self):
        self.check_continuous_j56("shadow", "compare")
        self.arm._log_rx_delta.assert_called_once_with("session_rx", (0,) * 9)
        meta = self.arm.open_trace.call_args.kwargs
        self.assertFalse(meta["empty_paddle"] or meta["single_ball"])
        calls = [m[0] for m in self.arm.mock_calls]
        self.assertLess(calls.index("finish"), calls.index("_log_rx_delta"))
        self.assertLess(calls.index("_log_rx_delta"), calls.index("close_trace"))

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_observer_decline(self):
        self.deploy("run", "--j56-p40-d3", "--paddle-state", "compare")
        self.assert_idle()
        self.arm.finish.assert_not_called()
        self.arm.close_trace.assert_called_once()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_observer_fault_stops_policy_and_reuses_finish(self):
        self.answer.return_value = "yes"
        self.arm.confirm.return_value = True
        self.arm.stop_log = {}
        self.episode.side_effect = bounce.PaddleUnavailable("missing snapshot")
        with self.assertRaisesRegex(SystemExit, "missing snapshot"):
            self.deploy("shadow", "--j56-p40-d3", "--paddle-state", "observer")
        self.episode.assert_called_once()
        self.assertEqual(self.arm.stop_log["paddle_error"], "missing snapshot")
        self.arm.fail.assert_not_called()
        self.arm.finish.assert_called_once_with(bounce.HOME)
        self.arm.close_trace.assert_called_once()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM EKF")
    def test_observer_preflight_before_arm(self):
        with patch.object(bounce, "LinkObserver", side_effect=ValueError("URDF mismatch")):
            with self.assertRaisesRegex(ValueError, "URDF mismatch"):
                self.deploy("run", "--j56-p40-d3", "--paddle-state", "observer")
        self.factory.assert_not_called()
        self.arm.prepare.assert_not_called()
        self.assert_idle()

    def check_continuous_j56(self, mode, state="encoder"):
        import dm_monitored
        args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--policy-arm", "dm",
                "--mode", mode, "--no-wrist", "--j56-p40-d3", "--continuous", "--servo-log"]
        if state != "encoder":
            args.extend(["--paddle-state", state])
            if mode == "run":
                args.append("--single-ball")
        self.answer.return_value = "yes"
        self.arm.confirm.return_value = True
        with patch.object(sys, "argv", args), patch.object(sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(bounce, "quit_key", return_value=nullcontext(lambda: False)), \
                patch.object(dm_monitored, "MonitoredDM", self.factory), \
                patch.object(bounce, "run_continuous") as run:
            bounce.main()
        np.testing.assert_array_equal(self.factory.call_args.kwargs["kp"], [50, 150, 150, 30, 40, 40])
        np.testing.assert_array_equal(self.factory.call_args.kwargs["kd"], [3, 5, 5, 2, 3, 3])
        self.assertTrue(self.arm.open_trace.call_args.kwargs["continuous"])
        self.assertEqual(self.arm.open_trace.call_args.kwargs["mode"], mode)
        self.assertEqual(run.call_args.args[2], mode == "shadow")
        bb = run.call_args.args[0]
        meta = self.arm.open_trace.call_args.kwargs
        self.assertEqual(meta["paddle_state"], state)
        self.assertEqual(bb.compare_ekf is not None, state == "compare")
        if state == "encoder":
            self.assertIsNone(bb.link_observer)
            self.assertIsNone(bb.paddle_log)
        else:
            self.assertEqual(meta["observer_sha256"], bb.link_observer.digest)
            self.assertNotEqual(bb.policy_log.path, bb.paddle_log.path)
            self.assertTrue(bb.paddle_log.path.with_suffix(".summary.json").exists())
        self.assertIn("请输入 yes 确认", self.answer.call_args.args[0])
        self.assertIn("使能 J1–J6", self.answer.call_args.args[0])
        self.assertIn("不主动击球" if mode == "shadow" else "快速运动", self.arm.confirm.call_args.args[0])
        self.assertIn("请保持拍面无球 3 秒", self.log.getvalue())
        self.assertIsNone(run.call_args.args[1].max_s)
        self.arm.finish.assert_called_once_with(bounce.HOME)

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_continuous_j4_uses_one_monitored_session(self):
        import dm_monitored
        args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--policy-arm", "dm",
                "--mode", "run", "--no-wrist", "--j4-p30-d2", "--continuous", "--servo-log"]
        self.answer.return_value = "yes"
        self.arm.confirm.return_value = True
        with patch.object(sys, "argv", args), patch.object(sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(bounce, "quit_key", return_value=nullcontext(lambda: False)), \
                patch.object(dm_monitored, "MonitoredDM", self.factory), \
                patch.object(bounce, "run_continuous") as run:
            bounce.main()
        self.answer.assert_called_once()
        self.arm.confirm.assert_called_once()
        self.arm.start.assert_called_once()
        self.assertTrue(self.arm.open_trace.call_args.kwargs["continuous"])
        self.assertEqual(self.factory.call_args.kwargs["kp"][3], 30.)
        self.assertEqual(self.factory.call_args.kwargs["kd"][3], 2.)
        self.assertIs(run.call_args.args[0].session, self.arm.session)
        self.assertTrue(run.call_args.args[0].policy_log.path.with_suffix(".summary.json").exists())
        self.assertFalse(run.call_args.args[2])
        self.assertIsNone(run.call_args.args[1].max_s)
        self.assertIsNone(self.arm.open_trace.call_args.kwargs["max_s"])
        self.assertIn("不限球数，单球不限时", self.log.getvalue())
        self.episode.assert_not_called()
        self.arm.finish.assert_called_once_with(bounce.HOME)
        self.arm.close_trace.assert_called_once()
        self.arm.shutdown.assert_not_called()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_timed_continuous_and_fixed_count_default(self):
        import dm_monitored
        with patch.object(dm_monitored, "MonitoredDM", self.factory):
            self.deploy("run", "--j4-p30-d2")
            self.assertEqual(self.arm.open_trace.call_args.kwargs["max_s"], 30.)
            args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY),
                    "--policy-arm", "dm", "--continuous", "--max-s", "20"]
            with patch.object(sys, "argv", args), patch.object(sys, "stdin", Mock(isatty=lambda: True)):
                bounce.main()
            self.assertEqual(self.arm.open_trace.call_args.kwargs["max_s"], 20.)
            self.arm.start.assert_not_called()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_continuous_invalid_args_fail_before_prepare(self):
        import dm_monitored
        args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--continuous"]
        for extra, tty in [(["--episodes", "1"], True), (["--wait-s", "0"], True),
                           (["--max-s", "0"], True), (["--max-s", "nan"], True),
                           (["--mode", "relay"], True), ([], False)]:
            with self.subTest(args=extra, tty=tty), patch.object(sys, "argv", args+extra), \
                    patch.object(sys, "stdin", Mock(isatty=lambda: tty)), redirect_stderr(io.StringIO()), \
                    patch.object(dm_monitored, "MonitoredDM", self.factory), self.assertRaises(SystemExit):
                bounce.main()
            self.factory.assert_not_called()

    def test_decline_at_entry_even_with_sim_yes_flag(self):
        for mode in ("run", "shadow", "relay", "relay-shadow"):
            for response in ("no", "", EOFError(), KeyboardInterrupt()):
                with self.subTest(mode=mode, response=response):
                    self.answer.side_effect = [response]
                    self.deploy(mode, "--yes")
                    self.assert_idle()
        self.assertEqual(self.answer.call_count, 16)
        self.assertEqual(self.arm.prepare.call_count, 16)

    def test_pose_outside_zero_before_prompt(self):
        self.arm.prepare.return_value[1] = 0.16
        self.deploy()
        self.answer.assert_not_called()
        self.assert_idle()

    def test_start_recheck_failed(self):
        self.answer.return_value = "yes"
        self.arm.start.side_effect = RuntimeError("pose changed")
        with self.assertRaisesRegex(RuntimeError, "pose changed"):
            self.deploy()
        self.arm.start.assert_called_once_with(zero_tol=0.15)
        self.arm.ramp_to.assert_not_called()
        self.arm.shutdown.assert_not_called()

    def test_decline_ready_only_after_approved_entry(self):
        calls = Mock()
        calls.attach_mock(self.answer, "confirm")
        calls.attach_mock(self.arm, "driver")
        self.answer.side_effect = ["yes", "no"]
        self.arm.confirm.return_value = False
        self.deploy()
        order = [c[0] for c in calls.mock_calls if c[0] in {
            "driver.prepare", "confirm", "driver.start", "driver.ramp_to", "driver.shutdown",
            "driver.confirm", "driver.finish"}]
        tail = (["driver.confirm", "driver.finish"] if bounce.spec.ARM == "dm"
                else ["confirm", "driver.ramp_to", "driver.shutdown"])
        self.assertEqual(order, ["driver.prepare", "confirm", "driver.start", "driver.ramp_to",
                                 *tail])
        self.episode.assert_not_called()
        self.assertIn("零调平偏移", self.log.getvalue())

    def test_log_error_after_start_still_cleans_up(self):
        self.answer.side_effect = ["yes", "no"]
        self.arm.confirm.return_value = False
        self.arm.close_trace.side_effect = OSError("log failure")
        self.arm.save_servo_log.side_effect = OSError("log failure")
        with self.assertRaisesRegex(OSError, "log failure"):
            self.deploy("shadow", "--servo-log")
        if bounce.spec.ARM == "dm":
            self.assertEqual(self.arm.ramp_to.call_count, 1)
            self.arm.finish.assert_called_once()
        else:
            self.assertEqual(self.arm.ramp_to.call_count, 2)
            self.arm.shutdown.assert_called_once()

    @unittest.skipUnless(bounce.spec.ARM == "dm", "DM continuous")
    def test_fault_finishes_before_csv_close_and_exit_output(self):
        args = ["deploy_bounce", "--backend", "real", "--policy", str(POLICY), "--policy-arm", "dm",
                "--mode", "run", "--continuous", "--no-wrist", "--j56-p40-d3", "--servo-log"]
        self.answer.return_value = "yes"
        self.arm.confirm.return_value = True
        logs = []

        def fault(bouncer, args, shadow, streams):
            logs.extend(streams)
            raise RuntimeError("stale DM feedback")

        def finish(home):
            self.assertEqual(len(logs), 3)
            self.assertTrue(all(not f.closed for f in logs))
            self.assertNotIn("颠球日志", self.log.getvalue())

        self.arm.finish.side_effect = finish
        with patch.object(sys, "argv", args), patch.object(sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(bounce, "quit_key", return_value=nullcontext(lambda: False)), \
                patch.object(bounce, "run_continuous", side_effect=fault), \
                self.assertRaisesRegex(RuntimeError, "stale DM feedback"):
            bounce.main()
        self.arm.fail.assert_called_once()
        self.arm.finish.assert_called_once_with(bounce.HOME)
        self.arm.close_trace.assert_called_once()
        self.assertTrue(all(f.closed for f in logs))

    def test_level_file_from_first_measurement_and_shadow(self):
        # Synthetic measured angles. The real application file remains untouched.
        record = self.tmp / "level_check_mock.json"
        q = bounce.HOME + np.radians([0, 0, 0, 1.3, 0, -0.7])
        record.write_text(json.dumps({"backend": "real", "q_meas": q.tolist(), "level_offset_d": [0.] * 6}))
        self.answer.side_effect = ["yes", "yes", "yes"]
        with patch.object(sys, "argv", ["apply_level_check", str(record)]):
            apply_level.main()
        d = np.radians(json.loads(self.level.read_text())["level_offset_deg"])
        np.testing.assert_allclose(bounce.Model().paddle(q + d)[1], [0, 0, 1], atol=2e-6)
        self.deploy()
        self.assertEqual(self.factory.call_args.kwargs["max_joint_speed"], 6.0)
        bouncer, _, shadow, *_ = self.episode.call_args.args
        self.assertTrue(shadow)
        np.testing.assert_allclose(bouncer.d, d)
        if bounce.spec.ARM == "dm":
            np.testing.assert_allclose(bouncer.ball_shift, 0, atol=1e-12)
        np.testing.assert_allclose(bouncer.to_base({"ball_base": [0.4, 0.01, 0.5]})[0], [0.4, 0.01, 0.5])
        bouncer.send(bounce.HOME + 0.1, shadow)
        np.testing.assert_allclose(self.arm.command.call_args.args[0], bounce.HOME - d)
        np.testing.assert_allclose(bouncer.state_q()[0], bounce.HOME + d)
        if bounce.spec.ARM == "dm":
            self.arm.finish.assert_called_once()
        else:
            self.arm.shutdown.assert_called_once()

    def test_goto_level_record_rest_declined(self):
        for args in [("--target", "bounce", "--level-check"), ("--target", "bounce", "--record", "25"),
                     ("--target", "rest")]:
            with patch.object(sys, "argv", ["goto_pose", "--backend", "real", *args]):
                pose.main()
            self.assert_idle()
        self.assertEqual(self.arm.prepare.call_count, 3)
        self.assertEqual(self.answer.call_count, 3)

    def test_goto_rest_allows_nonzero_only_after_consent(self):
        self.arm.prepare.return_value[1] = 0.4
        self.answer.return_value = "yes"
        with patch.object(sys, "argv", ["goto_pose", "--backend", "real", "--target", "rest"]):
            pose.main()
        self.arm.start.assert_called_once_with(zero_tol=None)
        self.arm.ramp_to.assert_called_once()
        self.arm.shutdown.assert_called_once()

    def test_camera_calibration_declined(self):
        with patch.object(sys, "argv", ["calibrate_cams", "--top-device", "0"]):
            cams.main()
        self.arm.prepare.assert_called_once()
        self.assert_idle()
        self.d435.close.assert_called_once()
        self.top.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
