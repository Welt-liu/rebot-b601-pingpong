"""Driver lifecycle with mocks or a local pseudo-terminal. No physical bus."""

import importlib.util
import os
import select
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
import drivers  # noqa: E402
import read_joints  # noqa: E402


class DriverLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.q = np.array([0.01, 0.02, 0.03, -0.04, -0.05, 0.06])
        self.sdk = Mock(has_gripper=False, _connected=False, _ctrl_map={}, _motor_map={})
        self.sdk._all_joints = [
            SimpleNamespace(name=name, motor_id=i, vendor="damiao")
            for i, name in enumerate(drivers.spec.JOINT_NAMES, 1)
        ]
        self.sdk.connect.side_effect = self.connect
        self.sdk.arm.mode_mit.return_value = True
        self.controllers = []
        self.motors = []
        loader = patch.object(drivers, "_load_sdk_rebotarm_class", return_value=lambda _: self.sdk)
        loader.start()
        self.addCleanup(loader.stop)
        sleep = patch.object(drivers.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.driver = drivers.RealRebotDriver()
        self.driver.ramp_to = Mock()

    def connect(self):
        if self.sdk._connected:
            return
        ctrl = Mock()
        self.controllers.append(ctrl)
        self.sdk._ctrl_map["damiao"] = ctrl
        for joint, pos in zip(self.sdk._all_joints, self.q * drivers.spec.JOINT_SIGN):
            motor = Mock()
            self.motors.append(motor)
            motor.get_state.return_value = SimpleNamespace(pos=pos)
            self.sdk._motor_map[joint.name] = motor
        self.sdk._connected = True

    def assert_no_enable(self):
        self.driver.shutdown()
        self.sdk.enable_all.assert_not_called()
        self.sdk.start_control_loop.assert_not_called()
        self.sdk.disable_all.assert_not_called()
        self.sdk.disconnect.assert_not_called()
        self.driver.ramp_to.assert_not_called()
        for ctrl in self.controllers:
            ctrl.close_bus.assert_called_once_with()
            ctrl.close.assert_called_once_with()
            ctrl.shutdown.assert_not_called()
        for motor in self.motors:
            motor.close.assert_called_once_with()

    def test_cancel_after_prepare(self):
        np.testing.assert_array_equal(self.driver.prepare(), self.q)
        self.assertEqual(self.controllers[0].poll_feedback_once.call_count, 6)
        self.sdk.arm.mode_mit.assert_not_called()
        self.assert_no_enable()

    def test_readonly_reopen_command(self):
        with patch.object(sys, "argv", ["read_joints", "--check-reopen"]):
            read_joints.main()
        self.assertEqual(len(self.controllers), 2)
        self.assertEqual(len(self.motors), 12)
        self.sdk.arm.mode_mit.assert_not_called()
        self.assert_no_enable()

    def test_readonly_reopen_command_stops_on_first_failure(self):
        self.sdk.connect.side_effect = RuntimeError("Device or resource busy")
        with patch.object(sys, "argv", ["read_joints", "--check-reopen"]), self.assertRaisesRegex(RuntimeError, "busy"):
            read_joints.main()
        self.sdk.connect.assert_called_once()
        self.assert_no_enable()

    def test_prepare_closes_partial_connection(self):
        def interrupted():
            self.connect()
            raise KeyboardInterrupt

        self.sdk.connect.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.driver.prepare()
        self.assert_no_enable()

    def test_release_all_handles_even_if_bus_close_fails(self):
        self.connect()
        self.controllers[0].close_bus.side_effect = RuntimeError("bus close failed")
        with self.assertRaisesRegex(RuntimeError, "bus close failed"):
            self.driver.prepare()
        self.assertFalse(self.sdk._connected)
        self.assertEqual(self.sdk._motor_map, {})
        self.assertEqual(self.sdk._ctrl_map, {})
        self.assert_no_enable()

    def test_missing_nonfinite_or_out_of_range(self):
        for q, bad in [(self.q, ["joint3"]), (np.full(6, np.nan), []), (np.full(6, 4.0), [])]:
            with self.subTest(q=q, bad=bad), patch.object(drivers, "read_motor_angles", return_value=(q, bad)):
                with self.assertRaises(RuntimeError):
                    self.driver.prepare()
        self.assert_no_enable()

    def test_pose_changed_while_waiting(self):
        self.driver.prepare()
        self.q[0] = 0.2
        with self.assertRaisesRegex(RuntimeError, "zero pose"):
            self.driver.start(zero_tol=0.15)
        self.sdk.arm.mode_mit.assert_not_called()
        self.assert_no_enable()

    def test_mode_failure(self):
        self.sdk.arm.mode_mit.return_value = False
        with self.assertRaisesRegex(RuntimeError, "MIT"):
            self.driver.start()
        self.assert_no_enable()

    def test_pose_changed_during_mode_switch(self):
        def move():
            self.sdk._motor_map["joint1"].get_state.return_value.pos = 0.2
            return True

        self.sdk.arm.mode_mit.side_effect = move
        with self.assertRaisesRegex(RuntimeError, "zero pose"):
            self.driver.start(zero_tol=0.15)
        self.assert_no_enable()

    def test_partial_enable_exception(self):
        self.sdk.enable_all.side_effect = RuntimeError("enable failed")
        with self.assertRaisesRegex(RuntimeError, "enable failed"):
            self.driver.start()
        self.driver.shutdown()
        self.driver.ramp_to.assert_not_called()
        self.sdk.start_control_loop.assert_not_called()
        self.sdk.disable_all.assert_called_once_with()
        self.sdk.disconnect.assert_called_once_with()

    def test_interrupted_loop_start(self):
        self.sdk.start_control_loop.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.driver.start()
        self.driver.shutdown()
        self.driver.ramp_to.assert_not_called()
        self.sdk.stop_control_loop.assert_called_once_with()
        self.sdk.disable_all.assert_called_once_with()
        self.sdk.disconnect.assert_called_once_with()

    def test_successful_start_uses_new_feedback(self):
        self.driver.prepare()
        self.q[0] = 0.12
        self.driver.start(zero_tol=0.15)
        self.assertEqual(len(self.controllers), 2)
        np.testing.assert_array_equal(self.driver.state()[1], self.q)
        self.sdk.enable_all.assert_called_once_with()
        self.sdk.start_control_loop.assert_called_once_with(self.driver._loop, rate=200.0)
        self.driver.shutdown()
        self.driver.shutdown()
        self.driver.ramp_to.assert_called_once_with(drivers.spec.REST_JOINT_POS, max_vel=0.3)
        self.sdk.disconnect.assert_called_once_with()

    def test_start_without_prepare_for_legacy_callers(self):
        self.q[1] = 0.3
        self.driver.start()
        self.driver.shutdown()
        self.sdk.enable_all.assert_called_once_with()
        self.sdk.disable_all.assert_called_once_with()

    def test_refuse_gripper_config_before_connect(self):
        self.sdk.has_gripper = True
        with self.assertRaisesRegex(ValueError, "arm-only"):
            drivers.RealRebotDriver()
        self.sdk.connect.assert_not_called()


@unittest.skipUnless(sys.platform.startswith("linux") and drivers.spec.ARM == "dm"
                     and importlib.util.find_spec("motorbridge") is not None
                     and (drivers.spec.SDK_ROOT / "reBotArm_control_py/actuator/rebotarm.py").is_file(),
                     "needs Linux, REBOT_ARM=dm and the installed SDK with MotorBridge")
class DMSerialReopenTest(unittest.TestCase):
    def test_sdk_reopens_same_pty_after_prepare_without_writing(self):
        # A real MotorBridge serial controller and six native motor handles.
        # Only the feedback values are simulated. Always redirect the SDK to our PTY.
        from motorbridge import Controller

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        path = os.ttyname(slave)
        self.assertTrue(path.startswith("/dev/pts/"))
        driver = drivers.RealRebotDriver()
        robot = driver.robot

        def factory(vendor):
            return Controller.from_dm_serial(path, 921600)

        with patch.object(robot, "_make_controller", side_effect=factory) as make, \
                patch.object(drivers, "read_motor_angles", side_effect=[
                    (np.zeros(6), []), (np.full(6, 0.2), []), (np.zeros(6), [])]), \
                patch.object(robot.arm, "mode_mit") as mode, patch.object(robot, "enable_all") as enable:
            driver.prepare()
            # Follow the post-confirmation connection path up to the second pose check.
            with self.assertRaisesRegex(RuntimeError, "zero pose"):
                driver.start(zero_tol=0.15)
            driver.prepare()
            self.assertEqual(make.call_count, 3)
            mode.assert_not_called()
            enable.assert_not_called()
            self.assertFalse(select.select([master], [], [], 0)[0], "unexpected serial bytes")


if __name__ == "__main__":
    unittest.main()
