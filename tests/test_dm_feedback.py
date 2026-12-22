"""Exercise the active MotorBridge library using only a private os.openpty()."""
from contextlib import contextmanager
import json
from threading import Event, Thread
import os
from pathlib import Path
import select
import sys
import tempfile
import time
import tty
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dm_feedback import DMFeedback  # noqa: E402

try:
    from motorbridge import Controller
    from motorbridge.abi import get_abi
except ImportError:
    Controller = None

HAS_AGE = Controller is not None and hasattr(get_abi().lib, "rebot_dm_state_age")


@contextmanager
def mit_responder(master, *, missing=(), drop_after=0, on_query=None, on_mit=None):
    """Reply once per MIT frame, withholding selected axes after drop_after cycles."""
    stop, wire, errors = Event(), [], []

    def respond():
        buf = bytearray()
        mit_count = 0
        try:
            while True:
                if not select.select([master], [], [], .005)[0]:
                    if stop.is_set():
                        break
                    continue
                buf.extend(os.read(master, 4096))
                while len(buf) >= 30:
                    tx = bytes(buf[:30])
                    del buf[:30]
                    if int.from_bytes(tx[13:17], "little") == 2047:
                        j = tx[21]
                        if (j not in missing or tx[21:29] != bytes([j, 0, 204, 0, 0, 0, 0, 0])
                                or mit_count % 6):
                            raise AssertionError(f"unexpected supplemental query {tx.hex()}")
                        rx = on_query(j) if on_query else b""
                        wire.append((tx, rx))
                        if rx:
                            os.write(master, rx)
                        continue
                    cycle, axis = divmod(mit_count, 6)
                    mit_count += 1
                    j = axis + 1
                    if (tx[:4] != b"\x55\xaa\x1e\x03" or tx[18] != 8 or
                            int.from_bytes(tx[13:17], "little") != j or tx[21:28] == b"\xff"*7):
                        raise AssertionError(f"Expected J{j} MIT, got {tx.hex()}")
                    # Hold position constant. A changing synthetic rotor byte identifies
                    # the exact generation copied into the production trace.
                    data = bytes([0x10 | j, 0x80, 0, 0x80, 0, 0x80, 30, 32 + cycle % 8])
                    rx = b"\xaa\x11\x08" + (16+j).to_bytes(4, "little") + data + b"\x55"
                    if on_mit:
                        rx = on_mit(cycle, j, rx)
                    elif cycle >= drop_after and j in missing:
                        rx = b""
                    wire.append((tx, rx))
                    if not rx:
                        continue
                    if j == 6:
                        time.sleep(.0005)  # last axis arrives after the immediate poll
                    if os.write(master, rx) != len(rx):
                        raise AssertionError("short PTY write")
            if buf:
                raise AssertionError(f"incomplete MIT frame {buf.hex()}")
        except BaseException as exc:
            errors.append(exc)

    responder = Thread(target=respond, daemon=True)
    responder.start()
    try:
        yield wire
    finally:
        stop.set()
        responder.join(1)
        if responder.is_alive():
            raise AssertionError("PTY responder did not stop")
        if errors:
            raise errors[0]


@unittest.skipUnless(Controller is not None and hasattr(os, "openpty"), "requires MotorBridge and a PTY")
class DMFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.master, slave = os.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, slave)
        tty.setraw(slave)
        path = os.ttyname(slave)
        self.assertTrue(path.startswith("/dev/pts/"))
        self.ctrl = Controller.from_dm_serial(path, 921600)
        self.addCleanup(self.ctrl.close)
        joints = [SimpleNamespace(name=f"joint{i}", motor_id=i, feedback_id=16+i, vendor="damiao")
                  for i in range(1, 7)]
        motors = {}
        for j in joints:
            model = "4340P" if j.motor_id <= 3 else "4310"
            motor = self.ctrl.add_damiao_motor(j.motor_id, j.feedback_id, model)
            self.addCleanup(motor.close)
            motors[j.name] = motor
        self.addCleanup(self.ctrl.close_bus)
        self.robot = SimpleNamespace(_motor_map=motors, _all_joints=joints)
        self.reader = DMFeedback.if_available(self.robot)

    def feed(self, *, absent=None, fault=None):
        # Synthetic replies only. No SDK transmit calls.
        for i in range(1, 7):
            if i == absent:
                continue
            status = 13 if i == fault else 1
            data = bytes([(status << 4) | i, 0x80, 0, 0x80, 0, 0x80, 30, 31])
            frame = b"\xaa\x11\x08" + (16+i).to_bytes(4, "little") + data + b"\x55"
            self.assertEqual(os.write(self.master, frame), 16)
        deadline = time.perf_counter() + 1.
        while time.perf_counter() < deadline:
            self.ctrl.poll_feedback_once()
            try:
                states, ages = self.reader.snapshot()
            except RuntimeError as e:
                if "missing DM status" not in str(e):
                    raise
            else:
                if all(age < .06 for i, age in enumerate(ages, 1) if i != absent):
                    if fault is None or states[fault - 1].status_code == 13:
                        return
            time.sleep(.001)
        self.fail("PTY did not deliver the expected feedback")

    def test_plain_abi_is_explicitly_unsupported(self):
        if HAS_AGE:
            self.assertIsInstance(self.reader, DMFeedback)
        else:
            self.assertIsNone(self.reader)
            with self.assertRaisesRegex(RuntimeError, "lacks rebot_dm_state_age"):
                DMFeedback(self.robot)

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_missing_and_invalid_status(self):
        with self.assertRaisesRegex(RuntimeError, "missing DM status"):
            self.reader.snapshot()
        self.feed(fault=4)
        with self.assertRaisesRegex(RuntimeError, "joint4 DM status 0xD"):
            self.reader.check(.1)
        with self.assertRaises(ValueError):
            self.reader.check(float("nan"))

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_same_value_new_frame_is_fresh_and_one_missing_axis_is_stale(self):
        self.feed()
        first, _ = self.reader.check(.1)
        time.sleep(.12)
        self.feed(absent=4)
        with self.assertRaisesRegex(RuntimeError, "stale DM feedback: joint4 [0-9.]+ ms$"):
            self.reader.check(.1)
        self.feed()
        latest, _ = self.reader.check(.1)
        self.assertEqual([s.pos for s in first], [s.pos for s in latest])
        self.assertEqual([s.torq for s in first], [s.torq for s in latest])
        self.assertFalse(select.select([self.master], [], [], 0)[0])

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_full_freeze_visible_despite_valid_cached_state(self):
        self.feed()
        self.reader.check(.1)
        time.sleep(.12)
        self.assertTrue(all(m.get_state().status_code == 1 for m in self.robot._motor_map.values()))
        with self.assertRaisesRegex(RuntimeError, "stale DM feedback: joint1 .*joint6"):
            self.reader.check(.1)

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_j4_packet_and_fault_suppression_on_private_pty(self):
        self.check_profile_on_pty(j56=False)

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_j56_packet_and_stale_feedback_on_private_pty(self):
        self.check_profile_on_pty(j56=True)

    def check_profile_on_pty(self, *, j56):
        import drivers
        import dm_monitored as dm
        if drivers.spec.ARM != "dm":
            self.skipTest("requires REBOT_ARM=dm")
        self.robot.has_gripper = False
        self.robot._ctrl_map = {"damiao": self.ctrl}
        if j56:
            from deploy_bounce import dm_experiment_gains
            kp, kd = dm_experiment_gains(j56_p40_d3=True)
        else:
            kp = drivers.spec.MIT_KP.copy()
            kd = drivers.spec.MIT_KD.copy()
            kp[3], kd[3] = 30., 2.
        expected_kp = [50, 150, 150, 30] + [40 if j56 else 50]*2
        expected_kd = [3, 5, 5, 2] + [3 if j56 else 4]*2
        with patch.object(drivers, "_load_sdk_rebotarm_class", return_value=lambda _: self.robot):
            arm = dm.MonitoredDM(kp=kp, kd=kd)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trace = Path(tmp.name) / "trace.bin"
        arm.open_trace(trace)
        self.addCleanup(lambda: arm.trace.close() if arm.trace.thread.is_alive() else None)
        arm.reader = self.reader
        arm._q = arm._sent = arm._target = drivers.spec.REST_JOINT_POS.copy()
        for phase in ("entry", "run", "fold"):
            arm.mark(phase)
            with mit_responder(self.master) as wire:
                if phase == "entry":
                    self.feed()
                arm._t = time.perf_counter()
                arm._loop(self.robot, .005)
            self.assertIsNone(arm.fault)
            tx = b"".join(t for t, _ in wire)
            self.assertEqual(len(tx), 6 * 30)
            ids = [int.from_bytes(tx[i+13:i+17], "little") for i in range(0, len(tx), 30)]
            self.assertEqual(ids, list(range(1, 7)))
            for i, (p, d) in enumerate(zip(expected_kp, expected_kd)):
                packet = tx[i*30+21:i*30+29]
                self.assertEqual(((packet[3] & 15) << 8) | packet[4], p*4095//500)
                self.assertEqual((packet[5] << 4) | (packet[6] >> 4), d*4095//5)
        if j56:
            time.sleep(.08)
            self.feed(absent=6)
        else:
            self.feed(fault=4)
        arm._t = time.perf_counter()
        arm._loop(self.robot, .005)
        self.assertIn("stale DM feedback: joint6" if j56 else "0xD", arm.fault)
        self.feed()
        arm._loop(self.robot, .005)
        self.assertFalse(select.select([self.master], [], [], .01)[0])
        arm.close_trace(trace.with_suffix(".npz"))
        meta = json.loads(trace.with_suffix(".json").read_text())
        self.assertEqual(meta["feedback_fault"], arm.fault)
        self.assertEqual(meta["servo_feedback"], "mit_demand")
        self.assertEqual(meta["mit_queries_returned"], 0)
        self.assertEqual((meta["mit_calls_returned"], meta["mit_rounds_complete"]), (18, 3))
        self.assertEqual(meta["tx_gap_us_env"], os.environ.get("MOTORBRIDGE_TX_GAP_US"))
        self.assertEqual(meta["kp"], expected_kp)
        self.assertEqual(meta["kd"], expected_kd)
        with np.load(trace.with_suffix(".npz")) as log:
            np.testing.assert_array_equal(log["kp"], expected_kp)
            np.testing.assert_array_equal(log["kd"], expected_kd)
            self.assertEqual([dm.PHASES[i] for i in log["phase"]], ["entry", "run", "fold"])
            self.assertEqual(log["events"][:, dm.COLUMNS.index("phase")].tolist(), [dm.PHASES.index("fault")])

    @unittest.skipUnless(HAS_AGE, "optional DM state-age ABI missing")
    def test_identity_must_match_config(self):
        self.feed()
        self.robot._all_joints[1].feedback_id = 0x77
        with self.assertRaisesRegex(RuntimeError, "joint2 DM feedback ID mismatch"):
            self.reader.check(.1)


if __name__ == "__main__":
    unittest.main()
