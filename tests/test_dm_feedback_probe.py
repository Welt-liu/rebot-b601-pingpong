"""Exercise the read-only CLI with the installed DM SDK on a private Linux PTY."""
import csv
import os
from pathlib import Path
import select
import sys
import tempfile
import time
import tty
import unittest
from contextlib import ExitStack
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
import read_joints
from dm_feedback import DMFeedback, FeedbackFault

try:
    from motorbridge import Controller
    from motorbridge.abi import get_abi
except ImportError:
    Controller = None


@unittest.skipUnless(read_joints.spec.ARM == "dm" and Controller is not None
                     and hasattr(get_abi().lib, "rebot_dm_state_age"), "needs DM age ABI")
class ProbeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "probe.csv"
        self.master, slave = os.openpty()
        stack.callback(os.close, self.master)
        stack.callback(os.close, slave)
        tty.setraw(slave)
        port = os.ttyname(slave)
        self.assertTrue(port.startswith("/dev/pts/"))
        driver = read_joints.RealRebotDriver()
        self.robot = driver.robot
        stack.enter_context(patch.object(self.robot, "_make_controller",
                                         side_effect=lambda _: Controller.from_dm_serial(port, 921600)))
        stack.enter_context(patch.object(read_joints, "RealRebotDriver", return_value=driver))
        self.request = read_joints.FeedbackProbe.request

    def replies(self, delay=0, status=0, missing=None, bad_header=None):
        original = self.request

        def send(reader, bus, *, since):
            original(reader, bus, since=since)
            if delay:
                time.sleep(delay)
            for j in range(1, 7):
                if j == missing:
                    continue
                data = bytes([status << 4 | j, 128, 0, 128, 0, 128, 30, 31])
                msg = bytes([170, 17, 8]) + (16+j).to_bytes(4, "little") + data + bytes([0 if j == bad_header else 85])
                os.write(self.master, msg)

        return patch.object(read_joints.FeedbackProbe, "request", send)

    def check_reads(self, count, order=(1, 2, 3, 4, 5, 6)):
        self.assertFalse(self.robot._connected)
        self.assertFalse(self.robot._motor_map or self.robot._ctrl_map)
        tx = bytearray()
        while select.select([self.master], [], [], .01)[0]:
            tx.extend(os.read(self.master, 4096))
        # Exact six MotorBridge 0.5.0 feedback queries, including cleanup traffic.
        queries = b"".join(bytes.fromhex("55aa1e03010000000a00000000ff07000000080000")
                           + bytes([j, 0, 204, 0, 0, 0, 0, 0, 0]) for j in order)
        self.assertEqual(bytes(tx), queries*count)
        with self.path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), count)
        self.assertNotIn(None, rows[0])
        self.assertEqual(rows[0]["query_order"], " ".join(f"J{i}" for i in order))
        return rows

    def test_cli_normal(self):
        with self.replies(), patch.object(read_joints, "ROOT", self.path.parent), \
                patch.object(sys, "argv", ["read_joints.py", "--feedback-test-s", ".02"]):
            read_joints.main()
        self.path, = (self.path.parent / "logs/bounce").glob("feedback_readonly_*.csv")
        with self.path.open() as f:
            count = len(list(csv.DictReader(f)))
        self.assertGreater(count, 1)
        rows = self.check_reads(count)
        self.assertEqual(rows[1]["J6_status"], "0")
        self.assertGreater(float(rows[1]["J6_gap_ms"]), 0)
        self.assertEqual(rows[0]["prev_csv_ms"], "")
        self.assertGreaterEqual(float(rows[1]["prev_sleep_requested_ms"]), 0)
        self.assertGreaterEqual(float(rows[1]["prev_sleep_ms"]), 0)
        if hasattr(get_abi().lib, "rebot_dm_serial_counts"):
            for row in rows:
                self.assertEqual(row["rx_bytes"], "96")
                self.assertEqual(row["bad_candidates"], "0")
                self.assertEqual([row[f"J{i}_parsed"] for i in range(1, 7)], ["1"]*6)

    def test_slow_csv_is_separate_from_waiting_for_motors(self):
        real_writer = csv.writer

        def slow_writer(log):
            writer = real_writer(log)

            class SlowWriter:
                def writerow(self, row):
                    if row[2] == "":  # first sample has no previous interval
                        time.sleep(.030)
                    writer.writerow(row)

            return SlowWriter()

        with self.replies(), patch.dict(os.environ, MOTORBRIDGE_TX_GAP_US="250"), \
                patch.object(read_joints.csv, "writer", slow_writer):
            read_joints.feedback_test(.08, self.path)
        with self.path.open() as f:
            count = len(list(csv.DictReader(f)))
        rows = self.check_reads(count)
        self.assertEqual(rows[1]["tx_gap_us_env"], "250")
        self.assertEqual(rows[0]["result"], "ok")
        self.assertGreaterEqual(float(rows[1]["interval_ms"]), 30.)
        self.assertGreaterEqual(float(rows[1]["prev_csv_ms"]), 30.)
        self.assertEqual(float(rows[1]["prev_sleep_requested_ms"]), 0.)

    def test_swapped_query_missing_j6(self):
        with self.replies(missing=6), self.assertRaises(FeedbackFault):
            read_joints.feedback_test(1, self.path, j6_first=True)
        row = self.check_reads(1, (6, 2, 3, 4, 5, 1))[0]
        self.assertEqual(row["prev_csv_ms"], "")
        self.assertEqual(row["prev_sleep_ms"], "")
        self.assertLess(float(row["J6_query_ms"]), float(row["J1_query_ms"]))
        self.assertEqual([row[f"J{i}_fresh"] for i in range(1, 7)], ["1"]*5+["0"])
        if hasattr(get_abi().lib, "rebot_dm_serial_counts"):
            self.assertEqual(row["rx_bytes"], "80")
            self.assertEqual(row["bad_candidates"], "0")
            self.assertEqual(row["read_errors"], "0")
            self.assertEqual([row[f"J{i}_parsed"] for i in range(1, 7)], ["1"]*5+["0"])

    def test_corrupt_last_frame(self):
        if not hasattr(get_abi().lib, "rebot_dm_serial_counts"):
            self.skipTest("optional serial counters unavailable")
        with self.replies(bad_header=6), self.assertRaises(FeedbackFault):
            read_joints.feedback_test(1, self.path)
        row = self.check_reads(1)[0]
        self.assertEqual(row["rx_bytes"], "96")
        self.assertEqual(row["bad_candidates"], "1")
        self.assertEqual(row["J6_parsed"], "0")
        self.assertEqual(row["J6_fresh"], "0")

    def test_swapped_send_error_names_the_queried_axis(self):
        from motorbridge.core import Motor
        with patch.object(Motor, "request_feedback", side_effect=RuntimeError("write failed")), \
                self.assertRaisesRegex(RuntimeError, "write failed"):
            read_joints.feedback_test(1, self.path, j6_first=True)
        with self.path.open() as f:
            row, = csv.DictReader(f)
        self.assertIn("J6 request_feedback", row["result"])
        self.assertEqual(row["J6_tx_ok"], "0")
        self.assertEqual(row["J1_tx_ok"], "")
        self.assertEqual(row["J1_fresh"], "")
        self.assertFalse(select.select([self.master], [], [], .01)[0])

    def test_30ms_arrival(self):
        with self.replies(.030):
            read_joints.feedback_test(.005, self.path)
        self.assertEqual(self.check_reads(1)[0]["result"], "late")

    def test_silence_stops_without_retry(self):
        with self.assertRaises(FeedbackFault):
            read_joints.feedback_test(1, self.path)
        row = self.check_reads(1)[0]
        self.assertIn("missing DM status", row["result"])
        self.assertGreaterEqual(float(row["wait_ms"]), 60)
        self.assertEqual([row[f"J{i}_tx_ok"] for i in range(1, 7)], ["1"]*6)
        self.assertEqual([row[f"J{i}_fresh"] for i in range(1, 7)], ["0"]*6)

    def test_only_first_joint_missing(self):
        with self.replies(missing=1), self.assertRaises(FeedbackFault):
            read_joints.feedback_test(1, self.path)
        row = self.check_reads(1)[0]
        self.assertEqual([row[f"J{i}_fresh"] for i in range(1, 7)], ["0"]+["1"]*5)

    def test_host_send_error_is_separate_from_no_reply(self):
        from motorbridge.core import Motor
        with patch.object(Motor, "request_feedback", side_effect=RuntimeError("write failed")), \
                self.assertRaisesRegex(RuntimeError, "write failed"):
            read_joints.feedback_test(1, self.path)
        with self.path.open() as f:
            row, = csv.DictReader(f)
        self.assertIn("J1 request_feedback", row["result"])
        self.assertEqual(row["J1_tx_ok"], "0")
        self.assertEqual(row["J2_tx_ok"], "")
        self.assertFalse(self.robot._connected)
        self.assertFalse(select.select([self.master], [], [], .01)[0])

    def test_enabled_is_not_a_pass(self):
        with self.replies(status=1), self.assertRaisesRegex(FeedbackFault, "status=1"):
            read_joints.feedback_test(1, self.path)
        row = self.check_reads(1)[0]
        self.assertEqual([row[f"J{i}_fresh"] for i in range(1, 7)], ["1"]*6)
        self.assertEqual([row[f"J{i}_status"] for i in range(1, 7)], ["1"]*6)

    def test_interrupt_still_closes_readonly(self):
        with patch.object(DMFeedback, "refresh", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            read_joints.feedback_test(1, self.path)
        self.assertFalse(self.robot._connected)
        self.assertFalse(select.select([self.master], [], [], .01)[0])
