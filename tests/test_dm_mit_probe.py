"""MotorBridge on a private PTY and saved/reconstructed usbmon records only."""
import csv
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import select
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import dm_mit_probe as mit
import dm_usb_probe as usb
import test_dm_feedback_probe as fixture
from test_dm_usb_probe import DEV, header, packet


@unittest.skipUnless(fixture.read_joints.spec.ARM == "dm" and fixture.Controller is not None
                     and hasattr(fixture.get_abi().lib, "rebot_dm_serial_counts"), "needs DM counters")
class MITTests(unittest.TestCase):
    def setUp(self):
        self.pty = fixture.ProbeTests()
        self.addCleanup(self.pty.doCleanups)
        self.pty.setUp()  # patches RealRebotDriver to use a fresh /dev/pts/ slave only
        self.root = self.pty.path.parent
        self.wire = []

    def exercise(self, *, seconds=.045, status=0, missing=(), change=False, compare=False, hold=(), drop=(),
                 demand_only=False, prior_j1=False):
        stop = threading.Event()
        errors = []

        def bridge():
            buf = bytearray()
            pending = bytes.fromhex("aa1108110000000180008000801e1f55") if prior_j1 else b""
            try:
                while True:
                    if not select.select([self.pty.master], [], [], .005)[0]:
                        if stop.is_set():
                            break
                        continue
                    buf.extend(os.read(self.pty.master, 4096))
                    while len(buf) >= 30:
                        frame = bytes(buf[:30])
                        del buf[:30]
                        index = len(self.wire)
                        motor_id = int.from_bytes(frame[13:17], "little")
                        j = frame[21] if motor_id == 2047 else motor_id
                        code = status if index < 6 else int(change and j == 3)
                        rx = (bytes([170, 17, 8, 16+j, 0, 0, 0, code*16+j]) +
                              bytes([128, 0, 128, 0, 128, 30, 31 + int(motor_id == 2047), 85]))
                        if (index >= 6 and j in missing) or index in drop:
                            rx = b""
                        if index in hold:
                            pending, rx = pending + rx, b""
                        else:
                            rx, pending = pending + rx, b""
                        self.wire.append((frame, rx))
                        if rx:
                            os.write(self.pty.master, rx)
                self.assertFalse(buf)
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=bridge, daemon=True)
        thread.start()
        try:
            mit.disabled_mit_test(seconds, self.root/"feedback.csv", compare=compare, demand_only=demand_only)
        finally:
            stop.set()
            thread.join(1)
            self.assertFalse(thread.is_alive() or errors, errors)
            self.assertFalse(self.pty.robot._connected)
            for i, (f, _) in enumerate(self.wire):
                motor_id = int.from_bytes(f[13:17], "little")
                j = f[21] if motor_id == 2047 else motor_id
                self.assertIn(j, mit.AXES)
                if not (compare or demand_only) or i < 6:
                    self.assertEqual(motor_id, 2047 if i < 6 else i%6+1)
                    self.assertEqual(j, (6,2,3,4,5,1)[i] if demand_only else i%6+1)
                if motor_id == 2047:
                    self.assertEqual(f[21:29], bytes([j, 0, 204, 0, 0, 0, 0, 0]))
                else:
                    self.assertEqual(f[23:29], bytes.fromhex("7ff0000007ff"))

    def test_demand_isolates_early_j1_then_probes(self):
        self.exercise(demand_only=True, prior_j1=True, hold=(11,))
        with (self.root/"feedback.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[0]["early_J1"], "1")
        self.assertEqual(rows[0]["rx_bytes"], "112")
        self.assertEqual(rows[1]["phase"], "demand")
        self.assertEqual(rows[1]["J6_parsed"], "2")
        self.assertGreaterEqual(float(rows[1]["J6_query_ms"]), 3.)

    def test_probe_withheld_tail_released_only_by_following_request(self):
        # Precheck 0..5, pure 6..11, tail 12..18, demand 19..25.
        self.exercise(compare=True, hold=(17, 24))
        with (self.root/"feedback.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["phase"] for r in rows[:4]], ["precheck", "pure", "tail", "demand"])
        self.assertEqual([r["rx_bytes"] for r in rows[:4]], ["96", "96", "112", "112"])
        self.assertEqual([self.wire[i][0][21] for i in (18, 25)], [1, 6])
        self.assertTrue(all(len(self.wire[i][1]) == 32 for i in (18, 25)))
        self.assertEqual(rows[3]["J6_parsed"], "2")
        self.assertGreaterEqual(float(rows[3]["J6_query_ms"]), 3.)

    def test_probe_ambiguous_single_response_never_advances(self):
        with self.assertRaisesRegex(RuntimeError, "原期限|stale"):
            self.exercise(compare=True, drop=(24,))
        self.assertEqual(len(self.wire), 26)
        self.assertEqual(self.wire[-1][0][21], 6)
        self.assertFalse((self.root/"mit_complete").exists())

    def test_probe_pure_does_not_send_any_query_after_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "原期限|stale"):
            self.exercise(compare=True, hold=(11,))
        self.assertEqual(len(self.wire), 12)

    def analyze(self, wire, drops=0, seconds=None):
        (self.root/"device.json").write_text(json.dumps(dict(DEV, experiment="disabled_mit", seconds=seconds)))
        (self.root/"tcpdump.log").write_text(f"{drops} packets dropped by kernel\n")
        data = bytearray(header())
        for i, (tx, rx) in enumerate(wire):
            t = i*1000
            data += packet(t, 1, b"S", 5, tx, status=-115)
            data += packet(t+50, 1, b"C", 5, length=len(tx))
            if rx:
                data += packet(t+300, 2, b"C", 132, rx)
        (self.root/"usb.pcap").write_bytes(data)
        with redirect_stdout(io.StringIO()) as out:
            result = usb.analyze(self.root)["mit"]
        self.console = out.getvalue()
        return result

    def test_capture_gap_does_not_count_as_missing_sdk_feedback(self):
        self.exercise()
        # Lose an OUT/IN pair in the file, keeping the independently recorded SDK rows.
        report = self.analyze(self.wire[:7] + self.wire[8:], drops=4)
        self.assertFalse(report["verified"] or report["usb_ok"] or report["order_ok"])
        self.assertTrue(report["sdk_verified"])
        self.assertEqual(report["sdk_mit_states"], len(self.wire)-6)
        self.assertEqual(report["tx_frames"], report["sdk_mit_states"]-1)
        self.assertIn("SDK 逐轮收齐", self.console)
        self.assertIn("USB 抓包漏记", self.console)

    def test_end_to_end_and_misleading_totals(self):
        self.exercise()
        result = self.analyze(self.wire)
        self.assertTrue(result["verified"], result)
        self.assertGreaterEqual(result["rounds"], 2)
        self.assertEqual(result["tx_frames"], 6*result["rounds"])
        # Duplicate the penultimate J6 reply, lose the final one. Totals still match.
        wire = self.wire.copy()
        wire[-7] = (wire[-7][0], wire[-7][1]*2)
        wire[-1] = (wire[-1][0], b"")
        report = self.analyze(wire)
        self.assertFalse(report["verified"])
        self.assertEqual((report["empty"][5], report["extra"][5]), (1, 1))
        wire = self.wire.copy()
        wire[-1] = self.wire[5]
        self.assertFalse(self.analyze(wire)["verified"])
        self.assertFalse(self.analyze(self.wire, drops=1)["verified"])
        self.assertFalse(self.analyze(self.wire, seconds=120)["verified"])
        (self.root/"mit_complete").unlink()
        self.assertFalse(self.analyze(self.wire)["verified"])

    def test_enabled_precheck_only_queries(self):
        with self.assertRaises(fixture.FeedbackFault):
            self.exercise(status=1)
        self.assertEqual(len(self.wire), 6)

    def test_unexpected_status_exits(self):
        with self.assertRaisesRegex(RuntimeError, "J3|joint3"):
            self.exercise(change=True)
        self.assertEqual(len(self.wire), 12)

    def test_cache_is_not_a_response(self):
        with self.assertRaisesRegex(fixture.FeedbackFault, "J6"):
            self.exercise(missing=(6,))
        self.assertEqual(len(self.wire), 12)
        with (self.root/"feedback.csv").open() as log:
            self.assertEqual(list(csv.DictReader(log))[-1]["J6_parsed"], "0")
        report = self.analyze(self.wire)
        self.assertTrue(report["order_ok"])
        self.assertEqual(report["empty"], [0]*5+[1])
        self.assertFalse(report["verified"] or report["sdk_verified"])

    def test_all_missing_no_retry(self):
        with self.assertRaises(fixture.FeedbackFault):
            self.exercise(missing=range(1, 7))
        self.assertEqual(len(self.wire), 12)
        self.assertEqual(self.analyze(self.wire)["empty"], [1]*6)
        self.assertEqual(self.analyze(self.wire[:-2])["partial_tx"], 4)

    def test_cancel_before_sudo_and_connect(self):
        with patch.dict(os.environ), patch.object(usb, "check_capture_context"), \
                patch.object(usb.os, "geteuid", return_value=1000), patch.object(sys.stdin, "isatty", return_value=True), \
                patch("builtins.input", return_value="no"), patch.object(usb.subprocess, "run") as sudo, \
                patch.object(self.pty.robot, "connect") as connect:
            usb.record(1, DEV, disabled_mit=True)
            sudo.assert_not_called()
            connect.assert_not_called()
