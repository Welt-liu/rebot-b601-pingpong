"""Offline usbmon records only. No real serial or USB access."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import dm_usb_probe as probe

DEV = dict(port="1-9", bus=1, address=15, bulk={"out":5, "in":132})


def header(kind=220):
    return struct.pack("<IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 262144, kind)


def packet(us, tag, event, ep, data=b"", length=None, status=0, device=15, kind=220):
    n = len(data) if length is None else length
    h = struct.pack("<QcBBBHBBqiiII", tag, event, 3, ep, device, 1, 0, 0 if data else 62,
                    1, us, status, n, len(data))
    content = h.ljust(64 if kind==220 else 48, b"\0") + data
    return struct.pack("<IIII", 1, us, len(content), len(content)) + content


# Example J1 and J2 records from the 2026-12-01 disabled-state capture.
Q1 = bytes.fromhex("55aa1e03010000000a00000000ff070000000800000100cc000000000000")
Q2 = Q1[:21]+bytes([2])+Q1[22:]
R1 = bytes.fromhex("aa110811000000017f1c7ff8031c1a55")
R2 = bytes.fromhex("aa110812000000027fdc7ff8021b1955")


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"device.json").write_text(json.dumps(DEV))
        (self.root/"feedback.csv").write_text(
            "result,J1_parsed,J2_parsed,J3_parsed,J4_parsed,J5_parsed,J6_parsed\nok,1,1,0,0,0,0\n")
        (self.root/"tcpdump.log").write_text("0 packets dropped by kernel\n")

    def review(self, trace):
        (self.root/"usb.pcap").write_bytes(trace)
        with contextlib.redirect_stdout(io.StringIO()):
            return probe.analyze(self.root)

    def test_split_merged_error_and_counter_windows(self):
        trace = header()
        for i, block in enumerate([Q1+Q2, Q1[:17], Q1[17:], Q2, Q1+Q2]):
            t = i*1000
            trace += packet(t, 1, b"S", 5, block, status=-115)
            trace += packet(t+20, 1, b"C", 5, length=len(block))
            if i == 0:
                trace += packet(t+80, 2, b"C", 132, R1[:8])
                trace += packet(t+90, 3, b"C", 132, R1[8:]+R2)
        trace += packet(5000, 4, b"C", 132, status=-71)
        a = self.review(trace)
        self.assertEqual(a["queries"], [3,3,0,0,0,0])
        self.assertEqual(a["usb_states"], [1,1,0,0,0,0])
        self.assertEqual(a["sdk_parsed"], a["usb_states"])
        self.assertEqual(a["errors"], {"IN C -71":1})
        self.assertEqual(a["windows"], {"60":2,"split":1,"30":1})
        self.assertEqual(a["empty_windows"], {"split":1,"30":1})
        self.assertEqual(a["out_completed"], {60:2, 30:1, 13:1, 17:1})
        self.assertEqual(a["captured_drops"], 0)

    def test_reject_truncation_and_wrong_device(self):
        for p in (packet(0, 1, b"S", 5, Q1, length=60), packet(0, 1, b"C", 132, R1)[:-1],
                  packet(0, 1, b"C", 132, R1, device=20)):
            with self.assertRaises(ValueError):
                self.review(header()+p)

    @unittest.skipUnless(shutil.which("tcpdump"), "tcpdump required for offline filter")
    def test_actual_bpf_limits_data_to_bridge_bulk(self):
        for kind in (189, 220):
            path = self.root/"in.pcap"
            path.write_bytes(header(kind) + packet(0, 1, b"S", 5, Q1, kind=kind)
                             + packet(1, 1, b"C", 132, R1, kind=kind)
                             + packet(2, 2, b"S", 5, Q2, device=33, kind=kind)
                             + packet(3, 3, b"C", 131, R2, kind=kind))
            p = subprocess.run(["tcpdump", "-r", str(path), "-w", "-", probe.capture_filter(DEV)],
                               check=True, capture_output=True)
            self.assertEqual([r[-1] for r in probe.records(io.BytesIO(p.stdout),DEV)], [Q1,R1])

    def test_default_info_never_records(self):
        with patch.object(probe, "device", return_value=DEV), patch.object(probe, "record") as call, \
                patch.object(sys, "argv", ["dm_usb_probe.py"]), contextlib.redirect_stdout(io.StringIO()):
            probe.main()
            call.assert_not_called()

    def test_passive_is_exclusive_and_timed(self):
        for args in (["0"], ["-1"], ["2", "--read-only-s", "1"],
                     ["2", "--disabled-mit-s", "1"], ["2", "--analyze", "."]):
            with patch.object(sys, "argv", ["probe", "--passive-s", *args]), \
                    patch.object(probe, "device") as device, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    probe.main()
                device.assert_not_called()

    def passive(self, stats="0 packets dropped by kernel", rc=0, early=False):
        self.output = io.StringIO()
        with patch.object(probe, "ROOT", self.root), patch.object(probe, "device", return_value=DEV), \
                patch.object(probe, "check_capture_context"), patch.object(probe.os, "geteuid", return_value=1000), \
                patch.object(probe.subprocess, "run") as setup, patch.object(probe.subprocess, "Popen") as start, \
                patch.object(sys, "argv", ["probe", "--passive-s", "60"]), patch.object(probe.time, "sleep"), \
                patch.dict(sys.modules, {k: None for k in ("read_joints", "dm_monitored", "motorbridge",
                                                          "dm_mit_probe", "dm_usb_frames")}), \
                contextlib.redirect_stdout(self.output):
            def open_capture(cmd, *, stdout, stderr, env):
                self.assertIn("usbmon1", cmd)
                self.assertEqual(cmd[-1], probe.capture_filter(DEV))
                self.assertIn("/usr/bin/timeout", cmd)
                self.assertNotIn("-U", cmd)
                self.assertEqual(env["LC_ALL"], "C")
                stdout.write(header() + packet(1, 1, b"S", 5, Q1, status=-115)
                             + packet(2, 1, b"C", 5, length=30) + packet(3, 2, b"C", 132, status=-71))
                stderr.write(f"listening on usbmon1\n{stats}\n".encode())
                stderr.flush()
                proc = start.return_value
                proc.poll.return_value = None
                proc.wait.side_effect = [rc if early else subprocess.TimeoutExpired(cmd, 60), rc]
                return proc

            start.side_effect = open_capture
            probe.main()
            setup.assert_called_once_with(["sudo", "/usr/sbin/modprobe", "usbmon"], check=True)
            self.assertEqual(start.return_value.wait.call_args_list[0].kwargs, {"timeout":60})
            folder, = (self.root/"logs/bounce").glob("passive_usb_*")
            self.assertEqual({p.name for p in folder.iterdir()}, {"device.json", "usb.pcap", "tcpdump.log"})
            self.assertEqual(json.loads((folder/"device.json").read_text()), dict(DEV, experiment="passive", seconds=60))
            with patch.object(sys, "argv", ["probe", "--analyze", str(folder)]):
                probe.main()
            return json.loads((folder/"summary.json").read_text())

    def test_passive_capture_and_analysis_without_sdk(self):
        result = self.passive()
        self.assertEqual(result["events"], {"OUT S":1, "OUT C":1, "IN C":1})
        self.assertEqual(result["errors"], {"IN C -71":1})
        self.assertEqual(result["captured_drops"], 0)
        self.assertNotIn("mit", result)
        self.assertNotIn("sdk_parsed", result)

    def test_passive_identity_lifetime_and_device(self):
        folder = self.root/"passive_usb_test"
        folder.mkdir()
        (folder/"device.json").write_text(json.dumps(dict(DEV, experiment="passive", seconds=180)))
        (folder/"tcpdump.log").write_text("listening on usbmon1\n")
        with patch.object(probe, "device", return_value=DEV) as device:
            with (folder/"usb.pcap").open("wb") as cap:
                (folder/".recording").write_text(json.dumps(
                    dict(pid=probe.os.getpid(), fd=cap.fileno(), until=probe.time.monotonic()+150)))
                self.assertEqual(probe.active_passive(self.root, 30), folder.name)
                with self.assertRaisesRegex(ValueError, "剩余|仅余"):
                    probe.active_passive(self.root, 170)
                with self.assertRaisesRegex(ValueError, "改变"):
                    probe.active_passive(self.root, 30, expected="passive_usb_old")
                device.return_value = dict(DEV, address=111)
                with self.assertRaises(ValueError):
                    probe.active_passive(self.root, 30)
                device.return_value = DEV
            with self.assertRaises(ValueError):
                probe.active_passive(self.root, 30)

    def test_passive_reports_incomplete_capture(self):
        with self.assertRaisesRegex(RuntimeError, "不完整"):
            self.passive("777 packets dropped by kernel")
        self.assertIn("漏记 777", self.output.getvalue())
        with self.assertRaisesRegex(RuntimeError, "退出未确认"):
            self.passive("")
        with self.assertRaisesRegex(RuntimeError, "异常"):
            self.passive(rc=1)
        with self.assertRaisesRegex(RuntimeError, "未按时退出"):
            self.passive(rc=subprocess.TimeoutExpired("mock capture", 6))
        with self.assertRaisesRegex(RuntimeError, "提前退出"):
            self.passive(early=True)

    def test_vscode_stops_before_starting_capture(self):
        with patch.object(probe.os, "geteuid", return_value=1000), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(Path, "read_text", return_value="vscode (unconfined)\n"), \
                patch.object(probe.subprocess, "run") as sudo:
            with self.assertRaisesRegex(RuntimeError, "AppArmor"):
                probe.record(1, DEV)
            sudo.assert_not_called()

    def test_drops_and_trailing_cancellations(self):
        self.assertIsNone(probe.kernel_drops("tcpdump: listening on usbmon1"))
        self.assertEqual(probe.kernel_drops("1 packet dropped by kernel"), 1)
        cancelled = packet(2, 5, b"C", 132, status=-2)
        a = self.review(header()+cancelled+packet(3, 3, b"C", 132, R1)+cancelled*2)
        self.assertEqual(a["errors"], {"IN C -2":3})
        self.assertEqual(a["trailing_in_cancellations"], 2)

    @patch.object(probe, "check_capture_context", return_value=None)
    def test_failed_capture_does_not_query(self, context):
        sys.path.insert(0, str(probe.ROOT/"real"))
        import read_joints
        import dm_monitored
        with patch.dict(probe.os.environ), patch.object(probe.os, "geteuid", return_value=1000), \
                patch.object(read_joints.spec, "HW_YAML", probe.ROOT/"real/config/rebotarm_dm_arm_only.yaml"), \
                patch.object(probe, "ROOT", self.root), patch.object(dm_monitored, "require_age_abi"), \
                patch.object(probe.subprocess, "run"), patch.object(probe.subprocess, "Popen") as popen, \
                patch.object(read_joints, "feedback_test") as query, contextlib.redirect_stdout(io.StringIO()):
            popen.return_value.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "没有打开串口"):
                probe.record(1, DEV)
            query.assert_not_called()
