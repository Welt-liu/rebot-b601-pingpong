"""Read-only snapshots and analysis of synthetic servo traces."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dm_servo_watch import main, snapshot, watch  # noqa: E402
from dm_vibration_report import analyze_file, read_live, summary  # noqa: E402


class WatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "servo_live.bin"
        self.data = np.zeros((1, 75), dtype="<f8")
        self.data[0, [0, 67, 68]] = (102.0, 10, 1)
        self.data[0, 1:7] = np.nan
        self.data[0, 69:75] = [0.001, 0.8, np.nan, 0.1, 0.2, 0.3]

    def header(self, **metadata):
        self.path.with_suffix(".json").write_text(json.dumps(metadata))

    def test_partial_only_and_single_pose_without_commands(self):
        self.path.write_bytes(b"partial")
        self.assertIn("暂无完整样本", snapshot(self.path))
        self.assertEqual(analyze_file(self.path)["rows"], 0)
        self.path.write_bytes(self.data.tobytes() + b"xy")
        self.header(format="<75d", complete=False)
        os.utime(self.path, (1, 1))
        before = self.path.read_bytes()
        buf = io.StringIO()
        with patch.object(sys, "argv", ["watch", "--file", str(self.path)]), contextlib.redirect_stdout(buf):
            main()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(list(self.path.parent.iterdir())), 2)
        for message in ("before_enable", "已过期", "未写完", "800.0", "缺少", "150 ms", "—"):
            self.assertIn(message, buf.getvalue())
        report = analyze_file(self.path)
        self.assertEqual((report["rows"], report["invalid_rows"], report["no_command_rows"]), (1, 0, 1))
        self.assertEqual(report["age_missing_rows"], 1)
        self.assertEqual(report["max_age_ms"], 150)
        self.assertEqual(report["age_over_limit_rows"], 1)
        json.dumps(report, allow_nan=False)

    def test_fault_in_closed_file_and_directory_latest_only(self):
        self.data[:, 1:67] = np.nan
        self.data[0, 67] = 12
        self.data.tofile(self.path)
        self.header(complete=True, feedback_fault="timeout J2", dropped=4, recorder_error="disk")
        text = snapshot(self.path)
        report = "\n".join(summary(analyze_file(self.path)))
        for s in (text, report):
            for key in ("fault", "timeout J2", "丢帧 4", "disk"):
                self.assertIn(key, s)
        self.assertIn("已关闭", text)
        old = self.path.with_name("z_old_live.bin")
        old.write_bytes(b"old")
        os.utime(old, (1, 1))
        with patch("dm_servo_watch.time.monotonic", side_effect=[0, 0, 10]), patch("dm_servo_watch.time.sleep"):
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                watch(self.path.parent, 1)
        self.assertIn("timeout J2", buf.getvalue())
        self.assertNotIn(old.name, buf.getvalue())

    def test_disable_error_is_distinct_from_initial_fault(self):
        self.data.tofile(self.path)
        self.header(complete=True, feedback_fault="run / stale DM feedback", disabled_confirmed=False,
                    stop={"confirm_error": "等待新反馈 J1, J2, J3, J4, J5, J6"})
        text = snapshot(self.path)
        self.assertIn("run / stale DM feedback", text)
        self.assertIn("失能确认失败，等待新反馈 J1, J2, J3, J4, J5, J6", text)

    def test_profile_age_and_recent_j4_motion(self):
        data = np.repeat(self.data, 30, axis=0)
        data[:, 0] += np.arange(30) * .005
        data[:, 1:7] = 0
        data[:, 10] = np.radians(np.arange(30) % 2)
        data[:, 69:] = .0001
        data[-1, 72] = .021
        data.tofile(self.path)
        self.header(max_age_s=.02, kp=[50, 150, 150, 30, 50, 50], kd=[3, 5, 5, 2, 4, 4])
        text = snapshot(self.path)
        for key in ("超过 20 ms", "Kp=30 Kd=2", "反馈 1.000°"):
            self.assertIn(key, text)
        self.assertIn("J5 Kp=50 Kd=4", text)
        self.header(max_age_s=.02, kp=[50, 150, 150, 30, 40, 40], kd=[3, 5, 5, 2, 3, 3])
        self.assertIn("J5 Kp=40 Kd=3，J6 Kp=40 Kd=3", snapshot(self.path))
        self.assertEqual(analyze_file(self.path)["age_over_limit_rows"], 1)

    def test_identical_positions_new_frames_do_not_count_as_frozen(self):
        data = np.zeros((201, 75), dtype="<f8")
        data[:, 0] = 123 + np.arange(201) * .005
        data[:, 69:] = .001
        data.tofile(self.path)
        self.header(max_age_s=.02)
        self.assertIn("均有新解码", snapshot(self.path))
        self.assertFalse(analyze_file(self.path)["freezes"])
        data[:, 72] = np.arange(201) * .005 + .001
        data.tofile(self.path)
        self.assertEqual(len(analyze_file(self.path)["freezes"]), 1)

    def test_bounded_tail_and_old_header(self):
        data = np.repeat(self.data, 800, axis=0)
        data[:, 0] += np.arange(len(data)) * 0.005
        data[:, 68] = np.arange(len(data))
        data[-1, 67] = 13
        data.tofile(self.path)
        self.assertEqual(read_live(self.path, limit=600)[0][0, 68], 200)
        text = snapshot(self.path)
        self.assertIn("disable", text)
        self.assertIn("全组反馈同值", text)
        self.assertFalse(analyze_file(self.path)["holds"])
        data[:, :69].tofile(self.path)
        self.header(format="<69d", complete=True)
        self.assertEqual(analyze_file(self.path)["rows"], 800)
        self.assertIn("缺少有效 SDK 解码年龄", snapshot(self.path))


if __name__ == "__main__":
    unittest.main()
