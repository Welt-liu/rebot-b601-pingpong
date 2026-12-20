"""Synthetic DM servo traces only."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dm_vibration_report import analyze_file, analyze_loop  # noqa: E402


def fixture():
    loop = np.zeros((600, 25))
    t = np.arange(len(loop)) * 0.005
    loop[:, 0] = 1e4 + t + 0.0003 * np.cos(t * 46)
    loop[:, 13] = np.arange(len(loop)) % 5 * 0.01
    return loop


class VibrationTests(unittest.TestCase):
    def test_periodic_joint_with_jitter_drift_and_torque(self):
        loop = fixture()
        t = loop[:, 0] - loop[0, 0]
        wave = np.sin(2 * np.pi * 50.4 * t)
        loop[:, 10] = np.radians(0.2 * wave + 0.3 * t)
        loop[:, 16] = -0.6 * wave
        loop[:, 7] = np.radians(3 * np.exp(-15 * t))  # one settling transient
        loop[240:, 8] = np.radians(1)  # single step
        loop[:, 9] = np.radians(0.011 * np.sign(wave))
        peaks = analyze_loop(loop)["holds"][0]["peaks"]
        self.assertEqual([i for i, p in enumerate(peaks) if p], [3])
        self.assertAlmostEqual(peaks[3]["hz"], 50.4, delta=0.25)
        self.assertAlmostEqual(peaks[3]["pp_deg"], 0.4, delta=0.01)
        self.assertAlmostEqual(peaks[3]["torque_pp_nm"], 1.2, delta=0.02)
        self.assertGreater(peaks[3]["fit"], 0.95)

    def test_frozen_feedback_even_while_sent_changes(self):
        loop = fixture()
        loop[200:400, 7:] = loop[200, 7:]
        loop[200:400, 2] = np.linspace(0, 0.8, 200)
        report = analyze_loop(loop)
        self.assertEqual(len(report["holds"]), 2)
        freeze, = report["freezes"]
        # The next sample's torque also happens to equal that of row 200.
        self.assertAlmostEqual(freeze["duration_s"], 1, delta=0.01)
        self.assertLess(report["holds"][0]["end_s"], freeze["start_s"])
        self.assertGreater(report["holds"][1]["start_s"], freeze["end_s"])
        loop[:, 7:] = loop[0, 7:]
        report = analyze_loop(loop)
        self.assertEqual(report["freezes"][0]["rows"], len(loop))
        self.assertFalse(report["holds"])

    def test_no_freeze_from_positions_alone_or_across_gaps(self):
        loop = fixture()
        loop[200:, 0] += 0.25
        loop[400, 13] = np.nan
        r = analyze_loop(loop)
        self.assertEqual((r["gap_count"], r["invalid_rows"]), (1, 1))
        self.assertEqual(len(r["holds"]), 3)
        self.assertFalse(r["freezes"])
        self.assertFalse(analyze_loop(loop[:, :13])["freeze_check"])
        loop[:, 1] = np.arange(600) * 0.001
        self.assertFalse(analyze_loop(loop)["holds"])

    def test_historical_npz_and_live_snapshot_with_partial_last_row(self):
        loop = fixture()
        live = np.zeros((len(loop), 75), dtype="<f8")
        live[:, :25] = loop
        live[:300, 67], live[300:, 67] = 4, 5
        live[:, 68] = np.arange(len(loop))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old_servo.npz"
            np.savez(path, loop=loop, marks=np.array([["setup", 0]], dtype=object))
            old = analyze_file(path)
            path = path.with_name("new_live.bin")
            path.write_bytes(live.tobytes() + b"partial row")
            new = analyze_file(path)
        self.assertEqual(new["trailing_bytes"], 11)
        self.assertEqual(new["holds"][0].pop("phases"), ["稳定", "等球"])
        self.assertEqual(new["holds"], old["holds"])
        json.dumps(new, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
