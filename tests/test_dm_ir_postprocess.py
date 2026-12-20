"""Offline reconstruction from closed DM recordings. No camera or robot required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

import dm_ir_replay as replay


class PostprocessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.config = dict(
            rotation=[[1, 0, 0], [0, 0, -1], [0, 1, 0]], translation=[0, .1, 1],
            intrinsics=[400, 400, 80, 48, .05], face=[0, 0, 0], shape=[96, 160],
            box=dict(g_lo=95, g_hi=255, r_ref=9), roi=[[30, 5, 125, 90], [10, 5, 105, 90]],
            board_mode="observe",
        )
        empty = np.full((2, 96, 160), 32, np.uint8)
        ball = empty.copy()
        for i, eye in enumerate(ball):
            cv2.circle(eye, (80 - 20*i, 48), 8, 160, -1)
            cv2.circle(eye, (140, 48), 8, 160, -1)  # outside the recorded ROI
        np.save(self.folder / "ball.npy", ball)
        np.save(self.folder / "empty_1.npy", empty)
        np.save(self.folder / "empty_2.npy", ball)
        np.save(self.folder / "missing.npy", [empty[0], ball[1]])

    def row(self, n, *, empty=1, missing=False):
        present = not missing and empty != 2
        row = dict(seq=n, frame_l=n+100, frame_r=n+100, t_meas=n/90, empty=empty,
                   image="missing.npy" if missing else "ball.npy", live_left=int(present),
                   live_right=1 if present else None, in_volume=int(present),
                   result="valid" if present else "no_left", t_ball_sent=None, points=[])
        if present:
            row.update(t_ball_sent=n/90+.005, final_xyz_m=[0, 0, .1],
                       points=[[[0, 0, .1], 80, 48, 8]])
        return row

    def write(self, rows):
        (self.folder / "config.json").write_text(json.dumps(self.config))
        (self.folder / "summary.json").write_text(json.dumps({"saved": len(rows)}))
        (self.folder / "live.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def frames(self):
        return [json.loads(s) for s in (self.folder / "frames.jsonl").read_text().splitlines()]

    def test_original_observations_and_independent_right_eye(self):
        rows = [self.row(i) for i in range(10)]
        rows += [self.row(10, missing=True), self.row(11, empty=2), self.row(12, empty=0)]
        self.write(rows)
        originals = {p: p.read_bytes() for p in self.folder.iterdir()}
        with patch.object(replay.stream.IrBallLocator, "locate", side_effect=AssertionError):
            report = replay.postprocess(self.folder)
        self.assertEqual(report["saved"], 13)
        self.assertEqual(report["results"], {"valid": 11, "no_left": 2})
        self.assertEqual(report["differing_in_volume"], 0)
        self.assertEqual(sum(report["board"].values()), 13)
        self.assertEqual(report, json.loads((self.folder / "diagnostics.summary.json").read_text()))
        frames = self.frames()
        for live, f in zip(rows, frames, strict=True):
            self.assertTrue(f["offline"])
            self.assertEqual({k: f[k] for k in live}, live)
            self.assertNotIn("t_arc_done", f)
            self.assertNotIn("t_board_done", f)
            self.assertGreaterEqual(f["arc_ms"], 0)
        self.assertEqual(frames[0]["pairs"][0]["disp_px"], 20)
        self.assertEqual(frames[0]["board"]["pair_count"], 1)
        self.assertTrue(frames[0]["left"][0]["contour"])
        self.assertTrue(frames[10]["right"][0]["contour"])
        self.assertEqual(frames[10]["arc"]["reason"], "left_arc")
        self.assertEqual(frames[11]["arc"]["reason"], "no_recent_track")
        self.assertEqual(frames[11]["stages"][0]["foreground_pixels"], 0)
        with patch.object(replay, "read_pair", side_effect=AssertionError):
            self.assertEqual(replay.postprocess(self.folder), report)
        for path, data in originals.items():
            self.assertEqual(path.read_bytes(), data)

    def test_sequence_gap_and_board_disabled(self):
        self.config["board_mode"] = "off"
        self.write([self.row(i) for i in range(10)] + [self.row(11, missing=True)])
        report = replay.postprocess(self.folder)
        last = self.frames()[-1]
        self.assertEqual(last["arc"]["reason"], "no_recent_track")
        self.assertNotIn("board", last)
        self.assertFalse(report["board"])
        self.assertEqual(report["arc_r_px"], [7, 12])

    def test_joint_radius_survives_gap_and_background_change(self):
        self.config.update(calibration_sha256=replay.stream.DM_JOINT_SHA, board_mode="off")
        self.write([self.row(0), self.row(2), self.row(3, empty=2)])
        report = replay.postprocess(self.folder)
        # fx=400, depth=1 +/- 0.105 m. The new range follows geometry, even after a reset.
        self.assertEqual(report["arc_r_px"], [7, 9])
        self.assertEqual(report["differing_in_volume"], 0)

    def test_interrupted_pass_and_existing_archive(self):
        self.write([self.row(0), dict(self.row(1), image="lost.npy")])
        with self.assertRaises(FileNotFoundError):
            replay.postprocess(self.folder)
        self.assertFalse((self.folder / "frames.jsonl").exists())
        self.assertFalse((self.folder / "diagnostics.summary.json").exists())
        archive = self.folder / "frames.jsonl"
        archive.write_text("old recording")
        with self.assertRaises(FileExistsError):
            replay.postprocess(self.folder)
        self.assertEqual(archive.read_text(), "old recording")


if __name__ == "__main__":
    unittest.main()
