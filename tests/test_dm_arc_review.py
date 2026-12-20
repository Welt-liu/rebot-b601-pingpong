"""Offline tests using small synthetic joined logs. No camera or motion."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from dm_arc_review import review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = d = Path(tmp.name)
        cfg = dict(rotation=np.eye(3).tolist(), translation=[0,0,0], face=[0,0,1], shape=[96,160],
                   intrinsics=[400,400,80,48,.05], box=dict(g_lo=95,g_hi=255,r_ref=9))
        (d/"config.json").write_text(json.dumps(cfg))
        with (d/"frames.jsonl").open("w") as raw, (d/"joined.csv").open("w") as table:
            w = csv.writer(table)
            w.writerow("image controller run_at_exposure frame_l t_meas in_volume left_frame_gap".split())
            for k in range(11):
                name = f"{k}.npy"
                n = 1 if k == 7 else 2 if k == 8 else 0
                w.writerow([name if k != 9 else "", "arm", 1 if k != 10 else "", k, k, n, 0])
                if k == 9:
                    continue
                arc = dict(reason="left_arc", seed_uv=[80,48])
                if k in (0,1,2,3,4,10):
                    u = 90 if k == 1 else 80
                    arc.update(reason="arc_candidate", left_uv=[u,48], right_uv=[u-20,48],
                               xyz_m=[(u-80)/400,0,1])
                elif n:
                    arc = dict(reason="regular_detection" if n==1 else "ambiguous")
                elif k == 6:
                    arc = dict(reason="no_recent_track")
                frame = dict(frame_l=k,frame_r=k+1,image=name,t_meas=k,in_volume=n,
                             result="no_left" if not n else "valid" if n==1 else "ambiguous",
                             arc=arc,arc_ms=.8,t_arc_done=k+.025)
                raw.write(json.dumps(frame)+"\n")
                np.save(d/name, np.zeros((2,96,160), np.uint8))

    def test_only_regular_misses_no_unreviewed_success(self):
        summary = review(self.folder)
        self.assertEqual(summary["run_regular_zero"], 8)
        self.assertEqual(summary["missing_regular_zero"], 1)
        self.assertEqual(summary["unlabeled"], 7)
        self.assertEqual(summary["candidates_unlabeled"], 5)
        self.assertEqual(summary["candidate_compute_ms"]["median"], .8)
        self.assertAlmostEqual(summary["candidate_exposure_to_writer_done_ms"]["p95"], 25)
        self.assertIsNone(summary["precision"]["fraction"])
        self.assertIsNone(summary["false_positive_absent"]["fraction"])
        self.assertEqual(summary["relative_to_manual_mm"]["n"], 0)

    def test_blind_labels_and_distinct_denominators(self):
        labels = {f"{k}.npy":dict(t_meas=k,label="ball",centers=[[80,48],[60,48]]) for k in (0,1)}
        labels.update({f"{k}.npy":dict(t_meas=k,label="absent") for k in (2,5,6)})
        labels["3.npy"] = dict(t_meas=3,label="unclear")
        (self.folder/"arc_labels.json").write_text(json.dumps(labels))
        counts = review(self.folder)
        self.assertEqual(counts["adjudicable"], 5)
        self.assertEqual(counts["unclear"], 1)
        self.assertEqual(counts["unlabeled"], 1)
        self.assertEqual(counts["precision"]["fraction"], 1/3)
        self.assertEqual(counts["false_discovery"]["fraction"], 2/3)
        self.assertEqual(counts["false_positive_absent"]["fraction"], 1/3)
        self.assertEqual(counts["false_positive_searched_absent"]["fraction"], .5)
        self.assertEqual(counts["relative_to_manual_mm"]["maximum"], 25)
        self.assertEqual(counts["on_ball_mm"]["maximum"], 0)

    def test_label_viewer_click_zoom_and_resume(self):
        def key(_):
            click = gui.setMouseCallback.call_args.args[1]
            for x in (79,220,86):  # left eye then right eye, then left eye 6 px at 6x
                click(cv2.EVENT_LBUTTONDOWN, x, 48, 0, None)
            return next(keys)
        with patch("dm_arc_review.cv2", wraps=cv2) as gui:
            gui.EVENT_LBUTTONDOWN = cv2.EVENT_LBUTTONDOWN
            gui.WINDOW_NORMAL = cv2.WINDOW_NORMAL
            gui.WINDOW_KEEPRATIO = cv2.WINDOW_KEEPRATIO
            for fn in ("namedWindow","resizeWindow","imshow","setMouseCallback","destroyAllWindows"):
                getattr(gui,fn).return_value = None
            for name in ("COLOR_GRAY2BGR","BORDER_CONSTANT","FONT_HERSHEY_SIMPLEX","LINE_AA"):
                setattr(gui,name,getattr(cv2,name))
            gui.getWindowProperty.return_value = 1
            gui.waitKey.side_effect = key
            keys = iter([13, ord("n"), ord("q")])
            first = review(self.folder, interactive=True)
            self.assertEqual(first["unlabeled"], 5)
            self.assertEqual(first["on_ball_mm"]["maximum"],0)
            keys = iter([ord("u"),ord("q")])
            resumed = review(self.folder, interactive=True)
            self.assertEqual(resumed["unlabeled"],4)
            self.assertEqual(resumed["unclear"],1)


if __name__ == "__main__":
    unittest.main()
