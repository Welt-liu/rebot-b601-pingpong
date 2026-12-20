"""Feed small, temporary observation records through the full reporting path."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"real")]
from dm_bounce_compare import compare, group
from deploy_bounce import VISION_COLUMNS


class Groups(unittest.TestCase):
    def test_record_to_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"A"
            folder.mkdir()
            cfg = dict(rotation=np.eye(3).tolist(), translation=[0,0,0], face=[0,0,1], shape=[96,160],
                       intrinsics=[400,400,80,48,.05], box=dict(g_lo=95,g_hi=255,r_ref=9), arc_mode="observe")
            (folder/"config.json").write_text(json.dumps(cfg))
            (folder/"summary.json").write_text('{"missing":0}')
            base = "bounce_real_test"
            with (root/(base+"_vision.csv")).open("w",newline="") as stream:
                w = csv.DictWriter(stream,fieldnames=VISION_COLUMNS)
                w.writeheader()
                for epoch in range(1, 11):
                    w.writerow(dict(episode=epoch, phase="run", t_sense=epoch, result="run_start"))
                    w.writerow(dict(episode=epoch, phase="run", frame=3*epoch, t_exposure=epoch+.01,
                                    t_sense=epoch+.02, result="stereo",gap_ms=70,prior_dx_mm=3,
                                    prior_dy_mm=0, prior_dz_mm=-4))
                    w.writerow(dict(episode=epoch, phase="run", t_sense=epoch+.2, result="time"))
            meta = dict(columns=["monotonic_s"]+[f"J{i}_measured_rad" for i in range(1,7)],
                        started=0, monotonic=0, level_offset_deg=[0]*6, feedback_fault=None,
                        disabled_confirmed=True, mode="run", continuous=True, max_s=None)
            (root/(base+"_live.json")).write_text(json.dumps(meta))
            raw = np.zeros((2,7),dtype="<f8")
            raw[1,0] = 11.
            raw.tofile(root/(base+"_live.bin"))
            with (folder/"timing.jsonl").open("w") as t, (folder/"frames.jsonl").open("w") as f:
                for i in range(1,11):
                    for j in range(3):
                        k = 3*i+j
                        data = dict(frame_l=k,frame_r=k,t_meas=i+.01*(1+j),in_volume=int(j==0),
                                    t_ball_sent=i+.015 if not j else None, sent_source="regular" if not j else "")
                        t.write(json.dumps(dict(**data,frame_seq=k,sent_xyz_m=[0,0,1] if not j else None))+"\n")
                        f.write(json.dumps(dict(**data,seq=k, image=f"{k}.npy", result="no_left" if j else "valid",
                                                arc={"reason":"no_recent_track" if j else "regular_detection"}))+"\n")
            g = group(folder, root)
            self.assertEqual(g["episodes"],10)
            self.assertEqual(g["configuration"]["max_s"],"unlimited")
            self.assertEqual(g["vision"]["gap_abs_z_mm"]["median"],4.)
            self.assertEqual(g["vision"]["prior_xyz_norm_mm"]["median"],5.)
            self.assertEqual(g["vision"]["regular_no_unique"]["fraction"],2/3)
            self.assertIsNone(g["actual_hits"])
            self.assertEqual(g["vision"]["arc_sent"],0)
            with self.assertRaises(ValueError):
                compare(g,g)
            g["configuration"] = {"mode":"run","kp":[1],"max_s":"unlimited"}
            b = dict(g, controller="B", arc_mode="fallback")
            self.assertEqual(compare(g,b)["A"]["episodes"],10)
            b["episodes"] = 13
            self.assertEqual(compare(g,b)["B"]["episodes"],13)
            b["configuration"] = {"mode":"run","kp":[1],"max_s":20}
            with self.assertRaisesRegex(ValueError,"max_s"):
                compare(g,b)
            b["configuration"] = {"mode":"run","kp":[2],"max_s":"unlimited"}
            with self.assertRaisesRegex(ValueError,"kp"):
                compare(g,b)


if __name__ == "__main__":
    unittest.main()
