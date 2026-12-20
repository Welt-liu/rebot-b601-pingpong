"""Analytic trajectory and file alignment checks. No camera or SDK."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"real")]
import dm_contact_report as cr
from dm_telemetry import COLUMNS


def samples(t, p, vin, vout):
    xyz = p + t[:, None]*np.where((t < 0)[:, None], vin, vout) + .5*t[:, None]**2*cr.G
    return np.c_[t, np.arange(len(t)), xyz]


def pose(t):
    s, c = np.sin(2*t), np.cos(2*t)
    return np.array([[c, 0, s, .04*t],[0, 1, 0, -.02*t],[-s, 0, c, .3*t],[0, 0, 0, 1.]])


@unittest.skipUnless(cr.spec.ARM == "dm", "requires DM configuration")
class ContactTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(-.105, .26, .01)
        self.pts = samples(t, np.array([.05, 0., cr.R]), [.1, .05, -1.8], [.2, -.1, 1.6])

    def test_fit_surface_rotation_and_drift(self):
        rows = cr.detect(self.pts, -.08, .25, pose)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["status"], "supported")
        self.assertAlmostEqual(r["t_contact"], 0)
        self.assertAlmostEqual(r["normal_z"], 1)
        self.assertAlmostEqual(r["surface_v_z"], .2, places=4)
        self.assertAlmostEqual(r["rotation_normal"], -.1, places=4)
        self.assertAlmostEqual(r["normal_in"], -2., places=4)
        self.assertAlmostEqual(r["normal_out"], 1.4, places=4)
        self.assertAlmostEqual(r["dv_normal_z"], 3.4)
        self.assertAlmostEqual(r["dv_tangent_y"], -.15)
        cr.drift(r, self.pts, .25, pose)
        self.assertAlmostEqual(r["relative_shift_mm_x"], (.2-.04)*80)
        self.assertAlmostEqual(r["relative_shift_mm_y"], (-.1+.02)*80)
        cr.apex(r, self.pts, .25, pose)
        self.assertAlmostEqual(r["t_apex"], 1.6/9.59)
        self.assertAlmostEqual(r["apex_mm"], 1000*(1.6**2/2-.3*1.6)/9.59)
        s = cr.summarise(rows, [{}], 0)
        self.assertEqual(s["relative_pos_x_neg_y"], 1)
        self.assertEqual(s["supported_hits"], 1)

    def test_missing_and_non_contacts_are_not_supported(self):
        for keep, fn, reason in [(abs(self.pts[:, 0])>.06, pose, "long_gap"),
                                 (self.pts[:, 0]<1, lambda t: None, "feedback_gap")]:
            rows = cr.detect(self.pts[keep], -.08, .25, fn)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "uncertain")
            self.assertIn(reason, rows[0]["reason"])
        high = self.pts.copy()
        high[:, 4] += .06
        self.assertIn("height_mismatch", cr.detect(high, -.08, .25, pose)[0]["reason"])
        low = self.pts.copy()
        low[:, 2] += .08
        self.assertIn("near_or_beyond_edge", cr.detect(low, -.08, .25, pose)[0]["reason"])
        self.assertFalse(cr.detect(self.pts[self.pts[:, 0]<0], -.08, .25, pose))

    def test_joined_report_excludes_arc_and_does_not_invent_apex(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            controller = "bounce_real_run_example_vision"
            base = controller.removesuffix("_vision")
            d = [0, 0, 0, -4.033, 0, 1.0543]
            home = cr.spec.BOUNCE.DEFAULT_JOINT_POS
            T = cr.CHAIN.fk(home)
            # Host wall times 999.8 to 1000.3, with a distinct motor time base.
            times = np.arange(4.8, 5.30, .005)
            trace = np.zeros((len(times), len(COLUMNS)), dtype="<f8")
            trace[:, 0] = times
            trace[:, 7:13] = home-np.radians(d)
            trace.tofile(root/(base+"_live.bin"))
            meta = dict(started=1000.,monotonic=5.,columns=COLUMNS,level_offset_deg=d)
            (root/(base+"_live.json")).write_text(json.dumps(meta))
            (root/(controller+".csv")).write_text(
                "frame,episode,result,t_sense\n,1,run_start,999.94\n,1,ball lost (camera),1000.1\n"
                ",2,run_start,1000.2\n")
            pts = self.pts.copy()
            pts[:, 2:] += T[:3, 3]-[.05, 0, 0]
            with (root/"joined.csv").open("w") as fp, (root/"timing.jsonl").open("w") as timing:
                print("controller,t_meas,frame_l,detector,in_volume,sent_source", file=fp)
                for i, p in enumerate(pts):
                    detector = {9:"not_saved", 10:"no_left"}.get(i, "valid")
                    print(controller,1000+p[0],i,detector,int(i!=10),"arc" if i==10 else "regular",sep=",",file=fp)
                    pos = p[2:].tolist() if i!=10 else [99.,99.,99.]
                    print(json.dumps(dict(t_meas=1000+p[0], frame_l=i, sent_xyz_m=pos)), file=timing)
            summary = cr.report(root, root)
            self.assertEqual(summary["episodes"], 1)
            self.assertEqual(summary["supported_hits"], 1)
            self.assertIsNone(summary["median_apex_mm"])
            with (root/"contacts.csv").open() as fp:
                r = next(csv.DictReader(fp))
            self.assertAlmostEqual(float(r["t_contact"]), 1000)
            self.assertLess(abs(float(r["bottom_gap_mm"])), .1)
            self.assertEqual(r["frame_before"], "9")
            self.assertEqual(r["frame_after"], "11")


if __name__ == "__main__":
    unittest.main()
