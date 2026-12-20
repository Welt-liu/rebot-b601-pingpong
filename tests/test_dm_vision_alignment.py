"""No hardware. Exercise the DM observation path and recording join."""
import csv
import io
import json
import sys
import tempfile
from threading import Lock
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "real"), str(ROOT / "tools")]
import deploy_bounce as db
from dm_monitored import MonitoredDM
from dm_ir_join import join


@unittest.skipUnless(db.spec.ARM == "dm", "requires REBOT_ARM=dm")
class DMVisionTests(unittest.TestCase):
    def setUp(self):
        self.msg = []
        opts = SimpleNamespace(ekf_restitution=.82, ekf_gravity=9.59, meas_sigma_mm=4, ray_sigma_mm=20, policy_arm="dm")
        level = [0., 0., 0., -4.033, 0., 1.0543]
        self.b = db.Bouncer(None, SimpleNamespace(messages=lambda t:self.msg), None, None, db.Model(),
                            dict(yaw_deg=0, t=[0]*3, level_offset_deg=level), opts)
        self.file = io.StringIO()
        self.b.vision_log = csv.writer(self.file)
        self.b.vision_log.writerow(db.VISION_COLUMNS)

    def test_callback_time_and_level_applied_once(self):
        b = self.b
        q = db.HOME.copy()
        q_next = q + np.array([.01, 0, 0, 0, 0, 0])
        samples = [(5., q-b.d), (5.005, q_next-b.d)]
        driver = SimpleNamespace(_vision_q=samples, _lock=Lock(),
                                 trace=SimpleNamespace(meta={"started":1000., "monotonic":5.}))
        b.vision_samples = lambda: MonitoredDM.vision_samples(driver)
        center, R = b.pad_frame(.5*(q+q_next))
        self.msg = [dict(n=22, t=1000.0025, ball_base=center+R[:, 2]*.075, _rx_time=1000.009)]
        b.sense(1000.01, b.paddle_now(q_next, 1000.01), q_next)
        row = list(csv.DictReader(io.StringIO(self.file.getvalue())))[0]
        self.assertEqual(float(row["t_pose"]), 1000.0025)
        self.assertAlmostEqual(float(row["radius_mm"]), 0.)
        self.assertAlmostEqual(float(row["center_height_mm"]), 75.)
        self.assertEqual(row["result"], "stereo")

    def test_feedback_frame_and_gate_by_exposure(self):
        b = self.b
        q0 = db.HOME.copy()
        q1 = q0.copy()
        q1[0] += .08
        b.vision_samples = lambda: [(1.,q0-b.d),(1.02,q1-b.d),(1.04,q1-b.d)]
        c, R = b.pad_frame(.5*(q0+q1))
        now_c, now_R = b.pad_frame(q1)
        tangent = (R.T @ (now_c-c))[:2]
        point = c + R @ np.r_[.090*tangent/np.linalg.norm(tangent), .020]
        self.assertIsNone(b.plausible(point, now_c, now_R))
        self.msg = [dict(n=202, t=1.01, ball_base=point, _rx_time=1.03)]
        b.sense(1.04, b.paddle_now(q1, 1.04),q1)
        row = list(csv.DictReader(io.StringIO(self.file.getvalue())))[0]
        self.assertAlmostEqual(float(row["radius_mm"]),90)
        self.assertAlmostEqual(float(row["center_height_mm"]),20)
        self.assertEqual(row["result"],"beside the face")
        self.assertEqual(row["frame"],"202")
        self.assertEqual(b.n_meas,0)
        self.assertEqual(db.exposure_angles(b.vision_samples(), 0)[0],1)
        self.assertEqual(db.exposure_angles(b.vision_samples(), 3)[0],1.04)

    def test_log_prior_at_exposure_not_filtered_or_repeated_on_rejection(self):
        b = self.b
        c, R = b.pad_frame(db.HOME)
        first = c + .18 * R[:, 2]
        self.msg = [dict(n=10, t=1., ball_base=first)]
        b.sense(1.01, b.paddle_now(db.HOME, 1.01), db.HOME)
        pad = b.paddle_now(db.HOME, 1.09)
        p = b.ekf.query(1.08, b.paddle_fn)[0]
        self.msg = [dict(n=11, t=1.08, ball_base=p + [.001, .002, -.003]),
                    dict(n=12, t=1.085, ball_base=c+R @ [.10,0,.02])]
        b.sense(1.09, pad, db.HOME)
        start, reappeared, beside = csv.DictReader(io.StringIO(self.file.getvalue()))
        self.assertEqual(start["prior_dz_mm"], "")
        self.assertEqual(beside["prior_dz_mm"], "")
        self.assertEqual(beside["result"], "beside the face")
        self.assertAlmostEqual(float(reappeared["gap_ms"]), 80.)
        for axis, expected in zip("xyz", [-1., -2., 3.]):
            self.assertAlmostEqual(float(reappeared[f"prior_d{axis}_mm"]), expected)

    def test_midpoint_with_irregular_dt_and_newest_interval(self):
        b = self.b
        n = np.array([0.,0.,1.])
        last = None
        for t in (0.,.02,.05):
            c = (t*t)*n
            v = 0*n if last is None else (t+last)*n
            b.pad_hist.append((t,c,n,v))
            last = t
        np.testing.assert_allclose(b.paddle_fn(.02).velocity,.04*n)
        np.testing.assert_allclose(b.paddle_fn(.042).velocity,.07*n)
        np.testing.assert_allclose(b.paddle_fn(.035).center,.00145*n)

    def test_no_reflection_after_whole_ball_below_tilted_face(self):
        n = np.array([0.,.6,.8])
        p = db.Paddle(np.array([.4,0.,.3]), n, np.zeros(3))
        for h,hit in [(-.035,False),(.0205,True)]:
            ekf = self.b.new_filter()
            ekf.reset(1.,p.center+h*n,np.eye(3)*1e-4)
            ekf.x[3:] = -n
            query = ekf.query(1.002,p)
            self.assertEqual(query[1] @ n > 0.,hit)
            self.assertEqual(ekf.t,1.)
            x,_,_ = ekf._propagate(ekf.x.copy(),ekf.P.copy(),1.,1.002,p,False)
            np.testing.assert_allclose(x,np.r_[query[0],query[1]],atol=1.e-10)
            self.assertEqual(ekf._impact,hit)
            self.assertAlmostEqual(ekf.e,.82)

    def test_frame_join_includes_silent_and_dropped_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.b.phase = "run"
            self.b.episode_number = 1
            self.b.log_vision(1.,{}, "run_start")
            self.b.log_vision(1.03,dict(n=1,t=1.01,_rx_time=1.022),"stereo")
            self.b.log_vision(1.3,{}, "ball lost (camera)")
            f = path/"arm_vision.csv"
            f.write_text(self.file.getvalue())
            ts = [dict(frame_seq=k,frame_l=k,t_meas=t,t_ball_sent=1.02 if k==1 else None)
                  for k,t in [(1,1.01),(2,1.021),(4,1.043)]]
            (path/"timing.jsonl").write_text("".join(json.dumps(i)+"\n" for i in ts))
            (path/"frames.jsonl").write_text("".join(json.dumps(dict(seq=k,result=rs,
                arc={"reason":"none"},image="test.npy"))+"\n" for k,rs in [(1,"valid"),(2,"no_left")]))
            self.assertEqual(join(path,[f],path/"out.csv"),dict(stereo=1,no_left=1,not_saved=1))
            with (path/"out.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-1]["left_frame_gap"],"1")
            self.assertEqual(float(rows[0]["send_to_rx_ms"]),2)
            self.assertEqual(rows[0]["end_reason"],"ball lost (camera)")
            self.assertEqual([r["outcome"] for r in rows],["stereo","no_left","not_saved"])

    def test_frame_join_when_timing_trace_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.b.log_vision(1.,{}, "run_start")
            self.b.log_vision(1.02,dict(n=1,t=1.01,_rx_time=1.015),"stereo")
            self.b.log_vision(1.1,{}, "ball lost (camera)")
            f = path/"arm_vision.csv"
            f.write_text(self.file.getvalue())
            (path/"timing.jsonl").write_text("")
            frames = [dict(frame_l=k,frame_r=k+1,t_meas=t,seq=k,image="demo.npy",
                           t_ball_sent=None if k==2 else t+.003,result="no_left" if k==2 else "valid",
                           arc={"reason":"regular_detection"}) for k,t in [(1,1.01),(2,1.02),(3,1.03)]]
            frames[1]["arc"] = {"reason":"arc_candidate","left_blob":{"gate":["outer_radius"],"r":37}}
            frames[0]["board"] = dict(reason="arc_fit", method="diff", arc_xyz_m=[.4,.0,.37], ms=1.3)
            (path/"frames.jsonl").write_text("".join(json.dumps(x)+"\n" for x in frames))
            self.assertEqual(join(path,[f],path/"out.csv"),dict(stereo=1,no_left=1,sent_not_in_sense=1))
            with (path/"out.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["left_gate"],"outer_radius")
            self.assertEqual(rows[0]["board_method"],"diff")
            self.assertEqual(rows[0]["board_z_m"],"0.37")
            self.assertEqual(rows[1]["board_z_m"],"")
            self.assertEqual(rows[1]["left_r_px"],"37")
            self.assertEqual(rows[2]["outcome"],"sent_not_in_sense")


if __name__=="__main__":
    unittest.main()
