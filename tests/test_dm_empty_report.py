"""File-only synthetic demand and legacy MIT traces, no device access."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dm_usb_probe import DEV, Q1, R1, header, packet
from dm_empty_report import COLUMNS, PHASES, report


class DemandReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder/"test_live.bin"
        self.meta = dict(
            started=1., monotonic=10., ended=1.1, empty_paddle=True, marks=dict(entry=10., wait=10.005),
            complete=True, samples=5, recorder_error=None, dropped=0, feedback_fault=None,
            disabled_confirmed=True, mit_rounds_complete=4, mit_calls_returned=24,
            servo_feedback="mit_demand", mit_queries_by_axis=[0]*5+[1], mit_queries_returned=1,
            mit_queries_recovered=1, kp=[50, 150, 150, 30, 40, 40], kd=[3, 5, 5, 2, 3, 3],
            loop_hz=200, tx_gap_us_env="250", max_age_s=.020, loop_timeout_s=.025,
            stop=dict(empty_q_mono=10.010, safe_home="ramp_finished", disable_call_mono=10.020,
                      confirm_start_mono=10.022, session_rx=dict(read_errors=0, bad_candidates=0,
                                                                parsed_j1_j6=[6]*6)))
        rows = np.zeros((5, len(COLUMNS)))
        rows[:, 0] = 10.004 + np.arange(5)*.005
        for i, phase in enumerate(("entry", "wait", "exit_home", "fold", "disable")):
            rows[i, COLUMNS.index("phase")] = PHASES.index(phase)
        for j in range(1, 7):
            rows[:4, COLUMNS.index(f"J{j}_status")] = 1
            rows[-1, COLUMNS.index(f"J{j}_sent_rad")] = np.nan
        rows.tofile(self.path)
        (self.folder/"device.json").write_text(json.dumps(dict(DEV, experiment="passive")))
        (self.folder/"tcpdump.log").write_text("0 packets dropped by kernel\n")

    def review(self, *, stage=None, ir=None, query=True, replies=2, repeated=False, early=0, identical=False,
               separate=False, bad_status=False, axis=6):
        data = bytearray(header())

        def send(t, payload):
            data.extend(packet(t, t, b"S", 5, payload, status=-115))
            data.extend(packet(t+30, t, b"C", 5, length=len(payload)))

        for i in range(self.meta["mit_rounds_complete"]):
            for j in range(1, 7):
                t = i*5000+j*250
                send(t, Q1[:13]+j.to_bytes(4, "little")+Q1[17:21]+bytes.fromhex("7fff7ff0000007ff00"))
                rx = R1[:3]+bytes([16+j])+R1[4:7]+bytes([16+j])+R1[8:]
                if query and i == 0 and j == axis:
                    first = rx
                else:
                    data.extend(packet(t+200, 2, b"C", 132, rx))
            if query and i == 0:
                if early:
                    data.extend(packet(2850, 2, b"C", 132, first*early))
                q = Q1[:21]+bytes([axis])+Q1[22:]
                send(3000, q)
                if repeated:
                    send(3120, q)
                second = first if identical else first[:9]+bytes([first[9] ^ 1])+first[10:]
                if bad_status:
                    second = second[:7]+bytes([axis])+second[8:]
                remaining = ([first]+[second]*(replies-1))[early:]
                if separate:
                    for k, payload in enumerate(remaining):
                        data.extend(packet(3500+200*k, 2, b"C", 132, payload))
                elif remaining:
                    data.extend(packet(3500, 2, b"C", 132, b"".join(remaining)))
        data.extend(packet(self.meta["mit_rounds_complete"]*5000+2500, 2, b"C", 132, R1))
        (self.folder/"usb.pcap").write_bytes(data)
        self.path.with_suffix(".json").write_text(json.dumps(self.meta))
        with redirect_stdout(io.StringIO()):
            result = report(self.path, self.folder, stage=stage, ir=ir)
        self.info = json.loads(self.path.with_suffix(".report.json").read_text())
        return result

    def test_demand_pair_and_legacy(self):
        self.assertEqual(self.review(), 0, self.info)
        self.assertEqual(self.info["usb"]["demand"]["queries_by_axis"], [0]*5+[1])
        self.assertEqual(self.info["mit_queries_recovered"], 1)
        self.meta["servo_feedback"] = "mit_only"
        for key in ("mit_queries_by_axis", "mit_queries_returned", "mit_queries_recovered"):
            self.meta.pop(key)
        self.assertEqual(self.review(query=False), 0, self.info)

    def test_separate_supervised_and_fault_return_timeouts(self):
        self.meta["loop_timeout_s"] = .045
        self.assertEqual(self.review(), 1)  # no indication of supervised stop
        self.meta.update(supervised_link_stop=True, fault_return_loop_timeout_s=.025)
        self.assertEqual(self.review(), 0, self.info)
        self.meta["fault_return_loop_timeout_s"] = .045
        self.assertEqual(self.review(), 1)
        self.meta.update(fault_return_loop_timeout_s=.025, max_age_s=.045)
        self.assertEqual(self.review(), 1)

    def test_scratch_rejects_unrelated_trace(self):
        self.review()
        with self.assertRaisesRegex(ValueError, "Scratch 120"):
            report(self.path, self.folder, scratch120=True)

    def test_capture_pinned_to_entry(self):
        self.meta.update(passive_usb="passive_usb_other")
        self.assertEqual(self.review(), 1)
        self.assertIn("关联的场次不符", " ".join(self.info["issues"]))

    def test_round_join_preserves_both_replies_to_query(self):
        import csv
        from dm_empty_report import demand_usb
        from dm_scratch_report import write_packets
        self.assertEqual(self.review(early=1, identical=True), 0)
        packets = []
        check = demand_usb(self.folder, self.meta, packets=packets)
        self.assertEqual(check["rounds"], 4)
        x = np.fromfile(self.path, dtype=float).reshape(-1, len(COLUMNS))
        x[:, 68] = np.arange(10, 15)
        with open(write_packets(self.path, x[:4], packets)) as stream:
            timing = list(csv.DictReader(stream))
        self.assertEqual(len(timing), 4*12+2)
        self.assertEqual([r["event"] for r in timing if r["joint"] == "6" and r["sample"] == "10"],
                         ["mit", "reply", "query", "reply"])

    def test_stop_evidence_split_frames_and_status(self):
        from dm_scratch_report import stop_evidence
        on = R1[:7]+b"\x11"+R1[8:]
        lost = R1[:7]+b"\xd1"+R1[8:]
        off = Q1[:13]+b"\x01\x00\x00\x00"+Q1[17:21]+b"\xff"*7+b"\xfd\x00"
        data = (header()+packet(1, 1, b"C", 132, R1+on+lost[:9])+
                packet(80, 2, b"C", 132, lost[9:])+packet(200, 3, b"S", 5, off[:15], status=-115)+
                packet(250, 4, b"S", 5, off[15:], status=-115)+packet(570, 5, b"C", 132, R1))
        (self.folder/"usb.pcap").write_bytes(data)
        axes = stop_evidence(self.folder, dict(started=1., ended=2.))
        self.assertEqual(axes[0]["status_counts"], {0: 2, 1: 1, 13: 1})
        self.assertEqual(axes[0]["first_fault"]["raw"], lost.hex())
        self.assertEqual(axes[0]["off_minus_disable_us"], 320)
        self.assertIsNone(axes[1]["off_minus_disable_us"])

    def test_incomplete_duplicate_or_unlogged_query(self):
        for kwargs in (dict(replies=1), dict(replies=3), dict(repeated=True), dict(early=2),
                       dict(early=1, replies=1), dict(early=1, bad_status=True), dict(query=False)):
            with self.subTest(**kwargs):
                self.assertEqual(self.review(**kwargs), 1, self.info)
        self.meta["mit_queries_recovered"] = 0
        self.assertEqual(self.review(), 1)

    def test_identical_pair_requires_independent_in_events(self):
        self.assertEqual(self.review(identical=True), 1)
        self.assertIn("无法排除重复帧", self.info["issues"][0])
        self.assertEqual(self.review(identical=True, separate=True), 0)
        usb = self.info["usb"]["demand"]
        self.assertEqual(usb["equal_separate_in_by_axis"], [0]*5+[1])
        self.assertEqual(usb["reply_before_query_by_axis"], [0]*6)
        self.meta.update(mit_queries_by_axis=[0]*6, mit_queries_recovered=0, mit_queries_returned=0)
        self.assertEqual(self.review(query=False), 0, self.info)

    def test_j5_in_flight_before_query_does_not_override_control_fault(self):
        self.meta["mit_queries_by_axis"] = [0, 0, 0, 0, 1, 0]
        self.assertEqual(self.review(axis=5, early=1, identical=True), 0)
        usb = self.info["usb"]["demand"]
        self.assertEqual(usb["reply_before_query_by_axis"], self.meta["mit_queries_by_axis"])
        self.assertEqual(usb["equal_separate_in_by_axis"], self.meta["mit_queries_by_axis"])
        self.meta.update(mit_queries_recovered=0, feedback_fault="wait / J5 误停")
        self.assertEqual(self.review(axis=5, early=1, identical=True), 1)
        self.assertEqual(self.info["usb"]["demand"], usb)
        self.assertIn("存在伺服或电机故障", self.info["issues"])
        self.assertTrue(all("USB" not in s for s in self.info["issues"]))

    def test_capture_drop_blocks_recovery_verdict(self):
        (self.folder/"tcpdump.log").write_text("1 packet dropped by kernel\n")
        self.assertEqual(self.review(), 1)
        self.assertNotIn("demand", self.info["usb"])

    def make_shadow(self):
        phases = ("entry","wait","run","home","exit_home","fold","disable")
        self.meta.update(mode="shadow", paddle_state="compare", continuous=True, empty_paddle=False,
                         single_ball=False, level_offset_deg=[0,0,0,-4,0,1], columns=COLUMNS,
                         phases=PHASES, format="<75d", samples=7, mit_rounds_complete=6, mit_calls_returned=36)
        self.meta["stop"].pop("empty_q_mono")
        self.meta["stop"].update(disable_call_mono=10.030, confirm_start_mono=10.032,
                                 session_rx=dict(read_errors=0,bad_candidates=0,parsed_j1_j6=[8]*6))
        data = np.zeros((7,len(COLUMNS)))
        data[:,0] = 10.004 + .005*np.arange(7)
        data[:,COLUMNS.index("phase")] = [PHASES.index(p) for p in phases]
        data[:,COLUMNS.index("sample")] = np.arange(1,8)
        target = [0,.8349,.6079,.227,0,0] - np.radians(self.meta["level_offset_deg"])
        for i in range(1,7):
            data[:6,COLUMNS.index(f"J{i}_status")] = 1
            data[-1,COLUMNS.index(f"J{i}_sent_rad")] = np.nan
            for name in ("sent_rad","goal_rad"):
                data[1:4,COLUMNS.index(f"J{i}_{name}")] = target[i-1]
        data.tofile(self.path)
        state = [[.4,0,.5],[0,0,-1]]
        p = dict(episode=1,phase="run",sample=3)
        self.pose = dict(kind="paddle_estimate",seq=1,t_read=1.015,t_feedback=1.014,elapsed_ms=.7,**p)
        self.compare = dict(kind="compare",seq=2,t_sense=1.016,encoder=state,observer=state,**p)
        self.policy = dict(kind="policy",seq=1,episode=1,t_sense=1.016,shadow=True,
                           ball_m=state[0],ball_m_s=state[1])
        self.recorder("paddle", [self.pose,self.compare])
        self.recorder("policy", [self.policy])
        (self.folder/"test_vision.csv").write_text("episode,frame,t_exposure,t_sense,result\n"
                                                  "1,,,1.013,run_start\n1,15,1.005,1.016,stereo\n")

    def recorder(self, name, rows, drops=0):
        (self.folder/f"test_{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (self.folder/f"test_{name}.summary.json").write_text(json.dumps(
            dict(events=len(rows),queue_drops=drops,error=None)))

    def test_shadow_compare_requires_distinct_mode(self):
        self.make_shadow()
        for stage in ("A","trial",None):
            with self.assertRaises(ValueError):
                self.review(stage=stage)
        for key,value in (("mode","run"),("paddle_state","observer"),("empty_paddle",True)):
            old = self.meta[key]
            self.meta[key] = value
            with self.assertRaises(ValueError):
                self.review(stage="shadow")
            self.meta[key] = old

    def test_shadow_compare_checks_same_recording_without_offline_analysis(self):
        self.make_shadow()
        (self.folder/"timing.jsonl").write_text(json.dumps(dict(frame_l=15,t_meas=1.005)))
        summary = self.folder/"summary.json"
        summary.write_text(json.dumps(dict(saved=1,received=1,queue_drops=0)))
        self.assertEqual(self.review(stage="shadow", ir=self.folder),0,self.info)
        self.assertEqual(self.info["paired_frames"],1)
        self.assertEqual(self.info["observer_ms_p50_p99_max"],[.7]*3)
        self.assertEqual(self.info["effort"]["valid_cycles"],6)
        summary.write_text(json.dumps(dict(saved=0,received=1,queue_drops=1)))
        self.assertEqual(self.review(stage="shadow", ir=self.folder),1)
        data = np.fromfile(self.path).reshape(7,-1)
        data[2,COLUMNS.index("J4_goal_rad")] += .02
        data.tofile(self.path)
        self.assertEqual(self.review(stage="shadow"),1)
        self.assertEqual(self.info["goal_rad_mismatches"],1)

    def test_shadow_rejects_missing_pair_or_nonshadow_policy_and_drops(self):
        self.make_shadow()
        self.recorder("paddle",[dict(self.pose,t_feedback=1.013),self.compare])
        self.assertEqual(self.review(stage="shadow"),1)
        for bad in (dict(observer=None),dict(t_sense=1.017),dict(sample=4)):
            self.recorder("paddle",[self.pose,dict(self.compare,**bad)])
            self.assertEqual(self.review(stage="shadow"),1)
        self.recorder("paddle",[self.pose,self.compare])
        self.recorder("policy",[dict(self.policy,shadow=False)])
        self.assertEqual(self.review(stage="shadow"),1)
        for name,events in (("policy",[self.policy]),("paddle",[self.pose,self.compare])):
            self.recorder(name,events,drops=1)
            self.assertEqual(self.review(stage="shadow"),1)
            self.recorder(name,events)
            (self.folder/f"test_{name}.summary.json").unlink()
            self.assertEqual(self.review(stage="shadow"),1)
            self.recorder(name,events)
