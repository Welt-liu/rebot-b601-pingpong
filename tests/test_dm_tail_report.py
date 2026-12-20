"""Synthetic CSV and in-memory USB events only. No serial port, sudo or device."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_dm_usb_probe import DEV, Q1, R1, header, packet, probe


class TailReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"mit_complete").touch()
        self.rows, self.events = [], {}
        for i, mode in enumerate(["precheck", "pure", "tail", "demand", "pure", "tail", "demand"]):
            row = dict(phase=mode, wall_s=1+i*.005, elapsed_s=max(0, i-1)*.005, result="ok",
                       first_six_ms=3.4 if i == 3 else 1.9, wait_ms=3.6 if i == 3 else 2.0,
                       bad_candidates=0, read_errors=0)
            self.rows.append(row)
            query = 1 if mode == "tail" else (6 if i == 3 else None)
            row["rx_bytes"] = (6+int(query is not None))*16
            for j in range(1, 7):
                q = Q1[:21]+bytes([j])+Q1[22:]
                tx = Q1[:13]+j.to_bytes(4, "little")+Q1[17:21]+bytes.fromhex("7fff7ff0000007ff00")
                rx = R1[:3]+bytes([16+j])+R1[4:7]+bytes([j])+R1[8:]
                row[f"J{j}_status"] = 0
                row[f"J{j}_parsed"] = 1+int(j == query)
                row[f"J{j}_query_ms"] = ""
                send = 10 + 250*(j-1)
                self.events[i, "tx", j] = (send, q if not i else tx)
                reply = (1760 if query == 1 else 3320) if j == 6 and query else send+175
                self.events[i, "rx", j] = (reply, rx)
                if j == query:
                    send = 1510 if mode == "tail" else 3100
                    row[f"J{j}_query_ms"] = send/1000
                    self.events[i, "query", j] = (send, q)
                    self.events[i, "extra", j] = (1760 if mode == "tail" else 3320, rx)

    def review(self, *, drops=0, duration=.030, merge=True, demand_only=False):
        (self.root/"device.json").write_text(json.dumps(dict(DEV, experiment="disabled_mit_compare",
                                                              seconds=duration, demand_only=demand_only)))
        (self.root/"tcpdump.log").write_text(f"{drops} packets dropped by kernel\n")
        with (self.root/"feedback.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        events, incoming = [], {}
        for (i, kind, j), (offset, data) in self.events.items():
            t = 5000*i+offset
            if kind in ("tx", "query"):
                events.append((t, packet(t, 1, b"S", 5, data, status=-115)))
                events.append((t+10, packet(t+10, 1, b"C", 5, length=len(data))))
            elif merge:
                incoming[t] = incoming.get(t, b"")+data
            else:
                events.append((t, packet(t, 2, b"C", 132, data)))
        events.extend((t, packet(t, 2, b"C", 132, data)) for t, data in incoming.items())
        (self.root/"usb.pcap").write_bytes(header()+b"".join(p for _,p in sorted(events)))
        with redirect_stdout(io.StringIO()):
            report = probe.analyze(self.root)["compare"]
        self.evidence = [json.loads(s) for s in (self.root/"tail_events.jsonl").read_text().splitlines()]
        return report

    def test_isolated_prior_j1_cannot_replace_precheck_reply(self):
        self.rows = self.rows[:2]
        self.rows[0].update(early_J1=1, J1_parsed=2, rx_bytes=112)
        self.rows[1]["phase"] = "demand"
        self.events = {k: v for k, v in self.events.items() if k[0] < 2}
        for kind in ("tx", "rx"):
            for j, shift in ((6, -1250), (1, 1250)):
                offset, data = self.events[0, kind, j]
                self.events[0, kind, j] = (offset+shift, data)
        self.events[0, "early", 1] = (185, R1)
        result = self.review(demand_only=True, duration=None)
        self.assertTrue(result["verified"], result)
        pre = result["precheck"]["rx_us_and_in_event"]
        self.assertEqual(pre[1][0][1], pre[6][0][1])
        del self.events[0, "rx", 1]
        self.assertFalse(self.review(demand_only=True, duration=None)["verified"])

    def test_tail_and_demand_with_and_without_shared_packet(self):
        report = self.review()
        self.assertTrue(report["verified"], report)
        self.assertEqual(report["tx_frames"], 36)
        groups = report["phases"]
        self.assertEqual(groups["tail"]["query_shared_in"], 2)
        self.assertEqual(groups["demand"]["query_shared_in"], 1)
        self.assertEqual(groups["demand"]["queries"], [0]*5+[1])
        self.assertEqual(groups["demand"]["wait_ms"][-1], 3.6)
        self.assertEqual(groups["demand"]["first_six_ms"][-1], 3.4)
        self.assertEqual(self.evidence[0]["query_shared_in"], {"1": [6]})
        # Timestamps alone cannot prove batching.
        self.assertEqual(self.review(merge=False)["phases"]["tail"]["query_shared_in"], 0)

    def test_demand_only_one_reply_is_unresolved(self):
        del self.events[3, "extra", 6]
        self.rows[3].update(J6_parsed=1, rx_bytes=96)
        result = self.review()
        self.assertFalse(result["verified"] or result["sdk_verified"] or result["usb_ok"])
        self.assertEqual(result["phases"]["demand"]["query_without_pair"], 1)
        self.assertEqual(result["phases"]["demand"]["sdk_missing"][-1], 1)
        event = next(r for r in self.evidence if r["round"] == 3)
        self.assertEqual(event["query_without_pair"], [6])

    def test_holes_and_duplicates_do_not_cancel_or_shift_other_rounds(self):
        self.events[1, "extra", 6] = self.events[1, "rx", 6]
        del self.events[2, "rx", 6]
        del self.events[2, "tx", 5]
        result = self.review(drops=4)
        self.assertTrue(result["sdk_verified"])
        self.assertFalse(result["verified"] or result["order_ok"])
        self.assertEqual(result["phases"]["pure"]["usb_extra"][-1], 1)
        self.assertEqual(result["phases"]["tail"]["usb_missing"][-1], 1)
        self.assertEqual(result["phases"]["demand"]["matched"], 2)
        self.assertEqual(result["phases"]["tail"]["matched"], 1)

    def test_early_extra_and_late_final_reply(self):
        self.events[2, "extra", 1] = (1200, self.events[2, "extra", 1][1])
        self.events[6, "rx", 6] = (3500, self.events[6, "rx", 6][1])
        result = self.review()
        self.assertFalse(result["verified"])
        self.assertEqual(result["phases"]["tail"]["query_without_pair"], 1)
        self.assertEqual(result["phases"]["demand"]["unresolved"], 1)

    def test_duration_capture_integrity_and_mode_order(self):
        self.assertFalse(self.review(duration=1.)["sdk_verified"])
        self.assertFalse(self.review(drops=1)["verified"])
        self.rows[1]["phase"] = "demand"
        self.assertFalse(self.review()["verified"])
        self.rows[1]["phase"] = "pure"
        self.rows[3]["J6_query_ms"] = 2.0
        self.assertFalse(self.review()["verified"])
        (self.root/"mit_complete").unlink()
        self.assertFalse(self.review()["complete"])
