"""Production MonitoredDM._loop on an isolated PTY. No real device or enable call."""
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("tests", "real", "source")]
import test_dm_feedback as fixture
import drivers
import dm_monitored as dm
from dm_feedback import MissingDMState


@unittest.skipUnless(fixture.HAS_AGE and hasattr(os, "openpty") and drivers.spec.ARM == "dm",
                     "requires REBOT_ARM=dm and MotorBridge with feedback ages")
class MITLoopTests(unittest.TestCase):
    def test_j6_missing(self):
        self.exercise((6,))

    def test_all_missing(self):
        self.exercise((1, 2, 3, 4, 5, 6))

    def setUp(self):
        pty = fixture.DMFeedbackTests()
        self.addCleanup(pty.doCleanups)
        with patch.dict(os.environ, MOTORBRIDGE_TX_GAP_US="250"):
            pty.setUp()  # creates and checks its own /dev/pts/ slave
        robot = pty.robot
        robot.has_gripper = False
        robot._ctrl_map = {"damiao": pty.ctrl}
        with patch.object(drivers, "_load_sdk_rebotarm_class", return_value=lambda _: robot):
            arm = dm.MonitoredDM()
        self.assertEqual((arm.loop_hz, dm.MAX_AGE_S, dm.LOOP_TIMEOUT_S), (200, .020, .025))
        arm._q = arm._target = arm._sent = drivers.spec.REST_JOINT_POS.copy()
        arm.reader = pty.reader
        arm.mark("run")
        samples = []
        arm.trace = SimpleNamespace(error=None, dropped=0,
                                    push=lambda phase, row, age: samples.append((phase, row, age)))
        self.arm, self.robot, self.pty, self.samples = arm, robot, pty, samples

    def release(self, scenario, missing=(6,)):
        """Use the 03:21 J6 and 04:09 J5 packets on a private PTY."""
        arm, pty, robot = self.arm, self.pty, self.robot
        held, queries = {}, []
        j5 = bytes.fromhex("aa110815000000157ffe7ff7fc211e55")

        def on_mit(cycle, j, rx):
            if cycle == 0 and j in missing:
                held[j] = {5: j5, 6: bytes.fromhex("aa1108160000001680267ff815222055")}.get(j, rx)
                return b""
            return rx

        def on_query(j):
            queries.append((j, perf_counter()))
            first = held.pop(j)
            second = first[:8]+b"\x80\x00"+first[10:14]+b"\x25\x55"
            if scenario == "race":
                return first  # the original was delivered just before the write
            if scenario in ("equal_split", "shared_read", "undecoded", "catch_up", "regress"):
                overlap = 1 if scenario == "shared_read" else 0
                os.write(pty.master, first + first[:overlap])
                sleep(.001262)
                return first[overlap:]
            if scenario == "split":
                os.write(pty.master, first)
                sleep(.0007)
                return second
            if scenario == "one":
                return first
            if scenario == "duplicate":
                return first+first
            if scenario == "excess":
                return first+second+second
            if scenario == "bad_first":
                return first[:7]+bytes([0xd0+j])+first[8:]+second
            if scenario == "late":
                sleep(.021)
            return first+second

        with fixture.mit_responder(pty.master, missing=missing, on_mit=on_mit, on_query=on_query) as wire:
            pty.feed()
            if scenario == "race":
                # Host already decided to query. Deliver J5 just before the
                # query reaches the wire, then return the same bytes again.
                reader = pty.reader
                motor = reader._motors[4]
                count = reader.serial_snapshot()[7]
                def write_query():
                    os.write(pty.master, j5)
                    sleep(.000886)
                    pty.ctrl.poll_feedback_once()
                    self.assertEqual(reader.serial_snapshot()[7], count + 1)
                    motor.request_feedback()
                proxy = Mock(wraps=motor)
                proxy.request_feedback.side_effect = write_query
                reader._motors = (*reader._motors[:4], proxy, reader._motors[5])
            if scenario in ("undecoded", "catch_up", "regress"):
                read_pair = pty.reader._pair
                decoded_checks = 0
                def dispatch_behind(handle, axis, out):
                    nonlocal decoded_checks
                    rc = read_pair(handle, axis, out)
                    if out[6]:
                        decoded_checks += 1
                        if (scenario == "undecoded" or (scenario == "catch_up" and decoded_checks == 1)
                                or (scenario == "regress" and decoded_checks == 2)):
                            out[6] = 0
                    return rc
                pty.reader._pair = dispatch_behind
            start = arm._t = perf_counter()
            arm._loop(robot, .005)
            end = perf_counter()
            self.assertEqual([j for j,_ in queries], list(missing), arm.fault)
            if scenario != "late":
                self.assertEqual(len(wire), 6+len(missing))
            self.assertEqual(arm.mit_calls_returned, 6)
            self.assertEqual(sum(arm.mit_queries_by_axis), len(missing))
            if scenario in ("held", "split", "race", "equal_split", "catch_up"):
                self.assertIsNone(arm.fault, arm.fault)
                self.assertEqual(arm.mit_queries_recovered, len(missing))
                column, rotor = ("J5_rotor_C", 30) if missing == (5,) else ("J6_rotor_C", 37)
                self.assertEqual(self.samples[0][1][dm.COLUMNS.index(column)], rotor)
                self.assertLess(end-start, dm.MAX_AGE_S)
                sleep(max(0., start+.005-perf_counter()))
                arm._loop(robot, .005)
                self.assertIsNone(arm.fault, arm.fault)
                self.assertEqual(arm.mit_rounds_complete, 2)
                self.assertEqual(len(wire), 12+len(missing))
                self.assertEqual(sum(arm.mit_queries_by_axis), len(missing))
            else:
                self.assertIsNotNone(arm.fault)
                self.assertEqual((arm.mit_queries_recovered,arm.mit_rounds_complete), (0,0))
                self.assertFalse(arm._vision_q)
                arm._loop(robot, .005)
                self.assertEqual(arm.mit_calls_returned, 6)
        print(f"PTY {scenario} {missing} query_ms={[round(1000*(t-start),3) for j,t in queries]} "
              f"elapsed_ms={1000*(end-start):.3f} recovered={arm.mit_queries_recovered} fault={arm.fault}")
        return arm.fault

    def test_held_j6_and_supplemental_in_one_read(self):
        self.arm.note_entry_confirmation()
        self.release("held")
        # No real motion or real enable. Check admission to both mocked legs.
        self.arm._started = self.robot.control_loop_active = True
        self.arm.ramp_to = Mock()
        self.arm.safe_home(self.arm._q)
        self.assertEqual(self.arm.ramp_to.call_count, 2)

    def test_split_replies(self):
        self.release("split")
        self.arm._started = self.robot.control_loop_active = True
        self.arm.ramp_to = Mock()
        with self.assertRaisesRegex(RuntimeError, "未取得操作者"):
            self.arm.safe_home(self.arm._q)
        self.arm.ramp_to.assert_not_called()

    def test_only_the_two_missing_axes_are_queried(self):
        self.release("held", missing=(1, 6))

    def test_only_late_original(self):
        self.arm.note_entry_confirmation()
        self.assertIn("原期限", self.release("one"))
        self.pty.feed()
        self.arm._started = self.robot.control_loop_active = True
        self.arm.ramp_to = Mock()
        with self.assertRaisesRegex(RuntimeError, "原期限"):
            self.arm.safe_home(self.arm._q)
        self.arm.ramp_to.assert_not_called()

    def test_duplicate_after_query(self):
        self.assertIn("完全相同", self.release("duplicate"))

    def test_stationary_j5_reply_before_query_write(self):
        self.release("race", missing=(5,))

    def test_stationary_j5_separate_replies_after_query(self):
        self.release("equal_split", missing=(5,))

    def test_identical_frames_sharing_part_of_one_read(self):
        self.assertIn("完全相同", self.release("shared_read", missing=(5,)))

    def test_two_equal_reads_do_not_let_old_cache_pass(self):
        self.assertRegex(self.release("undecoded", missing=(5,)), "原期限|stale DM feedback")

    def test_dispatch_catches_up_without_another_query(self):
        self.release("catch_up", missing=(5,))

    def test_dispatch_regression_while_sampling_is_not_fresh(self):
        self.assertIn("解码顺序改变", self.release("regress", missing=(5,)))

    def test_excess_after_query(self):
        self.assertIn("重复帧", self.release("excess"))

    def test_bad_status_hidden_by_last_good_frame(self):
        self.assertIn("双帧状态异常", self.release("bad_first"))

    def test_replies_past_original_deadline(self):
        self.assertRegex(self.release("late"), "stale DM feedback|原期限")

    def test_stray_after_complete_round_blocks_next_mit(self):
        arm, pty = self.arm, self.pty
        with fixture.mit_responder(pty.master) as wire:
            pty.feed()
            arm._t = perf_counter()
            arm._loop(self.robot, .005)
            self.assertIsNone(arm.fault)
            os.write(pty.master, wire[-1][1])
            until = perf_counter()+.01
            while tuple(pty.reader.serial_snapshot()) == arm._last_rx:
                pty.ctrl.poll_feedback_once()
                self.assertLess(perf_counter(), until)
            arm._loop(self.robot, .005)
            self.assertIn("轮间", arm.fault)
            self.assertEqual(len(wire), 6)

    def exercise(self, missing):
        arm, robot, pty, samples = self.arm, self.robot, self.pty, self.samples
        rotor = dm.COLUMNS.index("J1_rotor_C")
        cycles, dt = 1, 1 / arm.loop_hz
        durations, peaks = [], []
        with fixture.mit_responder(pty.master, missing=missing, drop_after=cycles) as wire:
            pty.feed()  # one valid seed only
            baseline = pty.reader.serial_snapshot()
            start = arm._t = perf_counter()
            for k in range(cycles):
                sleep(max(0., start + k*dt - perf_counter()))
                tick = perf_counter()
                arm._loop(robot, dt)
                durations.append((perf_counter()-tick)*1000)
                self.assertIsNone(arm.fault)
                self.assertEqual(len(wire), (k+1)*6)
                phase, row, ages = samples[k]
                self.assertEqual(phase, "run")
                self.assertEqual(tuple(row[rotor:rotor+6]), (32+k%8,)*6)
                self.assertTrue(all(0 <= a <= dm.MAX_AGE_S for a in ages))
                peaks.append(max(ages)*1000)
            tx, rx = [sum(map(len, packets)) for packets in zip(*wire)]
            self.assertEqual((tx, rx), (cycles*180, cycles*96))
            self.assertEqual((arm.mit_calls_returned, arm.mit_rounds_complete), (cycles*6, cycles))
            if baseline is not None:
                totals = [b-a for a, b in zip(baseline, pty.reader.serial_snapshot())]
                self.assertEqual(totals, [rx, 0, 0] + [cycles]*6)
            sleep(max(0., start + cycles*dt - perf_counter()))
            arm._loop(robot, dt)
            fault = arm.fault
            self.assertRegex(fault or "", "stale DM feedback|原期限内未收齐")
            self.assertEqual(samples[-1][0], "fault")
            expired = {i for i, a in enumerate(samples[-1][2], 1) if a > dm.MAX_AGE_S}
            self.assertTrue(expired.issubset(missing))
            self.assertEqual(len(wire), (cycles+1)*6 + len(missing))
            self.assertEqual([i for i, (_, r) in enumerate(wire[6:12], 1) if not r], list(missing))
            self.assertEqual([t[21] for t,_ in wire[12:]], list(missing))
            self.assertEqual(arm.stop_log["mit_fault_calls_returned"], 6)
            if baseline is not None:
                parsed = [int(j not in missing) for j in range(1, 7)]
                self.assertEqual(arm.stop_log["mit_fault_rx"],
                                 dict(rx_bytes=sum(parsed)*16, bad_candidates=0,
                                      read_errors=0, parsed_j1_j6=parsed))
            # Prove the SDK cache recovered before checking the fault latch.
            since = perf_counter()
            pty.feed()
            while True:
                pty.ctrl.poll_feedback_once()
                try:
                    sample = pty.reader.snapshot(since=[since]*6)
                except MissingDMState:
                    self.assertLess(perf_counter()-since, .1)
                    sleep(.0002)
                else:
                    pty.reader.validate(sample, dm.MAX_AGE_S)
                    break
            for _ in range(5):
                arm._loop(robot, dt)
                sleep(dt)
        self.assertEqual(arm.fault, fault)
        self.assertEqual(arm.mit_calls_returned, (cycles+1)*6)
        self.assertEqual(arm.mit_rounds_complete, cycles)
        self.assertEqual(len(wire), (cycles+1)*6 + len(missing))
        print(f"PTY {cycles} cycles TX {tx} B RX {rx} B, ms p50/p99/max",
              "callback", np.percentile(durations, [50,99,100]).round(3),
              "oldest age", np.percentile(peaks, [50,99,100]).round(3),
              f"drop {missing} -> {fault}, subsequent MIT count 0",
              arm.stop_log.get("mit_fault_rx"))


if __name__ == "__main__":
    unittest.main()
