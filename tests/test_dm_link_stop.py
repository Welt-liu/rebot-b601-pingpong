"""No arm, real terminal, camera, or network. Exercise the active bounce cleanup."""
import io
from contextlib import redirect_stdout, ExitStack
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'real'), str(Path(__file__).parent)]
import dm_monitored as dm
import dm_feedback
import dm_link_stop as link
from dm_feedback import FeedbackSnapshot, FeedbackLoss, FeedbackFault
import test_dm_j4_profile as fixture


@unittest.skipUnless(dm.spec.ARM == 'dm', 'DM driver')
class StopTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        f = self.f = fixture.MonitoredTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        arm = self.arm = f.arm
        arm.supervised_link_stop = True
        f.start()
        arm.smooth = False
        arm.mark('run')
        self.clock = time.perf_counter()
        self.residual = 0.
        clock = SimpleNamespace(perf_counter=lambda: self.clock, sleep=self.advance)
        stack.enter_context(patch.object(link, "time", clock))
        stack.enter_context(patch.object(dm_feedback, "time", clock))
        # Use the same simulated clock for the first good round and the fault.
        arm._t = self.clock
        with patch.object(dm, "time", clock):
            arm._loop(f.sdk, .005)
        self.assertIsNone(arm.fault)
        self.release = stack.enter_context(patch.object(link, 'close_readonly'))
        self.approve = stack.enter_context(patch.object(link, 'confirm_home', return_value=False))
        self.support = stack.enter_context(patch.object(link, 'confirm_supported', return_value=False))
        self.rounds = self.queries = 0
        self.events = []
        self.f.feedback.serial_snapshot = self.counts
        self.f.feedback.refresh.side_effect = self.query
        self.f.feedback.wait_mit = self.mit
        self.f.bus.disable_all.side_effect = lambda: self.events.append('disable')

    def advance(self, seconds):
        self.clock += seconds

    def counts(self):
        n = self.rounds + self.queries
        return (96*n, 0, 0) + (n,)*6

    def sample(self, enabled):
        states, ages = self.f.sample(enabled)
        for s in states:
            s.vel = 0.
        return FeedbackSnapshot(states, np.full(6, self.clock-.00001))

    def query(self, bus, age, *, enabled):
        self.assertEqual(age, .020)
        self.queries += 1
        self.advance(.001)
        self.last_check = self.clock
        self.events.append('check' if enabled else 'confirm_off')
        return self.sample(enabled)

    def mit(self, bus, since, age, deadline, **kw):
        self.assertEqual(age, .020)
        self.assertAlmostEqual(deadline - self.last_check, .025)
        self.assertEqual(kw['before'], self.counts())
        self.assertTrue(self.arm.stopping and self.arm.fault)
        self.assertFalse(self.f.sdk.control_loop_active)
        self.events.append('mit')
        self.rounds += 1
        self.advance(.002)
        for i, motor in enumerate(self.f.motors.values()):
            target, vel, kp, kd, tau = motor.send_mit.call_args.args
            self.assertEqual((vel, kp, kd, tau), (0., self.arm.kp[i], self.arm.kd[i], 0.))
            self.f.q[i] = dm.spec.JOINT_SIGN[i]*target
        self.f.q[0] += self.residual
        self.last_check = self.clock
        return self.sample(True), self.counts()

    def stop(self):
        self.arm.fail(FeedbackLoss('feedback missing', None))
        self.arm.finish(self.f.q.copy())
        self.arm.finish(self.f.q.copy())
        self.f.sdk.disable_all.assert_not_called()
        self.f.sdk.disconnect.assert_not_called()
        self.f.bus.shutdown.assert_not_called()
        self.f.sdk.start_control_loop.assert_called_once()
        self.f.bus.enable_all.assert_called_once()
        self.release.assert_called_once_with(self.f.sdk)
        self.assertIn('feedback missing', self.arm.fault)

    def test_continued_outage(self):
        self.f.feedback.refresh.side_effect = FeedbackLoss('still offline', None)
        self.stop()
        self.approve.assert_not_called()
        self.f.bus.disable_all.assert_not_called()
        self.assertIsNone(self.arm.disabled_confirmed)
        self.assertEqual(self.rounds, 0)

    def test_foreground_watchdog_45ms_then_one_confirmed_home(self):
        # Old 23:50:43 incident and the longest recorded pre-monitor gap.
        # Only check the watchdog here. No MIT may use a 29 ms old sample.
        with patch.object(dm, "time", link.time):
            self.arm._t = self.clock
            for end in (.029596, .041364, .044999):
                self.clock = self.arm._t + end
                self.arm.check()
            self.clock = self.arm._t + .045001
            with self.assertRaisesRegex(RuntimeError, "overdue"):
                self.arm.check()
        self.assertTrue(self.arm.link_loss)
        self.approve.return_value = True
        self.arm.finish(self.f.q.copy())
        self.approve.assert_called_once()
        self.assertEqual(self.arm.stop_log["safe_home"], "fault_return_verified")
        self.assertEqual(self.events[-2:], ["disable", "confirm_off"])
        self.f.bus.disable_all.assert_called_once()
        self.f.sdk.disable_all.assert_not_called()
        self.f.sdk.disconnect.assert_not_called()

    def test_overdue_callback_no_new_target_or_unconfirmed_home(self):
        with patch.object(dm, "time", link.time):
            self.arm._t = self.clock - .046
            self.arm._loop(self.f.sdk, .005)
        self.assertIn("servo callback overdue", self.arm.fault)
        self.assertEqual(self.arm.mit_calls_returned, 6)
        self.arm.finish(self.f.q.copy())
        self.approve.assert_called_once()  # refusal
        self.assertEqual(self.rounds, 0)
        self.f.sdk.disable_all.assert_not_called()
        self.f.sdk.disconnect.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_29ms_stall_never_reuses_aged_feedback(self):
        self.f.ages[:] = .029596
        with patch.object(dm, "time", link.time):
            self.arm._t = self.clock - .029596
            self.arm._loop(self.f.sdk, .005)
        self.assertIn("stale DM feedback", self.arm.fault)
        self.assertEqual(self.arm.mit_calls_returned, 6)
        self.f.feedback.refresh.side_effect = FeedbackLoss("still offline", None)
        self.arm.finish(self.f.q)
        self.approve.assert_not_called()
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_timeout_during_mit_stops_without_restarting_worker(self):
        with self.arm._round_lock, patch.object(dm, "time", link.time):
            self.arm._t = self.clock - .046
            with self.assertRaisesRegex(RuntimeError, "overdue during MIT"):
                self.arm.check()
        self.arm.finish(self.f.q.copy())
        self.approve.assert_called_once()
        self.f.sdk.start_control_loop.assert_called_once()
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_stall_during_partial_send_blocks_return_and_disable(self):
        self.arm._t = self.clock
        self.arm._last_rx = self.counts()
        self.f.motors["joint1"].send_mit.side_effect = lambda *args: self.advance(.046)
        with patch.object(dm, "time", link.time):
            self.arm._loop(self.f.sdk, .005)
        self.assertIn("J2 发送前", self.arm.fault)
        self.assertEqual(self.arm.mit_calls_returned, 7)
        self.arm.finish(self.f.q.copy())
        self.approve.assert_not_called()
        self.assertEqual(self.events, [])
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_29ms_round_accepts_only_timely_decodes_that_are_still_fresh(self):
        self.arm._t = self.clock
        self.arm._last_rx = self.counts()
        def delayed(bus, since, age, deadline, **kwargs):
            self.advance(.015)
            sample = self.sample(True)
            self.advance(.014596)
            return sample, self.counts()
        self.f.feedback.wait_mit = delayed
        with patch.object(dm, "time", link.time), patch.object(self.arm, "_record", wraps=self.arm._record) as record:
            self.arm._loop(self.f.sdk, .005)
        self.assertIsNone(self.arm.fault)
        self.assertEqual(self.arm.mit_rounds_complete, 2)
        np.testing.assert_allclose(record.call_args.args[1], .014606, atol=1e-9)

    def test_snapshot_ages_while_verifying_even_inside_45ms(self):
        self.arm._t = self.clock
        self.arm._last_rx = self.counts()
        def delayed(bus, since, age, deadline, **kwargs):
            self.assertAlmostEqual(deadline - self.arm._t, .045)
            self.assertEqual(age, .020)
            self.advance(.002)
            sample = self.sample(True)
            self.advance(.027596)
            return sample, self.counts()
        self.f.feedback.wait_mit = delayed
        with patch.object(dm, "time", link.time):
            self.arm._loop(self.f.sdk, .005)
        self.assertIn("stale DM feedback during MIT verification", self.arm.fault)
        self.assertTrue(self.arm.link_loss)
        self.assertEqual(self.arm.mit_rounds_complete, 1)
        self.arm.finish(self.f.q)
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_loss_reported_during_join_does_not_fall_through_to_disconnect(self):
        def stop():
            self.assertTrue(self.arm.stopping)
            self.arm.fail(FeedbackLoss("late worker timeout", None))
            self.f.sdk.control_loop_active = False
        self.f.sdk.stop_control_loop.side_effect = stop
        self.arm.mark("fold")
        self.arm._stop_and_disconnect()
        self.assertIn("late worker timeout", self.arm.fault)
        self.f.sdk.stop_control_loop.assert_called_once()
        self.f.sdk.disconnect.assert_not_called()
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()
        self.approve.assert_not_called()
        self.release.assert_called_once()

    def test_unjoined_worker_no_second_bus_owner(self):
        self.f.sdk.stop_control_loop.side_effect = None
        self.arm._stop_and_disconnect()
        self.assertIn("未退出", self.arm.stop_log["link_stop_error"])
        self.assertEqual(self.events, [])
        self.f.sdk.disconnect.assert_not_called()
        self.f.sdk.disable_all.assert_not_called()
        self.f.bus.disable_all.assert_not_called()
        self.release.assert_not_called()

    def test_stale_mit_path_not_a_power_cut(self):
        self.f.ages[4] = .022
        self.f.loop()
        self.assertTrue(self.arm.link_loss)
        self.f.feedback.refresh.side_effect = FeedbackLoss('still offline', None)
        self.arm.finish(self.f.q)
        self.release.assert_called_once()
        self.f.sdk.disconnect.assert_not_called()
        self.f.bus.disable_all.assert_not_called()
        self.f.sdk.disable_all.assert_not_called()

    def test_refusal(self):
        self.stop()
        self.approve.assert_called_once()
        self.f.bus.disable_all.assert_not_called()
        self.assertEqual(self.rounds, 0)

    def test_bad_counts_reject_late_or_duplicate(self):
        self.f.feedback.serial_snapshot = Mock(side_effect=[(0,)*9, (112,0,0,1,1,1,1,1,2)])
        self.stop()
        self.approve.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_no_movement_after_pose_change(self):
        def changed():
            self.f.q[0] += .03
            return True
        self.approve.side_effect = changed
        self.stop()
        self.assertIn('姿态改变', self.arm.stop_log['link_stop_error'])
        self.assertEqual(self.rounds, 0)
        self.f.bus.disable_all.assert_not_called()

    def test_status_changed(self):
        self.f.feedback.refresh.side_effect = lambda *a, **kw: self.sample(False)
        self.stop()
        self.approve.assert_not_called()
        self.f.bus.disable_all.assert_not_called()

    def test_second_outage_after_confirmation(self):
        self.approve.return_value = True
        self.f.feedback.wait_mit = Mock(side_effect=FeedbackLoss('lost on return', None))
        self.stop()
        self.f.feedback.wait_mit.assert_called_once()
        self.f.bus.disable_all.assert_not_called()
        self.assertEqual(self.arm.stop_log['safe_home'], 'fault_return_interrupted')

    def test_one_confirmed_return_then_one_disable(self):
        self.approve.return_value = True
        self.stop()
        self.approve.assert_called_once()
        self.assertEqual(self.events[-2:], ['disable', 'confirm_off'], self.arm.stop_log)
        self.assertTrue(self.arm.disabled_confirmed, self.arm.stop_log)
        self.assertGreater(self.rounds, 0)
        self.f.bus.disable_all.assert_called_once()
        self.assertEqual(self.arm.stop_log['safe_home'], 'fault_return_verified')

    def test_no_second_home_while_folding(self):
        self.arm.mark('fold')
        self.stop()
        self.approve.assert_not_called()
        self.assertEqual(self.events, [])

    def test_partial_writes_prevent_recovery(self):
        self.arm.link_batch_pending = True
        self.stop()
        self.assertEqual(self.events, [])
        self.approve.assert_not_called()

    def test_integrity_fault_is_not_recoverable(self):
        self.arm.fail(dm.LinkIntegrityFault('serial error', None))
        self.arm.finish(self.f.q.copy())
        self.assertEqual(self.events, [])
        self.f.sdk.disconnect.assert_not_called()
        self.f.sdk.disable_all.assert_not_called()
        self.release.assert_called_once()

    def test_enable_handshake_loss(self):
        self.arm.mark("after_enable")
        self.arm.fail(FeedbackLoss("lost", None))
        self.arm._stop_and_disconnect()
        self.assertEqual(self.events, [])
        self.f.sdk.disable_all.assert_not_called()
        self.f.sdk.disconnect.assert_not_called()
        self.release.assert_called_once()

    def test_live_read_position_before_command_not_advanced_target(self):
        approved = self.arm.link_last_sent.copy()
        self.arm._sent += .025
        obj = link.FaultReturn(self.arm, dm.MAX_AGE_S, dm.LOOP_TIMEOUT_S)
        np.testing.assert_array_equal(obj.target, approved)

    def test_fresh_confirmation_only(self):
        with patch.object(link.sys, 'stdin', Mock(isatty=lambda: True, fileno=lambda: 0)), \
                patch.object(link.sys, 'stdout', Mock(isatty=lambda: True)), \
                patch.object(link.termios, 'tcflush') as flush, \
                patch.object(link.select, 'select', return_value=([0], [], [])):
            for text, expected in [(b'yes\n', False), (b'q', False), (b'HOME\n', True)]:
                with patch.object(link.os, 'read', side_effect=[bytes([x]) for x in text]):
                    self.assertEqual(link._confirm(b'HOME', 'prompt'), expected)
            self.assertEqual(flush.call_count, 3)

    def test_return_deadline_during_send(self):
        self.approve.return_value = True
        first = next(iter(self.f.motors.values()))
        first.send_mit.side_effect = lambda *args: self.advance(.021)
        self.stop()
        self.assertIn("发令期限", self.arm.stop_log["link_stop_error"])
        self.assertEqual([m.send_mit.call_count for m in self.f.motors.values()], [2,1,1,1,1,1])
        self.f.bus.disable_all.assert_not_called()

    def test_fold_residual_requires_user_support(self):
        self.residual = .013
        self.approve.return_value = True
        self.stop()
        self.support.assert_called_once()
        self.f.bus.disable_all.assert_not_called()

    def test_supported_release_after_fold(self):
        self.residual = .013
        self.approve.return_value = self.support.return_value = True
        self.stop()
        self.support.assert_called_once()
        self.f.bus.disable_all.assert_called_once()
        self.assertTrue(self.arm.disabled_confirmed)

    def test_non_link_fault_keeps_old_protection(self):
        self.arm.fail(FeedbackFault("joint status 0xD", None))
        self.arm.finish(self.f.q)
        self.approve.assert_not_called()
        self.f.sdk.disable_all.assert_called_once()


if __name__ == '__main__':
    unittest.main()
