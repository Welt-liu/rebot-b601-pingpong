"""Supervised link-loss cleanup through MotorBridge on a private PTY only."""
from functools import partial
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dm_mit_loop as loop
import dm_link_stop as link

fixture, dm = loop.fixture, loop.dm
AXES = tuple(range(1, 7))


@unittest.skipUnless(fixture.HAS_AGE and hasattr(os, 'openpty') and dm.spec.ARM == 'dm'
                     and hasattr(fixture.get_abi().lib, 'rebot_dm_frame_pair_v2'),
                     'requires REBOT_ARM=dm and the project MotorBridge pair ABI')
class LinkStopPTYTests(unittest.TestCase):
    def setUp(self):
        f = self.f = loop.MITLoopTests()
        self.addCleanup(f.doCleanups)
        # finish() releases the native controller. Only the fixture's fallback
        # cleanup must tolerate an already freed handle, not the driver itself.
        close = fixture.Controller.close_bus

        def fallback(ctrl):
            if ctrl._ptr:
                close(ctrl)

        supervised = partial(dm.MonitoredDM, supervised_link_stop=True)
        with patch.object(fixture.Controller, 'close_bus', fallback), \
                patch.object(dm, 'MonitoredDM', supervised):
            f.setUp()
        f.arm.note_entry_confirmation()
        f.arm.smooth = False
        # Represent a running loop without ever starting a thread or enabling.
        f.robot.control_loop_active = f.arm._started = True
        f.robot.stop_control_loop = Mock(side_effect=lambda: setattr(f.robot, 'control_loop_active', False))
        self.forbidden = []
        for obj, names in ((f.robot, ('disconnect', 'enable_all', 'disable_all', 'start_control_loop')),
                           (f.pty.ctrl, ('shutdown', 'enable_all', 'disable_all'))):
            for name in names:
                spy = Mock(name=name, side_effect=AssertionError(name))
                setattr(obj, name, spy)
                self.forbidden.append(spy)

    def exercise(self, missing):
        arm, robot, pty = self.f.arm, self.f.robot, self.f.pty

        def mit(cycle, joint, response):
            return b'' if cycle and joint in missing else response

        def query(joint):
            # The failed axes stay silent even during the post-fault status check.
            if joint in missing:
                return b''
            return next(rx for tx, rx in wire if int.from_bytes(tx[13:17], 'little') == joint)

        with fixture.mit_responder(pty.master, missing=AXES, on_mit=mit, on_query=query) as wire, \
                patch.object(link, 'confirm_home', return_value=False) as confirm:
            pty.feed()
            start = arm._t = perf_counter()
            arm._loop(robot, .005)
            self.assertIsNone(arm.fault)
            sleep(max(0., start + .005 - perf_counter()))
            arm._loop(robot, .005)
            self.assertTrue(arm.link_loss, arm.fault)
            self.assertEqual(arm.mit_rounds_complete, 1)
            self.assertEqual(arm.stop_log['mit_fault_rx']['parsed_j1_j6'],
                             [int(j not in missing) for j in AXES])
            self.assertEqual([tx[21] for tx, _ in wire[12:]], list(missing))
            n = len(wire)
            arm._loop(robot, .005)  # latched even before foreground cleanup
            arm.finish(dm.spec.REST_JOINT_POS)
            arm.finish(dm.spec.REST_JOINT_POS)
            confirm.assert_not_called()

        # The responder rejects any enable/disable frame. Check the *only*
        # traffic after the fault was one six-axis status check, with no MIT.
        self.assertEqual([(int.from_bytes(tx[13:17], 'little'), tx[21], bool(rx))
                          for tx, rx in wire[n:]], [(2047, j, j not in missing) for j in AXES])
        self.assertEqual(arm.mit_calls_returned, 12)
        self.assertFalse(arm.stop_log['disable_requested'])
        self.assertIsNone(arm.disabled_confirmed)
        self.assertFalse(arm._started)
        robot.stop_control_loop.assert_called_once()
        self.assertIsNone(pty.ctrl._ptr)
        for spy in self.forbidden:
            spy.assert_not_called()

    def test_persistent_j6_loss(self):
        self.exercise((6,))

    def test_persistent_six_axis_loss(self):
        self.exercise(AXES)


if __name__ == '__main__':
    unittest.main()
