"""Check the fixed joint calibration through the camera CLI without opening hardware or sockets."""
import json
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("REBOT_ARM", "dm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ball_stream as stream
import dm_drop_check


class JointCameraTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "capture"
        self.argv = ["ball_stream", "--calibration", "joint", "--dm-ir-cache", str(self.cache)]
        self.meta = dict(schema="dm_aruco_joint_candidate", serial="synthetic",
                         intrinsics=[425,425,424,240,.05],
                         T_ir1_from_base=[[1,0,0,-.4],[0,0,-1,.5],[0,1,0,.68],[0,0,0,1]])
        path = self.root / "synthetic.json"
        path.write_text(json.dumps(self.meta))
        self.digest = sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".sha256").write_text(self.digest+"\n")
        lock = patch.object(stream, "DM_JOINT_CAL", path)
        lock.start()
        self.addCleanup(lock.stop)
        fx, fy, cx, cy, baseline = self.meta["intrinsics"]
        self.cam = Mock(K=SimpleNamespace(fx=fx, fy=fy, ppx=cx, ppy=cy), B=baseline,
                        serial=self.meta["serial"], domain="global_time", right_frame=1, right_time=2.)

    def test_matches_drop_check_without_legacy_box_or_pose(self):
        (self.root / "joint_candidate.json").write_bytes(stream.DM_JOINT_CAL.read_bytes())
        ref, ref_box, _ = dm_drop_check.setup(self.root)
        with (patch.object(sys, "argv", self.argv), patch.object(stream, "live") as live,
              patch.object(stream, "newest_ir_summary", side_effect=AssertionError)):
            stream.main()
        args, cal, box = live.call_args.args
        self.assertEqual((args.exposure, args.gain, box), (1400, 80, ref_box))
        self.assertAlmostEqual(box["r_ref"], 425*.02/(.68+ref.c0[1]))
        loc = stream.IrBallLocator(cal, box, *self.meta["intrinsics"])
        np.testing.assert_array_equal(loc.c0, ref.c0)
        for current, expected in zip(loc.pose, ref.pose, strict=True):
            np.testing.assert_array_equal(current, expected)

    def test_mismatch_stops_before_socket(self):
        with (patch.object(sys, "argv", self.argv), patch.object(stream, "IrPair", return_value=self.cam),
              patch.object(stream.socket, "socket") as sock):
            with (patch.object(stream, "DM_JOINT_CAL", stream.DM_CAL),
                  self.assertRaisesRegex(SystemExit, "校验失败")):
                stream.main()
            with patch.object(self.cam, "B", .1), self.assertRaisesRegex(ValueError, "内参"):
                stream.main()
            self.cam.serial = "other"
            with self.assertRaisesRegex(ValueError, "序列号"):
                stream.main()
            self.assertEqual(self.cam.close.call_count, 2)
            sock.assert_not_called()

    def test_missing_or_wrong_pin(self):
        pin = stream.DM_JOINT_CAL.with_suffix(".sha256")
        pin.unlink()
        with self.assertRaisesRegex(SystemExit, "校验失败"):
            stream.joint_calibration()
        pin.write_text("0"*64)
        with self.assertRaisesRegex(SystemExit, "校验失败"):
            stream.joint_calibration()

    def test_capture_metadata_and_frozen_pose(self):
        zero = np.zeros((480, 848), np.uint8)
        self.cam.grab.side_effect = [(1, 0, zero, zero), (2, 1, zero, zero), KeyboardInterrupt()]
        start = stream.threading.Thread.start

        def offline(thread):
            self.assertNotEqual(thread._target.__name__, "watcher")
            if thread._target.__name__ != "cmd_rx":
                start(thread)

        with (patch.object(sys, "argv", self.argv + ["--box", str(stream.DM_BOX)]),
              patch.object(stream, "IrPair", return_value=self.cam),
              patch.object(stream.socket, "socket") as sock,
              patch.object(stream.threading.Thread, "start", offline),
              patch.object(stream, "time", wraps=stream.time) as timer):
            timer.time.side_effect = iter([0, 1, 4] + [5]*50)
            stream.main()
            sock.return_value.sendto.assert_not_called()
        cfg = json.loads((self.cache / "config.json").read_text())
        self.assertEqual(cfg["calibration"], "joint")
        self.assertEqual(cfg["calibration_sha256"], self.digest)
        self.assertEqual(cfg["candidate"], self.meta)
        self.assertEqual(cfg["arc_mode"], "offline")
        self.assertEqual(cfg["board_mode"], "off")
        self.assertAlmostEqual(cfg["box"]["r_ref"], 425*.02/(.68+cfg["face"][1]))
        np.testing.assert_array_equal(np.column_stack([cfg["rotation"], cfg["translation"]]),
                                      self.meta["T_ir1_from_base"][:3])
        self.assertTrue((self.cache / "empty_1.npy").is_file())
