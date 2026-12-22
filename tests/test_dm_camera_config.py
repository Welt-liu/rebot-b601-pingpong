"""Offline checks of the camera entry point. Never open a device or socket."""

import io
import json
from hashlib import sha256
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ball_stream as stream  # noqa: E402


class CameraConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"synthetic.json"
        path.write_text(json.dumps(dict(serial="synthetic",intrinsics=[425,425,424,240,.05],
            joint_solution=dict(R_cam_from_base=[[1,0,0],[0,0,-1],[0,1,0]],
                                t_cam_from_base_m=[-.4,.5,.8]))))
        patcher = patch.multiple(stream, DM_CAL=path,DM_SHA=sha256(path.read_bytes()).hexdigest())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_chinese_help_and_board_error(self):
        with patch.object(sys, "stdout", io.StringIO()) as output, self.assertRaises(SystemExit) as result:
            self.settings("--help")
        self.assertEqual(result.exception.code, 0)
        self.assertIn("显示帮助并退出", output.getvalue())
        self.assertIn("不收发 UDP", output.getvalue())
        with patch.object(sys, "stderr", io.StringIO()) as error, self.assertRaises(SystemExit) as result:
            self.settings("--board-check", "--replay", "unused")
        self.assertEqual(result.exception.code, 2)
        self.assertIn("不能与 --replay 同用", error.getvalue())

    def settings(self, *args, arm="dm", recording=None):
        with patch.object(stream.spec, "ARM", arm), patch.object(sys, "argv", ["ball_stream", *args]), \
                patch.object(stream, "newest_ir_summary", return_value=recording), \
                patch.object(stream, "live") as live:
            stream.main()
            live.assert_called_once()
            return live.call_args.args

    def test_dm_entry_and_base_frame(self):
        # Synthetic camera and actual model HOME.
        with patch.object(stream, "CAL", stream.ROOT / "config/calib_example/cams_to_base.json"):
            a, cal, box = self.settings("--show")
        self.assertEqual((a.show, a.calibration, a.exposure, a.gain), (True, "wrist38", 1400, 80))
        self.assertEqual((box["g_lo"], box["g_hi"], box["r_ref"]), (95, 255, 9))
        self.assertEqual(stream.DEPLOY, ("127.0.0.1", 9870))
        profile = cal["wrist38_intrinsics"]
        stream.check_ir_profile(cal, *profile)
        loc = stream.IrBallLocator(cal, box, *profile)
        np.testing.assert_allclose(loc.c0, [0.403215535, 0.000002605, 0.351901831], atol=1e-9)
        self.assertEqual(loc.pose[3:], ((262, 0, 590, 402), (226, 0, 555, 402)))
        # Project an actual in-volume ball through the frozen transform, then triangulate it.
        pose = json.loads(stream.DM_CAL.read_text())["joint_solution"]
        p = loc.c0 + [0.03, -0.01, 0.1]
        x, y, z = np.array(pose["R_cam_from_base"]) @ p + pose["t_cam_from_base_m"]
        u, v = loc.fx * x / z + loc.cx, loc.fy * y / z + loc.cy
        with patch.object(loc, "_cands", side_effect=[[(u, v, 9)], [(u - loc.fx * loc.B / z, v, 9)]]):
            pts, _, _ = loc.locate(None, None)
        np.testing.assert_allclose(pts[0][0], p, atol=1e-12)
        self.assertEqual(set(loc.message(1, pts[0][0], 2)), {"t", "n", "ball_base", "ray"})

    def test_board_command(self):
        a, cal, box = self.settings("--board-check", "--box", str(stream.DM_BOX),
                                    "--exposure", "1400", "--gain", "80")
        self.assertTrue(a.board_check and a.show)
        self.assertEqual((a.volume, a.calibration, a.exposure, a.gain), ("bounce", "wrist38", 1400, 80))
        self.assertEqual(box["r_ref"], 9.)
        self.assertIn("wrist38_intrinsics", cal)

    def test_standard_and_explicit_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "cams_to_base.json"
            cal.write_text('{"when": "new"}')
            summary = Path(tmp) / "summary.json"
            summary.write_text(json.dumps({"d435_mode": "ir", "ref": {"d435": {"box": {"g_lo": 70, "g_hi": 210,
                                                         "r_ref": 11}}}, "exposure_ms": 1.2, "gain": 84}))
            with patch.object(stream, "CAL", cal):
                for args, arm in [(("--calibration", "standard"), "dm"), ((), "rs")]:
                    a, data, _ = self.settings(*args, arm=arm, recording=summary)
                    self.assertEqual((data["when"], a.box_src, a.exposure, a.gain), ("new", str(summary), 1000, 80))
                a, data, box = self.settings(recording=summary)
                self.assertIn("wrist38_intrinsics", data)
                self.assertEqual((box["g_lo"], a.exposure, a.gain), (70, 1200, 84))
                a, data, box = self.settings("--box", str(summary), "--exposure", "1500")
                self.assertEqual((box["r_ref"], a.exposure, a.gain), (11, 1500, 84))
                box = Path(tmp) / "box.json"
                box.write_text('{"g_lo": 110, "g_hi": 240, "r_ref": 8}')
                a, _, data = self.settings("--box", str(box), "--gain", "70", "--exposure", "1200", recording=summary)
                self.assertEqual((data["g_lo"], a.exposure, a.gain), (110, 1200, 70))

    def test_mismatches(self):
        with self.assertRaises(SystemExit):
            self.settings("--calibration", "wrist38", arm="rs")
        with patch.object(stream, "DM_CAL", stream.DM_BOX), self.assertRaisesRegex(SystemExit, "校验失败"):
            self.settings()
        a, cal, box = self.settings()
        cam = Mock(K=SimpleNamespace(fx=420, fy=420, ppx=424, ppy=240), B=0.05)
        with patch.object(stream, "IrPair", return_value=cam), self.assertRaisesRegex(ValueError, "内参"):
            stream.live(a, cal, box)
        cam.close.assert_called_once()
