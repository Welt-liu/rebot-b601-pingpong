"""dm-port recorder regressions and frozen DM live-camera integration. No physical devices."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

import ball_stream as stream
from dm_ir_cache import IrCache
from dm_ir_replay import postprocess
from dm_ir_storage import STREAM, read_pair
from dm_board_check import BoardCheck


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.box = {"g_lo": 95, "g_hi": 255, "r_ref": 9}
        ir = {
            "R_cam_from_base": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            "t_cam_from_base": [0, 0.1, 1],
        }
        self.cal = {"d435": {"ir1": ir}, "points": [{"P": [0.0, 0.0, 0.02]}]}
        self.zero = np.full((96, 160), 32, np.uint8)
        self.images = np.stack([self.zero, self.zero])
        for i, img in enumerate(self.images):
            cv2.circle(img, (80 - 20 * i, 48), 8, 160, -1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "ir"
        self.loc = stream.IrBallLocator(self.cal, self.box, 400, 400, 80, 48, .05, shape=self.zero.shape)
        self.loc.set_empty(self.zero, self.zero)

    def submit(self, cache, n, images):
        pts, nl, nr = self.loc.locate(*images)
        cache.submit(n, n / 90, *images, self.loc, pts,
                     {"frame_l": n, "live_left": nl, "live_right": nr if nl else None})

    def log(self, name):
        return [json.loads(s) for s in (self.folder / name).read_text().splitlines()]

    def test_raw_data_contours_and_background(self):
        cache = IrCache(self.folder, self.loc, self.box, {})
        for n in range(20):
            if n == 12:
                self.loc.set_empty(self.zero + 1, self.zero + 1)
            images = self.images if n < 10 else [self.zero, self.images[1]]
            self.submit(cache, n, images)
        with patch.object(sys, "stdout", io.StringIO()) as output:
            cache.close()
        self.assertIn("DM IR 双目记录汇总", output.getvalue())
        self.assertIn("左目无候选 10", output.getvalue())
        summary = json.loads((self.folder / "summary.json").read_text())
        self.assertEqual(summary["results"]["no_left"], 10)
        self.assertIsNone(cache.error)
        self.assertEqual(cache.dropped, 0)
        self.assertFalse((self.folder / "frames.jsonl").exists())
        live = self.log("live.jsonl")
        self.assertTrue(all("arc" not in r and "stages" not in r and "board" not in r for r in live))
        self.assertEqual(live[0]["final_xyz_m"], live[0]["points"][0][0])
        self.assertIsNone(live[10]["live_right"])
        postprocess(self.folder)
        frames = self.log("frames.jsonl")
        self.assertEqual([r["seq"] for r in frames], list(range(20)))
        self.assertEqual(frames[-1]["empty"], 2)
        self.assertTrue(frames[0]["left"][0]["contour"])
        self.assertEqual(frames[0]["pairs"][0]["disp_px"], 20)
        np.testing.assert_array_equal(read_pair(self.folder, frames[0]["image"]), self.images)
        self.assertEqual(frames[10]["result"], "no_left")
        self.assertNotIn("final_xyz_m", frames[10])
        self.assertTrue(frames[10]["right"][0]["contour"])
        self.assertEqual(frames[10]["arc"]["reason"], "left_arc")
        self.assertEqual(len(self.log("timing.jsonl")), 20)

    def test_independent_lossless_blocks_and_truncated_tail(self):
        cache = IrCache(self.folder, self.loc, self.box, {})
        noise = np.random.default_rng(99).integers(0, 256, size=self.images.shape, dtype=np.uint8)
        noise[:, ::2] = 255
        original = noise.copy()
        for i, images in enumerate((self.images, noise, self.images)):
            self.submit(cache, i, images)
        cache.close()
        np.testing.assert_array_equal(noise, original)
        refs = [row["image"] for row in self.log("live.jsonl")]
        self.assertEqual(len(set(refs)), 3)
        np.testing.assert_array_equal(read_pair(self.folder, refs[1]), original)
        path = self.folder / STREAM
        with path.open("r+b") as f:
            f.truncate(path.stat().st_size - 1)
        with self.assertRaises(EOFError):
            read_pair(self.folder, refs[2])
        np.testing.assert_array_equal(read_pair(self.folder, refs[0]), self.images)

    def test_slow_writer_and_full_queue(self):
        cache = IrCache(self.folder, self.loc, self.box, {}, capacity=2)
        block, release = Event(), Event()

        def slow(*_):
            block.set()
            release.wait(2)

        with patch.object(cache, "_write", slow):
            try:
                self.submit(cache, 1, self.images)
                self.assertTrue(block.wait(1))
                for i in range(2, 10):
                    self.submit(cache, i, self.images)
                self.assertEqual(cache.dropped, 6)
            finally:
                release.set()
                cache.close()
        timing = self.log("timing.jsonl")
        self.assertEqual(len(timing), 9)
        self.assertEqual(sum(e["queued"] is False for e in timing), 6)
        self.assertTrue(all(len(e["points"]) == 1 and e["result"] == "valid" for e in timing))

    def test_writer_uses_frame_background_and_resets_board_history(self):
        from dm_ir_cache import Diagnostics, Frame
        observer = Diagnostics(self.loc, self.box, record_board=True)
        pts, *_ = self.loc.locate(*self.images)
        first = Frame(1, 1., *self.images, self.loc.used_background, pts, {})
        self.loc.set_empty(*self.images)
        self.loc.locate(*self.images)
        result = observer.inspect(first)
        self.assertEqual(result["board"]["pair_count"], 1)
        self.assertIs(observer.board_loc.used_background, first.background)
        self.assertIsNot(observer.board_loc.used_background, self.loc.used_background)
        observer.board.seed = (1., 20.)
        new = Frame(2, 1.01, *self.images, self.loc.used_background, [], {})
        self.assertEqual(observer.inspect(new)["board"]["reason"], "no_pair")
        self.assertIsNone(observer.board.seed)

    def test_limit_disables_recorder_only(self):
        cache = IrCache(self.folder, self.loc, self.box, {}, max_bytes=1)
        self.submit(cache, 1, self.images)
        self.submit(cache, 2, [self.zero] * 2)
        cache.close()
        self.assertIn("storage limit", cache.error)
        self.assertIn("存储空间不足", cache.error_message)
        self.assertEqual(len(self.loc.locate(*self.images)[0]), 1)
        self.assertEqual(json.loads((self.folder / "summary.json").read_text())["missing"], 2)

    def test_delayed_disk_error_does_not_destroy_live_trace(self):
        cache = IrCache(self.folder, self.loc, self.box, {}, capacity=128)
        with patch("dm_ir_cache.os.fsync", side_effect=OSError("disk write failed")):
            for i in range(100):
                self.submit(cache, i, self.images)
            cache.close()
        self.assertEqual(cache.error, "disk write failed")
        self.assertEqual(len(self.log("timing.jsonl")), 100)
        self.assertFalse((self.folder / "frames.jsonl").exists())

    def test_pair_rejection_and_mask_gates(self):
        cache = IrCache(self.folder, self.loc, self.box, {})
        for i, shift in enumerate(((6, 0), (0, 20), (0, -10))):
            self.submit(cache, i, [self.images[0], np.roll(self.images[1], shift, axis=(0, 1))])
        big = self.zero.copy()
        cv2.circle(big, (80, 48), 24, 160, -1)
        self.submit(cache, 3, [big, self.zero])
        self.loc.set_empty(*self.images)
        self.submit(cache, 4, self.images)
        cache.close()
        postprocess(self.folder)
        rows = self.log("frames.jsonl")
        self.assertEqual([row["pairs"][0]["status"] for row in rows[:3]],
                         ["vertical", "disparity", "outside_volume"])
        self.assertIn("short_radius", rows[3]["stages"][0]["rejected"][0]["reasons"])
        self.assertGreater(rows[4]["stages"][0]["gray_pixels"], 0)
        self.assertEqual(rows[4]["stages"][0]["foreground_pixels"], 0)

    def test_board_only_relaxes_lower_z_for_display(self):
        for dx, dz, expected in ((0, -.12, 1), (.30, -.12, 0), (0, .80, 0)):
            x, y, z = self.loc.R_cal @ (self.loc.c0 + [dx, 0, dz]) + self.loc.t_cal
            u, v = self.loc.cx + self.loc.fx*x/z, self.loc.cy + self.loc.fy*y/z
            candidates = [[(u, v, 8)], [(u - self.loc.fx*self.loc.B/z, v, 8)]]
            pairs = []
            with patch.object(self.loc, "_cands", side_effect=candidates):
                points, _, _ = self.loc.locate(*self.images, board_pairs=pairs)
            self.assertFalse(points)
            self.assertEqual(len(pairs), expected)

    def test_board_live_preview_never_opens_udp(self):
        K = SimpleNamespace(fx=400, fy=400, ppx=80, ppy=48)
        cam = Mock(K=K, B=.05, right_frame=101, right_time=2.001, domain="global_time")
        self.cal["wrist38_intrinsics"] = [400, 400, 80, 48, .05]
        cam.grab.side_effect = [(1, 98, self.zero, self.zero)] + [(2, i, *self.images) for i in range(9)]
        a = SimpleNamespace(box_src="synthetic", exposure=1400, gain=80, dm_ir_cache=self.folder,
                            volume="bounce", show=True, board_check=True)
        with (patch.object(stream, "IrPair", return_value=cam),
              patch.object(stream.socket, "socket") as socket,
              patch.object(cv2, "imshow") as show,
              patch.object(cv2, "destroyAllWindows") as destroy,
              patch.object(cv2, "waitKey", return_value=ord("q")),
              patch.object(stream, "time", wraps=stream.time) as timer):
            timer.time.side_effect = iter([0, 1, 4] + [5]*60)
            stream.live(a, self.cal, self.box)
        socket.assert_not_called()
        show.assert_called_once()
        destroy.assert_called_once()
        cam.close.assert_called_once()
        for row in self.log("timing.jsonl"):
            self.assertTrue(row["board"]["inside"])
            self.assertIsNone(row["t_ball_sent"])
            self.assertIsNone(row["sent_xyz_m"])
            self.assertEqual(row["sent_source"], "")
        self.assertEqual(len(self.log("frames.jsonl")), 9)

    def test_board_retries_refit_both_views_and_expire(self):
        self.loc.locate(*self.images)
        check = BoardCheck()
        pairs = [(np.array([0., 0., .1]), 80, 48, 8, 20)]

        def fit(loc, left, right, u, v, radius, disp, status):
            if left[0, 0] == 32:
                status["reason"] = "left_arc"
            elif disp == 22:
                status["reason"] = "disparity"
            else:
                self.assertEqual(disp, 20)
                status.update(reason="outside_volume", xyz_m=[u/1000, 0, .1],
                              left_uv=[u, v], right_uv=[u-20, v])

        with patch("dm_board_check.fit", fit):
            first = check.inspect(self.loc, 1., *self.images, pairs)
            self.assertEqual(first["method"], "diff")
            self.assertEqual(check.inspect(self.loc, 1.01, *self.images, [])["reason"], "no_pair")
            self.assertEqual(check.inspect(self.loc, 1.02, *self.images, pairs*2)["reason"], "ambiguous")
            pairs = [(pairs[0][0], 82, 48, 8, 22)]
            second = check.inspect(self.loc, 1.06, *self.images, pairs)
            self.assertEqual(second["method"], "retry")
            self.assertEqual(second["arc_xyz_m"][0], .082)
            self.assertAlmostEqual(second["seed_age_ms"], 60)
            stale = check.inspect(self.loc, 1.11, *self.images, pairs)
            self.assertNotIn("arc_xyz_m", stale)
            self.assertNotIn("retry_reason", stale)

    def test_live_no_extra_udp_even_with_arc_candidate(self):
        # Emulate grab, learn-empty and UDP. Force a successful arc diagnostic on a blank pair.
        K = SimpleNamespace(fx=400, fy=400, ppx=80, ppy=48)
        cam = Mock(K=K, B=.05, right_frame=101, right_time=2.001, domain="global_time")
        self.cal["wrist38_intrinsics"] = [400, 400, 80, 48, .05]
        cam.grab.side_effect = [(1, 98, self.zero, self.zero), (1.9, 99, *self.images),
                                (2, 100, self.zero, self.zero), KeyboardInterrupt()]
        a = SimpleNamespace(box_src="synthetic", exposure=1400, gain=80, dm_ir_cache=self.folder, volume="bounce", show=False)
        out = Mock()
        def detect(arc, loc, t, L, R, pts):
            cam.close.assert_called_once()
            out.close.assert_called_once()
            self.assertTrue((self.folder / "summary.json").exists())
            arc.status = {"reason": "arc_candidate"}
            return np.zeros(3), np.zeros((2,2))
        # Only suppress the live command listener. Keep both writer threads real.
        start = stream.threading.Thread.start
        def skip_receiver(thread):
            if thread._target.__name__ != "cmd_rx":
                start(thread)
        with (patch.object(stream, "IrPair", return_value=cam),
              patch.object(stream.socket, "socket", return_value=out),
              patch.object(stream.threading.Thread, "start", skip_receiver),
              patch.object(stream, "time", wraps=stream.time) as timer,
              patch("dm_arc.Arc.detect", detect)):
            timer.time.side_effect = iter([0, 1, 4] + [5]*50)
            stream.live(a, self.cal, self.box)
        cam.close.assert_called_once()
        out.sendto.assert_called_once()
        payload, address = out.sendto.call_args.args
        self.assertEqual(address, stream.DEPLOY)
        msg = json.loads(payload)
        self.assertEqual(set(msg), {"ball_base", "ray", "n", "t"})
        self.assertEqual(msg["n"], 99)
        rows = self.log("frames.jsonl")
        self.assertEqual(rows[1]["arc"]["reason"], "arc_candidate")
        self.assertEqual(rows[0]["board"]["pair_count"], 1)
        self.assertEqual(rows[1]["board"]["reason"], "no_pair")
        self.assertNotIn("t_board_done", rows[0])
        self.assertEqual(json.loads((self.folder/"config.json").read_text())["board_mode"], "observe")
        self.assertEqual(json.loads((self.folder/"summary.json").read_text())["missing"], 0)
        self.assertEqual(rows[0]["sent_source"], "regular")
        self.assertEqual(rows[1]["sent_source"], "")
        self.assertGreaterEqual(rows[1]["arc_ms"], 0)
        self.assertGreaterEqual(rows[1]["regular_ms"], 0)
        self.assertNotIn("t_arc_done", rows[1])
        self.assertTrue(rows[1]["offline"])
        self.assertEqual(json.loads((self.folder/"config.json").read_text())["arc_mode"], "observe")
        self.assertIsNone(rows[1]["t_ball_sent"])
        self.assertEqual((rows[1]["frame_l"], rows[1]["frame_r"]), (100, 101))
        self.assertEqual(rows[1]["t_right"], 2.001)
