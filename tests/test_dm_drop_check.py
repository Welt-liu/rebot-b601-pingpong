"""No camera or arm required."""
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

os.environ.setdefault("REBOT_ARM", "dm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dm_drop_check import IrCache, alignment, projected, record, setup
from dm_drop_review import review


class DropTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        meta = dict(schema="dm_aruco_joint_candidate", intrinsics=[425, 425, 424, 240, .05],
                    T_ir1_from_base=[[1, 0, 0, -.4], [0, 0, -1, .55],
                                     [0, 1, 0, .68], [0, 0, 0, 1]])
        (self.root / "joint_candidate.json").write_text(json.dumps(meta))
        self.loc, self.box, self.config = setup(self.root)
        bg = np.zeros(self.loc.shape, np.uint8)
        self.loc.set_empty(bg, bg)

    def pair(self, disparity):
        (x, y), r = projected(self.loc, .23)
        imgs = [np.zeros(self.loc.shape, np.uint8) for _ in range(2)]
        for img, u in zip(imgs, [x, x-disparity]):
            cv2.circle(img, (u, y), round(r), 205, -1)
        return imgs

    def test_direction_only(self):
        self.assertIsNone(alignment(self.loc, *self.loc.background))
        self.assertGreater(alignment(self.loc, *self.pair(48)), .2)
        self.assertLess(abs(alignment(self.loc, *self.pair(31))), .01)
        self.assertLess(alignment(self.loc, *self.pair(26)), -.1)

    def test_no_udp_and_replay(self):
        folder = self.root / "run"
        cache = IrCache(folder, self.loc, self.box, self.config)
        try:
            for i, disp in [(1, 48), (2, 31), (4, 31)]:
                record(cache, self.loc, [i/90, i, i/90, i], *self.pair(disp))
        finally:
            cache.close()
        output = StringIO()
        summary = review(folder, output)
        frames = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(all(f["t_ball_sent"] is None and not f["sent_source"] for f in frames))
        self.assertEqual(summary["frame_gaps"], [1, 1])
        self.assertEqual(summary["differing"], 0)
        self.assertEqual(summary["regular"], {"valid": 2, "outside_volume": 1})
        self.assertEqual(frames[0]["pairs"][0]["status"], "outside_volume")
        self.assertEqual(self.config["original_box"]["r_ref"], 9.)
        self.assertAlmostEqual(self.box["r_ref"], 12.5, places=3)


if __name__ == "__main__":
    unittest.main()
