"""Offline MuJoCo check for the closed DM paddle mount."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "external/reBotArm_control_py/urdf/DM/meshes/collision"


@unittest.skipUnless(os.environ.get("REBOT_ARM") == "dm" and SDK.is_dir() and importlib.util.find_spec("mujoco"),
                     "requires REBOT_ARM=dm, MuJoCo and the DM SDK meshes")
class TestDmPaddleCarriers(unittest.TestCase):
    def test_closed_mount(self):
        import mujoco
        sys.path.insert(0, str(ROOT / "tools"))
        from mujoco_bounce_scene import build_model, set_home

        m = build_model()
        d = mujoco.MjData(m)
        set_home(m, d)
        wrist = d.body("end_link")
        self.assertEqual(m.nu, 6)

        def mesh_x(geom):
            # Project the compiled vertices onto the tool axis in the wrist frame.
            mesh = m.geom_dataid[geom]
            start = m.mesh_vertadr[mesh]
            vertices = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
            world = vertices @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
            return (world - wrist.xpos) @ wrist.xmat.reshape(3, 3)[:, 0]

        bases, = np.flatnonzero(m.geom_dataid == m.mesh("tcp_bases").id)
        rear = mesh_x(bases).min()
        for side in ("left", "right"):
            with self.subTest(side=side):
                geom = m.geom(f"cnc_{side}").id
                self.assertEqual(m.geom_bodyid[geom], m.body("end_link").id)
                self.assertEqual(m.geom_group[geom], 1)
                self.assertEqual(m.geom_contype[geom], 0)
                self.assertEqual(m.geom_conaffinity[geom], 0)
                self.assertAlmostEqual(mesh_x(geom).max(), rear, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
