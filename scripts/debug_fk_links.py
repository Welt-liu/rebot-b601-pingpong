#!/usr/bin/env python3
"""Debug helper for a failing check_fk: compare EVERY link's pose in Isaac Lab with numpy FK of the same URDF.

    ~/IsaacLab3/isaaclab.sh -p scripts/debug_fk_links.py            # Isaac Lab 3.0 (headless without --viz)

Prints, for the zero pose and for single-joint moves, which link first deviates, and whether the joint angles
the sim reports match what was written. Gravity is off, PD holds the written angles.
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", choices=["reach", "bounce"], default="reach")
parser.add_argument("--steps", type=int, default=20, help="physics steps holding each pose before comparing")
parser.add_argument("--random", type=int, default=0, help="also test N random poses inside the reach joint limits")
parser.add_argument("--ground", action="store_true", help="add the ground plane (as check_fk.py does)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.assets import make_b601_rs_cfg  # noqa: E402
from rebot_lab.compat import set_joint_position_target, t, to_wxyz, write_joint_state  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402

LINKS = ["link1", "link2", "link3", "link4", "link5", "link6", spec.EE_LINK]


def ang(q1, q2):
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(q1, q2)), -1.0, 1.0))))


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=spec.SIM_DT, device=args_cli.device))
    if args_cli.ground:
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/ground", ground)
    urdf = spec.REACH_URDF if args_cli.urdf == "reach" else spec.BOUNCE_URDF
    cfg = make_b601_rs_cfg(urdf, spec.REACH.DEFAULT_JOINT_POS if args_cli.urdf == "reach" else spec.BOUNCE.DEFAULT_JOINT_POS)
    cfg.prim_path = "/World/Robot"
    cfg.spawn.rigid_props.disable_gravity = True
    robot = Articulation(cfg)
    sim.reset()
    links = LINKS + ([spec.PADDLE_LINK] if args_cli.urdf == "bounce" else [])
    chains = {n: UrdfChain(urdf, tip_link=n) for n in links}
    ids = {n: robot.find_bodies(n)[0][0] for n in links}
    print("bodies:", robot.body_names)
    print("joints:", robot.joint_names)

    poses = [("zero", np.zeros(6))]
    for j in range(6):
        q = np.zeros(6)
        lo, hi = spec.URDF_JOINT_LIMITS[j]
        q[j] = 0.6 if hi >= 0.6 else 0.5 * (lo + hi)
        poses.append((f"joint{j + 1}={q[j]:+.2f}", q))
    poses.append(("default", np.array(cfg.init_state.joint_pos[n] for n in spec.JOINT_NAMES) if False else
                  np.array([cfg.init_state.joint_pos[n] for n in spec.JOINT_NAMES])))
    rng = np.random.default_rng(0)
    for k in range(args_cli.random):
        poses.append((f"random{k}", rng.uniform(spec.REACH.JOINT_LIMITS[:, 0], spec.REACH.JOINT_LIMITS[:, 1])))
    for name, q in poses:
        q = np.clip(q, spec.URDF_JOINT_LIMITS[:, 0], spec.URDF_JOINT_LIMITS[:, 1])
        qt = torch.tensor(q, dtype=torch.float32, device=sim.device).unsqueeze(0)
        for _ in range(args_cli.steps):
            write_joint_state(robot, qt, torch.zeros_like(qt))
            set_joint_position_target(robot, qt)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(spec.SIM_DT)
        q_sim = t(robot.data.joint_pos)[0].cpu().numpy()
        root_p = t(robot.data.root_pos_w)[0].cpu().numpy()
        lowest = float(t(robot.data.body_pos_w)[0, :, 2].min())
        line = [f"{name:14s} |q_sim-q| max {np.abs(q_sim - q).max():.4f} rad, lowest body z {lowest:+.3f} |"]
        for n in links:
            T = chains[n].fk(q_sim[:len(chains[n].joint_names)])
            p = t(robot.data.body_pos_w)[0, ids[n]].cpu().numpy() - root_p
            qs = to_wxyz(t(robot.data.body_quat_w)[0, ids[n]].cpu().numpy())
            line.append(f" {n}: {np.linalg.norm(p - T[:3, 3]) * 1000:5.1f}mm/{ang(qs, mat_to_quat_wxyz(T[:3, :3])):4.1f}d")
        print("".join(line), flush=True)
        if name == "zero":
            for n in links:
                p = t(robot.data.body_pos_w)[0, ids[n]].cpu().numpy() - root_p
                print(f"   {n:12s} sim {np.round(p, 4)}  urdf {np.round(chains[n].fk(q_sim[:len(chains[n].joint_names)])[:3, 3], 4)}")


if __name__ == "__main__":
    main()
    simulation_app.close()
