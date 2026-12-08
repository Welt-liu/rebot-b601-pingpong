#!/usr/bin/env python3
"""Stage-1 acceptance test: is the robot inside Isaac Lab the same robot as the SDK URDF?

    bash il.sh scripts/check_fk.py

Checks
  1. joint order in the articulation == spec.JOINT_NAMES (the policy's observation/action order)
  2. joint limits seen by Isaac Lab == spec.REACH.JOINT_LIMITS (used to rescale actions)
  3. total mass ~= the URDF's measured mass
  4. for random joint angles, gripper_end pose in Isaac Lab == numpy FK of the SDK URDF
     (catches flipped joint axes / wrong zero offsets, the #1 sim2real killer)
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--samples", type=int, default=50)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import faulthandler  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

faulthandler.dump_traceback_later(180, repeat=True)  # prints where we are if a stage hangs

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.assets import REBOT_B601_RS_CFG  # noqa: E402
from rebot_lab.compat import body_masses, set_joint_position_target, t, to_wxyz, write_joint_state  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    return float(2.0 * np.arccos(np.clip(abs(np.dot(q1, q2)), -1.0, 1.0)))


def main() -> None:
    print("[stage] creating simulation context", flush=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=spec.SIM_DT, device=args_cli.device))
    sim.set_camera_view([1.2, 1.2, 0.9], [0.3, 0.0, 0.3])
    # no ground plane: random poses can put links below z = 0, and ground contact would push the arm away
    # from the written angles (a contact effect, not a kinematics error)
    light = sim_utils.DomeLightCfg(intensity=2500.0)
    light.func("/World/light", light)

    cfg = REBOT_B601_RS_CFG.copy()  # deep copy: we modify it below
    cfg.prim_path = "/World/Robot"
    cfg.spawn.rigid_props.disable_gravity = True  # pure kinematics check
    print("[stage] spawning robot (URDF -> USD conversion on first run)", flush=True)
    robot = Articulation(cfg)
    print("[stage] sim.reset() (PhysX parses the scene, cooks collision meshes)", flush=True)
    sim.reset()
    print("[stage] running checks", flush=True)

    ok = True
    # 1. joint order
    print("[1] articulation joints:", robot.joint_names)
    if list(robot.joint_names) != list(spec.JOINT_NAMES):
        ok = False
        print("    FAIL: expected", list(spec.JOINT_NAMES))
    # 2. limits
    lim = t(robot.data.soft_joint_pos_limits)[0].cpu().numpy()
    print("[2] joint limits in sim:\n", np.round(lim, 4))
    if not np.allclose(lim, spec.REACH.JOINT_LIMITS, atol=1e-3):
        ok = False
        print("    FAIL: expected\n", spec.REACH.JOINT_LIMITS)
    # 3. mass
    masses = body_masses(robot)[0].numpy()
    print(f"[3] total mass in sim: {masses.sum():.4f} kg (SDK URDF says 6.5503 kg), bodies: {robot.body_names}")
    if abs(masses.sum() - 6.5503) > 0.01:
        ok = False
        print("    FAIL: mass mismatch")

    # 4. FK
    chain = UrdfChain(spec.SDK_URDF, tip_link=spec.EE_LINK)
    ee_id = robot.find_bodies(spec.EE_LINK)[0][0]
    rng = np.random.default_rng(0)
    lo, hi = spec.REACH.JOINT_LIMITS[:, 0], spec.REACH.JOINT_LIMITS[:, 1]
    worst_p, worst_r = 0.0, 0.0
    for _ in range(args_cli.samples):
        q = rng.uniform(lo, hi)
        qt = torch.tensor(q, dtype=torch.float32, device=sim.device).unsqueeze(0)
        # hold the pose a few steps: Isaac Lab 3.0 refreshes body poses lazily, one step after a joint write the
        # link poses can still be those of the previous sample (2.x refreshed them immediately)
        for _ in range(5):
            write_joint_state(robot, qt, torch.zeros_like(qt))
            set_joint_position_target(robot, qt)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(spec.SIM_DT)
        q_sim = t(robot.data.joint_pos)[0].cpu().numpy()
        T = chain.fk(q_sim)  # compare at the angles the sim actually has after the step
        p_sim = (t(robot.data.body_pos_w)[0, ee_id] - t(robot.data.root_pos_w)[0]).cpu().numpy()
        quat_sim = to_wxyz(t(robot.data.body_quat_w)[0, ee_id].cpu().numpy())
        worst_p = max(worst_p, float(np.linalg.norm(p_sim - T[:3, 3])))
        worst_r = max(worst_r, quat_angle(quat_sim, mat_to_quat_wxyz(T[:3, :3])))
    print(f"[4] FK over {args_cli.samples} random poses: max position error {worst_p * 1000:.2f} mm, "
          f"max orientation error {np.degrees(worst_r):.2f} deg")
    if worst_p > 2e-3 or np.degrees(worst_r) > 1.0:
        ok = False
        print("    FAIL: Isaac Lab kinematics differ from the SDK URDF")

    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
    simulation_app.close()
