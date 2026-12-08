#!/usr/bin/env python3
"""Ball drop test in Isaac Lab (PhysX): paddle held at the home pose, ball dropped from a fixed height.
Measures the EFFECTIVE restitution e = sqrt(rebound / drop) for several nominal ball restitutions, so it can
be compared 1:1 with `python tools/mujoco_bounce_scene.py --drop-test` and with a real drop test.

    bash il.sh scripts/isaac_drop_test.py
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--drop", type=float, default=0.30, help="drop height of the ball bottom above the face (m)")
parser.add_argument("--mode", choices=["env", "spawn", "ball", "both"], default="env",
                    help="spawn: only the spawned materials; ball: write ball material via the tensor API (what the "
                         "randomization event does); both: write ball AND robot materials; env: keep the task's own "
                         "material events and report the effective restitution they produce")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.compat import get_materials, set_materials, t, write_root_state  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import BounceEnvCfg_PLAY  # noqa: E402

B = spec.BOUNCE
NOMINAL = [0.75, 0.80, 0.85, 0.90, 0.92]


def main() -> None:
    cfg = BounceEnvCfg_PLAY()
    cfg.scene.num_envs = len(NOMINAL)
    cfg.observations.policy.enable_corruption = False
    for name in ("ball_push", "ball_mass", "paddle_mass", "actuator_gains", "joint_armature"):
        setattr(cfg.events, name, None)
    if args_cli.mode != "env":
        cfg.events.ball_material = None
        cfg.events.paddle_material = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.events.reset_ball.params["pose_range"] = {}
    cfg.events.reset_ball.params["velocity_range"] = {}
    cfg.terminations.ball_dropped = None
    cfg.terminations.ball_out = None
    env = ManagerBasedRLEnv(cfg=cfg)
    robot, ball = env.scene["robot"], env.scene["ball"]
    dev = env.device

    # per-env nominal restitution (same mechanism as the randomization event: write the ball's material)
    envs = torch.arange(len(NOMINAL))
    if args_cli.mode in ("ball", "both"):
        mats = get_materials(ball)
        for i, e in enumerate(NOMINAL):
            mats[i, :, 2] = e
        set_materials(ball, mats, envs)
    if args_cli.mode == "both":
        rm = get_materials(robot)
        for i, e in enumerate(NOMINAL):
            rm[i, :, 2] = e
        set_materials(robot, rm, envs)
    print(f"[mode={args_cli.mode}] ball material now:", get_materials(ball)[:, 0].tolist())

    lo, hi = torch.tensor(B.JOINT_LIMITS[:, 0], device=dev), torch.tensor(B.JOINT_LIMITS[:, 1], device=dev)
    a_home = (2 * (torch.tensor(B.DEFAULT_JOINT_POS, device=dev) - lo) / (hi - lo) - 1).float()
    act = a_home.repeat(env.num_envs, 1)
    env.reset()
    pid = robot.find_bodies(spec.PADDLE_LINK)[0][0]
    # settle the arm under gravity with the ball parked far above
    for _ in range(50):
        st = t(ball.data.default_root_state).clone()
        st[:, :3] = env.scene.env_origins + torch.tensor([0.0, 0.0, 3.0], device=dev)
        write_root_state(ball, st)
        env.step(act)
    face = t(robot.data.body_pos_w)[:, pid].clone()
    st = t(ball.data.default_root_state).clone()
    st[:, :3] = face + torch.tensor([0.0, 0.0, B.BALL_RADIUS + args_cli.drop], device=dev)
    st[:, 7:] = 0.0
    write_root_state(ball, st)
    rising = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    apex = torch.full((env.num_envs,), float("nan"), device=dev)
    prev_vz = torch.zeros(env.num_envs, device=dev)
    for _ in range(100):
        env.step(act)
        vz = t(ball.data.root_lin_vel_w)[:, 2].clone()
        h = t(ball.data.root_pos_w)[:, 2] - t(robot.data.body_pos_w)[:, pid, 2] - B.BALL_RADIUS
        rising |= vz > 0.05
        top = rising & (prev_vz > 0) & (vz <= 0) & torch.isnan(apex)
        apex[top] = h[top]
        prev_vz = vz.clone()
    ball_e = get_materials(ball)[:, 0, 2].tolist()
    for e, eb, a in zip(NOMINAL, ball_e, apex.cpu().numpy()):
        label = f"ball material e={eb:.3f}" if args_cli.mode == "env" else f"nominal restitution {e:.2f}"
        print(f"{label} -> effective {np.sqrt(max(a, 0) / args_cli.drop):.3f} "
              f"(rebound {a * 100:.1f} cm from {args_cli.drop * 100:.0f} cm)")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
