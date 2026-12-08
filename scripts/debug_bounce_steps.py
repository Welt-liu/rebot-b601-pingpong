#!/usr/bin/env python3
"""Debug helper: step the bounce env with an ONNX policy and print, per policy step, the ball relative to the
paddle, the joint angles, and which termination term fired. Use it when eval_bounce.py reports short episodes.

    ~/IsaacLab3/isaaclab.sh -p scripts/debug_bounce_steps.py --onnx deploy/policies/bounce_v4_tcp_it1499.onnx
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--onnx", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=15)
parser.add_argument("--zero_action", action="store_true", help="hold the home pose instead of running the policy")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.compat import t  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE_HOME, BounceEnvCfg_PLAY  # noqa: E402

B = spec.BOUNCE
np.set_printoptions(precision=3, suppress=True)


def main() -> None:
    cfg = BounceEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    env = ManagerBasedRLEnv(cfg=cfg)
    sess = ort.InferenceSession(str(args_cli.onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    robot, ball = env.scene["robot"], env.scene["ball"]
    pid = robot.find_bodies(spec.PADDLE_LINK)[0][0]
    lo, hi = torch.tensor(B.JOINT_LIMITS[:, 0]), torch.tensor(B.JOINT_LIMITS[:, 1])
    a_home = (2 * (torch.tensor(B.DEFAULT_JOINT_POS) - lo) / (hi - lo) - 1).float()
    obs, _ = env.reset()
    print("PADDLE_HOME (base frame, numpy FK):", np.round(PADDLE_HOME, 4))
    print("env origins:", t(env.scene.env_origins).cpu().numpy())
    print("robot root pos:", t(robot.data.root_pos_w).cpu().numpy(), "quat:", t(robot.data.root_quat_w).cpu().numpy())
    print("default joint pos:", t(robot.data.default_joint_pos)[0].cpu().numpy(), "spec:", np.array(B.DEFAULT_JOINT_POS))
    tm = env.termination_manager
    origins = t(env.scene.env_origins).cpu().numpy()
    rr = t(robot.data.root_pos_w).cpu().numpy()
    bb = t(ball.data.root_pos_w).cpu().numpy()
    pw = t(robot.data.body_pos_w)[:, pid].cpu().numpy()
    for i in range(env.num_envs):
        print(f"env {i:2d}: origin {origins[i]}  robot root {rr[i]}  paddle {pw[i]}  ball {bb[i]}  ball-root {bb[i] - rr[i]}")
    for step in range(args_cli.steps):
        o = obs["policy"].cpu().numpy()
        if args_cli.zero_action:
            act = a_home.repeat(env.num_envs, 1).numpy()
        else:
            act = np.concatenate([sess.run(None, {name: o[i:i + 1]})[0] for i in range(env.num_envs)], axis=0)
        if step < 2:
            print(f"obs[0] = {o[0]}")
            print(f"act[0] = {act[0]}")
        obs, _, terminated, truncated, _ = env.step(torch.as_tensor(act, device=env.device))
        bp = t(ball.data.root_pos_w)[0].cpu().numpy() - t(robot.data.root_pos_w)[0].cpu().numpy()
        pp = t(robot.data.body_pos_w)[0, pid].cpu().numpy() - t(robot.data.root_pos_w)[0].cpu().numpy()
        q = t(robot.data.joint_pos)[0].cpu().numpy()
        fired = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
        print(f"step {step:2d}: ball-paddle {bp - pp}  paddle {pp}  q {q}  done {bool(terminated[0] | truncated[0])} {fired}")
        done_all = (terminated | truncated).cpu().numpy()
        if done_all.any():
            per = {n: np.nonzero(tm.get_term(n).cpu().numpy())[0].tolist() for n in tm.active_terms}
            print(f"         done envs {np.nonzero(done_all)[0].tolist()}  by term {per}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
