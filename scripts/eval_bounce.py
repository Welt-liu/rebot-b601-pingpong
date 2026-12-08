#!/usr/bin/env python3
"""Fixed evaluation protocol for a bounce policy in Isaac Lab (PhysX), same metrics as tools/sim2sim_bounce.py.

    bash il.sh scripts/eval_bounce.py --onnx logs/rsl_rl/rebot_b601_bounce/<run>/exported/policy.onnx

Deterministic policy (the exported ONNX is the actor mean), observation noise off, random ball pushes off,
one 10 s episode per environment. Reports: mean survival time, share of full 10 s episodes, paddle hits per
episode, apex height above the paddle (mean +- std).
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--onnx", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--keep_dr", action="store_true", help="keep observation noise and ball pushes on")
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
from rebot_lab.tasks.bounce.bounce_env_cfg import BounceEnvCfg_PLAY  # noqa: E402

B = spec.BOUNCE


def main() -> None:
    cfg = BounceEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    if not args_cli.keep_dr:
        cfg.observations.policy.enable_corruption = False
        cfg.events.ball_push = None
    env = ManagerBasedRLEnv(cfg=cfg)
    sess = ort.InferenceSession(str(args_cli.onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    robot, ball = env.scene["robot"], env.scene["ball"]
    pid = robot.find_bodies(spec.PADDLE_LINK)[0][0]
    n, dev = env.num_envs, env.device
    obs, _ = env.reset()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    survival = torch.zeros(n, device=dev)
    hits = torch.zeros(n, device=dev)
    prev_vz = torch.zeros(n, device=dev)
    apex: list[float] = []
    steps = int(B.EPISODE_S / spec.CONTROL_DT)
    with torch.inference_mode():
        for step in range(steps):
            o = obs["policy"].cpu().numpy()
            # the exported ONNX has a fixed batch of 1 (that is what the robot runs): evaluate row by row
            act = np.concatenate([sess.run(None, {name: o[i:i + 1]})[0] for i in range(n)], axis=0)
            obs, _, terminated, truncated, _ = env.step(torch.as_tensor(act, device=dev))
            vz = t(ball.data.root_lin_vel_w)[:, 2].clone()
            h = t(ball.data.root_pos_w)[:, 2] - t(robot.data.body_pos_w)[:, pid, 2]
            hit = (prev_vz < -0.1) & (vz > 0.1) & (h < B.BALL_RADIUS + 0.03) & alive
            hits += hit.float()
            top = (prev_vz > 0) & (vz <= 0) & alive
            apex += (h[top] - B.BALL_RADIUS).tolist()
            prev_vz = vz.clone()
            done = (terminated | truncated) & alive
            survival[done] = (step + 1) * spec.CONTROL_DT
            alive &= ~done
            if not alive.any():
                break
    survival[alive] = B.EPISODE_S
    s = survival.cpu().numpy()
    print(f"\nIsaac Lab eval over {n} episodes: mean survival {s.mean():.2f} s, "
          f"full 10 s episodes {np.mean(s >= B.EPISODE_S - 0.021) * 100:.0f}%, hits/episode {hits.mean().item():.1f}, "
          f"apex {np.mean(apex) if apex else float('nan'):.3f} +- {np.std(apex) if apex else float('nan'):.3f} m")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
