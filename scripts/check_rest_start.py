"""Check the bounce v7 "ball lying still on the face" start: after a reset, where is the ball relative to the face
(height of its bottom above the face, should be ~0.8 mm), and does it stay on the face while the arm holds still?

    bash il.sh scripts/check_rest_start.py
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import mdp, spec  # noqa: E402
from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV7EnvCfg  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE  # noqa: E402


def main() -> None:
    cfg = BounceV7EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.events.reset_ball.params["low_prob"] = 0.0
    cfg.events.reset_ball.params["rest_prob"] = 1.0  # every env: ball lying on the face
    cfg.events.ball_push = None
    env = ManagerBasedRLEnv(cfg)
    env.reset()
    PADDLE.resolve(env.scene)
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)  # a=0 = home targets
    for step in range(16):
        rel = mdp.ball_pos_b(env) - mdp.paddle_pos_b(env, PADDLE)
        n = mdp.paddle_normal_b(env, PADDLE)
        h = (rel * n).sum(-1) - spec.BOUNCE.BALL_RADIUS  # ball bottom above the face
        lat = torch.norm(rel - (rel * n).sum(-1, keepdim=True) * n, dim=-1)
        v = mdp.ball_vel_b(env).norm(dim=-1)
        if step in (0, 1, 3, 7, 15):
            print(f"step {step:2d} ({0.02 * step:.2f} s): ball bottom above the face mm min {1000 * h.min():.1f} "
                  f"median {1000 * h.median():.1f} max {1000 * h.max():.1f} | off-center cm max {100 * lat.max():.1f} "
                  f"| speed m/s max {v.max():.2f}", flush=True)
        env.step(act)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
