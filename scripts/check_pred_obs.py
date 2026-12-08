"""Bounce v8 observation check: PredictedBallObservation vs the true ball state (arm holding home, ball dropped).
With latency 3 steps and no dropouts the prediction must be exact in free flight; around the bounces it differs.

    bash il.sh scripts/check_pred_obs.py
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import mdp, spec  # noqa: E402
from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV8EnvCfg  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE  # noqa: E402


def main() -> None:
    cfg = BounceV8EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.observations.policy.enable_corruption = False
    cfg.events.ball_push = None
    prm = cfg.observations.policy.ball.params
    prm.update(latency_range=(3, 3), dropout_max=0.0, pos_noise_std=0.0, vel_noise_std=0.0, pos_bias_std=0.0)
    cfg.events.reset_ball.params.update(low_prob=0.0, rest_prob=0.0)
    env = ManagerBasedRLEnv(cfg)
    obs, _ = env.reset()
    PADDLE.resolve(env.scene)
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    free, near = [], []
    for step in range(60):
        obs, *_ = env.step(act)
        o = obs["policy"][:, 12:18]
        truth = torch.cat([mdp.ball_pos_b(env), mdp.ball_vel_b(env)], -1)
        rel = mdp.ball_pos_b(env) - mdp.paddle_pos_b(env, PADDLE)
        h = rel[:, 2] - spec.BOUNCE.BALL_RADIUS
        err_p = (o[:, :3] - truth[:, :3]).norm(dim=-1)
        err_v = (o[:, 3:] - truth[:, 3:]).norm(dim=-1)
        if step > 4:
            free.append(torch.stack([err_p[h > 0.08], err_v[h > 0.08]], -1) if bool((h > 0.08).any()) else torch.zeros(0, 2, device=env.device))
            near.append(torch.stack([err_p[h < 0.03], err_v[h < 0.03]], -1) if bool((h < 0.03).any()) else torch.zeros(0, 2, device=env.device))
    F, N = torch.cat(free), torch.cat(near)
    print(f"free flight (> 8 cm up): {len(F)} samples, position error median {1000 * F[:, 0].median():.2f} mm, "
          f"velocity error median {F[:, 1].median():.3f} m/s", flush=True)
    print(f"near / at the face (< 3 cm): {len(N)} samples, position error median {1000 * N[:, 0].median():.1f} mm "
          f"p90 {1000 * N[:, 0].quantile(0.9):.1f}, velocity error median {N[:, 1].median():.2f} m/s "
          f"p90 {N[:, 1].quantile(0.9):.2f}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
