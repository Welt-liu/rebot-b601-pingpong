"""Bounce v9 observation check: KalmanBallObservation vs the true ball, binned by the time since the last impact
(compare with the MuJoCo deploy BallEKF numbers). Arm holding home, balls dropped.

    bash il.sh scripts/check_kf_obs.py --dropout 0.5 --latency 1
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--dropout", type=float, default=0.02)
parser.add_argument("--latency", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import mdp, spec  # noqa: E402
from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV9EnvCfg  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE  # noqa: E402


def main() -> None:
    cfg = BounceV9EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.observations.policy.enable_corruption = False
    cfg.events.ball_push = None
    prm = cfg.observations.policy.ball.params
    prm.update(latency_range=(args_cli.latency, args_cli.latency), dropout_max=0.0, pos_noise_std=0.0,
               vel_noise_std=0.0, pos_bias_std=0.0)
    cfg.events.reset_ball.params.update(low_prob=0.0, rest_prob=0.0)
    cfg.episode_length_s = 4.0
    env = ManagerBasedRLEnv(cfg)
    obs, _ = env.reset()
    term = None  # class-based terms: the manager replaces cfg.func by the instance
    for c in env.observation_manager._group_obs_term_cfgs["policy"]:
        if isinstance(c.func, mdp.KalmanBallObservation):
            term = c.func
    assert term is not None, "KalmanBallObservation instance not found"
    term._drop[:] = args_cli.dropout
    PADDLE.resolve(env.scene)
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    since = torch.full((env.num_envs,), 9.9, device=env.device)
    prev_vz = None
    rows = []
    for step in range(150):
        obs, *_ = env.step(act)
        o = obs["policy"][:, 12:18]
        pb, vb = mdp.ball_pos_b(env), mdp.ball_vel_b(env)
        h = (pb - mdp.paddle_pos_b(env, PADDLE))[:, 2] - spec.BOUNCE.BALL_RADIUS
        if prev_vz is not None:
            imp = (prev_vz < -0.2) & (vb[:, 2] > 0.1) & (h < 0.03)
            since = torch.where(imp, torch.zeros_like(since), since + env.step_dt)
        prev_vz = vb[:, 2].clone()
        alive = h > -0.02
        rows.append(torch.stack([since, (o[:, :3] - pb).norm(dim=-1), (o[:, 3:] - vb).norm(dim=-1), alive.float()], -1))
    A = torch.cat(rows)
    A = A[A[:, 3] > 0]
    print(f"dropout {args_cli.dropout}, latency {args_cli.latency} steps", flush=True)
    for lo, hi in ((0, 0.02), (0.02, 0.04), (0.04, 0.06), (0.06, 0.1), (0.1, 9)):
        m = (A[:, 0] >= lo) & (A[:, 0] < hi)
        if int(m.sum()) < 5:
            continue
        e = A[m]
        print(f"   {1000 * lo:3.0f}-{(1000 * hi if hi < 9 else 999):3.0f} ms after impact: n {int(m.sum()):5d} | pos err median "
              f"{1000 * e[:, 1].median():5.1f} mm p90 {1000 * e[:, 1].quantile(0.9):5.1f} | vel err median "
              f"{e[:, 2].median():.2f} p90 {e[:, 2].quantile(0.9):.2f} m/s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
