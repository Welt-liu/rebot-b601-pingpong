"""Bounce v10 check: the policy's joint observation = true joint angles - the hidden per-episode bias, and the bias
tilts the real paddle. Prints the bias statistics and checks obs = q - bias.

    bash il.sh scripts/check_hidden_tilt.py
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import mdp  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE  # noqa: E402
from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV10EnvCfg  # noqa: E402


def main() -> None:
    cfg = BounceV10EnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.observations.policy.enable_corruption = False
    env = ManagerBasedRLEnv(cfg)
    env.reset()
    PADDLE.resolve(env.scene)
    term = env.action_manager.get_term("arm_action")
    # hold the default pose in the policy's belief: raw action that maps to the default joint targets
    for _ in range(60):
        act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        env.step(act)
    q_obs = mdp.joint_pos_rel_believed(env)
    from isaaclab.envs.mdp import joint_pos_rel

    q_true = joint_pos_rel(env)
    diff = (q_true - q_obs) - term._bias
    print("bias std per joint (deg):", [round(float(x), 2) for x in torch.rad2deg(term._bias.std(0))])
    print("max |(q_true - q_obs) - bias| (deg):", float(torch.rad2deg(diff.abs().max())))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
