#!/usr/bin/env python3
"""Fixed evaluation protocol for a catch-and-balance policy in Isaac Lab (same metrics as tools/sim2sim_catch.py).

    bash il.sh scripts/eval_catch.py --onnx deploy/policies/catch_v1_it1499.onnx [--keep_dr]

Deterministic policy (the exported ONNX), one 10 s episode per environment. --keep_dr keeps observation noise,
ball pushes and the random joint-target offset on (as in training).
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--onnx", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=100)
parser.add_argument("--keep_dr", action="store_true")
parser.add_argument("--ball_delay_ms", type=int, default=None, help="fixed camera->policy delay (multiple of 20 ms)")
parser.add_argument("--action_delay_ms", type=int, default=None, help="fixed policy->motor delay (multiple of 5 ms)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.catch_metrics import CatchEpisode, print_table  # noqa: E402
from rebot_lab.compat import t  # noqa: E402
from rebot_lab.tasks.catch.catch_env_cfg import CatchEnvCfg_PLAY  # noqa: E402

C = spec.CATCH


def main() -> None:
    cfg = CatchEnvCfg_PLAY()
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.keep_dr:
        cfg.observations.policy.enable_corruption = True
    else:
        cfg.actions.arm_action.target_bias_std = 0.0
    if args_cli.ball_delay_ms is not None:
        k = round(args_cli.ball_delay_ms / (spec.CONTROL_DT * 1000))
        cfg.observations.policy.ball.params["delay_range"] = (k, k)
    if args_cli.action_delay_ms is not None:
        k = round(args_cli.action_delay_ms / (spec.SIM_DT * 1000))
        cfg.actions.arm_action.delay_range = (k, k)
    env = ManagerBasedRLEnv(cfg=cfg)
    sess = ort.InferenceSession(str(args_cli.onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    robot, ball = env.scene["robot"], env.scene["ball"]
    pid = robot.find_bodies(spec.PADDLE_LINK)[0][0]
    n, dev = env.num_envs, env.device
    obs, _ = env.reset()
    eps = [CatchEpisode() for _ in range(n)]
    alive = np.ones(n, dtype=bool)
    kept = np.zeros(n, dtype=bool)
    with torch.inference_mode():
        for step in range(int(C.EPISODE_S / spec.CONTROL_DT)):
            o = obs["policy"].cpu().numpy()
            act = np.concatenate([sess.run(None, {name: o[i:i + 1]})[0] for i in range(n)], axis=0)
            obs, _, terminated, truncated, _ = env.step(torch.as_tensor(act, device=dev))
            bp, pp = t(ball.data.root_pos_w), t(robot.data.body_pos_w)[:, pid]
            vrel = t(ball.data.root_lin_vel_w) - t(robot.data.body_lin_vel_w)[:, pid]
            h = (bp[:, 2] - pp[:, 2] - C.BALL_RADIUS).cpu().numpy()
            d = torch.norm(bp[:, :2] - pp[:, :2], dim=-1).cpu().numpy()
            v = torch.norm(vrel, dim=-1).cpu().numpy()
            vz = t(ball.data.root_lin_vel_w)[:, 2].cpu().numpy()
            done = (terminated | truncated).cpu().numpy()
            trunc = truncated.cpu().numpy()
            for i in np.nonzero(alive)[0]:
                if done[i]:  # Isaac Lab already reset this env: the state now is the NEXT episode's, do not record it
                    alive[i] = False
                    kept[i] = bool(trunc[i])
                    continue
                eps[i].add((step + 1) * spec.CONTROL_DT, h[i], d[i], v[i], vz[i])
            if not alive.any():
                break
    lat = f"ball delay {cfg.observations.policy.ball.params['delay_range']} steps, command delay {cfg.actions.arm_action.delay_range} physics steps"
    print_table([e.summary(kept=bool(k)) for e, k in zip(eps, kept)], f"Isaac Lab catch eval{' (DR on)' if args_cli.keep_dr else ''} [{lat}]")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
