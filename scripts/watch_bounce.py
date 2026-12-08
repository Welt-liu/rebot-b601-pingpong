#!/usr/bin/env python3
"""Watch an exported bounce or catch policy (ONNX) in the Isaac Lab GUI, in real time, until the window is closed.

    bash il.sh scripts/watch_bounce.py --viz kit --onnx deploy/policies/bounce_v4_tcp_il3_it1499.onnx
    bash il.sh scripts/watch_bounce.py --viz kit --task catch --onnx deploy/policies/catch_v2_it1499.onnx

The ONNX file is exactly what the real robot runs, so this does not depend on the rsl_rl checkpoint format.
Episodes reset automatically when the ball is lost or after 10 s. The terminal prints a line per episode.
"""

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--onnx", type=Path, required=True)
parser.add_argument("--task", choices=["bounce", "catch"], default="bounce")
parser.add_argument("--episode_s", type=float, default=None, help="shorter episodes = more drops to watch")
parser.add_argument("--no_stagger", action="store_true", help="reset all envs at the same time")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
parser.add_argument("--max_episodes", type=int, default=0, help="stop after this many finished episodes (0 = never)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.tasks.bounce.bounce_env_cfg import BounceEnvCfg_PLAY  # noqa: E402
from rebot_lab.tasks.catch.catch_env_cfg import CatchEnvCfg_PLAY  # noqa: E402

B = spec.BOUNCE


def main() -> None:
    cfg = CatchEnvCfg_PLAY() if args_cli.task == "catch" else BounceEnvCfg_PLAY()
    if args_cli.task == "catch":
        cfg.actions.arm_action.target_bias_std = 0.0
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.episode_s is not None:
        cfg.episode_length_s = args_cli.episode_s
    env = ManagerBasedRLEnv(cfg=cfg)
    sess = ort.InferenceSession(str(args_cli.onnx), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    n, dev = env.num_envs, env.device
    obs, _ = env.reset()
    ep_len = torch.zeros(n, device=dev)
    if not args_cli.no_stagger:  # spread the episode ends so there is always a ball being dropped somewhere
        env.episode_length_buf[:] = torch.randint(0, env.max_episode_length, (n,), device=dev)
        ep_len[:] = env.episode_length_buf.float() * spec.CONTROL_DT
    finished = 0
    wall_next = time.perf_counter()
    with torch.inference_mode():
        while simulation_app.is_running():
            o = obs["policy"].cpu().numpy()
            act = np.concatenate([sess.run(None, {name: o[i:i + 1]})[0] for i in range(n)], axis=0)
            obs, _, terminated, truncated, _ = env.step(torch.as_tensor(act, device=dev))
            ep_len += spec.CONTROL_DT
            done = terminated | truncated
            for i in torch.nonzero(done).flatten().tolist():
                finished += 1
                why = (("kept the ball on the paddle" if args_cli.task == "catch" else "kept the ball bouncing")
                       + " until the episode end") if bool(truncated[i]) else "lost the ball"
                print(f"env {i:2d}: {why} ({ep_len[i].item():5.2f} s)", flush=True)
            ep_len[done] = 0.0
            if args_cli.max_episodes and finished >= args_cli.max_episodes:
                break
            if args_cli.speed > 0:
                wall_next += spec.CONTROL_DT / args_cli.speed
                time.sleep(max(0.0, wall_next - time.perf_counter()))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
