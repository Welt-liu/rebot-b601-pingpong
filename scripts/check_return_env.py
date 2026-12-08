"""Table-tennis return env check (no policy: the arm holds the ready pose): where the player's balls arrive, how
many hit the still paddle, what the judge says, when the ball is first seen and how good the filtered estimate is.

    bash il.sh scripts/check_return_env.py
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--v4", action="store_true", help="the v4 env (safe zones, shot mix)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import mdp, spec  # noqa: E402
from rebot_lab.mdp.table_tennis import _state  # noqa: E402
from rebot_lab.tasks.table_tennis.return_env_cfg import PADDLE, ReturnEnvCfg  # noqa: E402
from rebot_lab.tasks.table_tennis.return_v4_env_cfg import ReturnV4EnvCfg  # noqa: E402


def main() -> None:
    cfg = ReturnV4EnvCfg() if args_cli.v4 else ReturnEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.observations.policy.enable_corruption = False
    env = ManagerBasedRLEnv(cfg)
    obs, _ = env.reset()
    PADDLE.resolve(env.scene)
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    N = env.num_envs
    first_seen = torch.full((N,), -1.0, device=env.device)
    outcomes = {"hit": 0, "returned": 0, "missed": 0, "timeout": 0}
    scores, seen_before, est_err_p, est_err_v, arrive_err, speeds = [], [], [], [], [], []
    t_step = torch.zeros(N, device=env.device)
    by_n = []
    v4 = {"episodes": 0, "played": 0, "hit_played": 0, "hit_unplayed": 0, "zone_stop": 0, "max_out": 0.0}
    for k in range(args_cli.steps):
        st = _state(env)
        in_zone_before = st["in_zone"].clone()
        obs, rew, term, trunc, extras = env.step(act)
        st = _state(env)
        if args_cli.v4:
            done_ = term | trunc
            v4["episodes"] += int(done_.sum())
            v4["played"] += int((done_ & in_zone_before).sum())
            v4["hit_played"] += int((st["hit_now"] & st["in_zone"]).sum())
            v4["hit_unplayed"] += int((st["hit_now"] & ~st["in_zone"]).sum())
            v4["zone_stop"] += int(env.termination_manager.get_term("zone_violation").sum())
            v4["max_out"] = max(v4["max_out"], float(mdp.sector_out_dist(mdp.paddle_pos_b(env, PADDLE), spec.RETURN_V4.MOTION_ZONE).max()))
        o = obs["policy"]
        ball = o[:, 12:19]
        seen = ball[:, 6] > 0.5
        newly = seen & (first_seen < 0)
        first_seen[newly] = t_step[newly]
        # estimate error while seen and before the hit
        bp, bv = mdp.ball_pos_b(env), mdp.ball_vel_b(env)
        m = seen & ~st["hit"]
        if m.any():
            term_obj = [c.func for c in env.observation_manager._group_obs_term_cfgs["policy"] if isinstance(c.func, mdp.ReturnBallObservation)][0]
            nm = term_obj._n[m].cpu()
            ep_ = (ball[m, :3] - bp[m]).norm(dim=-1).cpu(); ev_ = (ball[m, 3:6] - bv[m]).norm(dim=-1).cpu()
            est_err_p.append(ep_); est_err_v.append(ev_)
            by_n.append(torch.stack([nm.float(), ep_, ev_], -1))
        hn = st["hit_now"]
        if hn.any():
            outcomes["hit"] += int(hn.sum())
            seen_before.append((t_step[hn] - first_seen[hn]).cpu())
            speeds.append(bv[hn].norm(dim=-1).cpu())
        rn = st["ret_now"]
        if rn.any():
            outcomes["returned"] += int(rn.sum())
            scores.append(st["score"][rn].cpu())
        outcomes["missed"] += int(st["miss_now"].sum())
        outcomes["timeout"] += int((trunc & ~term).sum())
        done = term | trunc
        t_step += env.step_dt
        t_step[done] = 0.0
        first_seen[done] = -1.0
    if args_cli.v4:
        print("\n=== v4 ===", v4, "| reward terms:", [n for n in env.reward_manager.active_terms])
    cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0)  # noqa: E731
    print("\n=== return env check (arm still at the ready pose) ===")
    print("outcomes:", outcomes, "| judge totals: hits", int(st["n_hit"]), "returned", int(st["n_ret"]), "missed",
          int(st["n_miss"]), f"mean score {float(st['sum_score']) / max(1, int(st['n_ret'])):.2f}, score > 0.5: {int(st['n_good'])}")
    s = cat(scores)
    if len(s):
        print(f"return score (0..1, still paddle): mean {s.mean():.2f}, > 0.5: {(s > 0.5).float().mean():.0%}")
    sb = cat(seen_before)
    if len(sb):
        print(f"first seen before the hit: median {1000 * sb.median():.0f} ms (10 % {1000 * sb.quantile(0.1):.0f})")
    sp = cat(speeds)
    if len(sp):
        print(f"ball speed at the paddle: median {sp.median():.2f} m/s")
    ep, ev = cat(est_err_p), cat(est_err_v)
    if len(ep):
        print(f"estimate error while seen (before the hit): position median {1000 * ep.median():.1f} mm, 90 % "
              f"{1000 * ep.quantile(0.9):.1f} mm; velocity median {ev.median():.2f} m/s, 90 % {ev.quantile(0.9):.2f}")
    if by_n:
        A = torch.cat(by_n)
        for lo, hi in ((2, 3), (3, 5), (5, 8), (8, 12), (12, 99)):
            mm = (A[:, 0] >= lo) & (A[:, 0] < hi)
            if mm.any():
                print(f"  frames seen {lo:2d}-{hi - 1:2d}: position error median {1000 * A[mm, 1].median():5.1f} mm, 90 % "
                      f"{1000 * A[mm, 1].quantile(0.9):6.1f}; velocity median {A[mm, 2].median():.2f}, 90 % {A[mm, 2].quantile(0.9):.2f} m/s")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
