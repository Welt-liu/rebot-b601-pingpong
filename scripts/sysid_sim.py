#!/usr/bin/env python3
"""Replay a real-robot step test in Isaac Lab and save the simulated joint angles.

    # 1) on the real arm:   python real/sysid_real.py --joints 2 3 --out logs/sysid/real.csv
    # 2) here:              bash il.sh scripts/sysid_sim.py --real logs/sysid/real.csv
    # 3) compare:           python tools/compare_sysid.py logs/sysid/real.csv logs/sysid/sim.csv

The simulated arm starts at the first measured pose and receives the same targets at the same times.
Try parameter changes without editing spec.py:
    --armature-scale 2.0 --kp-scale 0.9 --kd-scale 1.2 --delay-ms 10
When the curves overlap, copy the winning values into source/rebot_lab/spec.py
(ARMATURE / MIT gains stay as on the robot; delay -> REACH.ACTION_DELAY_STEPS) and retrain.
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--real", type=Path, required=True, help="CSV recorded by real/sysid_real.py")
parser.add_argument("--out", type=Path, default=Path("logs/sysid/sim.csv"))
parser.add_argument("--armature-scale", type=float, default=1.0)
parser.add_argument("--kp-scale", type=float, default=1.0)
parser.add_argument("--kd-scale", type=float, default=1.0)
parser.add_argument("--delay-ms", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec, sysid  # noqa: E402
from rebot_lab.assets import REBOT_B601_RS_CFG  # noqa: E402
from rebot_lab.compat import set_joint_position_target, t, write_joint_state  # noqa: E402


def main() -> None:
    t_real, tgt_real, q_real = sysid.load_csv(args_cli.real)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=spec.SIM_DT, device=args_cli.device))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2500.0)
    light.func("/World/light", light)

    cfg = REBOT_B601_RS_CFG.copy()
    cfg.prim_path = "/World/Robot"
    for act in cfg.actuators.values():
        act.armature = {k: v * args_cli.armature_scale for k, v in act.armature.items()}
        act.stiffness = {k: v * args_cli.kp_scale for k, v in act.stiffness.items()}
        act.damping = {k: v * args_cli.kd_scale for k, v in act.damping.items()}
    robot = Articulation(cfg)
    sim.reset()

    dev = sim.device
    q0 = torch.tensor(q_real[0], dtype=torch.float32, device=dev).unsqueeze(0)
    write_joint_state(robot, q0, torch.zeros_like(q0))
    set_joint_position_target(robot, q0)
    robot.write_data_to_sim()
    robot.update(0.0)

    delay = args_cli.delay_ms / 1000.0
    rows = [(0.0, *tgt_real[0], *q_real[0])]
    t = 0.0
    while t <= t_real[-1] and simulation_app.is_running():
        # zero-order hold of the recorded target, shifted by the modelled delay
        k = int(np.searchsorted(t_real, t - delay, side="right")) - 1
        tgt = tgt_real[max(k, 0)]
        set_joint_position_target(robot, torch.tensor(tgt, dtype=torch.float32, device=dev).unsqueeze(0))
        robot.write_data_to_sim()
        sim.step(render=not args_cli.headless)
        robot.update(spec.SIM_DT)
        t += spec.SIM_DT
        rows.append((t, *tgt_real[max(k, 0)], *t(robot.data.joint_pos)[0].cpu().numpy()))

    sysid.save_csv(args_cli.out, rows)
    print(f"saved {len(rows)} samples to {args_cli.out}")


if __name__ == "__main__":
    main()
    simulation_app.close()
