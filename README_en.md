<p align="right">
  <a href="./README.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-8c959f?style=for-the-badge"/></a>
  <a href="./README_en.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"/></a>
</p>

# reBot Ping-Pong: Ball Balancing · Bouncing · Rally on a Desktop Arm

**Sim2Real table-tennis skills on the Seeed reBot Arm B601-RS: a 3D-printed paddle, one RealSense D435i, and policies trained in Isaac Lab.**

<p align="center">
  <img src="docs/images/banner.png" alt="reBot Ping-Pong" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Robot-reBot%20Arm%20B601--RS-ff7a1a" alt="robot"/>
  <img src="https://img.shields.io/badge/Sim-Isaac%20Lab%203.0%20%7C%20MuJoCo-76b900" alt="sim"/>
  <img src="https://img.shields.io/badge/RL-PPO%20(rsl--rl)-1f6feb" alt="rl"/>
  <img src="https://img.shields.io/badge/Camera-RealSense%20D435i-0071c5" alt="camera"/>
  <img src="https://img.shields.io/badge/Software%20License-Apache--2.0-blue" alt="software license"/>
  <img src="https://img.shields.io/badge/Hardware%20License-CERN--OHL--W--2.0-green" alt="hardware license"/>
  <img src="https://img.shields.io/badge/Rally-WIP-yellow" alt="status"/>
</p>

<p align="center">
  <a href="#run-it-locally"><b>Run it locally</b></a> &nbsp;·&nbsp;
  <a href="#how-the-project-fits-together"><b>How it fits together</b></a> &nbsp;·&nbsp;
  <a href="#documentation"><b>Docs</b></a> &nbsp;·&nbsp;
  <a href="hardware/README.md"><b>Print files</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><b>reBot Arm</b></a>
</p>

---

## Contents

- [Introduction](#introduction)
- [The Three Demos](#the-three-demos)
- [How the Project Fits Together](#how-the-project-fits-together)
- [Run It Locally](#run-it-locally)
- [Scene and Camera Layout](#scene-and-camera-layout)
- [Hardware](#hardware)
- [Safety](#safety)
- [Roadmap and Status](#roadmap-and-status)
- [Documentation](#documentation)
- [Repository Structure](#repository-structure)
- [FAQ](#faq)
- [Acknowledgments](#acknowledgments) · [License](#license) · [Citation](#citation)

## Introduction

This repository makes a **Seeed reBot Arm B601-RS** (a 6-DoF desktop arm) play with a ping-pong ball. The setup has a **3D-printed paddle** in place of the gripper fingers and one **Intel RealSense D435i** placed beside the table. Code, trained policies, print files, calibration tools and lessons learned are all open.

**You can run all three demos in MuJoCo on a normal Linux PC, with no GPU and no robot**, in about ten minutes. See [Run It Locally](#run-it-locally).

- **Three demos, from easy to hard**: keep a ball centered on the paddle, bounce it continuously, and return a lob to a person (work in progress).
- **One set of parameters for sim and real**: `source/rebot_lab/spec.py` is the only place that defines joints, limits, gains, poses, rates and the observation layout.
- **The arm calibrates the camera**: a ball taped to the paddle is carried to ~20 poses. Forward kinematics gives the ground truth and PnP returns the extrinsics (leave-one-out median error **0.48 mm**). No markers are placed in the workspace.
- **Training includes the real robot's flaws**: delays, friction, zero-offset errors, a hidden paddle tilt and camera noise. The policy sees the ball through **the same Kalman filter used on the robot**.
- **Sim2sim before sim2real**: every policy first runs in MuJoCo **through the real deployment code**.

## The Three Demos

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/balance_real.png" width="100%"/><br/><b>① Ball balancing</b><br/><sub>real-robot log</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_bounce_mujoco.gif" width="100%"/><br/><b>② Ball bouncing</b><br/><sub>MuJoCo, deployment code</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_return_mujoco.gif" width="100%"/><br/><b>③ Table-tennis rally (WIP)</b><br/><sub>MuJoCo, 2× slow</sub></td>
</tr>
</table>

<!-- Real-robot videos: open this README in GitHub's web editor and drag an .mp4 (≤ 10 MB, made with
     tools_docs/make_readme_media.py) onto an empty line under each demo below. GitHub uploads it and
     inserts a https://github.com/user-attachments/assets/... link that plays inline. -->

### ① Ball balancing: a classical controller, no camera extrinsics needed

The ball is put anywhere on the paddle. It rolls back to the center and stays there. Only the two wrist joints move.
- **How**: PID on the ball position sets the paddle tilt (`ë = 0.6·g·δ` for a rolling thin-shell ball). A Kalman filter takes the commanded tilt as an input, so it predicts away the ~40 ms delay. The ball position is the camera ray intersected with the paddle plane (~0.15 mm static jitter).
- **No extrinsics**: at start-up J4 and J6 each move 3° and back, and the camera measures the joint → tilt map directly.
- **Results**: real ball jitter 0.13 mm. In MuJoCo, with all disturbances combined, 6/6 balls stay on the paddle.
- **Code**: `real/balance_ball.py` → `source/rebot_lab/balance.py` · **Doc**: [demo1_ball_balance.md](docs/demo1_ball_balance.md) (Chinese)

### ② Ball bouncing: a reinforcement-learning policy on the real robot

The arm keeps the ball bouncing ~20 cm above the paddle. A drop from the hand (10–45 cm) or a ball resting on the paddle both work.
- **How**: a PPO policy (`bounce_v10`, MLP 256-128-64) outputs joint-position targets at 50 Hz. Its ball input comes from **BallEKF**, which has flight, paddle-impact and on-paddle modes and uses the encoders' paddle-pose history.
- **Results**: on the real robot, 60 s continuous (the run cap), ~2.8 hits/s, with the impact point a median 1.7 cm from the center. The MuJoCo benchmark has 11 disturbance conditions × 24 balls.
- **Code**: `real/deploy_bounce.py` → `source/rebot_lab/perception/ekf.py`, `source/rebot_lab/policy_io.py` · **Doc**: [demo2_ball_bounce.md](docs/demo2_ball_bounce.md) (Chinese)

### ③ Table-tennis rally (lob return): work in progress

A person 1.0–1.4 m in front of the arm throws or hits a lob. The paddle, tilted back ~30°, lifts the ball back to the person's hand.
- **How**: a PPO policy plus three safety layers. Only balls whose predicted path crosses a **hit zone** are played. Joint targets that would leave a **motion zone** are not executed (the "wall"). A **watchdog** stops the arm if a joint lags far behind its command.
- **Results (MuJoCo)**:
  - Policy v3, on incoming balls near the ready pose: 30/30 hit and returned.
  - Current policy v4_explore, on a much wider spread of lobs with spin: of the balls through the hit zone, 77 % hit and 43 % returned.
  - On the real robot, the first real balls gave 8 swings on 10 balls.
- **Being worked on**: stereo pairing near the impact, and training on the measured incoming-ball spread (v5).
- **Code**: `real/deploy_return.py` → `source/rebot_lab/perception/return_kf.py` · **Doc**: [demo3_table_tennis.md](docs/demo3_table_tennis.md) (Chinese)

## How the Project Fits Together

### The big picture

```mermaid
flowchart TB
  SPEC["source/rebot_lab/spec.py<br/>(one source of all parameters)"]
  subgraph TRAIN["1 · Train (GPU, Isaac Lab)"]
    ENV["tasks/*/…_env_cfg.py<br/>+ mdp/ (actions, obs, rewards)"] -->|"scripts/train.py<br/>PPO, 4096 envs"| CKPT["model_*.pt"]
    CKPT -->|"tools/export_actor.py"| POL["deploy/policies/*.onnx / *.npz"]
  end
  subgraph RUN["2 · Run (same code for MuJoCo and the real arm)"]
    CAM["tools/ball_stream.py<br/>(camera process)"] -->|"UDP 9870"| DEP["real/deploy_*.py<br/>real/balance_ball.py"]
    DEP --> DRV["real/drivers.py<br/>--backend mujoco | real"]
  end
  SPEC --> ENV
  SPEC --> DEP
  POL --> DEP
```

- **Training** (Isaac Lab) and **running** (MuJoCo or the real arm) are separate. They share only `spec.py`, the policy file and a numpy copy of the observation code (`policy_io.py`). The policy therefore sees exactly the same inputs in both.
- **`--backend mujoco` and `--backend real` run the same deployment script.** If a policy works in MuJoCo through `real/deploy_*.py`, the remaining risk on the real robot is the physics and the camera, not the code.
- **The sim2real ladder** used for every policy: train in Isaac Lab → MuJoCo benchmark through the deployment code → real robot in **shadow mode** (the policy computes, the arm stays still) → real run.

### The three demos share one stack

| | ① Balancing | ② Bouncing | ③ Rally (WIP) |
|---|---|---|---|
| Controller | PID (`balance.py`) | PPO policy `bounce_v10` | PPO policy `return_lob_v4_explore` |
| Ball estimate | Kalman filter on the paddle plane | BallEKF (flight + impact + on paddle) | Rally Kalman filter (`return_kf.py`) |
| Camera input | D435i (white paddle) or wrist camera | D435i IR stereo, 90 fps | D435i IR stereo, 90 fps |
| Needs extrinsic calibration | **No** | Yes + paddle leveling | Yes |
| Joints used | J4, J6 | J1–J6 | J1–J6, inside the safety zones |
| Entry script | `real/balance_ball.py` | `real/deploy_bounce.py` | `real/deploy_return.py` |

### At runtime: two processes and one 50 Hz loop

```mermaid
sequenceDiagram
  participant C as Camera process<br/>tools/ball_stream.py
  participant D as Control process<br/>real/deploy_*.py
  participant M as Motors / MuJoCo<br/>real/drivers.py
  C->>D: UDP JSON {t, ball_base, ray, n}<br/>(3D ball in the base frame + exposure time)
  loop every 20 ms (50 Hz)
    D->>D: EKF: update with new points, predict to "now"
    D->>D: observation (policy_io.py) → policy (.npz, numpy)
    D->>D: EMA + rate limit + safety checks
    D->>M: joint targets
  end
  loop every 5 ms (200 Hz)
    M->>M: MIT-mode PD on each motor (CAN 1 Mbps)
  end
```

The camera process only turns each frame into **one 3D point in the robot base frame** with its exposure timestamp. It knows nothing about policies. Any camera that sends the same JSON can replace it.

### Where to start reading the code

| If you want to… | Read |
|---|---|
| See every parameter (joints, gains, poses, task versions) | `source/rebot_lab/spec.py` |
| Understand the bouncing task (observations, rewards, randomization) | `source/rebot_lab/tasks/bounce/bounce_env_cfg.py`, `source/rebot_lab/mdp/` |
| See how the real robot reproduces Isaac Lab's observation / action | `source/rebot_lab/policy_io.py` |
| Follow one deployment end to end | `real/deploy_bounce.py` (start at `main()`) |
| Understand the ball filter | `source/rebot_lab/perception/ekf.py` (bouncing), `return_kf.py` (rally) |
| See how the camera finds the ball | `tools/ball_stream.py`, `source/rebot_lab/perception/stereo_finder.py` |
| Swap MuJoCo for the real arm | `real/drivers.py` (same interface for both backends) |
| Calibrate the camera with the arm | `real/calibrate_cams.py` |

## Run It Locally

| Level | What you get | What you need |
|---|---|---|
| **1 · MuJoCo** | All three demos in simulation, through the real deployment code | Linux PC, Python 3.10–3.11. No GPU, no robot |
| **2 · Training** | Train and watch policies in Isaac Lab | NVIDIA RTX GPU, Isaac Sim 6.2 + Isaac Lab 3.0 |
| **3 · Real robot** | The real thing | reBot Arm B601-RS, D435i, printed paddle, USB-CAN |

> Level 1 was checked from scratch (fresh clone, empty virtual environment) on Ubuntu 22.04. Other operating systems are untested.

### Level 1 · Run the three demos in MuJoCo (no GPU, no robot)

**Step 1 · Clone this repository and the two official repos it needs**

```bash
git clone https://github.com/Yakamoz-27/rebot-b601-pingpong.git
cd rebot-b601-pingpong
mkdir -p external
git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py      # URDF + motor SDK
git clone --depth 1 https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git  external/ReBot_Arm_DigitalTwin_RS  # MuJoCo model
```

**Step 2 · Create a Python environment**

```bash
python3 -m venv .venv && source .venv/bin/activate        # or: conda create -n rebot_real python=3.11
pip install numpy pyyaml mujoco opencv-python
```

**Step 3 · Demo ① balancing**

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
```

The ball is placed at a random spot on the paddle with sensor latency, noise and joint errors switched on. Expected output (numbers vary a little):

```text
ball on the paddle at (+2.9, +1.0) cm -> balancing
   -> ok: start 28 mm, settled (<1 cm) after 0.70 s, mean offset over the last 1 s 1.0 mm
...
3 episodes: 3 kept on the paddle, settle time (to < 1 cm) median ..., final offset median ... mm
```

**Step 4 · Demo ② bouncing**

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
```

Five balls are dropped from 15–40 cm, and each one is bounced for 30 s (about a minute in total). Expected output:

```text
ball 5: dropped from 29 cm
  30.0 s, 89 hits, apex 19.9 +- 0.4 cm -> time

5 balls: 100% lasted 30 s, mean 30.0 s, 89.0 hits per ball
```

**Step 5 · Demo ③ rally**

The rally simulation needs a camera pose to know which part of the flight the D435i can see. Use the example:

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes
```

Ten lobs come from random spots in front of the arm, and each result is printed. Expected summary for the current WIP policy:

```text
10 balls: hit 60%, returned to the player (score > 0.5) 30%, ...
v4 played (path through the hit zone): 8 balls: hit 75%, returned 38%, ...
v4 motion-zone aborts: 0, targets stopped by the wall: ..., safety stops: 0
```

`skipped (path outside the hit zone)` is intended: the safety rule only plays balls that cross the hit zone. To compare with the earlier policy on its narrower spread of lobs (expect ~100 % hit and returned), use `--policy deploy/policies/return_lob_v3_safe_it2998.npz`.

**Watch it**: add `--viewer` to any of the three commands to open the MuJoCo window (runs in real time). For the rally, `--video logs/return.mp4` records an MP4 instead.
**Logs**: every run writes a CSV to `logs/balance/`, `logs/bounce/` or `logs/return/`.
**More**: `python tools/bounce_benchmark.py deploy/policies/bounce_v10_it7996.npz --repeats 3` runs the full bouncing robustness benchmark (11 conditions; takes a while).

### Level 2 · Train in Isaac Lab (NVIDIA GPU)

```bash
conda create -n env_isaaclab3 python=3.12 -y && conda activate env_isaaclab3
pip install --upgrade pip
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab3
cd ~/IsaacLab3 && ./isaaclab.sh -i 'rl[rsl-rl],visualizer[kit]' && cd -
```

`il.sh` runs a script with Isaac Lab's Python (default `~/miniforge3/envs/env_isaaclab3` and `~/IsaacLab3`; set `ISAACLAB_ENV` / `ISAACLAB_DIR` if yours differ). The first Isaac window compiles RTX shaders, so expect a few minutes.

```bash
# train (registered tasks: Rebot-B601-Reach-v0, Rebot-B601-Bounce-v0 … v10, Rebot-B601-Return-v0 / v4, …)
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
bash il.sh -m tensorboard.main --logdir logs/rsl_rl/rebot_b601_bounce
# watch a trained policy
bash il.sh scripts/watch_bounce.py --viz kit --onnx deploy/policies/bounce_v10_it7996.onnx
# export your checkpoint to .onnx + .npz (needs torch, so run it in env_isaaclab3)
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_1999.pt deploy/policies/my_bounce_v10
# then test it in MuJoCo exactly as in Level 1 (in the Level 1 environment)
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/my_bounce_v10.npz --yes
```

The training process, rewards, randomization and version history are covered in [docs/05_training.md](docs/05_training.md) (Chinese). Keep the version number in policy file names, because the deployment scripts pick the matching settings from the name.

### Level 3 · Real robot

Install the robot dependencies into the Level 1 environment (the motor SDK needs Python < 3.12):

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100     # after every boot / USB-CAN replug
```

First-time setup, in this order:

1. **Paddle**: print and mount it ([hardware/README.md](hardware/README.md)).
2. **Camera**: place the D435i beside the arm ([docs/02](docs/02_scene_and_cameras.md)).
3. **Calibration**: arm-based extrinsics, `python real/calibrate_cams.py` ([docs/03](docs/03_calibration.md)).
4. **Paddle leveling**: `python real/goto_pose.py --backend real --target bounce --level-check`, then `python tools/apply_level_check.py`.

Then use two terminals: **A = camera** (keep it running), **B = arm**. Always run shadow mode first, with a hand on the emergency stop.

| Demo | Terminal A (camera) | Terminal B (arm) |
|---|---|---|
| ① Balancing | `python tools/d435_ball_tracker.py --udp 127.0.0.1:9870` | `python real/balance_ball.py --backend real` |
| ② Bouncing | `python tools/ball_stream.py --show` | `python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow` → then without `--mode shadow` |
| ③ Rally (WIP) | `python tools/ball_stream.py --show --volume return` | `python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow` (or `--phantom`: a virtual ball, no camera) |

Notes:
- For bouncing, keep the paddle empty and hands out of view for the first 3 s of `ball_stream.py` (it records the empty scene).
- The balancing tracker looks for a **white** paddle. With the black face sheet, take the sheet off or use the wrist camera (`--ball-source wrist`).
- After power loss, a bumped camera or a new paddle, see [troubleshooting](docs/troubleshooting.md).

## Scene and Camera Layout

![Scene layout](docs/images/scene_layout.png)

All positions are **real**: arm poses from URDF forward kinematics, camera poses from the extrinsic calibration.

| Object | Position (arm base frame, m) | Notes |
|---|---|---|
| Paddle center (balance / bounce pose) | (0.44, 0.00, 0.36) | Paddle level, facing up |
| Paddle center (rally ready pose) | (0.45, 0.10, 0.35) | Tilted back 30° toward the player |
| **D435i left IR camera** | (0.53, −0.77, 0.51) | **Beside** the arm (front-right), landscape, nearly level, looking along +y; 0.79 m to the paddle |
| Top camera (optional) | (0.54, −0.04, 1.28) | Looking down |
| Player (rally) | x 1.0–1.4, y −0.3–0.4 | In front of the arm |

**Why the camera is placed like this** (full reasoning in [docs/02](docs/02_scene_and_cameras.md), Chinese):

1. Stereo error is **largest along the line of sight** (∝ distance²) and small across it. Looking along the robot's y axis, the **height z and forward x come from the image position** (1–3 mm). Only y comes from depth (~10–17 mm).
2. **Nearly level with the paddle**: the whole bouncing column and the falling part of a lob are in view, and the arm does not block them.
3. **Seeing early vs seeing precisely**: depth noise grows with distance². At 0.75–0.8 m the camera covers a full lob flight (0.3–0.6 s).
4. **No markers**: the camera is placed relative to the arm and the table. The exact pose always comes from the arm-based calibration, and a bumped camera is detected and guided back.

![Stereo principle](docs/images/stereo_principle.png)

## Hardware

| Category | Model / spec | Qty | Notes |
|---|---|---|---|
| Arm | Seeed reBot Arm B601-RS (6 axes + gripper; RobStride RS-06 on J1–J3, RS-00 on J4–J6) | 1 | MIT mode over USB-CAN, 1 Mbps. [Seeed wiki quick start](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/) |
| Main camera | Intel RealSense D435i | 1 | Uses the left/right **IR** streams (global shutter, 90 fps); color only for calibration |
| Top camera (optional) | 5 MP USB camera, 30 fps | 1 | Looks down; for cross-checking |
| Wrist camera (optional) | 720p USB camera, 30 fps | 1 | Rigidly attached to the paddle; balancing only |
| Paddle | 3D-printed one-piece `paddle_tcp` (Ø150 mm, PLA, ~99 g) | 1 | Mounted between the two gripper TCP bases. See [hardware/](hardware/README.md) |
| Paddle face sheet | 3D-printed matte black `face_sheet_D149_T0.8` (Ø149 × 0.8 mm) | 1 | Makes the ball easy to segment |
| Calibration probe (optional) | 3D-printed `ball_probe_tcp` + a real ball | 1 | Or tape a ball to the paddle center |
| Fasteners | M2.5×12 socket head + M2.5 nut + washer | 4 each | Same set as the official XYZ axis tool |
| Balls | ITTF 40+ 3-star, **orange** | 1 box | Do not print balls |
| Lighting | Bright white LEDs; the IR image needs a halogen lamp or daylight | — | See [lighting](docs/02_scene_and_cameras.md#4-灯光和背景) |
| ChArUco board (optional) | A4, `hardware/calibration/charuco_A4.pdf` | 1 | Only for the top camera's intrinsics |

## Safety

> [!WARNING]
> The bouncing and rally policies move the arm **fast** (up to 6 rad/s at the joints). Keep people and objects out of the arm's reach and **keep a hand on the emergency stop**. Always run a new policy in **shadow mode** first (`--mode shadow`). Do not disable the watchdog. Keep sessions short, because J3 heats up during long bouncing runs. You use this project at your own risk.

## Roadmap and Status

| Item | Status | Notes |
|---|---|---|
| Reach (getting started) | Done | Checks the train → export → MuJoCo → real pipeline |
| ① Ball balancing | Done | Real robot |
| ② Ball bouncing | Done | Policy v10 on the real robot |
| Arm-based camera calibration, paddle leveling, camera-bump detection | Done | [docs/03](docs/03_calibration.md) |
| ③ Rally: safety zones, watchdog, phantom-ball test, first real balls | Done | Policy v4_explore |
| ③ Rally: stereo pairing near the impact, v5 on the measured lob spread, reliable real returns | In progress | [demo 3 TODO](docs/demo3_table_tennis.md) |
| English translation of the detailed docs | Planned | Contributions welcome |

## Documentation

The detailed docs are in Chinese for now.

| Doc | Content |
|---|---|
| [01 Hardware and assembly](docs/01_hardware.md) | Arm, cameras, CAN, paddle mounting, gripper lock, mass properties |
| [02 Scene and camera layout](docs/02_scene_and_cameras.md) | **Layout figure, stereo principle, placement tips, camera settings, lighting** |
| [03 Calibration](docs/03_calibration.md) | Intrinsics, arm-based extrinsics, paddle leveling, camera-bump detection |
| [04 Vision and EKF](docs/04_vision_and_ekf.md) | IR stereo ball detection, triangulation, latency, BallEKF, rally filter |
| [05 Training and sim2real](docs/05_training.md) | Isaac Lab envs, PPO, observations / actions / rewards, randomization, versions |
| [Demo 1 · Balancing](docs/demo1_ball_balance.md) | Principle, no-extrinsics trick, results, how to run |
| [Demo 2 · Bouncing](docs/demo2_ball_bounce.md) | v0 → v10, robustness benchmark, real-robot workflow |
| [Demo 3 · Rally ](docs/demo3_table_tennis.md) | Safety zones, first real balls, next steps |
| [Troubleshooting](docs/troubleshooting.md) | Power loss, bumped camera, new paddle |
| [Print files](hardware/README.md) | STL / STEP / 3MF, print settings, assembly |
| [Trained policies](deploy/policies/README.md) | Which file is which |

## Repository Structure

```
rebot-b601-pingpong/
├── source/rebot_lab/          core package (shared by sim and real)
│   ├── spec.py                  the single source of parameters
│   ├── tasks/                   Isaac Lab envs + PPO configs (gym ids Rebot-B601-*)
│   ├── mdp/                     actions (delayed EMA), observations, rewards
│   ├── perception/              BallEKF (ekf.py), rally filter (return_kf.py), stereo detection
│   ├── balance.py               balancing controller + filter (numpy)
│   └── policy_io.py             numpy copy of Isaac Lab's observation / action processing
├── scripts/                   run inside Isaac Lab: train / play / watch / eval / sysid
├── real/                      run on a normal PC: drivers (MuJoCo / real), 3 demos, calibration
├── tools/                     camera stream, calibration, analysis, benchmark, export (no Isaac Lab needed)
├── tools_docs/                figures, banner and README media
├── assets/b601_rs/            training URDFs and meshes
├── deploy/policies/           trained policies (.onnx / .npz / .pt)
├── hardware/                  paddle / probe / base CAD scripts and print files (CERN-OHL-W-2.0)
├── config/calib_example/      example camera extrinsics (for the rally in MuJoCo / training)
├── docs/                      documentation and figures
└── external/                  official repos you clone (not part of this repo)
```

To change a parameter, edit only `source/rebot_lab/spec.py`, then run `python3 tools/make_urdf.py --task bounce` (or `return`) and retrain.

## FAQ

<details>
<summary><b>The script waits for input / prints "[type yes]".</b></summary>

Every arm motion asks for confirmation. In MuJoCo, add `--yes`. On the real robot, type `yes` on purpose.
</details>

<details>
<summary><b><code>ModuleNotFoundError: No module named 'cv2'</code></b></summary>

`pip install opencv-python`. The perception package imports OpenCV even when you only run MuJoCo.
</details>

<details>
<summary><b><code>FileNotFoundError: … logs/calib/cams_to_base.json</code> when running the rally</b></summary>

The rally needs a camera pose. Use the example (`cp config/calib_example/cams_to_base.json logs/calib/`) or calibrate your own camera.
</details>

<details>
<summary><b>MuJoCo model or URDF not found</b></summary>

Clone the two official repos into `external/` with exactly the folder names from Level 1, Step 1.
</details>

<details>
<summary><b>Do I need to retrain after moving the camera or swapping the paddle?</b></summary>

For bouncing, no: re-calibrate and re-level ([troubleshooting](docs/troubleshooting.md)). For the rally, fine-tune for a while, because its training simulates the camera's field of view.
</details>

<details>
<summary><b>Can I use a different camera?</b></summary>

Yes, if it gives the ball's 3D position in the robot base frame with a timestamp, at ≥ 60 fps and low latency. Send it to UDP 9870 as `{"t", "ball_base", "ray", "n"}` like `tools/ball_stream.py`. Prefer a global shutter.
</details>

<details>
<summary><b>The ball is not detected on the real robot.</b></summary>

The IR image is too dark. Add a halogen lamp (outside the image) or raise `--exposure` / `--gain` of `tools/ball_stream.py`.
</details>

<details>
<summary><b>Does it work with the B601-DM version?</b></summary>

Not tested. Motors, gains and URDF differ: it would need a DM backend in `real/drivers.py`, new values in `spec.py`, new URDFs and retraining.
</details>

## Acknowledgments

- [Seeed Studio reBot Arm](https://github.com/Seeed-Projects/reBot-DevArm) for the arm, [reBotArm_control_py](https://github.com/Seeed-Projects/reBotArm_control_py) (motor SDK, URDF), [reBot-Isaacsim](https://github.com/Seeed-Projects/reBot-Isaacsim), and the official soft-gripper base model (`hardware/vendor/`).
- [ReBot_Arm_DigitalTwin_RS](https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS) for the RS MuJoCo model.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [rsl-rl](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://github.com/google-deepmind/mujoco), [librealsense](https://github.com/IntelRealSense/librealsense).

## License

| Part | License |
|---|---|
| Software (everything except `hardware/` and third-party files) | [Apache-2.0](LICENSE) |
| Hardware design files in `hardware/` (CAD scripts, STL / STEP / 3MF) | [CERN-OHL-W-2.0](hardware/LICENSE) |
| Third-party files (`hardware/vendor/`, meshes from Seeed's URDF in `assets/b601_rs/`) | CERN-OHL-W-2.0 (from Seeed reBot-DevArm), see [NOTICE](NOTICE) |

This follows the split used by Seeed's [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm). This is a community project, not an official Seeed Studio product.

## Citation

```bibtex
@misc{rebot_pingpong_2026,
  title        = {reBot Ping-Pong: Ball Balancing, Bouncing and Rally on the reBot Arm B601-RS},
  author       = {Yakamoz-27},
  year         = {2026},
  howpublished = {\url{https://github.com/Yakamoz-27/rebot-b601-pingpong}}
}
```

Questions and bug reports: [GitHub Issues](https://github.com/Yakamoz-27/rebot-b601-pingpong/issues). Share your own setup or videos: [Discussions](https://github.com/Yakamoz-27/rebot-b601-pingpong/discussions).
