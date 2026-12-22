<p align="right">
  <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"/></a>
  <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-8c959f?style=for-the-badge"/></a>
</p>

# reBot Arm B601 Ping-Pong

Ping-pong on the Seeed reBot Arm B601, in two versions: the **B601-RS** (RobStride motors) and the **B601-DM** (Damiao motors). A 3D-printed paddle replaces the gripper fingers, one RealSense D435i watches the ball, and the policies are trained in Isaac Lab. Code, trained policies, print files and calibration tools are all here.

<p align="center">
  <picture><img src="docs/images/banner.png" alt="reBot Arm B601 Ping-Pong" width="100%"/></picture>
</p>

<p align="center">
  <picture><img src="https://img.shields.io/badge/Robot-reBot%20Arm%20B601--RS%20%7C%20B601--DM-ff7a1a" alt="robot"/></picture>
  <picture><img src="https://img.shields.io/badge/Sim-Isaac%20Lab%203.0%20%7C%20MuJoCo-76b900" alt="sim"/></picture>
  <picture><img src="https://img.shields.io/badge/RL-PPO-1f6feb" alt="rl"/></picture>
  <picture><img src="https://img.shields.io/badge/Camera-RealSense%20D435i-0071c5" alt="camera"/></picture>
  <picture><img src="https://img.shields.io/badge/Software%20License-Apache--2.0-blue" alt="software license"/></picture>
  <picture><img src="https://img.shields.io/badge/Hardware%20License-CERN--OHL--W--2.0-green" alt="hardware license"/></picture>
</p>

## Pick your arm

Each version has its own guide, from a first MuJoCo run to the real robot.

| | **[B601-RS guide →](docs/en/rs_guide.md)** | **[B601-DM guide →](docs/en/dm_guide.md)** |
|---|---|---|
| Motors | RobStride RS-06 on J1–J3, RS-00 on J4–J6 | Damiao DM-4340P on J1–J3, DM-4310 on J4–J6 |
| Bus | SocketCAN `can0` over USB-CAN, 1 Mbps | USB-CAN serial bridge `/dev/ttyACM0` |
| Select it with | the default | `export REBOT_ARM=dm` in every terminal |
| On the real arm | ball balancing and bouncing; the rally's arm side runs, the rest is in progress | continuous bouncing: one rally of **106 s and 295 hits**, stopped by the operator |
| Bounce policy | `bounce_v10_it7996`, trained in Isaac Lab with randomized latency, friction and camera noise | `scratch120_20261220` (Scratch 120), trained from scratch on the DM's measured dynamics with the camera simulated |
| Camera calibration | a ball on the paddle, the arm moves through ~20 poses | an ArUco marker on the paddle, the arm moved by hand |
| Try it without the arm | [three demos in MuJoCo](docs/en/rs_guide.md#level-1-the-three-demos-in-mujoco) | [frozen-weight check and MuJoCo holdout](docs/en/dm_guide.md#4-select-and-cross-check) |
| In the guide | the three demos, run it locally (MuJoCo, training, real robot), scene and camera layout, hardware | the path step by step: port, measure, train, select, freeze, real arm; results |

Both run on an ordinary Linux PC in MuJoCo without a GPU, through the same scripts that drive the real arm. Training needs an NVIDIA RTX GPU with Isaac Lab 3.0.

Use the mode buttons in the browser demo to switch between ball balancing, bouncing, and rally. [Play online](https://welt-liu.github.io/rebot-b601-pingpong/) · [Run locally](web_mujoco/README.md)

### Using a coding agent (Claude Code, Codex, Cursor, ...)? Point it at [AGENTS.md](AGENTS.md)

It has the deployment steps for both versions in the order the agent should run them, and what it must not do on the real arm.

## How it fits together

Both versions use the same structure:

- `source/rebot_lab/spec.py` holds every parameter (joints, limits, gains, poses, rates, observation layout) for both arms. Training and deployment both read it.
- Training includes the real arm's problems: command latency, joint friction, zero offsets, a hidden paddle tilt and camera noise, and the policy sees the ball through the same Kalman filter that runs on the robot. The DM goes further and simulates its measured two-mass joints and its camera pipeline.
- `--backend mujoco` and `--backend real` only swap the driver. A policy runs in MuJoCo first, then in shadow mode on the robot, then for real.

```mermaid
flowchart TB
  SPEC["source/rebot_lab/spec.py<br/>(all parameters, REBOT_ARM=rs | dm)"]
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

The DM's Scratch 120 is trained by `tools/dm_scratch/train.py` instead (1024 environments), which holds its own task code.

Training and running are separate programs. They share `spec.py`, the exported policy and `policy_io.py`, a numpy copy of Isaac Lab's observation and action processing, so the policy gets the same inputs in both. If a policy works in MuJoCo through `real/deploy_*.py`, what is left to go wrong on the robot is physics and the camera, not the code.

At runtime there are two processes. The camera process turns each frame into one 3D point in the robot base frame, stamped with the exposure time, and sends it as JSON over UDP. It knows nothing about the policy, so any camera that sends the same JSON can replace it. The control process runs at 50 Hz: update the filter with new points, predict the ball to "now", build the observation, run the policy in numpy, smooth and rate-limit the targets, check limits and send them. Each motor runs its own MIT-mode PD at 200 Hz.

```mermaid
sequenceDiagram
  participant C as Camera process<br/>tools/ball_stream.py
  participant D as Control process<br/>real/deploy_*.py
  participant M as Motors / MuJoCo<br/>real/drivers.py
  C->>D: UDP JSON {t, ball_base, ray, n}
  loop every 20 ms (50 Hz)
    D->>D: filter update, predict to now
    D->>D: observation (policy_io.py) -> policy (.npz)
    D->>D: EMA + rate limit + safety checks
    D->>M: joint targets
  end
  loop every 5 ms (200 Hz)
    M->>M: MIT-mode PD per motor (RS: CAN 1 Mbps, DM: USB-CAN serial)
  end
```

Where to start reading: `spec.py` for the numbers, `real/deploy_bounce.py` from `main()` for one deployment end to end, `perception/ekf.py` for the ball filter, `tools/ball_stream.py` for the camera and `real/drivers.py` for the backends. The [RS guide](docs/en/rs_guide.md#how-the-demos-work) and the [DM guide](docs/en/dm_guide.md#the-path-at-a-glance) go on from there.

## Safety

> [!WARNING]
> The bouncing and rally policies move the arm fast, up to 6 rad/s at the joints. Keep people and things out of its reach and keep a hand on the emergency stop. Run every new policy in shadow mode first and never disable the watchdog. Keep bouncing sessions short, J3 gets hot. You use this project at your own risk.

On the DM, continuous mode has no time limit, so the operator ends it with `q`. Stopping the commands does not guarantee that the arm holds its pose: have independent fall protection and the emergency stop ready, and keep everyone outside the whole motion area.

## Docs

- **B601-RS:** the [RS guide](docs/en/rs_guide.md) and the [docs listed there](docs/en/rs_guide.md#rs-docs) (English and Chinese)
- **B601-DM:** the [DM guide](docs/en/dm_guide.md) and the [docs listed there](docs/en/dm_guide.md#dm-docs) (mostly Chinese)
- **Both:** [trained policies](deploy/policies/README.md), [AGENTS.md](AGENTS.md) for coding agents, and PPO study notes in Chinese: [from policy gradient to PPO](docs/ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf) (10 pages), [score-function estimation](docs/ppo_notes/02_策略梯度的核心_得分函数估计.pdf) (6 pages), [PPO math, step by step](docs/ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf) (38 pages, annotated)

## Repository layout

```
rebot-b601-pingpong/
├── source/rebot_lab/          shared package (sim and real)
│   ├── spec.py                  all parameters, RS or DM by REBOT_ARM
│   ├── tasks/                   Isaac Lab envs + PPO configs (gym ids Rebot-B601-*)
│   ├── mdp/                     actions, observations, rewards
│   ├── perception/              BallEKF, rally filter, stereo detection
│   ├── balance.py               balancing controller and filter (numpy)
│   ├── policy_io.py             numpy copy of the Isaac Lab observation / action code
│   └── dm_two_mass.py           DM: J2/J3 two-mass model
├── scripts/                   run inside Isaac Lab (train.py)
├── real/                      run on a normal PC: drivers, the demos, calibration
│   ├── config/                  arm-only SDK configs, rebotarm_rs_arm_only.yaml / rebotarm_dm_arm_only.yaml
│   └── dm_*.py, bounce_session.py   DM: monitored driver, feedback, link-loss stop, continuous sessions
├── tools/                     camera stream, calibration, export and other tools
│   ├── dm_ball.sh               DM: Scratch 120 entry (camera / arm / usb / report)
│   ├── dm_scratch/              DM: Scratch 120 training, holdout and checks
│   ├── dm_identify/             DM: dynamics identification, USD conversion
│   └── dm_*.py, build_dm_pair.sh    DM: calibration, diagnostics, reports, MotorBridge build
├── tests/                     offline regression tests (DM, no hardware)
├── tools_docs/                figures and README media
├── assets/b601_rs/, b601_dm/  training URDFs and meshes
├── deploy/policies/           trained policies; scratch120_20261220/ is the DM's
├── hardware/                  paddle, probe and base CAD scripts and print files
├── config/                    example camera extrinsics, DM detector and observer settings
├── docs/                      docs, figures, ppo_notes/
└── external/                  official repos you clone yourself (not part of this repo)
```

Parameters live in `source/rebot_lab/spec.py`. After changing anything about the robot or the paddle there, run `python3 tools/make_urdf.py --task bounce` (for the rally `--task return`, then `--task return_v4`; for the DM with `REBOT_ARM=dm`) and retrain.

## License

Code is [Apache-2.0](LICENSE) and the print files in `hardware/` are [CERN-OHL-W-2.0](hardware/LICENSE). The arm meshes and the gripper base model come from Seeed's [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) (CERN-OHL-W-2.0), see [NOTICE](NOTICE). `tools/motorbridge_pair.patch` modifies [MotorBridge](https://github.com/motorbridge/motorbridge) and carries its MIT license at the top. This is a personal project, not an official Seeed Studio product.
