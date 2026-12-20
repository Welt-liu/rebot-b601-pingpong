<p align="right">
  <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"/></a>
  <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-8c959f?style=for-the-badge"/></a>
</p>

# reBot Arm B601 Ping-Pong

Ping-pong on the Seeed reBot Arm B601, in two versions: the **B601-RS** (RobStride motors) and the **B601-DM** (Damiao motors). A 3D-printed paddle replaces the gripper fingers, one RealSense D435i watches the ball, and the policies are trained in Isaac Lab. Both versions share this repository; `export REBOT_ARM=dm` switches it to the DM.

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

## Two versions: B601-RS and B601-DM

| | [B601-RS](#b601-rs) | [B601-DM](#b601-dm) |
|---|---|---|
| Motors | RobStride RS-06 on J1–J3 (36 Nm), RS-00 on J4–J6 (14 Nm) | Damiao DM-4340P on J1–J3 (27 Nm), DM-4310 on J4–J6 (7 Nm) |
| Bus | SocketCAN `can0` over USB-CAN, 1 Mbps | USB-CAN serial bridge `/dev/ttyACM0` |
| Select it with | the default | `export REBOT_ARM=dm` in every terminal |
| On the real arm | ball balancing and bouncing (about 20 cm above the paddle); the rally's arm side runs, the rest is in progress | continuous bouncing: one rally of **106 s and 295 hits**, stopped by the operator |
| Bounce policy | `bounce_v10_it7996` | `scratch120_20261220` (Scratch 120), trained from scratch on the DM's measured dynamics |
| Camera calibration | a ball on the paddle, the arm moves through ~20 poses | an ArUco marker on the paddle, the arm moved by hand, joint stereo solve |
| Main docs | [demo docs](#b601-rs-docs) (English and Chinese) | [Scratch 120](docs/dm_scratch120.md) (Chinese) |

The two versions share the parameters in `spec.py`, the observation and action layout (24-D observation, 6-D joint targets at 50 Hz), the ball filter and the deployment scripts. What depends on the arm (link lengths, joint directions, torque and kd limits, bus) is picked from `REBOT_ARM`, see [what differs on the DM](docs/en/b601_dm.md#what-differs-from-the-rs-and-how-the-code-handles-it).

## Contents

- [What this is](#what-this-is)
- [B601-RS](#b601-rs): [the three demos](#the-three-demos), [run it locally](#run-it-locally), [scene and camera layout](#scene-and-camera-layout), [hardware](#hardware)
- [B601-DM](#b601-dm): [Scratch 120 on the real arm](#scratch-120-continuous-bouncing-on-the-real-arm), [how it was trained](#how-scratch-120-was-trained), [check it without the arm](#check-it-without-the-arm), [run it on the DM](#run-it-on-a-b601-dm)
- [How it fits together](#how-it-fits-together)
- [Safety](#safety)
- [Docs](#docs)
- [Repository layout](#repository-layout)
- [License](#license)

## What this is

The gripper fingers of a reBot Arm B601 are replaced by a printed paddle, and a D435i stands next to the table. With that the arm can keep a ball centered on the paddle, bounce it, and return a lob thrown by a person (the last one is still being worked on). Code, trained policies, print files and calibration tools are all here.

You don't need the robot to try it. The demos run in MuJoCo on an ordinary Linux PC without a GPU, through the same scripts that drive the real arm. Setup takes about ten minutes, see [Run it locally](#run-it-locally).

A few things that may be useful if you build something similar:

- `source/rebot_lab/spec.py` holds every parameter (joints, limits, gains, poses, rates, observation layout). Training and deployment both read it.
- Training includes the real arm's problems: command latency, joint friction, zero offsets, a hidden paddle tilt and camera noise. The policy sees the ball through the same Kalman filter that runs on the robot. On the DM, the camera's compute time, latency and measurement error are simulated as well.
- `--backend mujoco` and `--backend real` only swap the driver. A policy runs in MuJoCo first, then in shadow mode on the robot, then for real.

### Using a coding agent (Claude Code, Codex, Cursor, ...)? Point it at [AGENTS.md](AGENTS.md)

It has the deployment steps in the order the agent should run them, and what it must not do on the real arm.

---

## B601-RS

Everything in this section is for the RS, the default (`REBOT_ARM` unset).

### The three demos

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/balance_real.png" width="100%"/><br/><b>1. Ball balancing</b><br/><sub>real-robot log</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_bounce_mujoco.gif" width="100%"/><br/><b>2. Bouncing</b><br/><sub>MuJoCo, deployment code</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_return_mujoco.gif" width="100%"/><br/><b>3. Rally (WIP)</b><br/><sub>MuJoCo, 2x slow</sub></td>
</tr>
</table>

<!-- Real-robot videos: open this README in GitHub's web editor and drag an .mp4 (<= 10 MB, made with
     tools_docs/make_readme_media.py) onto an empty line under each demo below. GitHub uploads it and
     inserts a https://github.com/user-attachments/assets/... link that plays inline. -->

#### 1. Ball balancing

Put the ball anywhere on the paddle and it rolls back to the center and stays there. Only the two wrist joints move. You can also drop the ball onto the paddle from 10 to 30 cm: the controller waits until it stops bouncing, then catches it. Try it in MuJoCo with `--sim-drop-height 0.2`.

This one is a classical controller. A PID on the ball position sets the paddle tilt (for a rolling thin-shell ball `ë = 0.6·g·δ`), and a Kalman filter that takes the commanded tilt as input hides the ~40 ms delay. The ball position comes from the camera ray intersected with the paddle plane. No camera extrinsics are needed: at start-up J4 and J6 each move 3° and back, and the camera measures the joint-to-tilt map directly.

Code: `real/balance_ball.py`, `source/rebot_lab/balance.py`. Doc: [demo1_ball_balance.md](docs/en/demo1_ball_balance.md).

#### 2. Bouncing

The arm keeps the ball bouncing about 20 cm above the paddle. It starts from a ball dropped by hand (10 to 45 cm) or from a ball lying on the paddle.

A PPO policy (MLP 256-128-64) outputs joint position targets at 50 Hz. Its ball input comes from BallEKF, which models flight, paddle impacts and a ball lying on the paddle, and takes the paddle pose from the encoder history. The bounce height and the incoming ball speeds are training parameters; [demo2_ball_bounce.md](docs/en/demo2_ball_bounce.md#changing-the-bounce-height-and-ball-speed) explains how to change them, retrain and deploy.

You can run the shipped files as they are: `deploy/policies/bounce_v10_it7996.npz` is the policy used on the real robot, and the deploy scripts need no changes. With the same arm and printed paddle, a camera that meets the view requirements and a calibration that passes, you can skip training. The camera layout is only a recommendation; run the checks in the demo doc.

Code: `real/deploy_bounce.py`, `source/rebot_lab/perception/ekf.py`, `source/rebot_lab/policy_io.py`.

#### 3. Rally (work in progress)

A person 1.0 to 1.4 m in front of the arm throws or hits a lob. The paddle, tilted back about 30°, lifts the ball back to their hand.

The policy is wrapped in three safety layers. It only plays balls whose predicted path crosses a hit zone, a joint target that would take the paddle out of the motion zone is not sent, and a watchdog stops the arm when a joint lags too far behind its command. The arm side works on the robot. Stereo pairing close to the impact and the spread of incoming balls still need work.

This one is still in development. The shipped rally policy was trained with my camera position, so it is better to calibrate your own camera, train and deploy the rally locally, and wait for later versions.

Code: `real/deploy_return.py`, `source/rebot_lab/perception/return_kf.py`. Doc: [demo3_table_tennis.md](docs/en/demo3_table_tennis.md).

### Run it locally

There are three levels. Level 1 needs only a Linux PC with Python 3.10 or 3.11. Level 2 needs an NVIDIA RTX GPU with Isaac Sim 6.2 and Isaac Lab 3.0. Level 3 needs the arm, a D435i, the printed paddle and a USB-CAN adapter.

#### Level 1: the three demos in MuJoCo

Clone this repo and the two official repos it uses:

```bash
git clone https://github.com/Yakamoz-27/rebot-b601-pingpong.git
cd rebot-b601-pingpong
mkdir -p external
git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py      # URDF + motor SDK
git clone --depth 1 https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git  external/ReBot_Arm_DigitalTwin_RS  # MuJoCo model
```

Tested with reBotArm_control_py `131dcf2` and ReBot_Arm_DigitalTwin_RS `f1b95a6`. If a newer version of either breaks something, clone without `--depth 1` and `git checkout` that commit.

Make a Python environment:

```bash
python3 -m venv .venv && source .venv/bin/activate        # or: conda create -n rebot_real python=3.11
pip install numpy pyyaml mujoco opencv-python
```

Balancing. The ball is placed at a random spot with latency, sensor noise and joint errors on, and each episode prints whether it settled:

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/balance_ball.py --backend mujoco --yes --episodes 3 --sim-drop-height 0.2    # dropped from 20 cm
```

Bouncing. Five balls, each bounced for up to 30 s. A ball is dropped from 15 to 40 cm, or (one time in four) put on the paddle:

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
```

Rally. The simulation needs a camera pose to know which part of the flight the D435i sees, so copy the example first:

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes
```

`skipped (path outside the hit zone)` in the output is expected: only balls that cross the hit zone are played. The copied camera pose is an example: delete `logs/calib/cams_to_base.json` before you calibrate the real camera, so it is never used on the robot.

Add `--viewer` to any of these to watch in a MuJoCo window. The rally also takes `--video logs/return.mp4` (needs `pip install imageio imageio-ffmpeg`). Every run writes a CSV under `logs/`.

#### Level 2: training in Isaac Lab

```bash
conda create -n env_isaaclab3 python=3.12 -y && conda activate env_isaaclab3
pip install --upgrade pip
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab3
cd ~/IsaacLab3 && ./isaaclab.sh -i 'rl[rsl-rl],visualizer[kit]' && cd -
```

`il.sh` runs a script with Isaac Lab's Python. It assumes `~/miniforge3/envs/env_isaaclab3` and `~/IsaacLab3`; set `ISAACLAB_ENV` (an environment name or the full path of the conda environment) / `ISAACLAB_DIR` if yours are elsewhere. The first start compiles shaders and takes a few minutes.

```bash
# bouncing (the rally is --task Rebot-B601-Return-v4)
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
# export to .onnx + .npz (needs torch, so run it in env_isaaclab3)
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_1999.pt deploy/policies/my_bounce_v10
# run it in MuJoCo as in level 1
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/my_bounce_v10.npz --yes
```

Any config field can be overridden at the end of the train command, for example `env.rewards.apex_event.params.target=0.30` for a higher bounce. [docs/en/05_training.md](docs/en/05_training.md) covers the rewards, randomization and PPO settings. A rally policy's file name has to contain `v4`, because `deploy_return.py` picks its safety-zone settings by name.

#### Level 3: the real robot

Install the robot packages into the level 1 environment (the motor SDK needs Python < 3.12) and bring up CAN:

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100     # after every boot or USB-CAN replug
```

Each demo doc has the full route with the checks at every step: [balancing](docs/en/demo1_ball_balance.md#reproduction-route), [bouncing](docs/en/demo2_ball_bounce.md#reproduction-route), [rally](docs/en/demo3_table_tennis.md#reproduction-route). Balancing needs no calibration and is the easiest to start with. For bouncing and the rally, the first-time setup is:

1. Print and mount the paddle ([hardware/README.md](hardware/README.md)).
2. Put the D435i next to the arm, hold the arm at the bounce pose (`python real/goto_pose.py --backend real`, don't press Enter once it is there) and check the view with `python tools/view_check.py` ([docs/02](docs/en/02_scene_and_cameras.md)).
3. Calibrate the camera with the arm: `python real/calibrate_cams.py`, plus `--face-layer-mm 0.8` if the black face sheet is on ([docs/03](docs/en/03_calibration.md)). It should report a median error under 5 mm.
4. Record the ball's look once, for the detector: `python real/goto_pose.py --backend real --record 25`.
5. Level the paddle: `python real/goto_pose.py --backend real --target bounce --level-check`, then `python tools/apply_level_check.py`.

Steps 3 and 4 currently also need a top USB camera looking down at the paddle. Any model works; if it is not the 5 MP camera used here, give its number with `REBOT_TOP_CAMERA=N` (see `ls /sys/class/video4linux/*/name`).

Then use two terminals, one for the camera (leave it running) and one for the arm. Run every new policy in shadow mode first (`--mode shadow`: the policy runs, the arm holds still) and keep a hand on the emergency stop.

| Demo | Camera terminal | Arm terminal |
|---|---|---|
| Balancing | `python tools/d435_ball_tracker.py --udp 127.0.0.1:9870` | `python real/balance_ball.py --backend real` |
| Bouncing | `python tools/ball_stream.py --show` | `python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow`, then the same without `--mode shadow` |
| Rally (WIP) | `python tools/ball_stream.py --show --volume return` | `python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow` (or `--phantom` for a virtual ball, no camera) |

Things that catch people out:

- `ball_stream.py` records the empty scene during its first 3 s. Keep the ball and your hands out of view until then.
- The balancing tracker looks for a white paddle, so take the black face sheet off. This also holds with the wrist camera (`--ball-source wrist`): at startup the D435i still has to find the paddle once.
- Rally: after every phantom, shadow or real session run `python tools/check_return_log.py`. It warns when the policy drives several joints to their limits, which is what happens when it runs on states it never saw in training.
- After a power cut, a bumped camera or a new paddle, see [troubleshooting](docs/en/troubleshooting.md).

### Scene and camera layout

![Scene layout](docs/images/scene_layout.png)

The positions in the figure are measured: arm poses from forward kinematics, camera poses from the calibration.

| Object | Position in the arm base frame (m) | Notes |
|---|---|---|
| Paddle center, balance / bounce pose | (0.44, 0.00, 0.36) | face level, up |
| Paddle center, rally ready pose | (0.45, 0.10, 0.35) | tilted back 30° toward the player |
| D435i left IR camera | (0.53, −0.77, 0.51) | front-right of the arm, landscape, almost level, looking along +y, 0.79 m from the paddle |
| Top camera | (0.54, −0.04, 1.28) | looking down, used for calibration |
| Player (rally) | x 1.0–1.4, y −0.3–0.4 | in front of the arm |

Stereo error is largest along the line of sight (it grows with distance squared) and small across it. With the camera looking along the robot's y axis, height and forward position come from the image coordinates (1 to 3 mm) and only y comes from depth (10 to 17 mm). Being nearly level with the paddle keeps the whole bounce column and the falling part of a lob in view without the arm in the way, and at 0.75 to 0.8 m the camera still covers a full lob. The camera is placed by eye relative to the arm and table; its exact pose always comes from the arm calibration, which also notices when it has been bumped. [docs/02](docs/en/02_scene_and_cameras.md) has the details.

This layout is a recommendation. The policies never see the camera, they get the ball's position and velocity in the robot base frame, so another placement works as long as the ball is tracked well: visible over the whole bounce (5 cm below to 70 cm above the paddle) without being hidden by the arm, height not measured along the camera's depth axis (don't look down from above), 90 fps, and a calibration that passes. The rally is a bit more sensitive because its training used the camera's view; [demo 3](docs/en/demo3_table_tennis.md#how-much-the-camera-matters-for-this-policy) explains how to check yours. Whatever you change, run the checks in the demo docs before the arm moves.

![Stereo principle](docs/images/stereo_principle.png)

### Hardware

| Part | Model / spec | Qty | Notes |
|---|---|---|---|
| Arm | Seeed reBot Arm B601-RS (6 axes + gripper; RobStride RS-06 on J1–J3, RS-00 on J4–J6) | 1 | MIT mode over USB-CAN at 1 Mbps, [Seeed wiki](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/) |
| Main camera | Intel RealSense D435i | 1 | left/right IR streams (global shutter, 90 fps); color only for calibration |
| Top camera | 5 MP USB camera, 30 fps | 1 | looks down; needed for calibration and the one-time ball recording |
| Wrist camera (optional) | 720p USB camera, 30 fps | 1 | fixed to the paddle, balancing only |
| Paddle | printed one-piece `paddle_tcp`, Ø150 mm, white PLA, about 99 g | 1 | between the two gripper TCP bases, see [hardware/](hardware/README.md) |
| Face sheet | printed matte black `face_sheet_D149_T0.8` | 1 | makes the ball easy to segment |
| Calibration probe (optional) | printed `ball_probe_tcp` + a ball | 1 | or tape a ball to the paddle center |
| Fasteners | M2.5×12 socket head, nut, washer | 4 each | same set as the official XYZ axis tool |
| Balls | ITTF 40+ 3-star, orange | 1 box | not printed balls |
| Light | bright white LEDs; the IR image also needs a halogen lamp or daylight | | see [lighting](docs/en/02_scene_and_cameras.md#4-lighting-and-background) |
| ChArUco board (optional) | A4, `hardware/calibration/charuco_A4.pdf` | 1 | only for the top camera's intrinsics |

---

## B601-DM

Everything in this section is for the DM. Run `export REBOT_ARM=dm` in every terminal, MuJoCo runs included; without it the scripts treat the arm as an RS on `can0`. On the DM, bouncing runs on the real arm, balancing is supported, and the rally and reach refuse to start. The DM-specific docs are in Chinese.

<!-- Real-robot video of the DM: drag an .mp4 (<= 10 MB) onto an empty line under this comment in GitHub's web editor. -->

### Scratch 120: continuous bouncing on the real arm

Scratch 120 is a bounce policy made for the DM from scratch. The arm's dynamics were measured first. The policy was then trained in Isaac Lab on those dynamics, with the camera's whole pipeline (compute time, latency and measurement error) simulated, and cross-checked in MuJoCo. The frozen weights are in [`deploy/policies/scratch120_20261220/`](deploy/policies/scratch120_20261220/README.md).

Real-robot runs on 2026-12-18 (white paddle face, fixed D435i, three sessions, nine rallies):

| | |
|---|---|
| Longest rally | **106.14 s**, ended by the operator pressing `q`, not by a miss |
| Hits in that rally | 295 (online estimate); the stereo camera saw 293 complete apexes |
| Apex height in that rally | 18.23 ± 3.58 cm (trained for 17 cm) |
| Second longest | 39.44 s |
| All nine | 4 lasted at least 12 s and 2 at least 30 s, median 7.70 s; 5 of the other 8 ended when someone reached in to catch the ball |

The numbers per rally are in [docs/dm_scratch120_results.csv](docs/dm_scratch120_results.csv), the full write-up in [docs/dm_scratch120.md](docs/dm_scratch120.md). Nine rallies show what the policy can do; they are too few to give a success rate without anyone stepping in. Two things are still open: in one session the six-axis feedback dropped out while the arm returned to its working pose after a lost ball (someone touched the arm then, the cause is not confirmed), and J3's actual current limit and its out-of-range feedback still need checking.

### How Scratch 120 was trained

- **Measured dynamics.** J2 and J3 are modeled as two masses (motor and link, joined by a stiffness and a damping), with identified armature, friction, damping and command delay: [`parameters.json`](deploy/policies/scratch120_20261220/parameters.json), `source/rebot_lab/dm_two_mass.py`, `tools/dm_identify/`.
- **The camera in the loop.** A virtual stereo camera makes observations from the simulated ball using measured latencies, 3D residuals and the gaps in detection near the paddle (`tools/dm_scratch/camera.py`, `profile.npz`). Vision errors are added step by step during training.
- **PPO from random weights** in Isaac Lab 3 / PhysX: 1024 environments, 144 updates, update 120 chosen after screening in MuJoCo. Target apex 17 cm, the same 24-D observation and 6-D action as the RS policies, 50 Hz.
- **Cross-engine check.** A MuJoCo holdout runs the deployment code itself (`Bouncer.episode` and the encoder EKF) against a virtual driver and a simulated clock.

Commands for retraining and for the Isaac Lab / MuJoCo comparison: [docs/dm_scratch_training.md](docs/dm_scratch_training.md).

### Check it without the arm

```bash
export REBOT_ARM=dm
(cd deploy/policies/scratch120_20261220 && sha256sum -c SHA256SUMS)
python -B tests/test_dm_scratch120.py -v        # NumPy only
```

The test feeds the frozen weights nine logged inputs from the three real sessions (first, middle and last frame each) and checks the outputs against the logs. A closed-loop single ball in MuJoCo (12 s, 36 hits, mean apex 17.0 cm) is in [the training doc](docs/dm_scratch_training.md#先复核冻结模型). The whole offline suite is `python -B -m unittest discover -s tests -p 'test_*.py'` (262 tests; those that need the patched MotorBridge library or the Isaac Lab interpreter are skipped without them). None of these open a camera, serial port or simulator window.

### Run it on a B601-DM

The full route, with the checks for every step, is in [docs/dm_scratch120.md](docs/dm_scratch120.md). In short:

1. **Host.** Python 3.11 in `.venv/` at the repository root (`numpy pyyaml mujoco opencv-python pyrealsense2 zstandard motorbridge==0.5.0`). Build the patched MotorBridge library from source: `bash tools/build_dm_pair.sh --check`, then `bash tools/build_dm_pair.sh` ([docs/dm_motorbridge_build.md](docs/dm_motorbridge_build.md)). No prebuilt library is shipped.
2. **Arm.** Zero pose, read-only direction check, first slow motion: [first real runs](docs/en/b601_dm.md#first-real-runs).
3. **Camera and paddle.** Eye-to-hand stereo calibration with an ArUco marker on the paddle while the arm is moved by hand, then paddle leveling: [docs/dm_calibration_port.md](docs/dm_calibration_port.md). Each arm makes its own extrinsics and leveling file; none are shipped.
4. **Bounce, stage by stage,** with `tools/dm_ball.sh`, one terminal for the camera and one for the arm:

| Stage | Camera terminal | Arm terminal |
|---|---|---|
| Shadow: the arm goes to its working pose and holds, the policy runs without hitting | `bash tools/dm_ball.sh shadow camera` | `bash tools/dm_ball.sh shadow arm scratch120` |
| One ball | `bash tools/dm_ball.sh trial camera` | `bash tools/dm_ball.sh trial arm scratch120` |
| Continuous | `bash tools/dm_ball.sh continuous camera` | `bash tools/dm_ball.sh continuous arm scratch120` |

The arm entry checks the weights' SHA-256 before it starts. Continuous mode has no limit on the number of balls or the length of a rally: after a lost ball the arm goes back to its working pose and stays enabled until the next one, and `q` ends the session. The monitored DM driver stops hitting when a motor's feedback is late (20 ms per axis) and does not send a blind return move while the link is down. Offline reports: `bash tools/dm_ball.sh continuous report`.

### Earlier DM work

Before Scratch 120, the DM ran the RS policy `bounce_v10_it7996` with a shifted ball observation, or `bounce_dm_v1_it9995` (v10 trained further on the DM model, `--policy-arm dm`), both tested in MuJoCo only. [docs/en/b601_dm.md](docs/en/b601_dm.md) lists what differs from the RS (motors, bus, joint directions, link lengths, kd range) and how the code handles it. The v1 experiment procedure is [docs/b601_dm_bounce.md](docs/b601_dm_bounce.md).

---

## How it fits together

Both versions use the same structure.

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

| | 1. Balancing | 2. Bouncing | 3. Rally (WIP, RS only) |
|---|---|---|---|
| Controller | PID (`balance.py`) | PPO policy | PPO policy |
| Ball estimate | Kalman filter on the paddle plane | BallEKF | `return_kf.py` |
| Camera | D435i (white paddle) or wrist camera | D435i IR stereo, 90 fps | D435i IR stereo, 90 fps |
| Extrinsic calibration | not needed | needed, plus paddle leveling | needed |
| Joints | J4, J6 | J1-J6 | J1-J6 inside the safety zones |
| Script | `real/balance_ball.py` | `real/deploy_bounce.py` | `real/deploy_return.py` |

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

Good places to start reading: `spec.py` for the numbers, `tasks/bounce/bounce_env_cfg.py` and `mdp/` for the bouncing task, `real/deploy_bounce.py` from `main()` for one deployment end to end, `perception/ekf.py` for the ball filter, `tools/ball_stream.py` for how the camera finds the ball, `real/drivers.py` for the two backends and `real/calibrate_cams.py` for the calibration. For the DM, add `real/dm_monitored.py` and `real/dm_link_stop.py` (the monitored driver and what happens when the link drops) and `tools/dm_scratch/` (training).

## Safety

> [!WARNING]
> The bouncing and rally policies move the arm fast, up to 6 rad/s at the joints. Keep people and things out of its reach and keep a hand on the emergency stop. Run every new policy in shadow mode first and never disable the watchdog. Keep bouncing sessions short, J3 gets hot. You use this project at your own risk.

On the DM, continuous mode has no time limit, so the operator ends it with `q`. Stopping the commands does not guarantee that the arm holds its pose: have independent fall protection and the emergency stop ready, and keep everyone outside the whole motion area.

## Docs

The RS docs have English and Chinese versions (link at the top of each page). The DM docs are in Chinese, except the B601-DM overview.

<a id="b601-rs-docs"></a>**B601-RS** (also the background for the DM):

- [01 Hardware and assembly](docs/en/01_hardware.md): arm, cameras, CAN, paddle mounting, gripper lock, mass properties
- [02 Scene and cameras](docs/en/02_scene_and_cameras.md): layout, stereo, placement, camera settings, lighting
- [03 Calibration](docs/en/03_calibration.md): intrinsics, arm-based extrinsics, paddle leveling, bump detection
- [04 Vision and filters](docs/en/04_vision_and_ekf.md): IR stereo detection, triangulation, latency, BallEKF, rally filter
- [05 Training](docs/en/05_training.md): Isaac Lab environments, PPO, observations, rewards, randomization, commands
- [Demo 1 balancing](docs/en/demo1_ball_balance.md), [Demo 2 bouncing](docs/en/demo2_ball_bounce.md), [Demo 3 rally](docs/en/demo3_table_tennis.md)
- [Troubleshooting](docs/en/troubleshooting.md): power loss, bumped camera, new paddle
- [Print files](hardware/README.md)

**B601-DM:**

- [B601-DM overview](docs/en/b601_dm.md): what differs from the RS, how the code handles it, first real runs
- [Scratch 120](docs/dm_scratch120.md): real-robot results, code walkthrough, offline checks, entry points ([per-rally CSV](docs/dm_scratch120_results.csv))
- [Scratch 120 training](docs/dm_scratch_training.md): Isaac Lab training, MuJoCo holdout, cross-engine check
- [DM calibration](docs/dm_calibration_port.md): eye-to-hand stereo extrinsics with ArUco, paddle leveling
- [MotorBridge build](docs/dm_motorbridge_build.md): pinned SDK, source patch, native library
- [DM v1 bouncing procedure](docs/b601_dm_bounce.md): the first DM experiment with `bounce_dm_v1_it9995`

**Both:**

- [Trained policies](deploy/policies/README.md)
- [AGENTS.md](AGENTS.md): real-robot deployment steps written for coding agents
- PPO study notes (the algorithm behind the bouncing and rally policies, in Chinese): [from policy gradient to PPO](docs/ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf) (10 pages), [score-function estimation](docs/ppo_notes/02_策略梯度的核心_得分函数估计.pdf) (6 pages), [PPO math, step by step](docs/ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf) (38 pages, annotated)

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
