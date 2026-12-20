# B601-RS guide

**English** | [中文](../rs_guide.md)

[README](../../README.md) · **B601-RS** · [B601-DM](dm_guide.md)

The B601-RS has RobStride motors (RS-06 on J1–J3, RS-00 on J4–J6) on SocketCAN `can0` at 1 Mbps. It is the repository's default, so leave `REBOT_ARM` unset. Three demos run on it: ball balancing and bouncing on the real arm, and a lob rally that is still being worked on.

## Contents

- [The three demos](#the-three-demos)
- [How the demos work](#how-the-demos-work)
- [Run it locally](#run-it-locally): [MuJoCo](#level-1-the-three-demos-in-mujoco), [training](#level-2-training-in-isaac-lab), [real robot](#level-3-the-real-robot)
- [Scene and camera layout](#scene-and-camera-layout)
- [Hardware](#hardware)
- [RS docs](#rs-docs)

## The three demos

<table>
<tr>
<td align="center" width="33%"><img src="../images/balance_real.png" width="100%"/><br/><b>1. Ball balancing</b><br/><sub>real-robot log</sub></td>
<td align="center" width="33%"><img src="../images/demo_bounce_mujoco.gif" width="100%"/><br/><b>2. Bouncing</b><br/><sub>MuJoCo, deployment code</sub></td>
<td align="center" width="33%"><img src="../images/demo_return_mujoco.gif" width="100%"/><br/><b>3. Rally (WIP)</b><br/><sub>MuJoCo, 2x slow</sub></td>
</tr>
</table>

<!-- Real-robot videos: open this page in GitHub's web editor and drag an .mp4 (<= 10 MB, made with
     tools_docs/make_readme_media.py) onto an empty line under each demo below. GitHub uploads it and
     inserts a https://github.com/user-attachments/assets/... link that plays inline. -->

### 1. Ball balancing

Put the ball anywhere on the paddle and it rolls back to the center and stays there. Only the two wrist joints move. You can also drop the ball onto the paddle from 10 to 30 cm: the controller waits until it stops bouncing, then catches it. Try it in MuJoCo with `--sim-drop-height 0.2`.

This one is a classical controller. A PID on the ball position sets the paddle tilt (for a rolling thin-shell ball `ë = 0.6·g·δ`), and a Kalman filter that takes the commanded tilt as input hides the ~40 ms delay. The ball position comes from the camera ray intersected with the paddle plane. No camera extrinsics are needed: at start-up J4 and J6 each move 3° and back, and the camera measures the joint-to-tilt map directly.

Code: `real/balance_ball.py`, `source/rebot_lab/balance.py`. Doc: [demo1_ball_balance.md](demo1_ball_balance.md).

### 2. Bouncing

The arm keeps the ball bouncing about 20 cm above the paddle. It starts from a ball dropped by hand (10 to 45 cm) or from a ball lying on the paddle.

A PPO policy (MLP 256-128-64) outputs joint position targets at 50 Hz. Its ball input comes from BallEKF, which models flight, paddle impacts and a ball lying on the paddle, and takes the paddle pose from the encoder history. The bounce height and the incoming ball speeds are training parameters; [demo2_ball_bounce.md](demo2_ball_bounce.md#changing-the-bounce-height-and-ball-speed) explains how to change them, retrain and deploy.

You can run the shipped files as they are: `deploy/policies/bounce_v10_it7996.npz` is the policy used on the real robot, and the deploy scripts need no changes. With the same arm and printed paddle, a camera that meets the view requirements and a calibration that passes, you can skip training. The camera layout is only a recommendation; run the checks in the demo doc.

Code: `real/deploy_bounce.py`, `source/rebot_lab/perception/ekf.py`, `source/rebot_lab/policy_io.py`.

### 3. Rally (work in progress)

A person 1.0 to 1.4 m in front of the arm throws or hits a lob. The paddle, tilted back about 30°, lifts the ball back to their hand.

The policy is wrapped in three safety layers. It only plays balls whose predicted path crosses a hit zone, a joint target that would take the paddle out of the motion zone is not sent, and a watchdog stops the arm when a joint lags too far behind its command. The arm side works on the robot. Stereo pairing close to the impact and the spread of incoming balls still need work.

This one is still in development. The shipped rally policy was trained with my camera position, so it is better to calibrate your own camera, train and deploy the rally locally, and wait for later versions.

Code: `real/deploy_return.py`, `source/rebot_lab/perception/return_kf.py`. Doc: [demo3_table_tennis.md](demo3_table_tennis.md).

## How the demos work

| | 1. Balancing | 2. Bouncing | 3. Rally (WIP) |
|---|---|---|---|
| Controller | PID (`balance.py`) | PPO policy | PPO policy |
| Ball estimate | Kalman filter on the paddle plane | BallEKF | `return_kf.py` |
| Camera | D435i (white paddle) or wrist camera | D435i IR stereo, 90 fps | D435i IR stereo, 90 fps |
| Extrinsic calibration | not needed | needed, plus paddle leveling | needed |
| Joints | J4, J6 | J1-J6 | J1-J6 inside the safety zones |
| Script | `real/balance_ball.py` | `real/deploy_bounce.py` | `real/deploy_return.py` |
| Shipped policy | none | `bounce_v10_it7996` | `return_lob_v4_explore_it4500` |

All three use the two-process structure in [How it fits together](../../README.md#how-it-fits-together): a camera process that sends one 3D ball point per frame over UDP, and a control process at 50 Hz in front of the motors' own 200 Hz MIT loop (CAN 1 Mbps).

Good places to start reading: `spec.py` for the numbers, `tasks/bounce/bounce_env_cfg.py` and `mdp/` for the bouncing task, `real/deploy_bounce.py` from `main()` for one deployment end to end, `perception/ekf.py` for the ball filter, `tools/ball_stream.py` for how the camera finds the ball, `real/drivers.py` for the two backends and `real/calibrate_cams.py` for the calibration.


## Run it locally

There are three levels. Level 1 needs only a Linux PC with Python 3.10 or 3.11. Level 2 needs an NVIDIA RTX GPU with Isaac Sim 6.2 and Isaac Lab 3.0. Level 3 needs the arm, a D435i, the printed paddle and a USB-CAN adapter.

### Level 1: the three demos in MuJoCo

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

### Level 2: training in Isaac Lab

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

Any config field can be overridden at the end of the train command, for example `env.rewards.apex_event.params.target=0.30` for a higher bounce. [docs/en/05_training.md](05_training.md) covers the rewards, randomization and PPO settings. A rally policy's file name has to contain `v4`, because `deploy_return.py` picks its safety-zone settings by name.

### Level 3: the real robot

Install the robot packages into the level 1 environment (the motor SDK needs Python < 3.12) and bring up CAN:

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100     # after every boot or USB-CAN replug
```

Each demo doc has the full route with the checks at every step: [balancing](demo1_ball_balance.md#reproduction-route), [bouncing](demo2_ball_bounce.md#reproduction-route), [rally](demo3_table_tennis.md#reproduction-route). Balancing needs no calibration and is the easiest to start with. For bouncing and the rally, the first-time setup is:

1. Print and mount the paddle ([hardware/README.md](../../hardware/README.md)).
2. Put the D435i next to the arm, hold the arm at the bounce pose (`python real/goto_pose.py --backend real`, don't press Enter once it is there) and check the view with `python tools/view_check.py` ([docs/02](02_scene_and_cameras.md)).
3. Calibrate the camera with the arm: `python real/calibrate_cams.py`, plus `--face-layer-mm 0.8` if the black face sheet is on ([docs/03](03_calibration.md)). It should report a median error under 5 mm.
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
- After a power cut, a bumped camera or a new paddle, see [troubleshooting](troubleshooting.md).

## Scene and camera layout

![Scene layout](../images/scene_layout.png)

The positions in the figure are measured: arm poses from forward kinematics, camera poses from the calibration.

| Object | Position in the arm base frame (m) | Notes |
|---|---|---|
| Paddle center, balance / bounce pose | (0.44, 0.00, 0.36) | face level, up |
| Paddle center, rally ready pose | (0.45, 0.10, 0.35) | tilted back 30° toward the player |
| D435i left IR camera | (0.53, −0.77, 0.51) | front-right of the arm, landscape, almost level, looking along +y, 0.79 m from the paddle |
| Top camera | (0.54, −0.04, 1.28) | looking down, used for calibration |
| Player (rally) | x 1.0–1.4, y −0.3–0.4 | in front of the arm |

Stereo error is largest along the line of sight (it grows with distance squared) and small across it. With the camera looking along the robot's y axis, height and forward position come from the image coordinates (1 to 3 mm) and only y comes from depth (10 to 17 mm). Being nearly level with the paddle keeps the whole bounce column and the falling part of a lob in view without the arm in the way, and at 0.75 to 0.8 m the camera still covers a full lob. The camera is placed by eye relative to the arm and table; its exact pose always comes from the arm calibration, which also notices when it has been bumped. [docs/02](02_scene_and_cameras.md) has the details.

This layout is a recommendation. The policies never see the camera, they get the ball's position and velocity in the robot base frame, so another placement works as long as the ball is tracked well: visible over the whole bounce (5 cm below to 70 cm above the paddle) without being hidden by the arm, height not measured along the camera's depth axis (don't look down from above), 90 fps, and a calibration that passes. The rally is a bit more sensitive because its training used the camera's view; [demo 3](demo3_table_tennis.md#how-much-the-camera-matters-for-this-policy) explains how to check yours. Whatever you change, run the checks in the demo docs before the arm moves.

![Stereo principle](../images/stereo_principle.png)

## Hardware

| Part | Model / spec | Qty | Notes |
|---|---|---|---|
| Arm | Seeed reBot Arm B601-RS (6 axes + gripper; RobStride RS-06 on J1–J3, RS-00 on J4–J6) | 1 | MIT mode over USB-CAN at 1 Mbps, [Seeed wiki](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/) |
| Main camera | Intel RealSense D435i | 1 | left/right IR streams (global shutter, 90 fps); color only for calibration |
| Top camera | 5 MP USB camera, 30 fps | 1 | looks down; needed for calibration and the one-time ball recording |
| Wrist camera (optional) | 720p USB camera, 30 fps | 1 | fixed to the paddle, balancing only |
| Paddle | printed one-piece `paddle_tcp`, Ø150 mm, white PLA, about 99 g | 1 | between the two gripper TCP bases, see [hardware/](../../hardware/README.md) |
| Face sheet | printed matte black `face_sheet_D149_T0.8` | 1 | makes the ball easy to segment |
| Calibration probe (optional) | printed `ball_probe_tcp` + a ball | 1 | or tape a ball to the paddle center |
| Fasteners | M2.5×12 socket head, nut, washer | 4 each | same set as the official XYZ axis tool |
| Balls | ITTF 40+ 3-star, orange | 1 box | not printed balls |
| Light | bright white LEDs; the IR image also needs a halogen lamp or daylight | | see [lighting](02_scene_and_cameras.md#4-lighting-and-background) |
| ChArUco board (optional) | A4, `hardware/calibration/charuco_A4.pdf` | 1 | only for the top camera's intrinsics |


## RS docs

Each doc also has a Chinese version (link at the top of the page).

- [01 Hardware and assembly](01_hardware.md): arm, cameras, CAN, paddle mounting, gripper lock, mass properties
- [02 Scene and cameras](02_scene_and_cameras.md): layout, stereo, placement, camera settings, lighting
- [03 Calibration](03_calibration.md): intrinsics, arm-based extrinsics, paddle leveling, bump detection
- [04 Vision and filters](04_vision_and_ekf.md): IR stereo detection, triangulation, latency, BallEKF, rally filter
- [05 Training](05_training.md): Isaac Lab environments, PPO, observations, rewards, randomization, commands
- [Demo 1 balancing](demo1_ball_balance.md), [Demo 2 bouncing](demo2_ball_bounce.md), [Demo 3 rally](demo3_table_tennis.md)
- [Troubleshooting](troubleshooting.md): power loss, bumped camera, new paddle
- [Print files](../../hardware/README.md) and [trained policies](../../deploy/policies/README.md)
- [AGENTS.md](../../AGENTS.md): real-robot deployment steps written for coding agents
