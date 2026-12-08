# AGENTS.md

Notes for a coding agent (Claude Code, Codex, Cursor, ...) that is helping someone run this project on their own reBot Arm B601-RS. People should read [README.md](README.md) instead; this file is the same material ordered as steps, with the rules an agent has to follow around the real arm.

## Rules for the real arm

These apply to every command with `--backend real`, and to anything that talks to `can0`.

- You do not move the arm on your own. Before each real-backend command, tell the user what will move and how, and wait until they say the area is clear and they have a hand on the emergency stop.
- The scripts ask for `yes` before each motion. The user types it, not you. Don't pipe input into them and don't add `--yes` (it only exists for `--backend mujoco`).
- Run long-lived processes (camera streams, deploys) in a terminal the user can see and stop, not as a hidden background job.
- Every policy runs in shadow mode first (`--mode shadow`: the policy runs, the arm holds still). Only go to a real run after the user has watched shadow mode and agrees.
- Keep the safety limits as they are: don't raise `--max-joint-speed` above the value the policy was trained with (6 rad/s for bouncing), don't disable the rally watchdog, don't widen joint windows or zones in `spec.py` to make something work.
- Never command joint 7 (the gripper). It is locked closed with the paddle mounted. No open, close, home or set-zero commands to it.
- Only one program on `can0` at a time. Stop the vendor's ROS controller or any other script first.
- The arm has to start near the folded zero pose (all joints within 0.15 rad). If a script refuses to start, run `python real/read_joints.py` (read-only, motors stay off) and let the user move the arm by hand.
- To stop safely: Ctrl+C in the arm terminal (the scripts move slowly back to zero and disable the motors), or `python real/goto_pose.py --backend real --target rest`.
- `sudo` commands (CAN bring-up) are for the user to run. Show them the command.
- If anything looks wrong (CAN errors, a joint lagging, the camera losing the ball, the arm moving differently from MuJoCo), stop and report. Don't retry with changed parameters on the real arm.

## Where things are

| What | Where |
|---|---|
| All parameters (joints, limits, gains, poses, rates, observation layout) | `source/rebot_lab/spec.py` |
| Isaac Lab tasks and rewards | `source/rebot_lab/tasks/`, `source/rebot_lab/mdp/` |
| Deploy scripts (MuJoCo and real) | `real/balance_ball.py`, `real/deploy_bounce.py`, `real/deploy_return.py` |
| Motor / MuJoCo drivers | `real/drivers.py`, CAN config `real/config/rebotarm_rs_arm_only.yaml` (`channel: can0`) |
| Camera processes | `tools/ball_stream.py` (bouncing, rally), `tools/d435_ball_tracker.py` (balancing) |
| Trained policies | `deploy/policies/` |
| Generated calibration | `logs/calib/cams_to_base.json` (camera extrinsics), `logs/bounce/camera_to_base.json` (paddle level offset), `logs/balance/level_correction.json` |
| Per-run logs | `logs/balance/`, `logs/bounce/`, `logs/return/` (CSV) |

`logs/` and `external/` are not in git.

## Step 0: find out what the user has

Ask before doing anything:

- Which demo: balancing, bouncing or the rally (the rally is still work in progress).
- Hardware: reBot Arm B601-RS, Intel RealSense D435i, printed paddle mounted, USB-CAN adapter. Balancing works without camera calibration; bouncing and the rally need it.
- Linux PC. A GPU is only needed to train new policies; running the shipped ones needs none.

## Step 1: software and a MuJoCo run

No hardware needed. Do this first even if the user only cares about the real robot, it checks the install.

```bash
git clone https://github.com/Yakamoz-27/rebot-b601-pingpong.git
cd rebot-b601-pingpong
mkdir -p external
git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py
git clone --depth 1 https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git  external/ReBot_Arm_DigitalTwin_RS
python3 -m venv .venv && source .venv/bin/activate        # Python 3.10 or 3.11 (the motor SDK needs < 3.12)
pip install numpy pyyaml mujoco opencv-python
```

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/   # rally only, MuJoCo only
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes
```

What to expect: balancing prints one line per episode saying whether the ball settled. Bouncing prints, per ball, seconds, hits and the apex height (about 20 cm). The rally prints one result per lob, and `skipped (path outside the hit zone)` is normal.

Remove the example `logs/calib/cams_to_base.json` before calibrating the real camera, so it is never used on the robot by mistake.

## Step 2: robot packages and CAN

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
```

The user runs this after every boot or USB-CAN replug:

```bash
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100
```

Check: `ip -details link show can0` shows `state UP` and `bitrate 1000000`. Then `python real/read_joints.py` should print six joint angles that change when the user moves the arm by hand. If the bus is stuck ("No buffer space"), the user takes `can0` down and up again.

## Step 3: hardware the user sets up

You can explain these, the user does them:

1. Print and mount the paddle between the two gripper TCP bases: [hardware/README.md](hardware/README.md), [docs/01_hardware.md](docs/01_hardware.md).
2. Place the D435i at the front-right of the arm, about 0.8 m from the paddle, landscape, nearly level, looking along the robot's +y: [docs/02_scene_and_cameras.md](docs/02_scene_and_cameras.md). No markers are needed.
3. Light: bright white LEDs, plus a halogen lamp or daylight for the IR image. The lamp itself must not be in the picture.

First motion test, once the user is ready (the arm goes slowly to the bounce pose and back):

```bash
python real/goto_pose.py --backend real
```

## Step 4: calibration (bouncing and the rally)

Skip this for balancing. Details are in [docs/03_calibration.md](docs/03_calibration.md).

Camera extrinsics. The user tapes an orange ball to the paddle center, turns the halogen lamp off and room light on. With `--face-layer-mm 0.8` if the black face sheet is mounted:

```bash
python real/calibrate_cams.py
```

The arm visits about 20 points (about a minute) and writes `logs/calib/cams_to_base.json`. It prints reprojection error (px) and leave-one-out error (mm). If the leave-one-out error is more than a few millimeters, look at the saved images in `logs/calib/extrinsic_<time>/` before going on.

Paddle leveling. The ball is used as a spirit level:

```bash
python real/goto_pose.py --backend real --target bounce --level-check
python tools/apply_level_check.py
```

In the first command the user puts the ball on the paddle and nudges the level with the arrow keys (1°) or `w s a d` (0.2°) until it stops rolling, then presses `q`. The terminal needs keyboard focus, not the image window. The second command writes the J4 / J6 offset to `logs/bounce/camera_to_base.json`. Redo it after a power cut, a new paddle or new TCP bases; a moved camera does not need it.

## Step 5: run a demo

Two terminals: camera (leave it running) and arm. Start the camera first and keep the paddle empty and hands out of view for its first 3 s.

| Demo | Camera terminal | Arm terminal |
|---|---|---|
| Balancing | `python tools/d435_ball_tracker.py --udp 127.0.0.1:9870` | `python real/balance_ball.py --backend real` |
| Bouncing | `python tools/ball_stream.py --show` | `python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow` |
| Rally (WIP) | `python tools/ball_stream.py --show --volume return` | `python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow` |

Balancing: the tracker needs a white paddle face, so the black sheet has to come off (or use the wrist camera, `--ball-source wrist`). The ball can be put anywhere on the paddle or dropped from 10 to 30 cm above its center.

Bouncing: in shadow mode the user drops balls from 15 to 30 cm and checks the printed hits and targets. For the real run, drop the `--mode shadow` and start with `--max-s 60 --episodes 3`. Keep sessions short, J3 gets hot.

Rally: `--phantom` instead of the camera runs a virtual ball through the real arm, useful to check the safety zones without throwing anything.

## Changing behaviour

- Bounce height and incoming ball speed: [docs/demo2_ball_bounce.md](docs/demo2_ball_bounce.md#改颠球高度和球速). The height is baked into the policy, so this means retraining (Hydra overrides on the train command, or fine-tuning from `deploy/policies/bounce_v10_it7996.pt` with `--checkpoint`). The deploy script stays the same.
- Training setup and commands: [docs/05_training.md](docs/05_training.md). Training needs Isaac Sim 6.2 + Isaac Lab 3.0 and runs through `bash il.sh scripts/train.py ...`.
- A rally policy's file name must contain `v4`; `deploy_return.py` picks its zones by name.
- After changing robot or paddle geometry in `spec.py`, regenerate the URDF (`python3 tools/make_urdf.py --task bounce` or `--task return`) and retrain.
- Any new policy goes MuJoCo first, then shadow mode, then a real run.

## When something goes wrong

[docs/troubleshooting.md](docs/troubleshooting.md) covers a power cut (zero offsets shift), a bumped camera (`ball_stream.py` checks the camera pose every 5 s and says when to recalibrate) and a new paddle.
