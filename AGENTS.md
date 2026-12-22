# AGENTS.md

Notes for a coding agent (Claude Code, Codex, Cursor, ...) that is helping someone run this project on their own reBot Arm B601-RS or B601-DM. People should read [README.md](README.md) and its two guides ([B601-RS](docs/en/rs_guide.md), [B601-DM](docs/en/dm_guide.md)) instead; this file is the same material ordered as steps, with the rules an agent has to follow around the real arm.

## B601-DM (Damiao motors)

If the user has a B601-DM instead of a B601-RS: every terminal needs `export REBOT_ARM=dm` (also for MuJoCo runs). Only balancing and bouncing are supported; the rally and reach refuse to start. The bus is the USB-CAN serial bridge `/dev/ttyACM0` (`real/config/rebotarm_dm_arm_only.yaml`), not `can0`, so skip the CAN bring-up. Wherever the rules below say `can0`, read the DM's serial port.

Bouncing on a real DM uses Scratch 120 (`deploy/policies/scratch120_20261220/`) through `tools/dm_ball.sh`. The [DM guide](docs/en/dm_guide.md) lays out the whole path; follow [docs/dm_scratch120.md](docs/dm_scratch120.md) (Chinese) for the route: host setup and the MotorBridge build ([docs/dm_motorbridge_build.md](docs/dm_motorbridge_build.md)), the first real runs in [docs/en/b601_dm.md](docs/en/b601_dm.md#first-real-runs) (zero pose, read-only direction check with `real/read_joints.py`, then `goto_pose.py`; stop if any joint reads with the wrong sign), the calibration in [docs/dm_calibration_port.md](docs/dm_calibration_port.md), then the stages shadow, trial, continuous. Extra rules on the DM:

- `bash tools/dm_ball.sh <stage> arm scratch120` enables the arm and moves it to its working pose, shadow included. The user runs it in their own terminal after the same go-ahead as any real-backend command.
- Continuous mode has no limit on balls or time; only the operator ends it, with `q`. Stopping the commands does not guarantee the arm holds its pose, so independent fall protection has to be in place.
- `bash tools/dm_ball.sh <stage> usb` runs `sudo modprobe usbmon` and a capture: the user runs it.
- Hand-guided calibration needs the user's own joint publisher; this repository has none. The camera extrinsics (`config/dm_aruco_joint.json` and its `.sha256`) are pinned by the user. Don't generate, edit or overwrite them.
- The offline checks (`tests/`, `tools/dm_scratch/holdout.py`) need no hardware and are fine to run.

The older v1 route ([docs/b601_dm_bounce.md](docs/b601_dm_bounce.md), `bounce_dm_v1_it9995`) has only been tested in MuJoCo. Don't mix the two routes.

## Rules for the real arm

These apply to every command with `--backend real`, and to anything that talks to `can0`.

- You do not move the arm on your own. Before each real-backend command, tell the user what will move and how, and wait until they say the area is clear and they have a hand on the emergency stop.
- The scripts ask for `yes` before each motion. The user types it, not you. Don't pipe input into them and don't add `--yes` (it only exists for `--backend mujoco`).
- The arm process always runs in a terminal the user can see and stop with Ctrl+C. The camera process may run in the background (`nohup ... > logs/.../stream.log 2>&1 &`, the commands are in each demo doc), but tell the user how to watch its log and how to stop it.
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

- Which demo: balancing, bouncing or the rally. Bouncing runs with the shipped files (`deploy/policies/bounce_v10_it7996.npz`, scripts unchanged) once the camera meets the view requirements and the calibration passes. The rally is still in development: the shipped rally policy was trained with the author's camera position, so recommend that the user calibrates, trains and deploys it locally, and tell them later versions will update it.
- Hardware: reBot Arm B601-RS, Intel RealSense D435i, printed paddle mounted, USB-CAN adapter. Balancing works without camera calibration; bouncing and the rally need it, and the calibration and the one-time ball recording currently also need a second USB camera looking down at the paddle (any model).
- Where their D435i is, or can be. Their layout does not have to match the reference one (see Step 3).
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

1. Print and mount the paddle between the two gripper TCP bases: [hardware/README.md](hardware/README.md), [docs/en/01_hardware.md](docs/en/01_hardware.md).
2. Place the D435i. The reference spot is the front-right of the arm, about 0.8 m from the paddle, landscape, nearly level, looking along the robot's +y ([docs/en/02_scene_and_cameras.md](docs/en/02_scene_and_cameras.md)). No markers are needed. This is a recommendation: the bounce policy never sees the camera, only the ball position and velocity in the base frame, so another spot works as long as
   - the ball stays in view and unoccluded from 5 cm below to 70 cm above the paddle,
   - height is not measured along the camera's depth axis (side view at about paddle height, not looking down),
   - the distance is 0.6 to 1.0 m and the IR stream runs at 90 fps.
   The rally policy is more sensitive to placement, see [docs/en/demo3_table_tennis.md](docs/en/demo3_table_tennis.md#how-much-the-camera-matters-for-this-policy).
3. Light: bright white LEDs, plus a halogen lamp or daylight for the IR image. The lamp itself must not be in the picture.
4. Mount the top USB camera above the paddle looking down (needed for calibration). It is found by its name `5MP USB Camera`; for another model pass `--top-device N` or set `REBOT_TOP_CAMERA=N` (`/dev/videoN`, names are in `/sys/class/video4linux/*/name`).

First motion test, once the user is ready (the arm goes slowly to the bounce pose and back):

```bash
python real/goto_pose.py --backend real
```

With the arm held at the bounce pose (don't press Enter in that terminal yet), check the camera view from a second terminal. No calibration is needed for this:

```bash
python tools/view_check.py
```

It draws the column from 0 to 50 cm above the paddle into the IR image. The whole column has to be in the picture and the background behind it must not be bright.

## Step 4: calibration (bouncing and the rally)

Skip this for balancing. Details are in [docs/en/03_calibration.md](docs/en/03_calibration.md).

Camera extrinsics. The user tapes an orange ball to the paddle center, turns the halogen lamp off and room light on. With `--face-layer-mm 0.8` if the black face sheet is mounted:

```bash
python real/calibrate_cams.py
```

The arm visits about 20 points (about a minute) and writes `logs/calib/cams_to_base.json`. It prints reprojection error (px), leave-one-out error (mm) and at the end the error of locating the ball with both cameras together. Pass: median under 5 mm and max under 10 mm (it says so). If it fails, look at the saved images in `logs/calib/extrinsic_<time>/` and at which camera has the larger leave-one-out error, then move or recalibrate that camera. Don't go on to the arm runs with a failed calibration.

Ball recording. `tools/ball_stream.py` takes its brightness range and the ball's pixel size from one IR recording. Do it once, and again after changing the light or moving the camera:

```bash
python real/goto_pose.py --backend real --record 25
```

The arm goes to the bounce pose; the user follows the prompts: empty paddle, hands out of view, Enter; ball resting on the paddle center, Enter; Enter again and drop the ball a few times from about 30 cm. It is saved under `logs/camera/two_cam/<time>/` and `ball_stream.py` uses the newest one. Without it `ball_stream.py` stops and says so.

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

Balancing: the tracker needs a white paddle face, so the black sheet has to come off (also with the wrist camera, `--ball-source wrist`: the D435i still finds the paddle once at startup). The ball can be put anywhere on the paddle or dropped from 10 to 30 cm above its center.

Checks while running. `ball_stream.py` prints a status line every 2 s: the share of frames with exactly one ball should be high while a ball is in play, processing should stay under 11 ms per frame and exposure-to-send around 10–20 ms, with no dropped frames. If those numbers are off, fix the camera side first (light, recording, calibration); the policy cannot make up for a bad ball estimate.

Bouncing: in shadow mode the user drops balls from 15 to 30 cm and checks that the printed hits and apex heights match what they see. For the real run, drop the `--mode shadow` and start with `--max-s 60 --episodes 3`. Each ball ends with a reason (time, ball lost by the camera, ball below the paddle, ball out of reach); many "ball lost" endings point to the camera, not the policy. Keep sessions short, J3 gets hot.

Rally: go in this order and run the log check after each stage:

```bash
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes   # with the user's own logs/calib/cams_to_base.json
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --phantom --balls 3
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow
python tools/check_return_log.py        # newest logs/return/return_*.csv
```

`--phantom` runs a virtual ball through the real arm, so the safety zones get checked without throwing anything. `check_return_log.py` looks for joints driven to their window limits. In one early session, after a miss, J2 / J3 / J4 / J6 were pinned at their limits together with raw actions up to 12. If it prints a WARNING, stop and show the user the table; don't go on to a real run. Details: [docs/en/demo3_table_tennis.md](docs/en/demo3_table_tennis.md#several-joints-at-their-limits).

## Changing behaviour

- Bounce height and incoming ball speed: [docs/en/demo2_ball_bounce.md](docs/en/demo2_ball_bounce.md#changing-the-bounce-height-and-ball-speed). The height is baked into the policy, so this means retraining (Hydra overrides on the train command, or fine-tuning from `deploy/policies/bounce_v10_it7996.pt` with `--checkpoint`). The deploy script stays the same.
- Training setup and commands: [docs/en/05_training.md](docs/en/05_training.md). Training needs Isaac Sim 6.2 + Isaac Lab 3.0 and runs through `bash il.sh scripts/train.py ...`.
- A rally policy's file name must contain `v4`; `deploy_return.py` picks its zones by name.
- Rally training (`Rebot-B601-Return-v4`) reads `logs/calib/cams_to_base.json` to know what the camera sees. If the user's camera is placed differently and the shipped rally policy fails the checks above, retrain with their own calibration file in place.
- After changing robot or paddle geometry in `spec.py`, regenerate the URDF (`python3 tools/make_urdf.py --task bounce`, or for the rally `--task return` followed by `--task return_v4`) and retrain.
- Any new policy goes MuJoCo first, then shadow mode, then a real run.

## When something goes wrong

[docs/en/troubleshooting.md](docs/en/troubleshooting.md) covers a power cut (zero offsets shift), a bumped camera (`ball_stream.py` checks the camera pose every 5 s and says when to recalibrate) and a new paddle.
