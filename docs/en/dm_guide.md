# B601-DM guide

**English** | [中文](../dm_guide.md)

[README](../../README.md) · [B601-RS](rs_guide.md) · **B601-DM**

The B601-DM has Damiao motors (DM-4340P on J1–J3, DM-4310 on J4–J6) on a USB-CAN serial bridge (`/dev/ttyACM0`). It shares the code with the RS: run `export REBOT_ARM=dm` in every terminal, MuJoCo runs included. Without it the scripts treat the arm as an RS on `can0`.

On the DM, the bounce policy **Scratch 120** runs on the real arm. On 2026-12-18 one rally lasted 106 s and 295 hits, until the operator ended it. Balancing is supported (tested in MuJoCo); the rally and reach refuse to start. The detailed DM docs are in Chinese; this page is the map through them.

<!-- Real-robot video of the DM: open this page in GitHub's web editor and drag an .mp4 (<= 10 MB) onto an empty line under this comment. -->

## Contents

- [The path at a glance](#the-path-at-a-glance)
- [1. Port the code to the DM](#1-port-the-code-to-the-dm)
- [2. Measure the arm and the camera](#2-measure-the-arm-and-the-camera)
- [3. Train Scratch 120 in Isaac Lab](#3-train-scratch-120-in-isaac-lab)
- [4. Select and cross-check](#4-select-and-cross-check)
- [5. Freeze the weights](#5-freeze-the-weights)
- [6. Run it on the real arm](#6-run-it-on-the-real-arm)
- [7. Results](#7-results)
- [DM docs](#dm-docs)

## The path at a glance

Scratch 120 is not the RS policy adapted to the DM. The DM's own dynamics were measured first, the policy was trained from random weights on them with the camera simulated as well, and it went to the real arm only after it held up in a second physics engine.

```mermaid
flowchart LR
  P["1 · Port<br/>REBOT_ARM=dm"] --> M["2 · Measure<br/>two-mass J2/J3<br/>camera errors"]
  M --> T["3 · Train<br/>Isaac Lab PPO<br/>from random weights"]
  T --> S["4 · Select<br/>MuJoCo screening<br/>held-out in 2 engines"]
  S --> F["5 · Freeze<br/>scratch120_20261220"]
  F --> R["6 · Real arm<br/>shadow, one ball,<br/>continuous"]
```

| Step | What happens | Main files | Result |
|---|---|---|---|
| 1. Port | `REBOT_ARM=dm` selects the DM's URDF, link lengths, joint directions, torque and kd limits and serial bus | `source/rebot_lab/spec.py`, `real/drivers.py`, `real/config/rebotarm_dm_arm_only.yaml`, `assets/b601_dm/` | the RS code runs on the DM, MuJoCo first |
| 2. Measure | 14 dynamics parameters fitted to a real servo trace; the camera's latency and errors measured from real recordings | `deploy/policies/scratch120_20261220/parameters.json`, `source/rebot_lab/dm_two_mass.py`, `tools/dm_scratch/profile.npz` | a simulated DM arm and a simulated camera |
| 3. Train | PPO in Isaac Lab 3 / PhysX, 144 updates, with the camera and the ball filter in the loop | `tools/dm_scratch/train.py`, `arena.py`, `task.py`, `camera.py`, `learner.py` | a checkpoint every 12 updates |
| 4. Select | screening in MuJoCo during training, then held-out tests in Isaac Lab and MuJoCo | `tools/dm_scratch/screen.py`, `holdout.py`, `isaac_check.py`, `final_check.py` | update 120 |
| 5. Freeze | weights, configs and checksums in one folder | `deploy/policies/scratch120_20261220/` | `scratch.npz` and `SHA256SUMS` |
| 6. Real arm | patched MotorBridge, arm checks, eye-to-hand calibration, then shadow, one ball, continuous | `tools/dm_ball.sh`, `real/deploy_bounce.py`, `real/dm_monitored.py`, `tools/ball_stream.py` | the 2026-12-18 runs |

To run the shipped policy on your own DM you need steps 1 and 6. Steps 2 to 5 are how it was made. Steps 3 to 5 can be rerun from this repository; for step 2 only the results are here, not the fitting scripts or the raw logs.

## 1. Port the code to the DM

Everything that depends on the arm is picked by `REBOT_ARM` in `spec.py`. The rest is the RS code.

| | B601-RS | B601-DM | In the code |
|---|---|---|---|
| Motors | J1–3 RS-06 (36 Nm), J4–6 RS-00 (14 Nm) | J1–3 DM-4340P (27 Nm), J4–6 DM-4310 (7 Nm) | `spec.EFFORT_LIMIT` |
| Bus | SocketCAN `can0` | USB-CAN serial bridge `/dev/ttyACM0` | `real/config/rebotarm_dm_arm_only.yaml` |
| Joint directions | | all six turn the other way | angles keep the RS convention; the driver multiplies by `spec.JOINT_SIGN` |
| Links | upper arm 236 mm, forearm 228 mm | upper arm 264 mm, forearm 243 mm | `assets/b601_dm/urdf/b601_dm_bounce.urdf` |
| MIT kd (default) | `[3, 10, 10, 5, 4, 4]` | `[3, 5, 5, 5, 4, 4]`, the Damiao frame carries 0–5 | clipped again in the driver |
| End-effector frame | `gripper_end` | `end_link` | `spec.EE_LINK` |

With the port alone, the RS policy (`bounce_v10_it7996`, ball observation shifted to the DM paddle) and `bounce_dm_v1_it9995` (v10 trained further on the DM URDF) bounce in MuJoCo:

```bash
export REBOT_ARM=dm
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --yes
```

[docs/en/b601_dm.md](b601_dm.md) has the details, the MuJoCo results of those two policies and the checks before the first real run.

## 2. Measure the arm and the camera

**Arm.** On the DM, J2 and J3 do not act like rigid joints: motor and link are joined by a stiffness you can measure. The parameters were fitted in MuJoCo to the servo trace of a real bounce run (2026-12-17: 200 Hz targets and measured angles, as written by `--servo-log`). Three models were compared: rigid joints, a flexible J2, and flexible J2 and J3. The last one was chosen.

| Parameter | J2 | J3 | J4 |
|---|---:|---:|---:|
| Armature (kg·m²) | 0.0886 | 0.0796 | 0.0002 |
| Friction (N·m) | 0.729 | 0.721 | 0.065 |
| Damping (N·m·s/rad) | 0.216 | 0.359 | 0.109 |
| Motor–link stiffness (N·m/rad) | 136.8 | 567.5 | – |
| Motor–link damping (N·m·s/rad) | 1.58 | 5.42 | – |

Command delay: 0.9 ms. The values are in [`parameters.json`](../../deploy/policies/scratch120_20261220/parameters.json) and drive both simulators: `source/rebot_lab/dm_two_mass.py` in Isaac Lab and `tools/dm_identify/closed_mj.py` in MuJoCo.

**Camera.** The real stereo pipeline was measured as well: sample period, latency samples, 3D residuals of the ball points, and the windows near the paddle where the ball is missed. They are in [`tools/dm_scratch/profile.npz`](../../tools/dm_scratch/profile.npz), with no images or trajectories. In training, a virtual stereo camera uses them to turn the simulated ball into the observations the real camera would give, and passes those through the same ball filter as the deployment (`tools/dm_scratch/camera.py`; `test_camera.py` compares it with the deployment code).

## 3. Train Scratch 120 in Isaac Lab

- Two branches side by side, 1024 environments each: **Scratch** from random weights and **Transfer** from `bounce_dm_v1_it9995`. Scratch 120 comes from the Scratch branch.
- Physics at 2000 Hz, servo at 200 Hz with the two-mass J2/J3, policy at 50 Hz. The same 24-D observation and 6-D action as the RS policies. PD gains kp `[50,150,150,30,40,40]`, kd `[3,5,5,2,3,3]`.
- Target apex 17 cm. Contact restitution 0.75, randomized over 0.685–0.815 later in training.
- The difficulty steps up every 36 updates: centered drops first, then off-center drops, different starting moments, spread dynamics and vision errors. In the last stage every new episode sees the ball only through the simulated camera and the filter.
- The reward covers consecutive hits, centering, height, smooth actions and the nominal torque demand before clipping.
- 144 updates of 24 steps.

After the setup in the [training doc](../dm_scratch_training.md) (three Python environments `M` for MuJoCo, `P` for Isaac Lab, `C` for the one-time USD import, plus `PYTHONPATH`):

```bash
RUN="logs/dm/train_$(date +%Y%m%d_%H%M%S)"
"$P" -Bu "$S/train.py" --envs 1024 --updates 144 --rollout 24 --save-every 12 \
  --seed 636127 --target-cm 17 --output "$RUN"
"$M" -B "$S/screen.py" "$RUN"
"$M" -B "$S/final_check.py" "$RUN" --isaac-python "$P" --balls 64 --jobs 5
"$M" -B "$S/report.py" "$RUN"
```

The original run was resumed once from a checkpoint at update 73, so a rerun will not give bit-identical weights.

## 4. Select and cross-check

- Every 12 updates, 16 balls in MuJoCo (seed 270593) rank the checkpoints. The choice is written to `selection.json` before any test data is opened: Scratch update 120, Transfer update 96.
- Held-out test: seed 809173, 64 balls in each engine. A ball counts when the active part lasts 12 s with at least 20 consecutive valid hits.

| Held-out test | DM v1 | Scratch 120 |
|---|---:|---:|
| Isaac Lab | 22/64 | 30/64 |
| MuJoCo | 17/64 | 62/64 |

- In both engines Scratch 120's nominal joint torques stayed within the model's reference limits at every 200 Hz sample, a main reason it was chosen. That says nothing about current limiting or success on the real arm.

The MuJoCo holdout runs the deployment code itself (`Bouncer.episode` from `real/deploy_bounce.py`, with the encoder EKF) against a virtual driver and a simulated clock, so a policy that passes it has been through the same code path as on the robot.

Check it yourself without the arm:

```bash
export REBOT_ARM=dm
(cd deploy/policies/scratch120_20261220 && sha256sum -c SHA256SUMS)
python -B tests/test_dm_scratch120.py -v        # frozen weights vs 9 logged real-robot inputs, NumPy only
```

One closed-loop ball in MuJoCo (12 s, 36 hits, mean apex 17.0 cm) and the 64-ball comparison are in the [training doc](../dm_scratch_training.md#先复核冻结模型). The whole offline suite is `python -B -m unittest discover -s tests -p 'test_*.py'` (262 tests; those that need the patched MotorBridge library or the Isaac Lab interpreter are skipped without them).

## 5. Freeze the weights

[`deploy/policies/scratch120_20261220/`](../../deploy/policies/scratch120_20261220/README.md), frozen on 2026-12-20:

| File | What it is |
|---|---|
| `scratch.npz` | weights for deployment (NumPy forward pass) |
| `scratch.pt` | the PyTorch checkpoint, for further training |
| `config.json`, `resume73_config.json` | training configuration, before and after the resume at update 73 |
| `parameters.json` | the fitted two-mass parameters |
| `selection.json` | the screening choice of both branches |
| `SHA256SUMS` | checksums; `tools/dm_ball.sh` checks `scratch.npz` before every real run |

The real-robot runs on 2026-12-18 loaded the same bytes from the training log folder.

## 6. Run it on the real arm

Every command that moves the arm is started by the person standing next to it, with a hand on the emergency stop and everyone else outside the motion area. The scripts ask for `yes` before the arm is enabled; type it yourself.

### 6.1 Host

- Linux and Python 3.11 in `.venv/` at the repository root: `pip install numpy pyyaml mujoco opencv-python pyrealsense2 zstandard "motorbridge==0.5.0"`.
- The SDK at reBotArm_control_py `131dcf2` in `external/reBotArm_control_py`.
- The DM path needs MotorBridge with three host-side changes (per-axis feedback age, serial handling, paired frames). Build it from source; no prebuilt library is shipped:

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/motorbridge/motorbridge.git external/motorbridge
bash tools/build_dm_pair.sh --check      # patch and checksums only, no Rust needed
bash tools/build_dm_pair.sh              # Rust build -> .local/dm_pair/libmotor_abi.so
```

Details and a load check: [docs/dm_motorbridge_build.md](../dm_motorbridge_build.md).

### 6.2 Arm checks

Zero pose, a read-only direction check (`python real/read_joints.py`: lift the upper arm and J2 must go positive, lift the forearm and J3 must go positive), then the first slow move (`python real/goto_pose.py --backend real --target bounce`). Step by step: [first real runs](b601_dm.md#first-real-runs).

### 6.3 Camera and paddle

The DM setup uses a fixed D435i and a white paddle face. The extrinsics come from an ArUco marker (`DICT_4X4_50`) taped to the paddle while the arm is moved by hand:

1. `bash tools/dm_aruco.sh preview --serial <your D435i serial>`, then `bash tools/dm_aruco.sh collect --serial <serial> --id 1 --side-mm 37.5` with your marker's ID and measured size. At least 12 poses for the fit and 5 more for the check. Moving the arm by hand needs your own joint publisher; the repository only receives the angles (`tools/dm_probe_drag.py`).
2. `bash tools/dm_aruco.sh joint <session>` solves RGB and stereo together; `python -B tools/dm_drop_check.py <session>` checks a free-falling ball.
3. Check the held-out errors and a white ball at a known position, then pin the result by hand as `config/dm_aruco_joint.json` and its SHA-256 in `config/dm_aruco_joint.sha256`. The camera process refuses a file whose digest, D435i serial, intrinsics or baseline do not match.
4. Level the paddle: `python real/goto_pose.py --backend real --target bounce --level-check`, then `python tools/apply_level_check.py`.

Redo steps 1 to 3 whenever the camera or the base moves. Details: [docs/dm_calibration_port.md](../dm_calibration_port.md).

### 6.4 Bounce, stage by stage

Two terminals, one for the camera and one for the arm. `tools/dm_ball.sh` sets `REBOT_ARM=dm` itself and uses `.venv/bin/python`.

| Stage | Camera terminal | Arm terminal | What happens |
|---|---|---|---|
| Shadow | `bash tools/dm_ball.sh shadow camera` | `bash tools/dm_ball.sh shadow arm scratch120` | the arm is enabled, goes to its working pose and holds; the policy runs on the real ball without hitting; `q` ends |
| One ball | `bash tools/dm_ball.sh trial camera` | `bash tools/dm_ball.sh trial arm scratch120` | after a second `yes` the arm hits; wait for `[READY]` and feed one ball; afterwards it holds at the working pose and `q` returns it |
| Continuous | `bash tools/dm_ball.sh continuous camera` | `bash tools/dm_ball.sh continuous arm scratch120` | no limit on balls or rally length; after a lost ball the arm returns to the working pose and stays enabled; feed the next ball after `[READY]`; `q` ends |

- The camera terminal runs the stereo detector at 90 fps (exposure 1400 µs, gain 80) and records the raw stereo pairs to `logs/camera/white_<stage>_<time>/`.
- Optional third terminal: `bash tools/dm_ball.sh <stage> usb` records the USB-CAN traffic with usbmon. It needs `sudo` and `DM_USB_SERIAL` set to your adapter's serial number.
- After a session, `bash tools/dm_ball.sh <stage> report` matches the servo trace with the USB and stereo recordings.

### 6.5 What the arm process does

- Policy at 50 Hz, MIT commands at 200 Hz on J1–J6 (J7 stays off with the paddle mounted), with the gains above.
- Ball filter: BallEKF with the paddle state from encoder forward kinematics (group "A"). The two-mass observer (group "D", `real/dm_paddle.py`) runs alongside for comparison only. The filter uses a restitution of 0.82, separate from the simulators' contact settings.
- Start check: a dropped ball starts a rally only if its horizontal speed is under 0.60 m/s. This applies only while waiting for a ball and cannot tell a hand from a ball.
- Monitored driver (`real/dm_monitored.py`): each axis' feedback must be younger than 20 ms, the main loop has 45 ms, the fault return 25 ms. On a link loss it stops hitting and sends no blind return move; the arm returns only after the link checks out again and the operator confirms HOME (`real/dm_link_stop.py`). Other faults have their own stop-and-disable path. Stopping the commands does not guarantee that the arm holds its pose, so have independent fall protection.
- Logs: `logs/bounce/*_live.bin` and `*_servo.npz` with targets, measured angles, torques, temperatures and per-axis feedback age.

## 7. Results

Real robot, 2026-12-18, white paddle face, fixed D435i, three sessions, nine rallies:

| | |
|---|---|
| Longest rally | **106.14 s**, ended by the operator pressing `q`, not by a miss |
| Hits in that rally | 295 (online estimate); the stereo camera saw 293 complete apexes |
| Apex height in that rally | 18.23 ± 3.58 cm (trained for 17 cm) |
| Second longest | 39.44 s |
| All nine | 4 lasted at least 12 s and 2 at least 30 s, median 7.70 s; 5 of the other 8 ended when someone reached in to catch the ball |

Per-rally numbers: [docs/dm_scratch120_results.csv](../dm_scratch120_results.csv). Full write-up: [docs/dm_scratch120.md](../dm_scratch120.md).

How to read them:

- Nine rallies show what the policy can do; they are too few to give a success rate without anyone stepping in.
- In one session the six-axis feedback dropped out while the arm returned to its working pose after a lost ball. Someone touched the arm then; the cause is not confirmed.
- J3's nominal torque demand peaked at 35.6 N·m in a 0.52 s rally. Its actual current limit and its out-of-range feedback still need checking.
- A first-frame comparison shows Scratch 120 using J4 earlier and moving J5 sideways less than before. The camera position and the way balls were started changed as well, so the gain cannot all be credited to the policy.

## DM docs

In Chinese, except the B601-DM overview:

- [B601-DM overview](b601_dm.md): what differs from the RS, MuJoCo results of the earlier policies, first real runs
- [Scratch 120](../dm_scratch120.md): real-robot results, code walkthrough, offline checks, entry points ([per-rally CSV](../dm_scratch120_results.csv))
- [Scratch 120 training](../dm_scratch_training.md): environments, Isaac Lab training, MuJoCo holdout, cross-engine check
- [DM calibration](../dm_calibration_port.md): eye-to-hand stereo extrinsics with ArUco, paddle leveling
- [MotorBridge build](../dm_motorbridge_build.md): pinned SDK, source patch, native library
- [Frozen weights](../../deploy/policies/scratch120_20261220/README.md)
- [DM v1 bouncing procedure](../b601_dm_bounce.md): the first DM route, with `bounce_dm_v1_it9995`, tested in MuJoCo only. Don't mix it with the Scratch 120 route.
