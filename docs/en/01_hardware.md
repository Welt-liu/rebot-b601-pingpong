# 01 Hardware and assembly

**English** | [中文](../01_hardware.md)

## 1. Arm: reBot Arm B601-RS

| Item | Value |
|---|---|
| Degrees of freedom | 6 axes + gripper (axis 7, locked once the paddle is mounted and no longer controlled) |
| Motors | J1–J3: RobStride RS-06; J4–J6: RobStride RS-00 (wrist, small motors, 14 N·m torque) |
| Communication | USB-CAN, 1 Mbps, `can0` |
| Control mode | MIT mode: each motor runs τ = kp (q_des − q) + kd (dq_des − dq) itself at a high rate |
| MIT gains (`spec.MIT_KP / MIT_KD`) | kp = [50, 150, 150, 50, 50, 50], kd = [3, 10, 10, 5, 4, 4] |
| Control rate | policy 50 Hz (20 ms); a driver thread sends targets to the motors at 200 Hz (SDK background 500 Hz) |
| Total mass (URDF) | 6.55 kg |
| SDK | [reBotArm_control_py](https://github.com/Seeed-Projects/reBotArm_control_py) (only `actuator/rebotarm.py` is loaded, Pinocchio is not needed) |

The simulation uses MIT PD too. Isaac Lab's `ImplicitActuator` computes τ = kp(q* − q) − kd·dq, and the real motors run the same equation, so from the policy's joint targets to the motor PD tracking, both sides use the same model. Pure PD has no gravity compensation, and at the initial bounce pose the paddle face sags by about 6°. The policy was trained with this sag and has learned to compensate for it, so don't add gravity feedforward on the real robot only, or the two sides will no longer match.

### CAN and the zero pose

```bash
sudo ip link set can0 down
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100
ip -details -statistics link show can0   # should show state UP, ERROR-ACTIVE, bitrate 1000000
```

- After a power cut the motors have no torque. Before powering on, move the arm back to the folded zero pose by hand (the program checks, and it won't start if the arm is not at zero). The zero offsets don't need to be recalibrated.
- Only one program can use `can0` at a time, and a camera can only be opened by one program.
- The 7 motors share a 1 Mbps bus, and sending and receiving at 500 Hz is already close to the bandwidth limit, so this repo uses 200 Hz (adjustable with `--loop-hz`) and prints the `overruns` / `bad readings` counts at the end. Measured: the 200 Hz loop has a median of 5.05 ms, 99 % < 5.5 ms.

### Safety layers (in every real-robot script)

1. Target joint angles are clipped to the joint window used in training (one window per task, much narrower than the hardware limits);
2. Command rate limit: 6 rad/s for bouncing, 5 rad/s for the rally, the same as in training;
3. The rally also has motion zone walls and a watchdog: if a joint lags its command by > 20° and is moving away from it, or lags by > 50°, for 3 steps in a row, or any joint goes faster than 6 rad/s, it does a safe stop;
4. If any joint's measured velocity is abnormal, the policy is stopped at once;
5. Shadow mode (`--mode shadow`): the policy computes and logs as usual, and the arm stays still at the initial pose;
6. Ctrl+C: back to the initial pose first, then slowly to the folded zero pose, then the motors are turned off;
7. Axis 7 (the gripper) never gets a command (`real/config/rebotarm_rs_arm_only.yaml`).

## 2. End effector: one-piece 3D-printed paddle

Files, print settings, assembly steps and mass properties are in [hardware/README.md](../../hardware/README.md). The main points:

- The paddle is one piece, mounted between the upper and lower flanges of the gripper's two TCP bases (4 × M2.5), with the same interface as the official XYZ axis tool;
- At the initial bounce pose the paddle face center is at (0.44, 0, 0.36) m in the base frame, with the normal pointing straight up;
- The print weighs 99.4 g (about 116 g with the black sheet); `tools/make_urdf.py --paddle-mass` writes it into the training URDF;
- **Once the paddle is mounted, axis 7 must not move again.**

## 3. Cameras

| Camera | Interface | Capabilities | Use |
|---|---|---|---|
| Intel RealSense D435i | USB 3 (5 Gbps) | left and right IR, global shutter, 848×480 up to 90 fps; RGB up to 60 fps; built-in IMU | main 3D sensor, IR stereo triangulation |
| Top 5MP USB camera | USB 2 | MJPG up to 2944×1656, only 30 fps at every resolution, latency about 60–70 ms | needed for calibration and for recording the ball detection parameters (looks down, measures x-y) |
| Wrist LRCP 720P | USB 2 | 1280×720, 30 fps, rolling shutter | optional, rigidly attached to the paddle, only sees where the ball is on the paddle (balancing / handoff) |

The D435i IR is the main sensor because the ball moves at 2.4–3 m/s near the paddle. At 30 fps the ball travels 8–10 cm per frame and the motion blur is bad; with a 90 fps global shutter and 1 ms exposure it travels only about 2.7 cm per frame, with about 2 mm of blur. IR frames carry a hardware timestamp of the exposure time, and the measured time from exposure until Python has the frame is only 8.3 ms.

Where to put the camera and how to set it up: [02 Scene and camera layout](02_scene_and_cameras.md).

Device numbers change after a reboot (for example `/dev/video0` is the wrist camera, `/dev/video2` the top camera, and the D435i takes video4–9), so the recording and calibration tools find cameras by name.

## 4. Ball and lighting

- Ball: ITTF 40+ 3-star match balls, orange. Don't use 3D-printed balls. A real ball is 40 mm in diameter, with a wall about 0.4 mm thick, and weighs 2.7 g. FDM can't print a shell that thin and even, so printed balls bounce poorly and each one is different. The ball's bounce is the hardest thing to match between simulation and the real robot.
- In IR the orange ball is not always brighter than the background: on a white paddle face it is darker than the face, and in front of a dark background it is brighter, so the sign of the contrast changes with the background. The fix in the end: a matte black sheet on the paddle face, lamps that light the ball, and looking for the ball only in pixels that changed compared with the frame without a ball. Details in [04 Vision](04_vision_and_ekf.md#2-why-the-ball-rule-is-so-simple).
- Lighting: the IR image needs IR light. Halogen lamps and sunlight have it, LEDs have almost none. The current setup is bright white LEDs plus one halogen lamp (or daylight), with the lamps outside the picture; the D435i IR is set to 1 ms / gain 80. The halogen lamp turns the D435i color image purple, so for the extrinsic calibration run, turn the halogen lamp off and the white room light on.

## 5. Restitution, one of the most important sim2real parameters

1. The arm holds the initial bounce pose and the ball is dropped from 30 cm above the paddle face;
2. Read the rebound height h₂ from the D435i IR at 90 fps (or 240 fps phone slow motion), e = √(h₂ / 0.30), repeat 10 times and take the mean;
3. Update the randomization range of `spec.BOUNCE*.BALL_RESTITUTION` and `BALL_DAMPING` in `tools/mujoco_bounce_scene.py` (`--drop-test` gives the mapping from damping to actual restitution), then check the actual value in Isaac Lab with `bash il.sh scripts/isaac_drop_test.py`. In Isaac Lab, setting restitution on the ball alone is not enough. The paddle material has to be set as well, and the nominal value is not the actual value.

Measured normal restitution on the black-sheet face is 0.73–0.89; the randomization range in training is 0.70–0.90.

## 6. A ping-pong ball's effective gravity is 9.59, not 9.81

Fitting drop recordings gives a falling acceleration of 9.42–9.56 m/s². The ball weighs only 2.7 g, so buoyancy (it displaces 0.040 g of air, 1.5 %) and added mass (it drags the surrounding air along when it accelerates, 0.7 %) can't be ignored:

```
g_eff = 9.81 × (2.7 − 0.040) / (2.7 + 0.020) ≈ 9.59 m/s²
```

PhysX has no air. Rally training uses an action term (`BallAeroAction`) that applies effective gravity (randomized 9.50–9.70), air drag k|v|v and the Magnus force to the ball at every physics step. In bouncing the ball doesn't fly high, so training only approximates air drag with rigid-body linear damping. The EKF on the deployment side uses 9.59 for gravity everywhere.
