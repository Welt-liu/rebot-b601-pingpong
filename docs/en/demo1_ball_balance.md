# Demo 1: Ball balancing

**English** | [中文](../demo1_ball_balance.md)

Put the ball anywhere on the paddle and the arm tilts the paddle to roll it back to the center and hold it there. You can also drop the ball onto the paddle from 10–30 cm: the controller waits until it stops bouncing, then catches it. When the ball is taken away or falls off, the paddle goes back to level and waits for the next ball. Only the two wrist joints J4 and J6 move.

This demo uses classical control. It needs no training and no camera extrinsic calibration, so it is the easiest of the three to reproduce on the real robot. Start with this one.

![Ball balancing, real-robot data](../images/balance_real.png)

*Real-robot log: just before t = 0 the ball is put on the paddle (5–8 cm off center). After about 1.5 s it is back within ±2 cm, then it slowly settles inside 1 cm. At t ≈ 7.5 s the ball drifts out by about 3 cm again and is pulled back about 2 s later. The lower plot is the paddle tilt commanded by the controller, all within a few degrees.*

## Reproduction route

| Step | What | Needs |
|---|---|---|
| 1 | Run it in MuJoCo | An ordinary Linux PC |
| 2 | Install the robot packages, bring up CAN | USB-CAN |
| 3 | Mount the paddle, place the camera | Printed paddle, D435i |
| 4 | Run on the real robot | All of the above |

### 1. Run it in MuJoCo

Set up the environment as in [level 1 of the README](../../README.md#level-1-the-three-demos-in-mujoco), then:

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/balance_ball.py --backend mujoco --yes --episodes 3 --sim-drop-height 0.2   # drop from 20 cm
python real/balance_ball.py --backend mujoco --yes --viewer                             # open a window to watch
```

Latency, sensor noise and joint errors are on by default. Normal output is one line per episode, `ok: ... settled (<1 cm) after ... s`, and a last line like `3 episodes: 3 kept on the paddle`. If the ball falls off in any episode, don't go to the real robot yet. Look at the error first.

### 2. Install the robot packages and bring up CAN

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100    # after every boot or USB-CAN replug
python real/read_joints.py    # read-only, motors stay off: move the arm by hand, the six joint angles should follow
```

### 3. Mount the paddle and place the camera

Print and mount the paddle as in [hardware/README.md](../../hardware/README.md). The tracker in this demo looks for the white round paddle face, so don't put the black face sheet on.

There is no strict rule for the camera position. It only has to see the whole paddle face and the ball clearly at the same time, and no extrinsic calibration is needed. The reference position is about 0.8 m to the front-right of the arm, at about paddle height, see [02 Scene and cameras](02_scene_and_cameras.md).

### 4. Run on the real robot

Two terminals. Start the camera first:

```bash
# terminal A: camera (leave it running)
python tools/d435_ball_tracker.py --udp 127.0.0.1:9870
# terminal B: control
python real/balance_ball.py --backend real
```

Before each motion you type `yes` in terminal B:

1. The arm starts from the folded zero pose and moves slowly, at 0.3 rad/s, to the catch pose.
2. Keep the paddle empty for now. J4 and J6 each turn 3° and back, which measures the 2×2 map from the joints to the paddle tilt. Then the paddle is leveled using the camera IMU.
3. Put the ball anywhere on the paddle, or drop it from 10–30 cm above the paddle center. It rolls back to the center and stops there.

Press Ctrl+C at any time and the arm moves slowly back to zero, then turns the motors off.

## Processes and checks while running

There are two processes at runtime. The camera process (`d435_ball_tracker.py`) finds the paddle and the ball in every frame and sends them to the control process over UDP 9870. The control process (`balance_ball.py`) runs the filter and the PID at 50 Hz and sends the J4 and J6 targets to the motors.

The camera process can run in the background. Keep the control process in the foreground so you can Ctrl+C it at any time:

```bash
mkdir -p logs/balance
nohup python tools/d435_ball_tracker.py --udp 127.0.0.1:9870 --headless > logs/balance/tracker.log 2>&1 &
python real/balance_ball.py --backend real
pkill -f d435_ball_tracker.py      # stop the camera process when done
```

The first time, run it with the window (without `--headless`), so you can see directly whether the paddle outline and the ball are detected.

Check these on every start:

- At start-up it prints `paddle at the catch pose: tilt ... deg, normal noise ... deg`. The smaller the normal noise the better. A few degrees means the paddle is not detected reliably (not enough light, the face is not white, or the camera is too far away).
- Next it prints `tilt map d(delta)/d(q4,q6) = ...`. The tilt directions of the two joints should be roughly perpendicular. If the map does not make sense, the program reports `implausible tilt map` and stops.
- After you put the ball down, the terminal prints `ball on the paddle at (...) cm -> balancing`. If the ball is clearly on the paddle and this line never shows up, the ball is not being detected.
- Logs are in `logs/balance/`, one line every 20 ms: state, error ex / ey, velocity, tilt command.

Notes:

- The paddle tilts at most `--max-tilt` degrees from level. Only J4 and J6 move. Joint 7 (the gripper) is never touched.
- Aim drops at the paddle center. If the ball bounces off the paddle on the first impact, it can't be caught.
- With the black face sheet on, the tracker can't find the paddle, so take the sheet off. The wrist camera (`--ball-source wrist|both`, see `python real/balance_ball.py --help`) doesn't avoid this: the tilt calibration at startup still needs the D435i to find the paddle.
- The camera IMU can be off by 1–3°. The integral term lets the ball find true level by itself (up to 5° of correction). The learned correction is saved in `logs/balance/level_correction.json` and used directly on the next start.

## How it works

```mermaid
flowchart LR
  C["D435i<br/>ball + paddle face"] -->|"UDP, 90 Hz"| KF["Kalman filter<br/>(knows the commanded tilt)"]
  KF -->|"e, ė (latency compensated)"| PID["PID: desired ball acceleration"]
  PID -->|"δ = −(kp·e + kd·ė + ki·∫e) / (0.6 g)"| MAP["2×2 map<br/>tilt → (J4, J6)"]
  MAP --> SH["Smoothing: second-order follower<br/>velocity / acceleration limits"]
  SH -->|"CAN"| ARM["J4 pitch / J6 roll"]
  ARM -.->|"paddle tilt"| C
```

At small angles the ball accelerates downhill, `ë = 0.6 · g · δ`. Here e is the ball's horizontal offset from the paddle center, δ is the horizontal component of the paddle normal, and 0.6 = 1 / (1 + 2/3) is the factor for a thin-shell ball rolling without slipping. The control law is `δ = −(kp·e + kd·ė + ki·∫e) / (0.6 g)`, with kp 6 s⁻², kd 4 s⁻¹ and ki 3 s⁻³ by default. The integral only acts within 8 cm of the center and is capped, and the paddle tilts at most 8°.

The Kalman filter takes the commanded tilt as an input, so the velocity estimate is fairly clean, and it can predict away the roughly 40 ms of combined camera and actuator latency.

In the catch pose, J4 pitches the paddle about the base y axis and J6 rolls it about the x axis. The two are nearly perpendicular, so these two joints are enough. J4 turns about an axis about 0.34 m away, so tilting too fast moves the paddle center up and down and makes the ball hop. That is why the tilt command first goes through a critically damped second-order follower (0.5 rad/s velocity limit, 5 rad/s² acceleration limit).

The ball position is the intersection of the left camera ray with the paddle plane raised by one ball radius. A resting ball jitters by about 0.15 mm, much better than stereo depth (2–3 mm). No extrinsics are needed because the joint-to-tilt map is measured directly at start-up, and the ball position is also measured relative to the paddle.

When the ball is dropped from a height, the ray intersection is wrong for the frames where the ball is in the air. The program looks at the ball center height from stereo: more than 45 mm above the paddle counts as still in the air, and the paddle does not move. After the last frame with the ball in the air it waits another 0.2 s before it uses the measurements (`AIR_HEIGHT`, `AIR_HOLD` in `balance_ball.py`). In MuJoCo, drops from 10, 20 and 30 cm are all caught. From 10 cm it settles in about 0.7 s.

## Known issues

The printed paddle face has texture. A resting ball gets stuck in small pits 0.02–0.1 mm deep and needs a 2.5–6° tilt to roll out, so the ball sometimes sits 1–2 cm from the center for a few seconds (1–4 s in the plot above) until the integral term slowly pushes it back. A smooth sheet or tape on the face helps.

The vision side has a few special cases. There is no background filtering on the paddle area (otherwise a resting ball would be learned into the background). The ball's shadow joins the ball and a dark area into one blob, so the tracker checks whether the ball's edge is free. Tracking only runs in a small window, about 1.2 ms per frame. The paddle radius is the outline the camera sees (73.3 mm), so that a resting ball sits exactly 20 mm above the paddle face.
