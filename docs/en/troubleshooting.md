# Troubleshooting: after hardware changes

**English** | [中文](../troubleshooting.md)

After a power cut, a bumped or moved camera, or new TCP bases / a new paddle, follow these steps to recover. None of these need retraining: the policy uses the ball position in the robot base frame and the joint angles, so all it needs is a camera calibration and joint leveling that match (training already added calibration errors and hidden zero offset errors).

Run all commands from the repo root. Only one arm program can use `can0` at a time, and a camera can only be opened by one program at a time.

| What happened | Steps |
|---|---|
| Power cut / USB-CAN replugged | A |
| D435i bumped (still roughly in place) | B |
| Camera moved to a new position | C |
| New TCP bases / paddle, or the bounce hit point always drifts to one side | D |

The camera is placed relative to the arm and the table, not relative to things in the room; no ArUco markers in the workspace (a bumped marker brings in error); the exact position always comes from the arm calibration (C, step 2).

## A. Power cut / USB-CAN replugged

```bash
ip link show can0                        # continue only if can0 exists; if not, ip link | grep can to see whether it became can1
sudo ip link set can0 down
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100
ip -details -statistics link show can0   # should show state UP, ERROR-ACTIVE, bitrate 1000000
```

After a power cut the motors have no torque. Before powering on, move the arm back to the zero pose by hand (the program checks, and it won't start if the arm is not at zero). The zero offsets don't need to be recalibrated. If the bounce hit point has shifted after a power cut, do D.

Motors not answering or the bus stuck (`No buffer space`): check the motor power, the emergency stop and the CAN cable, then `down` and `up` again.

## B. D435i bumped: put it back where it was calibrated

1. Stop `tools/ball_stream.py` (only one program can use the camera).
2. Run `python tools/cam_align.py` and adjust slowly as it tells you ("move left x mm", "turn up x°"). When the "ball position error" at the bottom is < 3 mm it is aligned; press `q` to quit. In the image, the cyan dashed lines are straight lines from the calibration image (table edge, wall), and the orange dashed line is where the arm should be at the zero pose (the arm doesn't need to be on). Press `b` to overlay the calibration image.
3. Start `python tools/ball_stream.py --show` again. At start-up it should print that the D435i matches the calibration (rotated 0.x°, moved x mm).

It also runs without putting the camera back: `ball_stream.py` corrects for D435i movement at start-up and every 5 s, but measured after automatic correction the hit point is still off by about 2 cm. To keep the hit point centered, put the camera back or recalibrate.

For the top camera use `python tools/cam_align.py --cam top`. It can only measure rotation (one camera can't measure translation); for translation, go by the arm's orange dashed line and the cyan dashed line of the table edge.

## C. Camera moved to a new position

1. Fix the camera in its new position (tips in [02 Camera layout](02_scene_and_cameras.md#6-placement-steps-and-tips), guide tool `tools/cam_place_guide.py`). No bright lamps in the picture.
2. Calibrate the extrinsics with the arm (a few minutes, automatic): turn off the halogen lamp and turn on the white room light; tape an orange ball to the exact center of the paddle; the arm is at the zero pose;
   `python real/calibrate_cams.py` (add `--face-layer-mm 0.8` if the face has the black sheet), type `yes` when asked, and the arm carries the ball through about 20 points. Look at the errors at the end: the leave-one-out median must be < 5 mm. The result is written to `logs/calib/cams_to_base.json`, and the reference images for the new position are saved too.
3. Record the position relative to the arm: `python tools/cam_arm_reference.py` writes `logs/calib/cam_refs/<time>.json` and two check images (the magenta outline must lie on the arm in the image). From then on, B uses this position as its target.
4. Take the ball off. At start-up `python tools/ball_stream.py --show` should report that the camera matches.
5. Rally training simulates what the camera can and can't see from its view frustum, so after moving the camera, continue training from the current model for a while (not from scratch).

## D. Paddle face tilted / height changed (after new TCP bases, a new paddle or a power cut)

Symptom: bouncing still works, but the hit point always drifts to the same side. For example, after new bases + a power cut, the face was actually 2.1° low at the front and 1.0° low on the left, and about 9 mm lower than the model. The hit point moved from 1.9 cm to 3.6 cm from the center, all toward the front left.

1. Terminal A (optional, also shows the ball offset): `python tools/ball_stream.py --show`
2. Terminal B: `python real/goto_pose.py --backend real --target bounce --level-check`
   (If you already know roughly how much it is tilted, add `--level-start X Y`: +X = front lower, +Y = left lower.)
3. Click terminal B with the mouse first (the camera's image window would take the key presses). Gently place the ball at the paddle center and press the key for the direction it rolls: arrow keys 1° per press (↑ rolls forward, ↓ rolls back, ← / → rolls left / right), `w s a d` 0.2° per press. Each press prints a "key received" line (1° is only 1.3 mm at the paddle rim, so you can't see the arm move). When the ball barely rolls once placed, press `q` to save.
4. Write the level compensation: `python tools/apply_level_check.py` (it shows the old and new compensation and how far the model paddle center moves; type `yes` to write `logs/bounce/camera_to_base.json`, the old file is backed up automatically).

## Other common problems

| Symptom | Cause / fix |
|---|---|
| `ball_stream` finds no ball at all | IR too dark: turn on the halogen lamp (lamp outside the picture) or adjust `--exposure` (µs) / `--gain`. Measured: it fails at a mean brightness of 19 and works at 36 and above |
| Many frames with "several candidates" | the empty-scene image is out of date (camera bumped, things on the table changed): restart `ball_stream`; a very bright lamp in the picture |
| Extrinsic calibration can't find the ball / the circle sits on the shadow | halogen lamp still on (color image turns purple); warm, dim light; paddle face not covered black (the ball's shadow is tinted orange) |
| The Isaac window looks frozen the first time it opens | it is compiling RTX shaders. Wait a few minutes, and when the system says "not responding", click "Wait" |
| Isaac Lab 2.3 / Isaac Sim 5.1 crashes in `librtx.scenedb` while rendering | the 595 driver series is not compatible with Isaac Sim 5.1's RTX. Upgrade to Isaac Lab 3.0 / Isaac Sim 6.2 (the code still works with 2.3: `source/rebot_lab/compat.py`) |
