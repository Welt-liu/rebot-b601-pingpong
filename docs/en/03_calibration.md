# 03 Camera calibration

**English** | [中文](../03_calibration.md)

The camera sees pixels; the arm needs the ball's position in its own frame. These are the things to calibrate:

| | D435i | Top camera | When to redo |
|---|---|---|---|
| Intrinsics (focal length, principal point, distortion) | not needed (factory calibrated, both color and IR) | needed (ChArUco, once) | new lens / new resolution |
| Extrinsics (camera pose in the arm base frame) | needed | needed | every time the camera moves (or use the automatic correction in section 5) |
| Paddle leveling (paddle tilt from joint zero offsets / the bases) | - | - | after a power cut, new TCP bases or a new paddle |
| Latency | hardware timestamps, printed directly | measured with drop recordings | new camera / new port |

Ball balancing (Demo 1) needs no extrinsics, see [Demo 1](demo1_ball_balance.md#how-it-works).

## 1. Top camera intrinsics (optional, one time)

```bash
python tools/make_charuco_board.py         # already generated: hardware/calibration/charuco_A4.pdf (print at 100 %, scale bar = 100 mm)
python tools/calib_top_intrinsics.py       # automatic capture: takes a shot whenever the board is still and different from the ones already taken
```

- Stick the board onto something rigid. At each position take one shot lying flat, then one or two with one side raised, tilted 20–40° (all-flat shots don't work, focal length and distance can't be separated);
- The area around the paddle (the middle of the image) matters most. It computes automatically at 30 shots, or press `c`; `--resume` continues shooting, `--from-saved` recomputes from the saved photos only;
- The result is in `logs/calib/top_intrinsics.json`. Reprojection < 0.5 px is very good, < 1 px is usable.

## 2. Extrinsics: the arm as the calibration tool

### How it works

```mermaid
flowchart LR
  A["Ball taped to the center of the paddle face"] --> B["The arm carries the paddle (kept level)<br/>through about 20–26 known positions"]
  B --> C["At each position: joint encoders → forward kinematics<br/>ball center = paddle center + (20 + 0.8) mm × normal"]
  B --> D["Each camera: find the ball center in the image (pixels)"]
  C --> E["3D point ↔ pixel pairs"]
  D --> E
  E --> F["PnP (6 DoF) → camera pose"]
  F --> G["D435i color pose × factory color → left IR extrinsics<br/>= left IR pose (used for stereo)"]
  F --> H["Checks: reprojection (px), leave-one-out (mm),<br/>locating with both cameras (mm), the IMU's up direction"]
```

- The arm is used for calibration because its forward kinematics can serve directly as ground truth, and one capture does both the calibration and the acceptance check (leave-one-out error = predicting a point with a calibration that has not seen it). No ChArUco board or ArUco markers are needed in the workspace, and the result is directly the camera's pose relative to the arm, which is what the policy needs.
- The ball is found in the color image. During calibration the ball is taped to the paddle and moves with it, so there is no empty frame to subtract, and a still orange ball is found most reliably by color. The IR camera pose is converted with the factory color → IR extrinsics (< 1 mm).
- Ball rule (`tools/color_ball.py`): at the start you click the ball once in each camera's image, and an HSV range is learned from the ball's own pixels. After that, each frame is searched for blobs in that color range, and a frame only counts if exactly one blob has a ball-like size (0.4–2.5×) and roundness (≥ 0.6). With zero or several it reports "not found" instead of guessing.
- If the paddle face has the black sheet on it (0.8 mm thick), add `--face-layer-mm 0.8`.

### Steps

Preparation: turn off the halogen lamp (it turns the color image purple) and turn on the white room light; close any program that uses can0 or the cameras; the arm is at the folded zero pose.

```bash
python real/calibrate_cams.py              # real robot
python real/calibrate_cams.py --sim        # no hardware: simulated test of the whole chain
python real/calibrate_cams.py --from-saved # recompute offline from the saved per-point photos (the arm doesn't move again)
```

1. Type `yes` and the arm moves to the initial bounce pose;
2. The window shows the D435i on the left and the top camera on the right; a green circle marks the ball it found. If both are right press Enter, otherwise click the ball in that camera's image;
3. The arm visits about 20 points on its own (face level, ±6–7 cm forward/back and left/right, −4…+8 cm in height, about 3 s per point), **keep a hand on the emergency stop**;
4. At the end it returns to the folded pose and prints the errors. The result is written to `logs/calib/cams_to_base.json`, and the photos for each point are saved in `logs/calib/extrinsic_<time>/`.

The vertical measured by the D435i accelerometer and the vertical from the calibration differ by 1.6–2.4°. More likely this IMU has a bias (a ball on a paddle face that is level by the kinematics stays still for more than ten seconds), so the true paddle tilt is measured by letting the ball roll (section 4), not with the IMU.

## 3. Record the camera position relative to the arm

```bash
python tools/cam_arm_reference.py
```

This saves the arm's outline in both camera images at the zero pose / the first calibration point (`logs/calib/cam_refs/<time>.json`), plus two check images (the magenta outline must lie on the arm in the image). If the camera gets bumped later, put it back using this as the target, without powering the arm and without relying on anything in the room.

## 4. Paddle leveling: let the ball find true level

After a power cut the zero position shifts a little, and after new TCP bases or a new paddle the face can be tilted 1–2° relative to the model and a few millimeters higher or lower. For example, after the bases were changed and the power was cut on 12-07, the face was actually 2.1° low at the front and 1.0° low on the left, about 9 mm lower than the model, and the hit point moved from 1.9 cm to 3.6 cm from the center.

The method uses the ball as a spirit level: see which way the ball rolls on the paddle, adjust until it stops rolling, and store the difference as a joint offset d on J4 / J6 (the policy sees q + d, the motors get target − d).

```bash
# terminal A (optional, also shows the ball offset)
python tools/ball_stream.py --show
# terminal B
python real/goto_pose.py --backend real --target bounce --level-check [--level-start X Y]
```

1. Click terminal B with the mouse first (the camera's image window would take the key presses);
2. Gently place the ball at the paddle center and press the key for the direction it rolls: arrow keys 1° per press (↑ rolls forward, ↓ rolls back, ← / → rolls left / right), `w s a d` 0.2° per press;
3. When the ball barely rolls once placed, press `q` to save;
4. Write the level compensation (it shows the old and new values, type `yes` to confirm, a backup is made automatically):
   ```bash
   python tools/apply_level_check.py        # → level_offset_deg in logs/bounce/camera_to_base.json
   ```

The offset is in joint space, so moving the camera doesn't affect it, and it stays valid as long as the motors are not re-zeroed. No retraining is needed: the bouncing and rally policies were trained with hidden zero offset errors.

## 5. When the camera gets bumped

### Automatic detection and correction (D435i)

`tools/ball_stream.py` runs a check at start-up and every 5 s while running (`tools/cam_motion.py`):

1. The background is cut into about 48 patches, and each patch's shift against the reference IR image saved at calibration is measured (phase correlation);
2. The depth of these patches is measured with the left and right images of the current frame, which gives pairs of current 3D points and calibration-image pixels, and PnP + RANSAC gives the camera's rotation and translation;
3. Patches that don't match because the arm is in another pose, or a hand or the ball is in them, are treated as outliers. The result is used only if ≥ 10 patches and ≥ 40 % agree; otherwise it reports "cannot confirm" and runs with the original calibration. While running, two checks (5 s apart) have to give the same new position before it updates.

What it can't fix: a camera moved too far (> 5° or > 6 cm, it will tell you to recalibrate), or a background that is largely blocked.

After automatic correction the hit point can still be off by about 2 cm (measured 12-07). To keep the hit point centered, it is better to put the camera back or recalibrate.

### Guided realignment

```bash
python tools/cam_align.py              # D435i
python tools/cam_align.py --cam top    # top camera (a single camera can only measure rotation)
```

On the live image, the cyan dashed lines are straight lines from the calibration image (table edge, wall), and the orange dashed line is where the arm should be at the zero pose. The bar below says how to move it still ("move right 20.7 mm / turn the lens right 0.85° / push forward 4.4 mm") and how many mm a ball above the paddle would be off at the current position. Under 3 mm it turns green, which means aligned. Keys: `b` overlays the target image, `e` the target edges, `q` quits.

## 6. Recovery after hardware changes

After a power cut, a bumped camera or a new paddle, no retraining is needed. Follow [Troubleshooting](troubleshooting.md) step by step.
