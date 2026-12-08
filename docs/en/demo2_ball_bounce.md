# Demo 2: Bouncing

**English** | [中文](../demo2_ball_bounce.md)

The arm keeps bouncing the ball to about 20 cm above the paddle. The ball can be dropped from your hand (10–45 cm) or placed at rest on the paddle, and the policy bounces it up by itself. It uses a PPO policy trained in Isaac Lab. The policy ships with the repo, so you can run it on the real robot without training.

<table>
<tr>
<td align="center"><img src="../images/demo_bounce_isaac.gif" width="380"/><br/>Isaac Lab 3.0 (training environment)</td>
<td align="center"><img src="../images/demo_bounce_mujoco.gif" width="380"/><br/>MuJoCo (same deployment code as the real robot)</td>
</tr>
</table>

![Bouncing on the real robot](../images/bounce_real.png)

*Real-robot log: the orange dots are the height of the ball's bottom measured by the D435i, and the black line is the paddle center height computed from the joint encoders. The apexes are 10–20 cm above the paddle.*

## Reproduction route

> **You can run the files in the repo as they are.** `deploy/policies/bounce_v10_it7996.npz` is the final policy I use on the real robot, and the deploy scripts need no changes. If your arm is a B601-RS, the paddle is printed from the repo files, the camera meets the view requirements in step 4 and the calibration passes, you can skip training (step 2) and go straight to the real robot. The camera position is only a recommendation and doesn't have to match mine exactly, but do the checks in every step.

| Step | What | Needs |
|---|---|---|
| 1 | Run it in MuJoCo | An ordinary Linux PC |
| 2 | Train your own policy (optional) | NVIDIA GPU + Isaac Lab |
| 3 | Install the robot packages, bring up CAN | USB-CAN |
| 4 | Mount the paddle, place the camera, check the view | Printed paddle, D435i |
| 5 | Calibrate the camera with the arm | A ping-pong ball, tape, top USB camera |
| 6 | Record the ball once (for the detector) | |
| 7 | Level the paddle | |
| 8 | Shadow mode | |
| 9 | Bouncing on the real robot | |

### 1. Run it in MuJoCo

Set up the environment as in [level 1 of the README](../../README.md#level-1-the-three-demos-in-mujoco), then:

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes --viewer   # open a window to watch
```

It drops 5 balls from 15–40 cm and bounces each for up to 30 s. Normally each ball prints a line like `30.0 s, 90 hits, apex 19.7 +- 0.6 cm -> time`: it lasts the full time and the apex is around 20 cm.

### 2. Train your own policy (optional)

`deploy/policies/bounce_v10_it7996.npz` in the repo is the final policy used on the real robot, so you can skip this step. You only need to retrain if you want a different bounce height or incoming ball speed, or if you changed the arm or paddle parameters. See [Changing the bounce height and ball speed](#changing-the-bounce-height-and-ball-speed) below and [05 Training](05_training.md).

### 3. Install the robot packages and bring up CAN

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100    # after every boot or USB-CAN replug
python real/read_joints.py    # read-only, motors stay off: move the arm by hand, the six joint angles should follow
python real/goto_pose.py --backend real                             # first motion: slowly to the bounce pose, back after Enter
```

### 4. Mount the paddle, place the camera, check the view

Print and mount the paddle as in [hardware/README.md](../../hardware/README.md), and put the matte black face sheet on (it makes the ball easier to detect).

The camera placement is a recommendation, not a hard requirement. The policy never sees the camera. It gets the ball position and velocity in the base frame, and as long as that estimate is accurate enough, the camera can be anywhere. It has to meet these points:

- The ball stays in the picture from 5 cm below to 50 cm above the paddle (the range `view_check.py` checks), and it is not hidden by the paddle or the arm when it hits the paddle.
- Height must not be measured by depth. Stereo error is largest along the line of sight (about 1–2 cm at 0.8 m), and height is what bouncing needs most, so the camera should be at about paddle height and look across level, not down from above.
- Distance 0.6–1.0 m, IR at 90 fps, exposure around 1 ms, and the ball brighter than the background in the image.

The reference position is front-right of the arm, about 0.8 m from the paddle, landscape, nearly level, looking along the robot's +y. Details are in [02 Scene and cameras](02_scene_and_cameras.md).

Once it is placed, check the view first. No calibration is needed for this. Hold the arm at the bounce pose (run `python real/goto_pose.py --backend real` in another terminal and don't press Enter once it gets there), then:

```bash
python tools/view_check.py
```

It projects the column from 0 to 50 cm above the paddle into the IR image and marks where each height is in the picture, the ball's radius in pixels and the brightness behind it. The whole column has to be in the picture, and the background must not be too bright.

### 5. Calibrate the camera with the arm

Tape an orange ping-pong ball to the paddle center, turn off the halogen lamp and turn on the white room light:

```bash
python real/calibrate_cams.py                      # add --face-layer-mm 0.8 if the black face sheet is on
```

The arm carries the ball through about 20 points (about 1 minute) and writes the result to `logs/calib/cams_to_base.json`. The last part prints the error of locating the ball with both cameras together. It has to be under 5 mm median and under 10 mm max, and then it shows `通过` (pass). If it fails, check which camera has the larger leave-one-out error, and move or recalibrate it.

For now the calibration script also needs a top USB camera (any model, looking down at the paddle). The program finds it by the name `5MP USB Camera`. For another model, give `/dev/videoN` with `--top-device N` or the environment variable `REBOT_TOP_CAMERA=N` (`ls /sys/class/video4linux/*/name` shows the name of each device).

### 6. Record the ball once (for the detector)

The brightness range and ball pixel size that `ball_stream.py` uses to find the ball come from one IR recording. Record it the first time, and again after changing the light or moving the camera:

```bash
python real/goto_pose.py --backend real --record 25
```

Once the arm is at the bounce pose and leveled, follow the prompts in the terminal: empty paddle, hands out of view, Enter; ball resting on the paddle center, Enter; Enter again and drop the ball a few times from about 30 cm. The recording is saved in `logs/camera/two_cam/<time>/`, and `ball_stream.py` uses the newest one automatically. The recording also needs the top camera.

### 7. Level the paddle

Redo this after a power cut, a new paddle or new TCP bases. The ball is used as a spirit level:

```bash
python real/goto_pose.py --backend real --target bounce --level-check
python tools/apply_level_check.py        # writes to logs/bounce/camera_to_base.json
```

Click the terminal first so it gets the keyboard. Put the ball gently on the paddle center. Whichever way it rolls, press the arrow key for that direction (1°) or `w s a d` (0.2°). When it hardly rolls any more, press `q`. Details are in [03 Calibration §4](03_calibration.md#4-paddle-leveling-let-the-ball-find-true-level).

### 8. Shadow mode

```bash
# terminal A: camera. For the first 3 s after start, keep the paddle empty and hands out of view (it is recording the empty scene)
python tools/ball_stream.py --show
# terminal B: the arm holds the initial pose, the policy runs as usual but nothing is sent to the motors
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --mode shadow --no-wrist
```

Type `yes` at the prompt to move to the initial pose, keep the paddle empty for 3 s, type `yes` again, then drop the ball from 15–30 cm above the paddle center. The ball bounces a few times on the still paddle, and the hit count and apex printed in the terminal should match what you see.

### 9. Bouncing on the real robot

Only do a real run once shadow mode looks right. Start by dropping the ball from 15 cm, with a hand next to the emergency stop:

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --max-s 60 --episodes 3
```

## Processes and checks while running

There are two processes at runtime. The camera process `ball_stream.py` turns each IR frame into one ball center position in the base frame (with the exposure time) and sends it over UDP 9870. The control process `deploy_bounce.py` loops at 50 Hz: update BallEKF, predict the ball to the current time, build the observation, run the policy, rate-limit and send to the motors.

The camera process can run in the background. Keep the control process in the foreground so you can Ctrl+C it at any time:

```bash
mkdir -p logs/bounce
nohup python tools/ball_stream.py > logs/bounce/ball_stream.log 2>&1 &
tail -f logs/bounce/ball_stream.log        # watch the status in another terminal
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow
pkill -f ball_stream.py                    # stop the camera process when done
```

`ball_stream.py` prints a status line every 2 s. With a ball in view it should look like this:

- `恰好一个球` (exactly one ball) close to 100 %, `几个候选` (several candidates) close to 0. Many candidates means there are ball-like bright spots in the background. Move or cover them.
- Processing time < 11 ms per frame (the budget at 90 fps), and `曝光→发出` (exposure to send) around 10–20 ms.
- The `相机丢帧` (dropped camera frames) count stops growing. With a bad USB cable or port it keeps going up.
- At start-up it checks whether the camera has moved since calibration. A small move is corrected automatically. A large one makes it tell you to recalibrate.

`deploy_bounce.py` prints one line at the end of each ball: duration, number of hits, apex mean and standard deviation, and the end reason. There are four end reasons: `time` (it lasted until `--max-s`), `ball lost (camera)` (no measurement for 0.3 s), `ball below the paddle` (missed), `ball out of reach` (the ball moved 25 cm off horizontally). If it is often `ball lost (camera)`, check the camera first. If the apex is clearly off from 20 cm, check the calibration and the leveling first.

Logs are in `logs/bounce/`: `*.csv` has joints, targets, ball and raw actions at 50 Hz, and `*_meas.csv` has every camera measurement.

Notes:

- Every new policy runs in shadow mode first. Keep a hand next to the emergency stop, and keep people and things out of the arm's reach.
- Joint targets are rate-limited to 6 rad/s, the same as in training. Don't raise it.
- Don't bounce for long stretches without a break, J3 gets hot.
- If the paddle is tilted or the camera got bumped, follow [troubleshooting](troubleshooting.md).

## Deployment pipeline

The entry point is `real/deploy_bounce.py`. MuJoCo and the real robot run the same code.

1. Ball: `ball_stream.py` sends 3D points in the base frame stamped with the exposure time, and they go into BallEKF. The EKF handles flight and paddle impacts, takes the paddle pose from the history of encoder forward kinematics, and outputs the ball state "now", after latency compensation. The measurement covariance is 4 mm across and 20 mm along the line of sight (the direction comes from the calibration), and gravity is set to 9.59.
2. Leveling: the joint offset d is stored in `level_offset_deg` in `logs/bounce/camera_to_base.json`. The policy sees q + d and the motors get target − d. Gravity sag is not compensated, because the policy learned with the sag in training.
3. Servo: the default is `--servo train`, the same as in Isaac Lab: a step target every 20 ms, a 6 rad/s rate limit and a velocity target of 0 (kd acts as a brake). Don't switch to "spline + velocity feedforward". Once the dynamics change, the policy no longer recognizes them.
4. Start: the paddle stays empty for 3 s first (which also lets `ball_stream` record the empty scene again). After 4 detections of the ball in a row, the policy takes over. If the ball is lost or falls below the paddle, the arm goes back to the initial pose and waits for the next ball.

## Changing the bounce height and ball speed

How high it bounces and how fast the incoming balls are both get fixed in training. The policy's observation has no "target height" term, so a different height needs a new policy. The deploy script stays the same, you only swap the `.npz`.

The related parameters are all in `source/rebot_lab/spec.py`:

| Parameter | Class | Default | What it controls |
|---|---|---|---|
| `TARGET_APEX` | `BOUNCE` | 0.20 m | Target apex (above the paddle face). The reward term `apex_event` scores each bounce at its apex by how far it is from this value |
| `TARGET_APEX_STD` | `BOUNCE` | 0.05 m | Width of the score. 5 cm off still gives 0.37 |
| `HIT_MIN_UP_SPEED` | `BOUNCE` | 1.4 m/s | A hit only counts if the upward speed after it is above this, so the policy can't do fast little bounces right on the paddle. √(g·TARGET_APEX) is a good value |
| `SPAWN_HIGH_RANGE` | `BOUNCE_V5` | (0.10, 0.45) m | Height range of the hand-dropped ball at the start |
| `SPAWN_VEL_Z` | `BOUNCE_V5` | (−0.5, 0.1) m/s | Vertical speed of the ball at the start. To train catching fast balls "thrown down", make the lower bound more negative |
| `SPAWN_VEL_XY` | `BOUNCE_V5` | ±0.15 m/s | Horizontal speed of the ball at the start |
| `SPAWN_REST_PROB`, `SPAWN_LOW_PROB` | `BOUNCE_V7` | 0.30, 0.15 | Share of two kinds of start: ball resting on the paddle, and ball falling onto the paddle from 3–6 cm |
| `MAX_TARGET_RATE` | `BOUNCE_V5` | 6 rad/s | Joint target rate limit, shared by training and deployment |

Some reference values (`HIT_MIN_UP_SPEED` from √(g·h)):

| Target height | `TARGET_APEX` | `HIT_MIN_UP_SPEED` | Suggested `SPAWN_HIGH_RANGE` |
|---|---|---|---|
| 15 cm | 0.15 | 1.21 | (0.10, 0.35) |
| 20 cm (default) | 0.20 | 1.40 | (0.10, 0.45) |
| 30 cm | 0.30 | 1.72 | (0.20, 0.55) |
| 40 cm | 0.40 | 1.98 | (0.25, 0.55) |

### Training

To try it first without changing code, override config fields at the end of the train command:

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 3000 --run_name apex30 \
    env.rewards.apex_event.params.target=0.30 \
    env.rewards.hit.params.min_up_speed=1.72 \
    'env.events.reset_ball.params.high_range=[0.20,0.55]' \
    'env.events.reset_ball.params.vel_z=[-1.0,0.1]'
```

The values actually used are recorded in `logs/rsl_rl/rebot_b601_bounce/<run>/params/env.yaml`. Open it to check.

Continuing from the trained 20 cm policy in the repo is much faster than training from scratch. Point `--checkpoint` at it:

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 1500 --run_name apex30 \
    --checkpoint deploy/policies/bounce_v10_it7996.pt \
    env.rewards.apex_event.params.target=0.30 env.rewards.hit.params.min_up_speed=1.72
```

To keep a height for good, change the matching values in `spec.py` directly, or add a subclass at the end of `source/rebot_lab/tasks/bounce/bounce_v5_env_cfg.py` and register a new task name in `__init__.py` in the same folder:

```python
# bounce_v5_env_cfg.py
@configclass
class BounceApex30EnvCfg(BounceV10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.apex_event.params["target"] = 0.30
        self.rewards.hit.params["min_up_speed"] = 1.72
        self.events.reset_ball.params["high_range"] = (0.20, 0.55)

# __init__.py
gym.register(
    id="Rebot-B601-Bounce-Apex30",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceApex30EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)
```

In TensorBoard, watch `Episode_Reward/apex_event` and `Episode_Reward/hit`. Once the first one has gone up and the episode length is close to 12 s, it has basically learned the task.

### Export and deploy

```bash
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_<iter>.pt deploy/policies/bounce_apex30
# check in MuJoCo first: drop heights as in training, the printed apex should be near the target
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_apex30.npz --yes --drop-height 0.20 0.55
```

In MuJoCo each ball ends with a line `apex <mean> +- <std> cm`. Use it to check that the bounce height is right. If it looks fine, go to the real robot with the same commands as above and the new `.npz`, again in shadow mode first.

A few points:

- If you changed `MAX_TARGET_RATE`, pass the same value with `--max-joint-speed` when deploying.
- The camera view has an upper limit. `ball_stream.py` only looks for the ball from −5 to 70 cm above the paddle (`COLUMN_Z` in `tools/drop_analysis.py`), and with the default placement the D435i sees up to about 55 cm above the paddle. For target heights above about 40 cm, first make sure the apex is still in the picture. If needed, move the camera farther away or higher, then recalibrate.
- The higher the bounce, the more spread out the landing points. Both training and deployment count the ball as lost when it is 25 cm horizontally from the initial paddle center.

## Restitution

See [01 Hardware §5](01_hardware.md#5-restitution-one-of-the-most-important-sim2real-parameters). Training uses a wide range of 0.70–0.90, so a different face material usually doesn't need retraining, but measure it again to make sure it is still inside this range.
