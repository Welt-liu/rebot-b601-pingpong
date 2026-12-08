# Demo 3: Rally (returning lobs), work in progress

**English** | [中文](../demo3_table_tennis.md)

> **The rally is still in development. I suggest training and deploying it locally yourself, and waiting for later versions.** The arm side (safety zones, watchdog, swing) already works on the real robot. Stereo pairing near the hit and the distribution of incoming balls are still being changed. `return_lob_v4_explore_it4500` in the repo was trained with my camera position, so it may not work directly if your camera is set up differently (the reason is in [How much the camera matters for this policy](#how-much-the-camera-matters-for-this-policy)). It is best to finish the real-robot calibration first, retrain locally with your own calibration (step 2), and then check step by step along the route below. The first time on the real robot, use only very gentle lobs.

A person stands 1.0–1.4 m straight in front of the arm and hits or throws the ball over at an angle (a lob). The paddle face is tilted back about 30° toward the person. The arm first draws the paddle back, then lifts from below and sends the ball back to the person's hand, also as a lob. There is no table, and the ball does not touch the ground.

![Returning a lob in MuJoCo](../images/demo_return_mujoco.gif)

*MuJoCo (real-robot deployment code, 2× slow motion).*

## Reproduction route

| Step | What | Needs |
|---|---|---|
| 1 | Run it in MuJoCo | An ordinary Linux PC |
| 2 | Train a policy with your own calibration (recommended) | NVIDIA GPU + Isaac Lab |
| 3 | Real-robot setup: packages, CAN, paddle, camera, calibration, ball detection parameters, leveling | Same as bouncing |
| 4 | Run MuJoCo again with your own calibration | |
| 5 | Virtual ball (phantom): the real arm swings, no camera | |
| 6 | Shadow mode: real ball, the arm stays still | |
| 7 | Rally on the real robot | |

After every run in steps 5, 6 and 7, check the log with `tools/check_return_log.py`, see [Several joints at their limits](#several-joints-at-their-limits) below.

### 1. Run it in MuJoCo

The rally simulation needs to know which part of the flight the D435i can see, so copy the example camera pose first:

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --balls 20
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --video logs/return.mp4   # --video needs pip install imageio imageio-ffmpeg
```

Each ball prints one result line, with a summary at the end. `skipped (path outside the hit zone)` is normal: only balls whose predicted path crosses the hit zone are played. The summary should say `safety stops: 0`.

### 2. Train a policy with your own calibration (recommended)

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Return-v4 --max_iterations 3000
python tools/export_actor.py logs/rsl_rl/rebot_b601_return/<run>/model_<iter>.pt deploy/policies/my_return_lob_v4
```

Training reads the camera pose in `logs/calib/cams_to_base.json` to decide which part of the flight can be seen, so do the camera calibration in step 3 first, then come back and train with your own camera pose. If you only want to see how it does first, you can also take the policy in the repo straight through the checks in steps 4–6. The exported file name has to contain `v4`, because `deploy_return.py` picks the safety-zone settings by name. Training details are in [05 Training](05_training.md).

### 3. Real-robot setup

Exactly the same as for bouncing. Follow [steps 3–7 of Demo 2](demo2_ball_bounce.md#reproduction-route): packages and CAN, mount the paddle, place the camera and check the view, calibrate with the arm, record the ball once for the detector, level the paddle.

The rally asks a bit more of the camera than bouncing, see [How much the camera matters for this policy](#how-much-the-camera-matters-for-this-policy) below.

### 4. Run MuJoCo again with your own calibration

After calibration, `logs/calib/cams_to_base.json` is your own camera. The MuJoCo simulation uses this pose to simulate the D435i's view, the noise along the line of sight and the latency, so running it again shows in advance how the released policy does with your camera setup:

```bash
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --balls 40
python tools/check_return_log.py
```

If the hit rate is about the same as with the example camera and the check says OK, go on. If it is much worse, adjust the camera first, or retrain with your own calibration.

### 5. Virtual ball (phantom): the real arm swings

No camera and no real ball needed. The software generates lobs from the training distribution of incoming balls and feeds them to the filter with the D435i's view, 90 fps, latency and noise along the line of sight. The ball bounces off the real paddle (forward kinematics of the measured joint angles) and is scored, and the arm really swings:

```bash
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --phantom --balls 3
python tools/check_return_log.py
```

### 6. Shadow mode: real ball, the arm stays still

```bash
# terminal A: camera, the workspace is the whole corridor from the person to the paddle
python tools/ball_stream.py --show --volume return
# terminal B: the policy runs as usual, the arm holds the ready pose
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow
```

Stand 1.0–1.4 m straight in front and throw gentle lobs. In shadow mode the arm doesn't move, but the joint targets the policy computes are still written to the log. So checking with `python tools/check_return_log.py` afterwards shows, before the arm really moves, whether the policy would push joints to their limits.

### 7. Rally on the real robot

Only remove `--mode shadow` once the log check from shadow mode says OK. The first time, throw only very gentle lobs straight at the paddle, and stand next to the emergency stop. After every session, run `python tools/check_return_log.py` again.

## Several joints at their limits

This happened on the real robot: after a miss, J2, J3, J4 and J6 all rushed to the limits of their windows at the same time, the arm twisted into an awkward corner pose, and the policy's raw action reached 12 (in training 95 % of actions are within 2.4).

The cause is that the policy ended up in states it never saw in training, where its output is basically random. Things that can lead it there:

- After a miss, or when it keeps running after the ball has already passed the paddle. Early training ended the episode on a miss, so the policy never learned what to do after one.
- Starting the swing when the ball is already very close.
- A wrong ball estimate: stereo mispairing near the hit, calibration error, a bumped camera. The policy is chasing a ball that doesn't exist.
- The ball is not in the hit zone and the policy reaches for it anyway.
- The zero offsets changed after a power cut and the paddle was not leveled again, so the joint angles the policy believes in differ from the real ones.

Training and deployment now handle this as follows:

- In training, the episode goes on for 0.3 s after a miss or a return, so the policy learns to pull back smoothly. Joints in the outer 10 % of their window are penalized (`POST_EVENT_S`, `WINDOW_MARGIN` in `spec.RETURN`).
- In deployment, whether to play a ball is decided once, when it is first tracked, and never changed afterwards, so the swing never starts very late.
- Once the ball is behind or below the paddle face, the stroke ends right away and the arm moves smoothly back to the ready pose.
- The motion zone is a wall for commands: a joint target that would take the paddle center out of the motion zone is not executed. If the paddle actually leaves the motion zone by 5 cm, the stroke is aborted.
- Watchdog: any joint more than 20° behind its command and moving the other way, or more than 50° behind, for 3 steps in a row; or any joint faster than 6 rad/s; or a raw action above 5. Any one of these triggers a safety stop: the arm moves slowly back to the ready pose and the run ends.

The check is `tools/check_return_log.py`. It reads the newest `logs/return/*.csv` (or a file you name) and lists, for each joint, the target and measured range, the share of time at the window edge, and the largest raw action. In a normal swing at most one joint touches its window edge briefly (J5 sits on the edge for about 0.2 s during a swing), and raw actions stay within 3. It prints a WARNING if any of these happens:

- two or more joints at their window edge at the same time;
- a joint stays at its window edge for more than 0.4 s;
- a raw action above 3.

If there is a WARNING, don't let the arm really move yet. Check in this order: whether the `ball_stream.py` status line looks normal, whether the camera was bumped (it checks this at start-up), whether the calibration error passed, whether the paddle was leveled again after a power cut, and whether the thrown balls are in the hit zone. The watchdog is on by default. Don't turn it off.

## How much the camera matters for this policy

The policy's inputs are the ball position and velocity from the filter, whether the ball is seen, and the joint states. The camera does not go into the policy directly. But rally training does use the camera:

- Training uses the camera pose in `logs/calib/cams_to_base.json` to decide on which part of the flight both IR cameras see the ball. Frames where it is not seen have no measurement. For the released policy, half of the episodes used the author's camera view and the other half a wider generic view (which sees the ball earlier).
- The measurement noise is set for depth along the robot's y axis (y 12 mm, x and z 2 mm), which matches a camera at the side of the arm looking along +y.

So if your camera is also at the side of the arm, looking across level, and sees the last part of the ball's fall toward the paddle (the earlier it sees the ball the better), the released policy can be used directly. If the camera is straight in front of or behind the arm (depth along the incoming ball direction), or sees less of the flight than the example, the policy is outside what it saw in training, and it is better to retrain with your own calibration. Whatever the placement, do step 4 first and run it in MuJoCo with your own calibration to see the result.

## Processes and checks while running

There are two processes at runtime. The camera process `ball_stream.py --volume return` looks for the ball in the whole corridor from the person to the paddle and sends it over UDP 9870. The control process `deploy_return.py` loops at 50 Hz. For each ball: wait in the ready pose → the filter has seen 2 frames, the ball is coming toward the arm and its predicted path crosses the hit zone → the policy takes over → 0.1 s after the ball touches the paddle, once the ball has passed the paddle, or after 0.3 s without a measurement → move smoothly back to the ready pose.

The camera process can run in the background. Keep the control process in the foreground so you can Ctrl+C it at any time:

```bash
mkdir -p logs/return
nohup python tools/ball_stream.py --volume return > logs/return/ball_stream.log 2>&1 &
tail -f logs/return/ball_stream.log        # watch the status in another terminal
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow
pkill -f ball_stream.py                    # stop the camera process when done
```

For how to read the `ball_stream.py` status line, see [the runtime checks in Demo 2](demo2_ball_bounce.md#processes-and-checks-while-running).

`deploy_return.py` prints one line per ball: the result (`touched`, `passed`, `lost (camera)`, `skipped`, or `ABORT`, `SAFETY STOP`), whether it was played, whether it was hit, and the return score. At the end it prints a summary. Look mainly at:

- `safety stops` should be 0. On a safety stop the program stops. Find the cause before going on.
- `targets stopped by the wall`: a few steps now and then is normal. Many means the policy keeps trying to go out of the motion zone.
- `tracking lag (deg)`: how far the joints lag behind their commands. In a normal swing J4 lags by up to about 30°, the other joints less.
- `max joint speed`: in MuJoCo the fastest joint is around 3.4 rad/s. Be careful if it is clearly faster (the watchdog stops the arm at 6 rad/s).

Logs are in `logs/return/`: `*.csv` has joints, targets, ball and raw actions at 50 Hz, `*_meas.csv` has the camera measurements, and on the real robot there are also the 200 Hz motor records `*_servo.npz` and the per-ball results `*_balls.jsonl`.

Notes:

- Every new policy runs with the virtual ball and in shadow mode first. Only move for real once the log check says OK.
- Stand next to the emergency stop and keep things out of the arm's reach.
- Throw only gentle lobs. The arm will not play balls outside the hit zone, so there is no need to chase them.
- Level the paddle again after a power cut or a new paddle. If the camera got bumped, follow what `ball_stream.py` tells you.

## Why lobs, and why this paddle

- The current paddle is mounted perpendicular to the forearm. To make the face point forward, the wrist would have to bend into an awkward pose close to its joint limits, so the arm does not play flat drives. An alternative paddle with the face turned 90° is in `hardware/out/paddle_fwd.*`, not used for now.
- Lobs are simpler. The ball comes down at an angle (about 50–60° downward), and with the face tilted back about 33° toward the person, a plain reflection off the still paddle sends the ball back on an arc of about 55°. What is lost to the restitution of 0.8 is made up by a push of about 0.4 m/s along the normal.
- Ready pose: paddle center (0.45, 0.10, 0.35) m, normal (0.5, 0, 0.866), 48° from the joint limits (`spec.RETURN.DEFAULT_JOINT_POS`). It is 10 cm left of the center line, a bit farther from the D435i on the right, so the camera sees a longer stretch of the incoming ball.

## Safety zones

The largest range of motion around the ready-to-hit pose is computed first from the arm's own poses and joint limits, and then safety thresholds are applied. Every motion stays inside the thresholds, and anything beyond them is not executed. Only balls that cross the safety zone are played.

![Workspace](../images/fig_return_workspace.png)

`tools/return_workspace.py` solves the inverse kinematics for the paddle center on a 2.5 cm grid (starting from the ready pose, staying on the same branch, with the paddle normal the same as in the ready pose), and computes collision clearances (the script needs scipy) with MuJoCo convex hulls. The safety thresholds: every joint ≥ 20° from its hardware limit; far enough from singular configurations (smallest singular value of the 6×6 Jacobian ≥ 0.35 times that of the ready pose); ≥ 3 cm from the table and from the arm's own parts, with the paddle rim ≥ 6 cm from the table; no collision along a straight-line interpolation from the ready pose; and the face can still turn 15° left / right / down to aim the return.

The result is a sector of a ring around the base, only about 15 cm tall (lower down J3 runs out of margin, higher up J4 gets close to −90°, which is also near a singular configuration):

| Zone | Range (r = distance from the base's vertical axis, φ = azimuth from +x, z = paddle center height) |
|---|---|
| Hit zone | r 0.40–0.56 m, φ ±45°, z 0.30–0.35 m |
| Motion zone (with margin for the backswing / follow-through) | r 0.32–0.64 m, φ ±55°, z 0.20–0.45 m |
| Joint window (policy action range) | J1 −58~73°, J2 24~113°, J3 20~127°, J4 −67~35°, J5 −18~53°, J6 −40~46° |

Training and deployment use the same rules. The motion zone is a wall for commands, and pushing against the wall is penalized. If the paddle actually leaves the motion zone by 5 cm, training ends the episode with a penalty and deployment aborts the stroke. Only balls that cross the hit zone are played. Hitting a ball outside it earns no reward; instead the reward is for keeping the joints at the ready pose. The return target is where the person is (x, y of the release point, at a height of 0.55 m).

## Training notes

The MDP is in section 6 of [05 Training](05_training.md). Main settings:

- Incoming balls (`spec.RETURN_V4`): the person stands at x 1.0–1.4, y −0.30…0.40 m, release height 0.20–0.75 m; flight time 0.35–1.0 s (from flat pushes to high lobs); spin 0–25 rev/s (mostly topspin / backspin, with some sidespin); air drag, Magnus force and effective gravity are all randomized. Aim points: 45 % straight on (a vertical strip 6 cm either side of the ready position), 30 % anywhere in the hit zone, 15 % just outside the zone (0–12 cm), 10 % clearly out of reach (12–40 cm). That works out to about 71 % of balls that should be played.
- Smooth swings: 5 rad/s rate limit, swing speed reward capped at 0.8 m/s; penalties for joints > 3 rad/s, sideways paddle motion, entering the outer 10 % of the window, and raw actions outside [−1, 1]; 0.3 s extra after a hit or a miss so the policy learns to pull the paddle back.
- Bad measurements: training injects a few wrong ball measurements, and the filter gate is 10 cm, so a single bad point does not throw the policy off.
- Entropy coefficient 0.0005 (with 0.005 the action noise grows out of control).
