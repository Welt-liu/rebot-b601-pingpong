# 04 Vision detection and EKF

**English** | [中文](../04_vision_and_ekf.md)

## 1. Pipeline overview

```mermaid
flowchart TB
  subgraph CAM["Camera process: tools/ball_stream.py (about 1 ms per frame)"]
    A["D435i left / right IR<br/>848×480 @ 90 fps, 1 ms exposure"] --> B["Candidates: brightness inside the ball's gray window<br/>and changed compared with the 'empty scene'<br/>and size and roundness like a ball"]
    B --> C["Pair left and right candidates on the same row<br/>→ disparity → 3D (camera frame)"]
    C --> D["Extrinsics → robot base frame<br/>(+ automatic correction when the camera is bumped)"]
    D --> E{"Exactly one<br/>in the workspace?"}
    E -->|"yes"| F["Send over UDP<br/>{t: exposure time, ball_base, ray}"]
    E -->|"0 or several"| G["Nothing sent for this frame (no guessing)"]
  end
  subgraph CTRL["Control process: real/deploy_*.py (policy at 50 Hz)"]
    F --> H["Filter fuses at the exposure time<br/>(Mahalanobis gate rejects outliers)"]
    J["Joint encoders → forward kinematics<br/>history of the paddle pose"] --> H
    H --> I["Predict to 'now' → ball p, v"]
    I --> K["Policy"]
  end
```

With two processes, the camera does not drop frames because of the control loop. The camera program can also be started on its own, or replay a recording on its own for offline checks (`ball_stream.py --replay <recording dir>`).

## 2. Why the ball rule is so simple

The principle is to avoid algorithms that can be ambiguous. Every frame goes through the same fixed rule, and the result is either exactly one ball or nothing sent for that frame. No guessing.

1. Empty scene: at start-up (arm at the initial pose, no ball on the paddle, no hands in view) it records 3 s as the reference. When the arm is back at the initial pose with no ball on the paddle, the deploy script sends `{"cmd": "learn_empty"}` (UDP 9871) to make it record again.
2. Candidates: pixels whose gray level is inside the ball's gray window (learned from a recording with the ball resting on the paddle, or given with `--box`) and that changed compared with the empty scene. These are grouped into connected components, and both size and roundness have to look like a ball. Still objects of the same color (arm parts, things on the table) don't change, so they are excluded.
3. Pairing: the RealSense IR images are already stereo-rectified, so a point lies on the same row in the left and right images. Left and right candidates are paired, and the disparity d gives the 3D point.
4. Workspace: only points inside the workspace count.
   - Bouncing: a vertical column ±20 cm around the paddle center, from −5 to +70 cm above the face.
   - Rally (`--volume return`): the channel from the person to the paddle, x 0.25–1.15, y −0.45 to 0.65, z 0.05–1.30 m (the person stands at 1.0–1.4 m, so their hand and paddle are outside).
5. If there is exactly one, it is sent: `{"t": exposure time (host clock, s), "ball_base": [x, y, z], "ray": unit vector camera→ball (base frame), "n": frame number}`.

Measured: replaying 1156 saved frame pairs offline, the live code found the ball in 973 frames (offline analysis: 978), with a median 3D difference of 6.7 mm (almost all along depth, because the saved frames are JPEG). 0.9 ms per frame, about 10 ms from exposure to send. In a shadow mode bouncing test on the real robot there were 90 measurements per second during flight, 1.6 % dropped camera frames and no false points from still objects.

### Coordinate transform

The extrinsics store `R_cam_from_base` and `t_cam_from_base` (p_cam = R · p_base + t), so

```
p_base = Rᵀ (p_cam − t)          ray_base = Rᵀ · (p_cam / |p_cam|)
```

`ray` is sent too, because almost all of the stereo error is along this direction (see the measurement covariance below).

### Known issues (most visible in the rally)

- Stereo mismatches: in about 20 % of frames the ball in the left image gets paired with another bright spot on the same row of the right image. The result is off only along depth (robot y), by 10–55 cm, often for two frames in a row. The filter gate rejects most of them. Two more rules are planned: the disparity has to match the ball's size in the image, and when a row has several candidates, take the one closest to the prediction.
- Ball lost near the hit: when the ball is next to the moving paddle or arm, the blobs merge or there are several candidates at once, and that frame is not sent. The plan is to send all the candidates and let the deploy side pick one by the prediction, excluding the arm itself (forward kinematics knows where it is).
- Ball center bias: when the light only hits one side of the ball, the centroid of the bright spot is 2–4 px off the true center, and depth is off by about 1.7 %. In offline analysis, fitting a circle of known radius to the outline removes it. The simpler fix is to light the ball from the camera side.

## 3. BallEKF: the extended Kalman filter for bouncing

Code: `source/rebot_lab/perception/ekf.py`. The filter estimates velocity from the position measurements with a physical model of the ball, not by differencing positions.

### State and the three motion modes

State x = [p, v] (base frame, 6-D), integrated in 2 ms substeps.

```mermaid
stateDiagram-v2
  state "On paddle" as OnPaddle
  [*] --> Flight: first measurement (velocity prior σ = 2 m/s)
  Flight --> Flight: predict + measurement update
  Flight --> Impact: predicted ball crosses the paddle plane<br/>moving toward the face, inside the paddle radius
  Impact --> Flight: normal relative velocity × (−e)<br/>inflate velocity covariance
  Impact --> OnPaddle: bounce too small (e·|vn| < 0.15 m/s)
  OnPaddle --> Flight: ball measured > 8 mm off the face
  Flight --> [*]: no measurement for 1 s (lost)
```

| Mode | Model |
|---|---|
| Flight | ṗ = v, v̇ = g − k·\|v\|·v. g = (0, 0, −9.59) (effective gravity of a ping-pong ball in air), k = ρ·Cd·A / (2m) ≈ 0.14 m⁻¹ (40 mm, 2.7 g ball) |
| Impact | The ball's normal velocity relative to the paddle face, vn, is reversed and multiplied by the restitution e (nominal 0.82); the tangential part is kept. (0.8 m/s)² is added to the velocity covariance, because the ball hits a moving paddle that absorbs energy, and the bounce is far less certain than e·v. For 0.1 s after the impact the gate is 25 times wider, so new measurements are trusted quickly |
| On paddle | Moves with the paddle face and rolls along it at 0.6·g·sin(tilt) (pure rolling of a thin-shell ball: 1/(1 + 2/3) = 3/5) |

Process noise: random acceleration q_acc = 4 m/s² (flight) / 1 m/s² (on paddle), to cover what is not modeled, such as spin and air currents.

### Paddle pose from the encoders, at the time of the measurement

Impact detection needs the position, normal and velocity of the paddle face, which come from the joint encoders through forward kinematics. Measurements are 20–40 ms apart and the paddle moves at about 1 m/s during a hit, so the paddle at the current time would be off by several centimeters, and both the impact time and the bounce would come out wrong. So `paddle` can be a function t → Paddle (interpolate the joint angle history, then forward kinematics), which gives the paddle at the moment of the measurement.

### Measurement update, gate, latency compensation

- The measurement covariance is anisotropic (`real/deploy_bounce.py`): σ⊥ = 4 mm in every direction, plus σ_ray = 20 mm along the camera's line of sight (`--ray-sigma-mm`):
  `R = σ⊥² · I + σ_ray² · ray · rayᵀ`
- Gate: a measurement with Mahalanobis distance m² = yᵀ S⁻¹ y > 16 (≈ 4σ) is rejected. If the ball has been lost for more than 0.15 s, or 3 measurements in a row are rejected (which means the track itself is wrong), the filter starts over from the new measurement. A new track is confirmed only after ≥ 3 consistent measurements, so one frame of a hand that looks like a ball does not start a track.
- Latency compensation: each measurement is fused at its exposure time. `query(t_now)` does not change the filter state. It only predicts the state to the current time with the same model (including any paddle impact in between). The policy gets a ball state with the latency compensated.

## 4. Training uses the same filter

On the real robot, the ball the policy sees is the filter output: nearly exact in flight, and right after a paddle impact a bounce guessed from the nominal restitution. The more latency and dropped frames, the longer it stays a guess. If training gave the policy the noisy ground truth directly, it would never see this kind of error, so training has a filter too.

`KalmanBallObservation` (`source/rebot_lab/mdp/ball.py`): one per-axis constant-acceleration Kalman filter per environment, on the GPU. 2 frames per policy step (about 100 fps), frames dropped at the episode's drop rate (0–60 %), and the measurements are delayed, noisy positions. The flight prediction reflects the ball off the paddle face as it was at that moment and inflates the velocity covariance (same as BallEKF). Velocity can only converge from the positions. So the ball the policy sees in training has the same error characteristics as what BallEKF gives on the real robot.

## 5. ReturnBallKF: the Kalman filter for the rally

Code: `source/rebot_lab/perception/return_kf.py`. It is the same filter as `mdp.ReturnBallObservation` in training (`source/rebot_lab/mdp/table_tennis.py`), so the 7 numbers the policy gets on the real robot have the same distribution as in training.

```python
kf = ReturnBallKF(meas_std=spec.RETURN.OBS_MEAS_STD, v_prior=spec.RETURN.OBS_V_PRIOR, ...)
kf.measure(t, p_base)        # every frame with a ball measurement (exposure time, base frame)
obs7 = kf.observe(t_now)     # (p, v, seen): predicted to now; fixed placeholder + seen = 0 with fewer than 2 frames
kf.reset()                   # a new ball
```

| Design | Value / method | Why |
|---|---|---|
| Model | per-axis constant velocity + gravity 9.6 along z, random acceleration 4 m/s² | incoming balls fly only briefly (0.3–1 s); drag and spin are left to the process noise |
| Measurement noise | (2, 12, 2) mm, y is the D435i's depth direction | matches the camera layout; randomized × 0.7–2.0 in training |
| First frame | position = measurement, velocity = prior (−2, 0, −2.5) ± (1, 0.8, 1.5) m/s (falling at an angle, toward the arm) | there is no velocity information when the ball is first seen |
| Gate | measurements more than 10 cm off the prediction are dropped; 3 rejected frames in a row → tracking restarts from the new measurement | handles stereo mismatches |
| Camera in training | visibility follows the real D435i view frustum (both left and right IR must see the ball, 10–40 px margin at the edges); 2 frames per step, latency 0–40 ms, 0–30 % dropped frames per episode, 3 % wrong measurements injected (10–25 cm off), calibration offset | so the policy has already seen in training what comes up on the real robot |

## 6. The balancing filter

Code: `source/rebot_lab/balance.py`. This one does not need the ball's 3D position, only its horizontal offset e from the paddle center:

- Measurement: the left camera's ray intersected with the paddle plane (raised by one ball radius), no stereo depth. At rest it jitters by about 0.15 mm, against 2–3 mm for stereo depth.
- Model: ë = 0.6 · g · δ (δ = horizontal component of the paddle normal, 0.6 = pure rolling of a thin-shell ball).
- The filter knows the tilt command that was sent (as the control input), so the velocity estimate is clean, and it can predict away the camera and actuation latency (about 40 ms).
