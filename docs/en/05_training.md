# 05 Training and Sim2Real

**English** | [中文](../05_training.md)

Balancing uses classical control ([Demo 1](demo1_ball_balance.md)). Bouncing and the rally use reinforcement learning: 4096 parallel environments in Isaac Lab 3.0, trained with rsl-rl's PPO. After export, a policy first runs in MuJoCo through the real-robot deployment code, then on the real robot.

For the derivation of PPO itself (policy gradient, GAE, importance sampling, clipping) see the [PPO study notes](../ppo_notes/) (Chinese): start with [01, the main line](../ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf) (Chinese), then [03, the full derivation](../ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf) (Chinese).

## 1. Overall flow

```mermaid
flowchart LR
  S["spec.py<br/>single source of parameters"] --> U["tools/make_urdf.py<br/>SDK URDF + paddle link<br/>(printed mass / inertia)"]
  U --> T["scripts/train.py<br/>Isaac Lab, 4096 envs, PPO"]
  T --> EX["tools/export_actor.py<br/>.pt → .onnx + .npz"]
  EX --> MJ["MuJoCo<br/>same code as the real-robot deployment"]
  MJ --> RS["Real robot: shadow mode → run"]
```

Parameters are changed only in `source/rebot_lab/spec.py`. After a change, run `python3 tools/make_urdf.py --task bounce` (for the rally `--task return`, then `--task return_v4`), then train again. Simulation and the real robot both read their parameters from this file.

### What happens in one training run

```
bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
  ├─ il.sh                      switch the conda env, cd to the project root, run with Isaac Lab's Python
  ├─ scripts/train.py           passes the arguments on unchanged → scripts/_isaaclab_runner.py
  │     import rebot_lab.tasks  → gym.register registers the task names
  └─ Isaac Lab's own rsl_rl training entry point
        env config   source/rebot_lab/tasks/bounce/
        PPO config   tasks/bounce/agents/rsl_rl_ppo_cfg.BouncePPORunnerCfg
        loop: ① each env collects 24 steps (each step 20 ms = 4 physics steps of 5 ms)
              ② critic estimates values, GAE computes advantages    ③ PPO update    saves model_<iteration>.pt every 100 iterations
```

## 2. Robot model

- URDF: `tools/make_urdf.py` starts from the official SDK URDF (measured masses, SDK joint directions) and generates the training files `assets/b601_rs/urdf/b601_rs_{reach,bounce,return}.urdf`. The gripper fingers are fixed (their mass is kept), and the paddle is added as a link (mass / center of mass / inertia from the sliced print, see [hardware](../../hardware/README.md)).
- The committed `b601_rs_bounce.urdf` has an 88.5 g paddle, and `bounce_v10_it7996` was trained with it. Running `make_urdf.py --task bounce` now writes about 99 g from the slicer data in `hardware/out/paddle_print_props.json` (screws and nuts included, closer to the real part). Both work: to only run the policy in the repo you don't need to regenerate. If you retrain, regenerate first, then weigh the paddle you actually printed and compare.
- Actuators: `ImplicitActuator` with kp / kd equal to the real robot's MIT gains, so the PD in simulation is the same as the PD in the motor.

## 3. The bouncing MDP

### Actions

- 6-D, each in [−1, 1], mapped linearly to a joint window around the initial pose (`spec.BOUNCE*.JOINT_LIMITS`, much narrower than the hardware limits. The narrower the window, the finer the action resolution and the safer the real robot).
- Smoothed by an EMA (α = 0.3) into joint targets, then a random command latency and a target rate limit are applied (6 rad/s, deployment uses the same limit).
- Implemented in `source/rebot_lab/mdp/actions.py` (latency, zero offsets, rate limit and friction are all there).

### Observations (asymmetric actor-critic)

| | Content | Dims |
|---|---|---|
| actor (what the real robot has) | joint angles (relative to the initial pose) 6, joint velocities 6, ball position in the base frame 3, velocity 3, previous action 6 | 24 |
| critic (training only) | ground truth of the above + paddle position and normal | 30 |

The ball the actor sees is the output of a Kalman filter, the same filter used in the real-robot deployment (see [04 Vision](04_vision_and_ekf.md#4-training-uses-the-same-filter)).

### Rewards

| Term | Purpose |
|---|---|
| Alive | constant reward while the ball has not dropped |
| Apex event (main reward) | at the apex of each bounce, scored by how close it is to the 0.20 m target, up to +1 |
| Hit event | only hits with an outgoing speed ≥ 1.4 m/s count, +0.5 each |
| Ball above the paddle | only computed while the ball is in the air |
| Paddle tilt, offset from the initial position | penalty |
| Action rate, joint velocity | penalty, for smooth motion |
| Joint offset from the initial pose (L1) | penalty, so the policy does not switch to another configuration to bounce |
| J3 torque | penalty, J3 heats up when it stays near its rated torque for a long time |
| Ball dropped | −2 |
| Ball resting on the paddle | penalty, so it does not learn to catch the ball and hold it |

The main reward is given per apex, not per hit. With a reward per hit, the policy makes the ball bounce low and fast right on the paddle to rack up hits.

### Episode start

55 % hand-dropped balls (10–45 cm above the face, ±5 cm horizontally, with a little initial velocity), 15 % small drops (3–6 cm), 30 % a ball lying still on the face (the policy has to bounce it up by itself). Episodes last 12 s (600 steps).

## 4. Domain randomization: putting the real robot's problems into training

| Category | Randomization in training | Source |
|---|---|---|
| Ball | actual restitution 0.70–0.90, mass ±10 %, small random disturbances in flight ±0.1 m/s (spin, air currents) | measured 0.73–0.89 on the black face |
| Paddle | mass ±15 % | printed parts 74–116 g |
| Command latency | 10–45 ms | Python → USB-CAN → motor |
| Joint friction | 0–1.3 × measured (Coulomb + viscous, applied as a target offset −τ/kp, which is exact for an implicit PD) | identified from logs of moving the arm |
| Motors | PD gains ±20 %, rotor inertia × 0.5–2 | |
| Static errors | constant offset per joint, std 0.6° | zero positions, leveling residual |
| Hidden paddle tilt | zero offset b: the motor goes to target + b, the policy reads q − b; for the wrist joints J4 / J6, b is raised to 1.5° (paddle pitch / roll ~1.7° each, up to ~4°) | the true level on the real robot is unknown |
| Perception | remaining latency 0–40 ms, position noise 4 mm, velocity noise 0.08 m/s, calibration offset 6 mm; observations go through the Kalman filter, drop rate 0–60 % per episode | measured with the D435i tracker + EKF |

The paddle needs a material too. Once a randomization event (tensor API) rewrites the ball's material, Isaac combines the restitution as the average of ball and paddle, and the paddle material imported from the URDF has restitution 0. So the paddle gets a material event as well. Actual restitution = 0.945 × (e_ball + e_paddle) / 2.

## 5. PPO settings

| Parameter | Value |
|---|---|
| actor / critic networks | MLP 256-128-64, ELU; the actor outputs a 6-D Gaussian mean (the real robot uses only the mean) |
| Observation normalization | off (the exported ONNX takes raw observations, no extra mean / variance file on the real robot) |
| Samples per iteration | 4096 envs × 24 steps ≈ 98k |
| clip / epochs / mini-batches | 0.2 / 5 / 4 |
| Learning rate | 1e-3, adaptive (desired_kl = 0.01) |
| γ / λ | 0.99 / 0.95 |
| Entropy coefficient | bouncing 0.005; rally 0.0005 |
| Initial noise std | 1.0 |

Training speed (RTX 5080): 3000 bouncing iterations take about 27 minutes.

## 6. The rally MDP (short version, details in [Demo 3](demo3_table_tennis.md))

- Observation, 25-D: joint angles (with hidden zero offsets) 6 | joint velocities 6 | ball (p, v, seen) 7 | previous action 6. The ball comes from `ReturnBallObservation`, which decides visibility from the real D435i view frustum, then goes through the Kalman filter (the same one used in deployment).
- Actions: as in bouncing (delayed, EMA-smoothed joint targets), with α = 0.5 (the swing has to be fast) and a 5 rad/s rate limit. There is also a motion zone wall: if a step's joint targets would take the paddle center out of the motion zone, that step is not executed (GPU forward kinematics in `fk_torch.py`; deployment does the same check).
- Incoming ball: one per episode, person at x 1.0–1.4 m, flight time 0.35–1.0 s, spin 0–25 rev/s. A shooting method accounts for drag, Magnus force and effective gravity, and `BallAeroAction` applies them at every physics step during flight.
- Judge (`TableTennisJudge`): once the hit ball is 12 cm on its way back, it predicts where the ball reaches the person's plane and scores by the distance to the person's hand (0.55 m high).
- Rewards: hit +1, return up to +5, miss −1. Before the hit there are shaping terms (paddle lined up with the incoming path, face oriented to reflect the ball toward the target). Smoothness, staying near the ready pose. Safety penalties (joint > 3 rad/s, entering the outer 10 % of the window, raw actions outside [−1, 1]).

## 7. Training and export

```bash
# bouncing
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000

# rally (reads logs/calib/cams_to_base.json to know what the camera can see: use the one from your own real-robot calibration;
#      if you have not calibrated yet, copy the example from config/calib_example/ first, but that is my camera position)
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Return-v4 --max_iterations 3000

# continue from an existing checkpoint (you can also use deploy/policies/bounce_v10_it7996.pt from the repo directly)
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000 \
    --checkpoint logs/rsl_rl/rebot_b601_bounce/<run>/model_<iteration>.pt

# export to .onnx + .npz (needs torch, so run it in env_isaaclab3)
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_<iteration>.pt deploy/policies/my_bounce_v10
```

- Any config field can be overridden for a run with Hydra syntax at the end of the command, for example `env.rewards.hit.weight=30`. The full procedure for changing the bounce height and the incoming ball speed is in [Demo 2](demo2_ball_bounce.md#changing-the-bounce-height-and-ball-speed).
- The full config each run actually used is in `logs/rsl_rl/<experiment>/<run>/params/env.yaml` and `agent.yaml`.
- In rally training the camera frustum comes from `logs/calib/cams_to_base.json` (half of the episodes use a wider generic view instead), and the observation noise assumes depth along y. If your camera is far from the reference position and the shipped rally policy fails the [Demo 3 checks](demo3_table_tennis.md#reproduction-route), retrain with your own calibration file. Bouncing training does not read the camera pose and is not affected.
- When you export a rally policy, its file name has to contain `v4` (for example `my_return_lob_v4`): `deploy_return.py` picks the safety zone and joint window settings by name.
- The exported `.npz` goes straight into `real/deploy_*.py` (the same for MuJoCo and the real robot), see [Run it locally in the README](../../README.md#run-it-locally).
