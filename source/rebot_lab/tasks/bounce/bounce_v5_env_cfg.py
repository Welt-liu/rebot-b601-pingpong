"""Bounce v5: the v4 task (same 24-dim observation, 6-dim EMA joint-target action, rewards) trained with everything
the real setup does that v4 never saw. Values: spec.BOUNCE_V5; reasons: docs/bounce_plan.md (section v5).

  start      hand drop / toss from 10-45 cm (75 %) or ball put onto the paddle (25 %): the policy launches it
  ball       effective restitution 0.70-0.90 (orange ball on the printed paddle, not measured yet), mass +-10 %,
             random kicks in flight (spin, air)
  robot      command latency 10-45 ms, joint friction 0-1.3 x the identified values, constant target offsets
             (zero / leveling residuals), PD gains +-20 %, rotor inertia x0.5-2, the deploy's target rate cap
  perception remaining ball latency 0-40 ms, 4 mm / 0.08 m/s noise, 5 % dropouts, 6 mm calibration bias
  reward     v4 + a small J3 torque penalty (J3 ran at its rated torque in v4: heat)
"""

# =====================================================================================================================
# 【注】文件导读（中文注释是后加的，只加了注释，代码没动）
# v5–v10 都在这个文件里，每一版继承上一版、只改一小部分，读的时候顺着继承链看：
#   BounceEnvCfg（bounce_env_cfg.py，v0）
#   └ BounceV5EnvCfg   把真机上的各种误差都加进训练（开局方式、恢复系数、延迟、摩擦、零点偏差、限速、感知噪声）
#     └ BounceV6EnvCfg   奖励：加“关节偏离初始姿态”的惩罚，动作变化率惩罚加倍，去掉 J3 力矩项
#       └ BounceV7EnvCfg   开局：30% 球静止躺在拍上，策略要自己把球颠起来
#         └ BounceV8EnvCfg   观测：球的状态改成“真机管线式”预测（PredictedBallObservation）
#           └ BounceV9EnvCfg   观测：球的状态改成卡尔曼滤波输出（KalmanBallObservation）← 真机部署用
#             └ BounceV10EnvCfg  动作 + 观测：关节零点误差对策略隐藏，模拟“真正的水平不知道”
# 所有数值来自 spec.py 的 BOUNCE_V5 … BOUNCE_V10 类；每一版为什么这么改，见 docs/bounce_plan.md 的 2.2b 节。
# 观测的维度（24）和动作（6）从 v0 到 v10 都没变，所以所有版本共用同一套部署代码。
# =====================================================================================================================

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rebot_lab import mdp, spec
from rebot_lab.tasks.bounce.bounce_env_cfg import (
    BALL,
    PADDLE_HOME,
    BounceEnvCfg,
    RewardsCfg,
)

V = spec.BOUNCE_V5
# 【注】同 bounce_env_cfg.py：按想要的实际恢复系数 0.70–0.90 反推球的材质该填的名义值
_E_P, _LOSS = V.PADDLE_NOMINAL_RESTITUTION, V.PHYSX_RESTITUTION_LOSS
BALL_NOMINAL_RESTITUTION_V5 = tuple(min(1.0, 2.0 * e / _LOSS - _E_P) for e in V.BALL_RESTITUTION)


# 【注】v5 奖励 = 基础奖励（RewardsCfg）+ J3 力矩平方的惩罚：J3 扛着大部分重力，v4 里长期接近额定力矩，会发热
@configclass
class BounceV5RewardsCfg(RewardsCfg):
    torque_j3 = RewTerm(
        func=mdp.joint_torques_l2, weight=V.TORQUE_J3_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint3"])},
    )


@configclass
class BounceV5EnvCfg(BounceEnvCfg):
    rewards: BounceV5RewardsCfg = BounceV5RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = V.EPISODE_S  # 【注】回合长度 12 s（600 步）
        # 【注】开局：关节随机范围缩小到 ±0.02 rad；球换成三种开局的混合（mdp.reset_ball_mixture）：
        #       75% 手放球（拍面上方 10–45 cm 落下或抛下）、25% 放到拍上（3–6 cm 小落差，策略要自己把球颠起来）
        ev = self.events
        ev.reset_robot_joints.params["position_range"] = (-V.RESET_JOINT_RANGE, V.RESET_JOINT_RANGE)
        ev.reset_ball = EventTerm(
            func=mdp.reset_ball_mixture, mode="reset",
            params={
                "home": PADDLE_HOME, "radius": V.BALL_RADIUS, "high_range": V.SPAWN_HIGH_RANGE,
                "low_range": V.SPAWN_LOW_RANGE, "low_prob": V.SPAWN_LOW_PROB, "xy_range": V.SPAWN_XY_RANGE,
                "vel_xy": V.SPAWN_VEL_XY, "vel_z": V.SPAWN_VEL_Z, "ball_cfg": BALL,
            },
        )
        # 【注】球：实际恢复系数 0.70–0.90、质量 ×0.9–1.1、飞行中随机推力加大到 ±0.1 m/s（三个方向）
        ev.ball_material.params["restitution_range"] = BALL_NOMINAL_RESTITUTION_V5
        ev.ball_mass.params["mass_distribution_params"] = V.BALL_MASS_SCALE
        p = V.BALL_PUSH_VEL
        ev.ball_push.params["velocity_range"] = {"x": (-p, p), "y": (-p, p), "z": (-p, p)}
        # 【注】动作端（实现见 mdp/actions.py）：指令延迟 2–9 个物理步（10–45 ms）、每个关节每回合一个固定偏差
        #       （std 0.01 rad ≈ 0.6°，零位/调平残差）、目标限速 6 rad/s（和真机驱动一致）、
        #       关节摩擦 = 真机辨识值 × 0–1.3（库仑 + 粘性）
        act = self.actions.arm_action
        act.delay_range = V.ACTION_DELAY_STEPS
        act.target_bias_std = V.TARGET_BIAS_STD
        act.max_target_rate = V.MAX_TARGET_RATE
        act.friction_c = tuple(float(x) for x in spec.JOINT_FRICTION_C)
        act.friction_v = tuple(float(x) for x in spec.JOINT_FRICTION_V)
        act.friction_scale_range = V.FRICTION_SCALE
        # 【注】观测端：关节速度噪声 ±0.2 rad/s（真机速度是位置差分来的）；球的观测加：剩余延迟 0–2 个策略步（0–40 ms）、
        #       位置噪声 4 mm、速度噪声 0.08 m/s、5% 丢帧（丢了就沿用上一次）、每回合固定 6 mm 偏差（相机标定误差）
        pol = self.observations.policy
        pol.joint_vel.noise.n_min, pol.joint_vel.noise.n_max = -V.NOISE_JOINT_VEL, V.NOISE_JOINT_VEL
        pol.ball.params = {
            "delay_range": V.BALL_OBS_DELAY_STEPS,
            "pos_noise_std": V.BALL_POS_NOISE,
            "vel_noise_std": V.BALL_VEL_NOISE,
            "dropout_prob": V.BALL_OBS_DROPOUT,
            "pos_bias_std": V.BALL_POS_BIAS_STD,
        }


@configclass
class BounceV5EnvCfg_PLAY(BounceV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None


# =====================================================================================================================
# v6: v5 + stay in the home posture (spec.BOUNCE_V6)
# =====================================================================================================================
W = spec.BOUNCE_V6


# 【注】v6 奖励 = 基础奖励（注意是从 RewardsCfg 继承，不含 v5 的 J3 力矩项）+ 关节偏离初始姿态的 L1 惩罚：
#       −0.5 × Σ|q − q_home|。v4/v5 学会了“底座转 + 手腕反向转”换一个构型来颠球，真机上动作激烈、手腕没余量。
@configclass
class BounceV6RewardsCfg(RewardsCfg):
    pose = RewTerm(func=mdp.joint_deviation_l1, weight=W.POSE_WEIGHT)


@configclass
class BounceV6EnvCfg(BounceV5EnvCfg):
    rewards: BounceV6RewardsCfg = BounceV6RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate.weight = W.ACTION_RATE_WEIGHT  # 【注】动作变化率惩罚 −0.01 → −0.02


@configclass
class BounceV6EnvCfg_PLAY(BounceV6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None


# =====================================================================================================================
# v7: v6 + launching a ball that lies still on the face (spec.BOUNCE_V7)
# =====================================================================================================================
X = spec.BOUNCE_V7


@configclass
class BounceV7EnvCfg(BounceV6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # low_prob / rest_prob are fractions of ALL episodes: rest is drawn among the non-low ones
        # 【注】开局比例改为：30% 球静止躺在拍上（速度 0、离中心 ±4 cm、手臂在初始姿态附近 ±0.03 rad，
        #       球按这个姿态的正运动学放在拍面上）、15% 小落差放到拍上、55% 手放球。
        #       后面几行把 URDF 路径、球拍连杆名、关节名传进去，reset_ball_mixture 要用它们算拍面位置。
        prm = self.events.reset_ball.params
        prm["low_prob"] = X.SPAWN_LOW_PROB
        prm["rest_prob"] = X.SPAWN_REST_PROB / (1.0 - X.SPAWN_LOW_PROB)
        prm["rest_xy"] = X.SPAWN_REST_XY
        prm["rest_joint_range"] = X.REST_JOINT_RANGE
        prm["urdf"] = str(spec.BOUNCE_URDF)
        prm["tip"] = spec.PADDLE_LINK
        prm["joint_names"] = tuple(spec.JOINT_NAMES)


# =====================================================================================================================
# v8: v7 + the ball observation as the real pipeline delivers it (spec.BOUNCE_V8, mdp.PredictedBallObservation)
# =====================================================================================================================
Y = spec.BOUNCE_V8


@configclass
class BounceV8EnvCfg(BounceV7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE

        # 【注】v8 只换球的观测：PredictedBallObservation（mdp/ball.py）。模拟真机 BallEKF 的行为：
        #       最新测量是 0–3 个策略步（0–60 ms）之前的，每回合丢帧率 0–40%；从测量时刻用重力 + 拍面反弹
        #       （按标称恢复系数 0.82）预测到“现在”。刚撞拍后的预测是“猜”的，和真机一样。
        self.observations.policy.ball = ObsTerm(
            func=mdp.PredictedBallObservation,
            params={
                "paddle_cfg": PADDLE,
                "latency_range": Y.OBS_LATENCY_STEPS,
                "dropout_max": Y.OBS_DROPOUT_MAX,
                "max_age": Y.OBS_MAX_AGE,
                "e_nom": Y.EKF_RESTITUTION,
                "radius": Y.BALL_RADIUS,
                "pos_noise_std": Y.BALL_POS_NOISE,
                "vel_noise_std": Y.BALL_VEL_NOISE,
                "pos_bias_std": Y.BALL_POS_BIAS_STD,
            },
        )


# =====================================================================================================================
# v9: v8 + a Kalman-filtered ball estimate (spec.BOUNCE_V9, mdp.KalmanBallObservation)
# =====================================================================================================================
Z = spec.BOUNCE_V9


@configclass
class BounceV9EnvCfg(BounceV8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from rebot_lab.tasks.bounce.bounce_env_cfg import PADDLE

        # 【注】v9 再换成 KalmanBallObservation（mdp/ball.py）：每个策略步模拟两帧带噪的球位置（约 100 fps，
        #       每帧按本回合 0–60% 的概率丢掉），送进一个小卡尔曼滤波器，再预测到现在。
        #       和 v8 的区别：速度不再直接给真值，而是要从几帧位置里慢慢“收敛”出来，跟真机 BallEKF 一样。
        self.observations.policy.ball = ObsTerm(
            func=mdp.KalmanBallObservation,
            params={
                "paddle_cfg": PADDLE,
                "latency_range": Z.OBS_LATENCY_STEPS,
                "dropout_max": Z.OBS_DROPOUT_MAX,
                "e_nom": Z.EKF_RESTITUTION,
                "radius": Z.BALL_RADIUS,
                "meas_std": Z.OBS_MEAS_STD,
                "q_acc": Z.OBS_Q_ACC,
                "impact_vel_std": Z.OBS_IMPACT_VEL_STD,
                "pos_noise_std": Z.OBS_EXTRA_POS_NOISE,
                "vel_noise_std": Z.OBS_EXTRA_VEL_NOISE,
                "pos_bias_std": Z.BALL_POS_BIAS_STD,
            },
        )


# =====================================================================================================================
# v10: v9 + a hidden paddle tilt (spec.BOUNCE_V10, mdp.joint_pos_rel_believed)
# =====================================================================================================================
W10 = spec.BOUNCE_V10


@configclass
class BounceV10EnvCfg(BounceV9EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.utils.noise import UniformNoiseCfg as Unoise

        # 【注】v10：每个关节的零点误差 b 加大（手腕 J4/J6 为 0.026 rad ≈ 1.5°），并且对策略隐藏：
        #       电机实际到 target + b（mdp/actions.py），策略读到的关节角是 q − b（mdp.joint_pos_rel_believed）。
        #       在策略看来一切自洽，只是拍面的真实朝向和它以为的差了一点，就像真机上“真正的水平”不确定。
        self.actions.arm_action.target_bias_std = tuple(float(x) for x in W10.TARGET_BIAS_STD)
        n = W10.NOISE_JOINT_POS
        self.observations.policy.joint_pos = ObsTerm(func=mdp.joint_pos_rel_believed, params={"action_name": "arm_action"},
                                                     noise=Unoise(n_min=-n, n_max=n))
