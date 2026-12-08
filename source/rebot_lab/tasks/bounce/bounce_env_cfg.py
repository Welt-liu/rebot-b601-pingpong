"""Ping-pong bouncing with the printed paddle on the reBot B601-RS.

v1 (this config): the policy sees the ball state from the simulator (with a
little noise). v2 only changes BallStateObservation's params (delay / noise / dropout of the real camera
tracker) and the domain randomization ranges; the rest of the task stays the same.

Actor (policy) observation, 24 dims, ORDER MATTERS (real-robot deploy must build the same vector):
    joint_pos_rel(6) | joint_vel(6) | ball pos in base frame(3) | ball vel in base frame(3) | last_action(6)
Critic observation (training only, "asymmetric actor-critic"): exact ball state + paddle pose.

Reward weights are a first guess: Isaac Lab multiplies every reward by the step time (0.02 s), so an
event reward that should be worth +1 per hit needs weight 50.
"""

# =====================================================================================================================
# 【注】文件导读（中文注释是后加的，只加了注释，代码没动）
# 这是颠球任务的基础配置（任务名 Rebot-B601-Bounce-v0）。Isaac Lab 的 manager-based 环境把一个强化学习任务拆成几个
# 独立的配置块，本文件从上到下依次是：
#   BounceSceneCfg   场景：地面、机械臂（带球拍）、乒乓球、灯光
#   ActionsCfg       动作：策略输出 6 个数 → 关节目标角（映射到关节窗口 + EMA 平滑 + 随机延迟）
#   ObservationsCfg  观测：policy 组 24 维给策略，critic 组 30 维真值给价值网络
#   EventCfg         事件：每回合开始时重置机械臂和球，以及各种物理参数的随机化（域随机化）
#   RewardsCfg       奖励：每一项 = 权重 × 函数值 × 0.02 s，各项相加就是这一步的奖励
#   TerminationsCfg  终止：时间到 / 球掉了 / 球飞出范围
#   BounceEnvCfg     把上面这些组装起来，再设仿真步长、并行环境数、回合长度
# v5–v10 都继承 BounceEnvCfg，只在 bounce_v5_env_cfg.py 里改其中一部分。
# 训练时每一步（20 ms）发生的事：
#   策略读观测 → 输出动作 → 动作项算出关节目标 → 物理仿真 4 步（4 × 5 ms，PD 电机跟踪目标、球飞行/碰撞）
#   → 算奖励、判断终止 → 终止的环境自动执行 reset 事件开始新回合
# 具体的观测/奖励/终止函数在 mdp/ball.py，动作在 mdp/actions.py，参数数值在 spec.py 的 BOUNCE / BOUNCE_V5… 类。
# =====================================================================================================================

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.sim.spawners.materials import PreviewSurfaceCfg, RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise  # additive by default (2.x alias: AdditiveUniformNoiseCfg)

from rebot_lab import mdp, spec
from rebot_lab.compat import ISAACLAB3
from rebot_lab.assets import make_b601_rs_cfg
from rebot_lab.urdf_fk import UrdfChain

# 【注】B = spec.py 里的 BOUNCE 参数类（初始姿态、关节窗口、球的参数、噪声等数值都在那里）。
#       PADDLE 指机械臂上名叫 "paddle" 的连杆（原点在拍面中心，+z 是拍面法向）；BALL 指场景里的球。
B = spec.BOUNCE
PADDLE = SceneEntityCfg("robot", body_names=[spec.PADDLE_LINK])
BALL = SceneEntityCfg("ball")

# paddle face center at the home pose, robot base frame (numpy FK of the same URDF)
_T_home = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK).fk(B.DEFAULT_JOINT_POS)
PADDLE_HOME = tuple(float(v) for v in _T_home[:3, 3])
BALL_SPAWN = (PADDLE_HOME[0], PADDLE_HOME[1], PADDLE_HOME[2] + B.BALL_RADIUS + B.SPAWN_HEIGHT)
PADDLE_RADIUS = 0.075
# nominal ball restitution range that gives the wanted EFFECTIVE range (spec.BOUNCE.BALL_RESTITUTION):
#   effective = LOSS * (e_ball + e_paddle) / 2   (PhysX "average" combine after tensor-API writes)
# 【注】在 Isaac 里给材质填的恢复系数（名义值）≠ 球实际弹跳的恢复系数。这里按落球测试测出的关系反推：
#       想让实际恢复系数落在 B.BALL_RESTITUTION 范围内，球的材质应该填多少。
_E_P, _LOSS = B.PADDLE_NOMINAL_RESTITUTION, B.PHYSX_RESTITUTION_LOSS
BALL_NOMINAL_RESTITUTION = tuple(min(1.0, 2.0 * e / _LOSS - _E_P) for e in B.BALL_RESTITUTION)


# --------------------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------------------
@configclass
class BounceSceneCfg(InteractiveSceneCfg):
    # 【注】{ENV_REGEX_NS} 开头的东西会被复制成 num_envs 份（/World/envs/env_0、env_1……），4096 个环境互不影响；
    #       /World/ground 和灯光只有一份，所有环境共用。
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(physics_material=RigidBodyMaterialCfg(restitution=0.8, restitution_combine_mode="max")),
    )
    # 【注】机械臂：从带球拍的 URDF 生成（电机模型见 assets.py），初始关节角 = 颠球初始姿态
    #       （拍面水平朝上，在基座前方约 0.44 m、高约 0.36 m）
    robot: ArticulationCfg = make_b601_rs_cfg(spec.BOUNCE_URDF, B.DEFAULT_JOINT_POS).replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )
    # 【注】乒乓球：半径 2 cm、质量 2.7 g 的刚体球；linear_damping 粗略代替空气阻力；
    #       恢复系数和摩擦在 EventCfg 里随机化（这里的 0.85 会在启动时被覆盖）
    ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BALL_SPAWN, lin_vel=(0.0, 0.0, 0.0)),  # rot: identity (wxyz/xyzw differ)
        spawn=sim_utils.SphereCfg(
            radius=B.BALL_RADIUS,
            mass_props=MassPropertiesCfg(mass=B.BALL_MASS),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_depenetration_velocity=10.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                linear_damping=B.BALL_LINEAR_DAMPING,
                disable_gravity=False,
            ),
            collision_props=CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.0),
            # "max": the ball's restitution wins against the paddle's (default 0) material
            physics_material=RigidBodyMaterialCfg(
                static_friction=0.3, dynamic_friction=0.3, restitution=0.85,
                friction_combine_mode="average", restitution_combine_mode="max",
            ),
            visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0)
    )


# --------------------------------------------------------------------------------------
# Actions: same action type as our reach task
# --------------------------------------------------------------------------------------
@configclass
class ActionsCfg:
    # 【注】策略每步输出 6 个数（大致在 [-1, 1]），这个动作项把它变成 6 个关节的目标角：
    #   ① 线性映射：-1 → 关节窗口下限，+1 → 上限（rescale_to_limits；窗口 = spec.BOUNCE.JOINT_LIMITS，初始姿态附近）
    #   ② EMA 平滑：目标 = alpha × 新目标 + (1 − alpha) × 上一次目标，alpha = 0.3
    #   ③ 随机延迟 delay_range 个物理步后再交给 PD 电机（模拟 电脑 → CAN → 电机 的通信延迟）
    #   实现见 mdp/actions.py；v5 起还加了目标限速、关节摩擦、零点偏差。
    arm_action = mdp.DelayedEMAJointPositionToLimitsActionCfg(
        asset_name="robot",
        joint_names=list(spec.JOINT_NAMES),
        preserve_order=True,
        scale=1.0,
        rescale_to_limits=True,
        alpha=B.EMA_ALPHA,
        delay_range=B.ACTION_DELAY_STEPS,
    )


# --------------------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------------------
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # 【注】策略（actor）的输入，按下面的书写顺序拼成 24 维：
        #   joint_pos 6（关节角 − 初始姿态）| joint_vel 6 | ball 6（球的位置 3 + 速度 3，基座坐标系）| actions 6（上一步动作）
        #   noise=Unoise(...) 表示训练时加均匀分布的噪声。这个顺序必须和真机 real/deploy_bounce.py 里拼的向量一致。
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-B.NOISE_JOINT_POS, n_max=B.NOISE_JOINT_POS))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-B.NOISE_JOINT_VEL, n_max=B.NOISE_JOINT_VEL))
        # 【注】球的观测：v0–v7 用 BallStateObservation（延迟后的真值 + 噪声 + 丢帧）；
        #       v8 换成 PredictedBallObservation，v9/v10 换成 KalmanBallObservation（见 bounce_v5_env_cfg.py）
        ball = ObsTerm(
            func=mdp.BallStateObservation,
            params={
                "delay_range": B.BALL_OBS_DELAY_STEPS,
                "pos_noise_std": B.BALL_POS_NOISE,
                "vel_noise_std": B.BALL_VEL_NOISE,
                "dropout_prob": B.BALL_OBS_DROPOUT,
            },
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True  # 【注】打开上面各项的噪声
            self.concatenate_terms = True  # 【注】各项按顺序拼成一个向量

    # 【注】价值网络（critic）的输入：全是不带噪声的真值，比策略多了拍面位置和法向，共 30 维。
    #       只在训练时用来估计“这个状态有多好”，真机上不需要，所以可以用真机拿不到的信息。
    @configclass
    class CriticCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        ball_pos = ObsTerm(func=mdp.ball_pos_b)
        ball_vel = ObsTerm(func=mdp.ball_vel_b)
        paddle_pos = ObsTerm(func=mdp.paddle_pos_b, params={"paddle_cfg": PADDLE})
        paddle_normal = ObsTerm(func=mdp.paddle_normal_b, params={"paddle_cfg": PADDLE})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# --------------------------------------------------------------------------------------
# Events (resets + domain randomization)
# --------------------------------------------------------------------------------------
@configclass
class EventCfg:
    # 【注】mode 的含义：startup = 程序启动时执行一次（每个环境抽一组值，之后不变）；
    #       reset = 每个环境每次开始新回合时执行；interval = 每隔一段随机时间执行一次。
    # 【注】新回合：关节角在初始姿态附近 ±0.05 rad 随机
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)},
    )
    # 【注】新回合：球放在拍面上方 SPAWN_HEIGHT 处附近，带一点随机位置和速度。
    #       v5 起换成 mdp.reset_ball_mixture（手放球 / 放到拍上 / 静止躺在拍上 三种开局）
    reset_ball = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.05, 0.05)},
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.3, 0.1)},
            "asset_cfg": BALL,
        },
    )
    # ball/paddle restitution and friction: the most important sim2real parameter of this task.
    # BOTH materials must be written: after a tensor-API write PhysX averages ball and paddle restitution, and an
    # unset paddle (e = 0) silently halves the bounce (bounce v1/v2 trained with effective e ~ 0.40 because of it).
    # 【注】恢复系数是本任务最重要的 sim2real 参数。球和拍子的材质都必须写：PhysX 会按 (球 + 拍) / 2 取平均，
    #       拍子不设就是 0，弹跳会悄悄减半（v1/v2 就是这样以实际 0.40 训练的）。球的材质分 64 档随机。
    paddle_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": PADDLE,
            "static_friction_range": (0.5, 0.5),
            "dynamic_friction_range": (0.5, 0.5),
            "restitution_range": (B.PADDLE_NOMINAL_RESTITUTION, B.PADDLE_NOMINAL_RESTITUTION),
            "num_buckets": 1,
        },
    )
    ball_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={
            "asset_cfg": BALL,
            "static_friction_range": (0.2, 0.5),
            "dynamic_friction_range": (0.2, 0.5),
            "restitution_range": BALL_NOMINAL_RESTITUTION,
            "num_buckets": 64,
        },
    )
    # 【注】以下是域随机化：球质量 ×0.95–1.05、球拍质量 ×0.85–1.15、电机 PD 增益 ×0.8–1.2（每回合重抽）、
    #       转子惯量 ×0.5–2。目的：真机的参数和仿真不完全一样，让策略对这些差别不敏感。
    ball_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": BALL, "mass_distribution_params": (0.95, 1.05), "operation": "scale"},
    )
    paddle_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": PADDLE, "mass_distribution_params": (0.85, 1.15), "operation": "scale"},
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    joint_armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.5, 2.0),
            "operation": "scale",
        },
    )
    # small random kicks to the flying ball: stands in for spin, drag and air flow errors
    # 【注】每隔 1–3 s 给球一个小的随机水平速度，代替旋转、空气阻力、气流这些没建模的误差
    ball_push = EventTerm(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 3.0),
        params={"velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}, "asset_cfg": BALL},
    )


# --------------------------------------------------------------------------------------
# Rewards
# --------------------------------------------------------------------------------------
@configclass
class RewardsCfg:
    # 【注】每一步的奖励 = Σ 权重 × 函数值 × 0.02 s（Isaac Lab 自动乘步长）。所以：
    #   持续项：权重 × 函数值 = 每秒得多少分；事件项（只在发生的那一步为 1）：权重 × 0.02 = 每次得多少分。
    #   TensorBoard 里每一项有自己的曲线 Episode_Reward/<名字>。v6 起另加 pose 项、action_rate 改为 −0.02（见 bounce_v5_env_cfg.py）。
    #   函数实现在 mdp/ball.py；is_alive、action_rate_l2、joint_vel_l2、is_terminated 是 Isaac Lab 自带的。
    alive = RewTerm(func=mdp.is_alive, weight=1.0)  # 【注】球没掉就每秒 +1
    # v2: the bounce is scored at its apex (+1 for exactly TARGET_APEX); hits only count if they send the ball
    # up >= 1.4 m/s (~10 cm). v1 paid +1 per hit without a gate and the policy "dribbled" the ball 2 cm high
    # at 8 hits/s (see docs/report).
    # 【注】主奖励：每次弹跳在最高点按高度打分 exp(−((h − 0.20) / 0.05)²)，正好 0.20 m 得 +1，偏 5 cm 只剩 +0.37
    apex_event = RewTerm(
        func=mdp.BallApexEvent, weight=50.0,  # x 0.02 s = up to +1 per bounce
        params={"target": B.TARGET_APEX, "std": 0.05, "radius": B.BALL_RADIUS, "paddle_cfg": PADDLE},
    )
    # 【注】有效击球：把球往上打到 ≥ 1.4 m/s（约弹起 10 cm）才算，每次 +0.5。门槛防止“低高度高频运球”刷分
    hit = RewTerm(
        func=mdp.PaddleHit, weight=25.0,  # x 0.02 s = +0.5 per (high enough) hit
        params={"paddle_cfg": PADDLE, "radius": B.BALL_RADIUS, "paddle_radius": PADDLE_RADIUS, "min_up_speed": 1.4},
    )
    # 【注】球在空中时，越靠近拍面中心正上方越好：exp(−(d / 0.05)²)，最多每秒 +1
    over_paddle = RewTerm(
        func=mdp.ball_over_paddle, weight=1.0, params={"std": 0.05, "radius": B.BALL_RADIUS, "paddle_cfg": PADDLE}
    )
    # 【注】球贴在拍面上不动：每秒 −2，防止学会“托住球不颠”
    resting = RewTerm(func=mdp.ball_resting, weight=-2.0, params={"radius": B.BALL_RADIUS, "paddle_cfg": PADDLE})
    tilt = RewTerm(func=mdp.paddle_tilt, weight=-1.0, params={"paddle_cfg": PADDLE})  # 【注】拍面倾斜：1 − cos(倾角)
    # 【注】拍面中心离初始位置的距离（m），让颠球留在工作空间中间
    drift = RewTerm(func=mdp.paddle_drift, weight=-2.0, params={"home": PADDLE_HOME, "paddle_cfg": PADDLE})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)  # 【注】相邻两步动作差的平方和：动作平滑
    # 【注】关节速度平方和：动作平滑、不要无谓地快速运动
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-3, params={"asset_cfg": SceneEntityCfg("robot")})
    # 【注】回合因掉球 / 出界而终止的那一步记 1（时间到不算），一次 −2。掉球真正的代价是之后的分都拿不到了
    dropped = RewTerm(func=mdp.is_terminated, weight=-100.0)  # x 0.02 s = -2 when the ball is lost


@configclass
class TerminationsCfg:
    # 【注】回合结束条件，任一项为真就结束并重置这个环境：
    #   time_out   时间到（time_out=True 表示这不是失败：不扣 dropped 的分，PPO 也会按“还能继续”来估计价值）
    #   ball_dropped  球心低于拍面中心 3 cm（没接到），或球离桌面不到 6 cm
    #   ball_out      球水平方向离拍面初始中心超过 25 cm
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    ball_dropped = DoneTerm(func=mdp.ball_dropped, params={"margin": 0.03, "paddle_cfg": PADDLE})
    ball_out = DoneTerm(func=mdp.ball_out_of_reach, params={"max_dist": 0.25, "home": PADDLE_HOME})


# --------------------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------------------
@configclass
class BounceEnvCfg(ManagerBasedRLEnvCfg):
    # 【注】把上面的配置块组装成一个完整的环境：4096 个并行环境，相邻间隔 1.5 m
    scene: BounceSceneCfg = BounceSceneCfg(num_envs=4096, env_spacing=1.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        # 【注】物理步长 5 ms（200 Hz）；每 4 个物理步策略决策一次 → 策略 50 Hz；回合长度 10 s（v5 起 12 s）
        self.sim.dt = spec.SIM_DT
        self.decimation = spec.DECIMATION  # 50 Hz policy
        self.sim.render_interval = self.decimation
        self.episode_length_s = B.EPISODE_S
        # contact settings that matter for a 2.7 g bouncing ball
        physx = dict(
            bounce_threshold_velocity=0.01,  # PhysX default 0.2-0.5 m/s: slower impacts would not bounce at all
            friction_correlation_distance=0.00625,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=16 * 1024,
        )
        if ISAACLAB3:
            from isaaclab_physx.physics import PhysxCfg

            self.sim.physics = PhysxCfg(**physx)
        else:
            for k, v in physx.items():
                setattr(self.sim.physx, k, v)
        self.viewer.eye = (1.1, -0.9, 0.8)
        self.viewer.lookat = (0.36, 0.0, 0.40)
        self.viewer.origin_type = "env"  # camera relative to env 0, not the world origin (between envs)


@configclass
class BounceEnvCfg_PLAY(BounceEnvCfg):
    # 【注】Play 版：16 个环境、关掉观测噪声和球的随机推力，用来看训练效果、导出 ONNX
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.ball_push = None
