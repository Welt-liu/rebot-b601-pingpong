from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

try:  # rsl-rl >= 4 (Isaac Lab 3.0): separate actor / critic model configs
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
except ImportError:  # rsl-rl 3.x (Isaac Lab 2.3)
    RslRlMLPModelCfg = None


# 【注】PPO 训练配置，所有颠球版本（v0–v10）共用。rsl-rl 的 OnPolicyRunner 按这里的设置循环：
#   ① 采样：4096 个环境各跑 num_steps_per_env 步，记录 观测 / 动作 / 奖励 / 是否结束
#   ② 用 critic 估计价值，按 GAE 算每一步的“优势”（这个动作比平均好多少）
#   ③ PPO 更新 actor 和 critic，然后回到 ①。每轮就是 TensorBoard 横轴上的一个 iteration。
@configclass
class BouncePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # 【注】每轮每个环境采 24 步（0.48 s）：4096 × 24 ≈ 9.8 万条样本更新一次
    max_iterations = 3000  # 【注】默认训练轮数，命令行 --max_iterations 可覆盖
    save_interval = 100  # 【注】每 100 轮存一个 model_<轮数>.pt
    experiment_name = "rebot_b601_bounce"  # 【注】日志目录 logs/rsl_rl/rebot_b601_bounce/
    run_name = ""
    # asymmetric actor-critic: the actor only gets what the robot will have, the critic gets the truth
    # rsl-rl >= 4 calls the actor's observation set "actor", rsl-rl 3.x called it "policy"
    # 【注】非对称 actor-critic：actor 用环境里的观测组 "policy"（24 维，真机能拿到的），
    #       critic 用观测组 "critic"（30 维真值，只在训练时用）。观测组的定义在 bounce_env_cfg.py 的 ObservationsCfg。
    obs_groups = {"actor" if RslRlMLPModelCfg is not None else "policy": ["policy"], "critic": ["critic"]}
    if RslRlMLPModelCfg is not None:
        # obs_normalization OFF: the exported ONNX eats raw observations, no mean/std file on the robot
        # 【注】actor = 策略网络：24 → 256 → 128 → 64 → 6，ELU 激活。输出 6 维高斯分布的均值；
        #       init_std=1.0 是初始的探索噪声，训练中会自动变小（TensorBoard 里的 Policy/mean_std）。
        #       真机上只用均值，不加噪声。
        # 【注】critic = 价值网络：30 → 256 → 128 → 64 → 1，估计“从当前状态往后还能拿多少回报”。
        actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        )
        critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=False)
    else:
        policy = RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=False,  # raw observations in the exported ONNX (no mean/std file on the robot)
            critic_obs_normalization=False,
            actor_hidden_dims=[256, 128, 64],
            critic_hidden_dims=[256, 128, 64],
            activation="elu",
        )
    # 【注】PPO 超参数（rsl-rl 常用的默认值）：
    #   value_loss_coef=1.0, use_clipped_value_loss  critic 损失的权重，以及对价值更新也做裁剪
    #   clip_param=0.2         每次更新时，新旧策略对同一动作的概率比限制在 0.8–1.2（PPO 的核心：限制步子）
    #   entropy_coef=0.005     熵奖励，鼓励保留一点探索
    #   num_learning_epochs=5, num_mini_batches=4   每轮的样本反复用 5 遍，每遍切成 4 个小批
    #   learning_rate=1e-3, schedule="adaptive", desired_kl=0.01   学习率按 KL 散度自动调：策略变得太快就降，太慢就升
    #   gamma=0.99             折扣因子：50 Hz 下大约看后面 100 步（2 s）的回报
    #   lam=0.95               GAE 优势估计的平滑系数
    #   max_grad_norm=1.0      梯度裁剪，防止一次更新过大
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
