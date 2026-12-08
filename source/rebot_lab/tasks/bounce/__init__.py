import gymnasium as gym

# 【注】这里把每个版本的颠球任务登记成一个“任务名”，train.py --task <任务名> 就靠它找到配置：
#   env_cfg_entry_point    = 环境配置类（场景、观测、动作、奖励、终止、随机化）
#   rsl_rl_cfg_entry_point = PPO 配置类（网络结构、超参数）；所有版本共用 agents/rsl_rl_ppo_cfg.py 的 BouncePPORunnerCfg
# 版本关系（每一版都继承上一版，只改一部分）：
#   v0   bounce_env_cfg.BounceEnvCfg      基础任务（报告里的 v1–v4 都是在这个配置上改出来的）
#   v5   bounce_v5_env_cfg.BounceV5EnvCfg 加入真机的各种误差：延迟、摩擦、感知噪声、两种开局
#   v6   BounceV6EnvCfg                   奖励里加“关节偏离初始姿态”的惩罚
#   v7   BounceV7EnvCfg                   开局加入“球静止躺在拍上”
#   v8   BounceV8EnvCfg                   球的观测改成“真机管线式”的预测
#   v9   BounceV9EnvCfg                   球的观测改成卡尔曼滤波输出（真机部署用这一版）
#   v10  BounceV10EnvCfg                  加入策略看不见的拍面倾斜（关节零点误差）
# 名字带 Play 的版本用来看效果 / 导出：只开 16 个环境，关掉观测噪声。
# strings only: imported before the Isaac Sim app starts
gym.register(
    id="Rebot-B601-Bounce-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_env_cfg:BounceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Bounce-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_env_cfg:BounceEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v5: v4 + full sim2real randomization (spec.BOUNCE_V5): hand drop or launch from the paddle, latency, friction, ...
gym.register(
    id="Rebot-B601-Bounce-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Bounce-v5-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV5EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v6: v5 + stay in the home posture (spec.BOUNCE_V6)
gym.register(
    id="Rebot-B601-Bounce-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v7: v6 + launching a ball that lies still on the face (spec.BOUNCE_V7)
gym.register(
    id="Rebot-B601-Bounce-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV7EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v8: v7 + the ball observation as the real pipeline (camera latency, missing frames, BallEKF prediction) delivers it
gym.register(
    id="Rebot-B601-Bounce-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV8EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v9: v8 + a Kalman-filtered ball estimate (noisy, delayed, partly missing positions -> velocity settles over frames)
gym.register(
    id="Rebot-B601-Bounce-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV9EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v10: v9 + a hidden paddle tilt (joint zero errors the policy cannot read: the true level is unknown on the real arm)
gym.register(
    id="Rebot-B601-Bounce-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV10EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)
