#!/usr/bin/env python3
"""Train with RSL-RL PPO. Run from the project root so logs land in ./logs:

    bash il.sh scripts/train.py --task Rebot-B601-Reach-v0

All of Isaac Lab's train.py options work (--num_envs, --max_iterations, --resume, --video ...).
"""

# 【注】这个文件本身不做事，只是把命令行参数原样交给 Isaac Lab 自带的训练脚本（见 _isaaclab_runner.py）。
# 常用参数：
#   --task Rebot-B601-Bounce-v10     任务名（所有颠球任务名在 source/rebot_lab/tasks/bounce/__init__.py）
#   --num_envs 4096                  并行环境数（默认 4096，显存不够时调小）
#   --max_iterations 2000            训练多少轮（每轮 = 每个环境采 24 步 + 一次 PPO 更新）
#   --run_name v11_test              给这次训练起名，日志目录名会带上它
#   --resume --load_run <目录名> --checkpoint model_5997.pt   从已有模型接着训（v8→v9→v10 都是这样接着训的）
#   env.rewards.hit.weight=30        放在命令最后，用 Hydra 语法临时覆盖环境配置里的任意字段
# 输出：logs/rsl_rl/rebot_b601_bounce/<日期时间>_<run_name>/model_<轮数>.pt 和 TensorBoard 日志，
#       params/env.yaml、params/agent.yaml 是这次训练实际用的完整配置。
from _isaaclab_runner import run

run("train.py")
