"""Run Isaac Lab's own rsl_rl training / play entry point with this project's tasks registered.

We do not copy Isaac Lab's scripts: we register our gym ids, then call the original entry point. That way
an Isaac Lab upgrade does not require touching this project.

  * Isaac Lab 3.0: the unified CLI (isaaclab_rl.entrypoints) with --rl_library rsl_rl.
  * Isaac Lab 2.3: <IsaacLab>/scripts/reinforcement_learning/rsl_rl/{train,play}.py.
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_unified(script_name: str) -> None:
    from isaaclab_rl.entrypoints import run_play_cli, run_train_cli

    fn = {"train.py": run_train_cli, "play.py": run_play_cli}[script_name]
    argv = sys.argv[1:]
    if "--rl_library" not in argv:
        argv = ["--rl_library", "rsl_rl", *argv]
    raise SystemExit(fn(argv))


def run(script_name: str) -> None:
    # 【注】① 把 source/ 加进搜索路径，再 import rebot_lab.tasks：这会执行各任务包 __init__.py 里的 gym.register(...)，
    #       把 "Rebot-B601-Bounce-v10" 这样的任务名登记到 gymnasium，Isaac Lab 之后就能按 --task 找到配置。
    sys.path.insert(0, str(ROOT / "source"))
    import rebot_lab.tasks  # noqa: F401  (gym.register only, no isaaclab import)

    # 【注】② Isaac Lab 3.0（本机用的版本）走这里，调用官方统一入口 run_train_cli / run_play_cli。之后全在 Isaac Lab 里：
    #       按 --task 查到注册信息 → 实例化环境配置（env_cfg_entry_point）和 PPO 配置（rsl_rl_cfg_entry_point）
    #       → 应用命令行覆盖 → 启动 Isaac Sim、创建 num_envs 个并行环境 → rsl-rl 的 OnPolicyRunner 循环“采样 → PPO 更新”。
    #       _run_unified 结束时会 SystemExit，下面的代码不会再执行。
    if importlib.util.find_spec("isaaclab_rl.entrypoints") is not None:
        _run_unified(script_name)

    # 【注】③ 以下是 Isaac Lab 2.3 的旧路径：找到 <IsaacLab>/scripts/reinforcement_learning/rsl_rl/train.py 直接运行。
    candidates: list[Path] = []
    if os.environ.get("ISAACLAB_PATH"):
        candidates.append(Path(os.environ["ISAACLAB_PATH"]))
    found = importlib.util.find_spec("isaaclab")
    if found is not None and found.origin:
        # <IsaacLab>/source/isaaclab/isaaclab/__init__.py -> <IsaacLab>
        candidates.append(Path(found.origin).resolve().parents[3])

    for root in candidates:
        script = root / "scripts" / "reinforcement_learning" / "rsl_rl" / script_name
        if script.exists():
            break
    else:
        raise SystemExit(
            f"Could not find Isaac Lab's rsl_rl/{script_name}. Run through <IsaacLab>/isaaclab.sh -p, "
            "or export ISAACLAB_PATH=<path to your IsaacLab checkout>."
        )

    sys.path.insert(0, str(script.parent))  # Isaac Lab scripts `import cli_args` from their own folder
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
