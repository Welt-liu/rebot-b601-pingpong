# Scratch 120 的训练与离线复核

Scratch 120 在 **Isaac Lab 3 / PhysX** 中从随机权重训练，第 120 次更新导出。MuJoCo 用于筛选和跨引擎复核。只想看效果时，直接用 [冻结策略](../deploy/policies/scratch120_20261220/scratch.npz) 跑下文的单球复核即可。这里所有命令都在项目根目录执行，不接机械臂、相机或串口。

## 输入和环境

- 使用本分支 DM URDF、网格及 [双惯量参数](../deploy/policies/scratch120_20261220/parameters.json)。[closed_loop.py](../tools/dm_identify/closed_loop.py) 保留仿真初始姿态、编码器偏置和六轴 PD 的数值，校验 URDF、参数和原版策略。仿真常数不可当作其他机器的标定结果。
- [profile.npz](../tools/dm_scratch/profile.npz) 只含采样周期、时延样本、三维残差、近拍面漏检区间和仿真视点。虚拟相机根据当下的仿真球生成观测，不读取个人相机外参、原始图像或历史球轨迹。
- [训练入口](../tools/dm_scratch/train.py) 同时训练两个分支。Scratch 随机初始化，Transfer 使用原作者的 `deploy/policies/bounce_dm_v1_it9995.pt` 初始化。程序还用同名 `.npz` 检查导出及评估基线。仅跑 MuJoCo 单球无需这两个原版权重。
- 下表列出 Linux 上使用的环境。将命令中的三个 Python 路径改成各自解释器的实际位置。已有相应环境可复用。USD 转换器与训练环境分开安装。

| 解释器 | 用途 | 原运行环境 |
|---|---|---|
| M | MuJoCo 复核、筛选 | Python 3.11、MuJoCo 3.13.0、NumPy 2.4.6、OpenCV 5.1、g++ 13 与 OpenMP。绘图另用 Matplotlib 3.11.2 |
| P | PPO、Isaac 复核 | Python 3.12、Isaac Lab 3.0.0、ovphysx 0.6.4.72118723、PyTorch 2.11.0、NumPy 2.2.6、Numba 0.68.1、CUDA GPU |
| C | 仅首次生成 USD | Python 3.12、isaacsim-asset-isolated 和 isaacsim-robot-schema 6.2.0.0、urdf-usd-converter 0.3.2 |

## 先复核冻结模型

```bash
export REBOT_ARM=dm OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=tools/dm_scratch
M="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/tools/dm_identify:$PWD/source:$PWD/tools:$PWD/$S:$PWD/real"
OUT="logs/dm/review_$(date +%Y%m%d_%H%M%S)"
ACTOR=deploy/policies/scratch120_20261220/scratch.npz
"$M" -B "$S/test_holdout.py"
"$M" -B "$S/holdout.py" --seed 809173 --balls 1 --jobs 1 --target-cm 17 \
  --policies "scratch=$ACTOR" --output "$OUT/one"
```

首次启动会在临时目录编译 [MuJoCo 子步循环](../tools/dm_identify/closed_mj.cc)。程序用虚拟驱动和仿真时钟调用部署版的 `Bouncer.episode` 和编码器 EKF。查看 `episodes.csv`、`hits.csv` 和 `summary.csv`。本次交付检查的单球结果为 12 秒、连续 36 击、平均顶点 17.03 cm。单球仅用于核对环境和代码能否跑通。

若要复核双引擎，沿用上面的变量。首次调用转换器前确认 `logs/dm/isaac_dm` 不存在。后续运行复用已有缓存，校验不一致时先核对模型及网格。

```bash
P="$PWD/.venv-isaac/bin/python"
C="$PWD/.venv-import/bin/python"
export NUMBA_CACHE_DIR="$PWD/logs/dm/numba_ppo"
"$C" -B tools/dm_identify/dm_usd.py  # 只执行一次
BASE=deploy/policies/bounce_dm_v1_it9995.npz
"$P" -B "$S/isaac_check.py" --seed 809173 --balls 64 --target-cm 17 \
  --policies "base=$BASE" "scratch=$ACTOR" --output "$OUT/isaac"
"$M" -B "$S/holdout.py" --seed 809173 --balls 64 --jobs 5 --target-cm 17 \
  --policies "base=$BASE" "scratch=$ACTOR" --output "$OUT/mujoco"
```

## 重新训练

使用独立输出目录，保留冻结权重。先完成环境设置和 USD 转换。相机测试与训练隔离 Numba 缓存。

```bash
NUMBA_CACHE_DIR="$PWD/logs/dm/numba_test" "$P" -B "$S/test_camera.py"
"$P" -B "$S/test_learner.py"
RUN="logs/dm/train_$(date +%Y%m%d_%H%M%S)"
"$P" -Bu "$S/train.py" --envs 1024 --updates 144 --rollout 24 --save-every 12 \
  --seed 636127 --target-cm 17 --output "$RUN"
"$M" -B "$S/screen.py" "$RUN"
"$M" -B "$S/final_check.py" "$RUN" --isaac-python "$P" --balls 64 --jobs 5
"$M" -B "$S/report.py" "$RUN"
```

每个分支有 1024 个环境，共 2048 个。策略 50 Hz，伺服 200 Hz，物理 2000 Hz。每 24 步更新一次，未结束的回合继续运行，最长 600 个主动动作。首轮训练在第 72 次更新后遇到 Numba 缓存冲突，从检查点恢复网络、优化器和采样器，重新初始化了仿真回合。此处命令连续运行，不能保证得到逐位相同的权重。历史配置中的文件散列对应当时的完整工作区，交付版已去掉对历史记录和其他仓库的路径依赖。

- [arena.py](../tools/dm_scratch/arena.py) 与 [task.py](../tools/dm_scratch/task.py) 使用 J2、J3 双惯量模型。J2 连杆行程为 0–3.14 rad，动作窗口为 0.24–1.44 rad。拍面目标高度 17 cm，Isaac 接触恢复系数 0.75，训练后期在 0.685–0.815 范围随机化反弹。MuJoCo 使用自己的接触参数，编码器 EKF 仍使用 0.82。
- 每 36 轮切换一次难度，从中心落球逐步加入偏心落球、不同起拍时刻、动力学散布及视觉误差。最后一阶段新回合全部使用 [批量视觉和 EKF](../tools/dm_scratch/camera.py)。[learner.py](../tools/dm_scratch/learner.py) 保留 24 维输入和 6 维动作，奖励兼顾连续击球、居中、高度、动作变化和限幅前名义力矩需求。
- 每 12 轮用种子 270593 的 16 球筛选，保存到 `selection.json`。独立测试用种子 809173，每组 64 球，成功要求主动段满 12 秒且至少连续 20 次有效击球。每个引擎内各策略使用配对条件。引擎间接触求解、曝光插值和噪声随机流有差异。历史评估还包括继承与末轮权重，改变并行批次可能影响数值结果。

| 历史独立测试 | 作者 DM v1 | Scratch 120 |
|---|---:|---:|
| Isaac Lab | 22/64 | 30/64 |
| MuJoCo | 17/64 | 62/64 |

Scratch 120 在上述两组仿真的 200 Hz 主动采样中，六轴名义力矩均未超过模型参考值。这是选择它的重要依据。不能据此推断实机限流行为或实机成功率。本包未包括原始辨识记录、全量中间检查点或生成的 USD。
