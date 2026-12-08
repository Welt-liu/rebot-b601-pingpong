<p align="right">
  <a href="./README.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-1f6feb?style=for-the-badge"/></a>
  <a href="./README_en.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"/></a>
</p>

# reBot 乒乓球：桌面机械臂上的板球平衡 · 颠球 · 对打

**在 Seeed reBot Arm B601-RS 上实现的 Sim2Real 乒乓球技能：一个 3D 打印球拍、一台 RealSense D435i、在 Isaac Lab 里训练的策略。**

<p align="center">
  <img src="docs/images/banner.png" alt="reBot Ping-Pong" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Robot-reBot%20Arm%20B601--RS-ff7a1a" alt="robot"/>
  <img src="https://img.shields.io/badge/Sim-Isaac%20Lab%203.0%20%7C%20MuJoCo-76b900" alt="sim"/>
  <img src="https://img.shields.io/badge/RL-PPO%20(rsl--rl)-1f6feb" alt="rl"/>
  <img src="https://img.shields.io/badge/Camera-RealSense%20D435i-0071c5" alt="camera"/>
  <img src="https://img.shields.io/badge/Software%20License-Apache--2.0-blue" alt="software license"/>
  <img src="https://img.shields.io/badge/Hardware%20License-CERN--OHL--W--2.0-green" alt="hardware license"/>
  <img src="https://img.shields.io/badge/对打-优化中-yellow" alt="status"/>
</p>

<p align="center">
  <a href="#本地运行"><b>本地运行</b></a> &nbsp;·&nbsp;
  <a href="#项目整体逻辑"><b>项目逻辑</b></a> &nbsp;·&nbsp;
  <a href="#文档索引"><b>文档</b></a> &nbsp;·&nbsp;
  <a href="hardware/README.md"><b>打印文件</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/Seeed-Projects/reBot-DevArm"><b>reBot Arm</b></a>
</p>

---

## 目录

- [简介](#简介)
- [三个 Demo](#三个-demo)
- [项目整体逻辑](#项目整体逻辑)
- [本地运行](#本地运行)
- [场景与相机布置](#场景与相机布置)
- [硬件清单](#硬件清单)
- [安全须知](#安全须知)
- [路线图与状态](#路线图与状态)
- [文档索引](#文档索引)
- [仓库结构](#仓库结构)
- [常见问题](#常见问题)
- [致谢](#致谢) · [许可证](#许可证) · [引用](#引用)

## 简介

用一台 **Seeed reBot Arm B601-RS** 桌面六轴机械臂、一个代替夹爪手指的 **3D 打印一体球拍**、一台放在桌边的 **Intel RealSense D435i**，完成三个乒乓球任务。代码、训练好的策略、打印文件、标定工具和踩过的坑全部开源。

**三个 demo 都可以在普通 Linux 电脑上用 MuJoCo 跑起来，不需要显卡、不需要机械臂**，约十分钟，见[本地运行](#本地运行)。

- **三个 demo 由易到难**：球在拍面上自动居中、连续颠球、把人打来的高吊球送回人手边（优化中）。
- **一套参数，仿真和真机共用**：`source/rebot_lab/spec.py` 是关节、限位、增益、姿态、频率、观测顺序的唯一来源。
- **用机械臂自己标定相机**：球贴在拍面中心，机械臂带着它走约 20 个点，正运动学给出真值 → PnP 求外参（留一法误差中位 **0.48 mm**），工作区里不放任何标记物。
- **训练里放进真机的“毛病”**：延迟、摩擦、零点误差、看不见的拍面倾斜、相机噪声；策略看到的球来自**和真机完全相同的卡尔曼滤波器**。
- **先 sim2sim 再上真机**：每个策略先在 MuJoCo 里**走真机部署的同一套代码**验证。

## 三个 Demo

<table>
<tr>
<td align="center" width="33%"><img src="docs/images/balance_real.png" width="100%"/><br/><b>① 板球平衡</b><br/><sub>真机数据</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_bounce_mujoco.gif" width="100%"/><br/><b>② 颠球</b><br/><sub>MuJoCo，部署代码</sub></td>
<td align="center" width="33%"><img src="docs/images/demo_return_mujoco.gif" width="100%"/><br/><b>③ 对打（优化中）</b><br/><sub>MuJoCo，2× 慢放</sub></td>
</tr>
</table>

<!-- 真机视频：在 GitHub 网页编辑器里打开本 README，把 ≤ 10 MB 的 .mp4（用 tools_docs/make_readme_media.py 生成）
     拖到下面每个 demo 小节里的空行上，GitHub 会上传并插入 https://github.com/user-attachments/assets/... 链接，直接播放。 -->

### ① 板球平衡：经典控制，不需要相机外参

球放在拍面任意位置，自动滚回中心并保持；只动两个手腕关节。
- **原理**：对球的位置做 PID，输出拍面倾角（薄壳球纯滚动 `ë = 0.6·g·δ`）；卡尔曼滤波把发出去的倾角当输入，能把约 40 ms 的延迟预测掉；球的位置用相机射线和拍面平面求交点（静止抖动约 0.15 mm）。
- **免外参**：启动时 J4、J6 各动 3° 再回来，相机直接测出“关节 → 拍面倾斜”的映射。
- **结果**：真机球位置抖动 0.13 mm；MuJoCo 全部扰动叠加 6/6 成功。
- **代码**：`real/balance_ball.py` → `source/rebot_lab/balance.py` · **文档**：[demo1_ball_balance.md](docs/demo1_ball_balance.md)

### ② 颠球：强化学习策略上真机

把球连续颠到拍面上方约 20 cm；从手里放下（10–45 cm）或静止放在拍上都能起颠。
- **原理**：PPO 策略（`bounce_v10`，MLP 256-128-64）以 50 Hz 输出关节位置目标；球的输入来自 **BallEKF**（飞行 / 撞拍 / 在拍上三种模式，拍面位姿来自编码器的历史）。
- **结果**：真机单次连续 60 s（设定上限），约 2.8 次/秒，击球点离中心中位 1.7 cm；MuJoCo 基准 11 种扰动 × 24 个球。
- **代码**：`real/deploy_bounce.py` → `source/rebot_lab/perception/ekf.py`、`source/rebot_lab/policy_io.py` · **文档**：[demo2_ball_bounce.md](docs/demo2_ball_bounce.md)

### ③ 对打（高吊球回球）：还在优化中

人在机械臂正前方 1.0–1.4 m 抛 / 打吊球；拍面后仰约 30°，从下往上把球托回人手边。
- **原理**：PPO 策略 + 三层安全：只打预测轨迹穿过**击球区**的球；会让拍子出**动作区**的关节目标不执行（“墙”）；关节落后指令太多时**看门狗**停机。
- **结果（MuJoCo）**：
  - v3 策略在准备位置附近的来球上 30/30 击中并回到人手边。
  - 当前 v4_explore 策略面对宽得多、带旋转的来球：穿过击球区的球击中 77 %、回到人手边 43 %。
  - 真机第一次真球：10 球 8 次挥拍。
- **正在做**：击球附近的双目配对，按实测来球分布训练 v5。
- **代码**：`real/deploy_return.py` → `source/rebot_lab/perception/return_kf.py` · **文档**：[demo3_table_tennis.md](docs/demo3_table_tennis.md)

## 项目整体逻辑

### 全局

```mermaid
flowchart TB
  SPEC["source/rebot_lab/spec.py<br/>（所有参数的唯一来源）"]
  subgraph TRAIN["1 · 训练（显卡，Isaac Lab）"]
    ENV["tasks/*/…_env_cfg.py<br/>+ mdp/（动作、观测、奖励）"] -->|"scripts/train.py<br/>PPO，4096 个环境"| CKPT["model_*.pt"]
    CKPT -->|"tools/export_actor.py"| POL["deploy/policies/*.onnx / *.npz"]
  end
  subgraph RUN["2 · 运行（MuJoCo 和真机同一套代码）"]
    CAM["tools/ball_stream.py<br/>（相机进程）"] -->|"UDP 9870"| DEP["real/deploy_*.py<br/>real/balance_ball.py"]
    DEP --> DRV["real/drivers.py<br/>--backend mujoco | real"]
  end
  SPEC --> ENV
  SPEC --> DEP
  POL --> DEP
```

- **训练**（Isaac Lab）和**运行**（MuJoCo 或真机）是分开的，只共享 `spec.py`、策略文件和观测处理的 numpy 复刻（`policy_io.py`），所以策略在两边看到的输入完全一样。
- **`--backend mujoco` 和 `--backend real` 跑的是同一个部署脚本**：策略在 MuJoCo 里通过 `real/deploy_*.py` 能跑，真机上剩下的风险就只是物理和相机，不是代码。
- **每个策略走同一条 sim2real 阶梯**：Isaac Lab 训练 → MuJoCo 走部署代码跑基准 → 真机**影子模式**（策略只计算，机械臂不动）→ 真机运行。

### 三个 demo 共用一套框架

| | ① 板球平衡 | ② 颠球 | ③ 对打（优化中） |
|---|---|---|---|
| 控制器 | PID（`balance.py`） | PPO 策略 `bounce_v10` | PPO 策略 `return_lob_v4_explore` |
| 球的估计 | 拍面平面上的卡尔曼滤波 | BallEKF（飞行 + 撞拍 + 在拍上） | 回球卡尔曼滤波（`return_kf.py`） |
| 相机输入 | D435i（白色拍面）或腕部相机 | D435i 红外双目 90 fps | D435i 红外双目 90 fps |
| 需要外参标定 | **不需要** | 需要 + 拍面调平 | 需要 |
| 用到的关节 | J4、J6 | J1–J6 | J1–J6，限制在安全区内 |
| 入口脚本 | `real/balance_ball.py` | `real/deploy_bounce.py` | `real/deploy_return.py` |

### 运行时：两个进程 + 一个 50 Hz 循环

```mermaid
sequenceDiagram
  participant C as 相机进程<br/>tools/ball_stream.py
  participant D as 控制进程<br/>real/deploy_*.py
  participant M as 电机 / MuJoCo<br/>real/drivers.py
  C->>D: UDP JSON {t, ball_base, ray, n}<br/>（底座系里的球 + 曝光时刻）
  loop 每 20 ms（50 Hz）
    D->>D: EKF：用新测量更新，预测到“现在”
    D->>D: 观测（policy_io.py）→ 策略（.npz，纯 numpy）
    D->>D: EMA + 限速 + 安全检查
    D->>M: 关节目标
  end
  loop 每 5 ms（200 Hz）
    M->>M: 每个电机 MIT 模式 PD（CAN 1 Mbps）
  end
```

相机进程只负责把每一帧变成**机器人底座系里的一个 3D 点**（带曝光时间戳），完全不知道策略的存在；任何能发同样 JSON 的相机都能替换它。

### 从哪里开始读代码

| 想了解… | 读这里 |
|---|---|
| 所有参数（关节、增益、姿态、各任务版本） | `source/rebot_lab/spec.py` |
| 颠球任务（观测、奖励、随机化） | `source/rebot_lab/tasks/bounce/bounce_env_cfg.py`、`source/rebot_lab/mdp/` |
| 真机怎么复刻 Isaac Lab 的观测 / 动作 | `source/rebot_lab/policy_io.py` |
| 一次部署的完整流程 | `real/deploy_bounce.py`（从 `main()` 开始） |
| 球的滤波器 | `source/rebot_lab/perception/ekf.py`（颠球）、`return_kf.py`（对打） |
| 相机怎么找球 | `tools/ball_stream.py`、`source/rebot_lab/perception/stereo_finder.py` |
| MuJoCo 和真机怎么切换 | `real/drivers.py`（两个后端同一接口） |
| 用机械臂标定相机 | `real/calibrate_cams.py` |

## 本地运行

| 级别 | 能做什么 | 需要什么 |
|---|---|---|
| **1 · MuJoCo** | 三个 demo 全部在仿真里跑，走真机部署代码 | Linux 电脑，Python 3.10–3.11；不需要显卡和机械臂 |
| **2 · 训练** | 在 Isaac Lab 里训练、观看策略 | NVIDIA RTX 显卡，Isaac Sim 6.2 + Isaac Lab 3.0 |
| **3 · 真机** | 真的跑起来 | reBot Arm B601-RS、D435i、打印的球拍、USB-CAN |

> 级别 1 在 Ubuntu 22.04 上从零验证过（全新 clone + 空的虚拟环境）；其他系统没测过。

### 级别 1 · 在 MuJoCo 里跑三个 demo（不需要显卡和机械臂）

**第 1 步 · 获取本仓库和它需要的两个官方仓库**

```bash
git clone https://github.com/Yakamoz-27/rebot-b601-pingpong.git
cd rebot-b601-pingpong
mkdir -p external
git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py      # URDF + 电机 SDK
git clone --depth 1 https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS.git  external/ReBot_Arm_DigitalTwin_RS  # MuJoCo 模型
```

**第 2 步 · 建 Python 环境**

```bash
python3 -m venv .venv && source .venv/bin/activate        # 或：conda create -n rebot_real python=3.11
pip install numpy pyyaml mujoco opencv-python
```

**第 3 步 · Demo ① 板球平衡**

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
```

球随机放在拍面上，传感器延迟、噪声、关节误差都打开。预期输出（数字会略有不同）：

```text
ball on the paddle at (+2.9, +1.0) cm -> balancing
   -> ok: start 28 mm, settled (<1 cm) after 0.70 s, mean offset over the last 1 s 1.0 mm
...
3 episodes: 3 kept on the paddle, settle time (to < 1 cm) median ..., final offset median ... mm
```

**第 4 步 · Demo ② 颠球**

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
```

从 15–40 cm 放 5 个球，每个颠 30 s（总共约一分钟）。预期输出：

```text
ball 5: dropped from 29 cm
  30.0 s, 89 hits, apex 19.9 +- 0.4 cm -> time

5 balls: 100% lasted 30 s, mean 30.0 s, 89.0 hits per ball
```

**第 5 步 · Demo ③ 对打**

对打的仿真需要一份相机位姿（模拟 D435i 能看到哪一段飞行），先用示例：

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes
```

10 个吊球从机械臂前方随机位置打过来，逐个打印结果。当前（优化中）策略的预期汇总：

```text
10 balls: hit 60%, returned to the player (score > 0.5) 30%, ...
v4 played (path through the hit zone): 8 balls: hit 75%, returned 38%, ...
v4 motion-zone aborts: 0, targets stopped by the wall: ..., safety stops: 0
```

出现 `skipped (path outside the hit zone)` 是正常的：安全规则只打穿过击球区的球。想对比之前在窄来球分布上训练的 v3（预期击中、回球都接近 100 %），换成 `--policy deploy/policies/return_lob_v3_safe_it2998.npz`。

**看画面**：三条命令都可以加 `--viewer` 打开 MuJoCo 窗口（实时运行）；对打还可以用 `--video logs/return.mp4` 直接录成 MP4。
**日志**：每次运行都会在 `logs/balance/`、`logs/bounce/` 或 `logs/return/` 写一个 CSV。
**更多**：`python tools/bounce_benchmark.py deploy/policies/bounce_v10_it7996.npz --repeats 3` 跑完整的颠球鲁棒性基准（11 种条件，比较久）。

### 级别 2 · 在 Isaac Lab 里训练（NVIDIA 显卡）

```bash
conda create -n env_isaaclab3 python=3.12 -y && conda activate env_isaaclab3
pip install --upgrade pip
pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab3
cd ~/IsaacLab3 && ./isaaclab.sh -i 'rl[rsl-rl],visualizer[kit]' && cd -
```

`il.sh` 用 Isaac Lab 的 Python 运行脚本（默认 `~/miniforge3/envs/env_isaaclab3` 和 `~/IsaacLab3`，路径不同时设置 `ISAACLAB_ENV` / `ISAACLAB_DIR`）。第一次打开 Isaac 窗口要编译 RTX 着色器，需要等几分钟。

```bash
# 训练（已注册的任务：Rebot-B601-Reach-v0、Rebot-B601-Bounce-v0 … v10、Rebot-B601-Return-v0 / v4 等）
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
bash il.sh -m tensorboard.main --logdir logs/rsl_rl/rebot_b601_bounce
# 观看训练好的策略
bash il.sh scripts/watch_bounce.py --viz kit --onnx deploy/policies/bounce_v10_it7996.onnx
# 导出成 .onnx + .npz（需要 torch，在 env_isaaclab3 里运行）
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_1999.pt deploy/policies/my_bounce_v10
# 然后和级别 1 一样在 MuJoCo 里测试（在级别 1 的环境里）
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/my_bounce_v10.npz --yes
```

训练过程、奖励、随机化和版本演进见 [docs/05_training.md](docs/05_training.md)。策略文件名里要保留版本号，部署脚本按名字选对应的参数。

### 级别 3 · 真机

在级别 1 的环境里再装真机依赖（电机 SDK 要求 Python < 3.12）：

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100     # 每次开机 / 重插 USB-CAN 之后
```

第一次上真机，按顺序：

1. **球拍**：打印并安装（[hardware/README.md](hardware/README.md)）。
2. **相机**：把 D435i 放在机械臂旁边（[docs/02](docs/02_scene_and_cameras.md)）。
3. **标定**：用机械臂标外参，`python real/calibrate_cams.py`（[docs/03](docs/03_calibration.md)）。
4. **拍面调平**：`python real/goto_pose.py --backend real --target bounce --level-check`，然后 `python tools/apply_level_check.py`。

之后用两个终端：**A = 相机**（一直开着），**B = 机械臂**。新策略一律先跑影子模式，手放在急停旁边。

| Demo | 终端 A（相机） | 终端 B（机械臂） |
|---|---|---|
| ① 板球平衡 | `python tools/d435_ball_tracker.py --udp 127.0.0.1:9870` | `python real/balance_ball.py --backend real` |
| ② 颠球 | `python tools/ball_stream.py --show` | `python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow` → 再去掉 `--mode shadow` |
| ③ 对打（优化中） | `python tools/ball_stream.py --show --volume return` | `python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow`（或 `--phantom`：虚拟来球，不需要相机） |

注意：
- 颠球时，`ball_stream.py` 开始的 3 s 拍子上不要有球、手不要在画面里（它在记录空场景）。
- 板球平衡的跟踪器要找**白色**拍面：贴了黑片就先揭下，或者用腕部相机（`--ball-source wrist`）。
- 断电、相机被碰、换拍子之后见[故障恢复](docs/troubleshooting.md)。

## 场景与相机布置

![场景布置](docs/images/scene_layout.png)

图中所有位置都是**真实的**：机械臂姿态由 URDF 正运动学算出，相机位姿是外参标定的结果。

| 物体 | 位置（机械臂底座坐标系，m） | 说明 |
|---|---|---|
| 拍面中心（颠球 / 平衡初始姿态） | (0.44, 0.00, 0.36) | 拍面水平朝上 |
| 拍面中心（对打准备姿态） | (0.45, 0.10, 0.35) | 拍面朝人后仰 30° |
| **D435i 左红外相机** | (0.53, −0.77, 0.51) | 在机械臂**右前方侧放**、横放、几乎水平，朝 +y 看；到拍面中心 0.79 m |
| 顶部相机（可选） | (0.54, −0.04, 1.28) | 从上往下看 |
| 人（对打） | x 1.0–1.4，y −0.3–0.4 | 站在机械臂正前方 |

**为什么这样放**（详细原理和建议见 [docs/02](docs/02_scene_and_cameras.md)）：

1. 双目测距的误差**沿视线方向最大**（∝ 距离²），垂直视线方向很小。视线沿机器人 y 方向，于是**高度 z 和前后 x 由画面里的位置给出**（1–3 mm），只有 y 靠深度（约 10–17 mm）。
2. 近乎**平视**拍面高度：颠球的整个竖直空间和吊球的下落段都在画面里，不被机械臂挡住。
3. **看得早 vs 看得准**：深度噪声按距离平方变大，0.75–0.8 m 能覆盖吊球的整段飞行（0.3–0.6 s）。
4. **不放标记物**：相机以机械臂和桌面为参照摆放，精确位姿一律由机械臂标定给出，被碰了能自动检测 / 引导摆回。

![双目原理](docs/images/stereo_principle.png)

## 硬件清单

| 类别 | 型号 / 规格 | 数量 | 说明 |
|---|---|---|---|
| 机械臂 | Seeed reBot Arm B601-RS（6 轴 + 夹爪，RobStride 电机：J1–J3 RS-06，J4–J6 RS-00） | 1 | MIT 模式，USB-CAN 1 Mbps；[Seeed wiki 快速上手](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/) |
| 主相机 | Intel RealSense D435i | 1 | 用左右**红外**（全局快门，90 fps）；彩色只在标定时用 |
| 顶部相机（可选） | 5MP USB 相机，30 fps | 1 | 俯视，交叉验证用 |
| 腕部相机（可选） | 720P USB 相机，30 fps | 1 | 和拍子刚性连接，只在板球平衡里用 |
| 球拍 | 3D 打印一体件 `paddle_tcp`（Ø150 mm，PLA，约 99 g） | 1 | 装在夹爪的两个 TCP 底座之间，见 [hardware/](hardware/README.md) |
| 拍面贴片 | 3D 打印哑光黑薄片 `face_sheet_D149_T0.8`（Ø149 × 0.8 mm） | 1 | 让球更好分割 |
| 标定探针（可选） | 3D 打印 `ball_probe_tcp` + 一个真乒乓球 | 1 | 也可以直接把球用胶带贴在拍面中心 |
| 五金 | M2.5×12 内六角 + M2.5 螺母 + 平垫圈 | 各 4 | 和官方 XYZ 坐标轴工具同一套 |
| 乒乓球 | ITTF 40+ 三星球，**橙色** | 1 盒 | 不要用打印的球 |
| 灯光 | 明亮的白光 LED；红外需要卤素灯 / 自然光 | — | 详见[灯光和背景](docs/02_scene_and_cameras.md#4-灯光和背景) |
| 标定板（可选） | ChArUco A4（`hardware/calibration/charuco_A4.pdf`） | 1 | 只有顶部相机内参需要 |

## 安全须知

> [!WARNING]
> 颠球和对打策略会让机械臂**快速运动**（关节最高 6 rad/s）。机械臂够得着的范围内不要有人和物品，**手放在急停旁边**。新策略一律先跑**影子模式**（`--mode shadow`），不要关看门狗。每次连续颠球不要太久（J3 会发热）。使用本项目的风险由使用者自行承担。

## 路线图与状态

| 项 | 状态 | 说明 |
|---|---|---|
| Reach（入门） | 完成 | 打通“训练 → 导出 → MuJoCo → 真机” |
| ① 板球平衡 | 完成 | 真机 |
| ② 颠球 | 完成 | 真机策略 v10 |
| 机械臂标定相机、拍面调平、相机被碰检测 | 完成 | [docs/03](docs/03_calibration.md) |
| ③ 对打：安全区、看门狗、虚拟来球测试、第一次真球 | 完成 | 策略 v4_explore |
| ③ 对打：击球附近的双目配对、按实测来球分布训练 v5、真机稳定回球 | 进行中 | [demo 3 待办](docs/demo3_table_tennis.md) |
| 详细文档的英文版 | 计划中 | 欢迎贡献 |

## 文档索引

| 文档 | 内容 |
|---|---|
| [01 硬件与装配](docs/01_hardware.md) | 机械臂、相机、CAN、球拍安装、夹爪锁定、质量参数 |
| [02 场景与相机布置](docs/02_scene_and_cameras.md) | **布置图、双目原理、摆放建议、相机参数、灯光** |
| [03 相机标定](docs/03_calibration.md) | 内参、用机械臂标定外参、拍面调平、相机被碰检测 |
| [04 视觉检测与 EKF](docs/04_vision_and_ekf.md) | 红外双目找球、三角测量、延迟、BallEKF、回球滤波器 |
| [05 训练与 Sim2Real](docs/05_training.md) | Isaac Lab 环境、PPO、观测 / 动作 / 奖励、随机化、版本演进 |
| [Demo 1 板球平衡](docs/demo1_ball_balance.md) | 原理、免外参标定、结果、运行 |
| [Demo 2 颠球](docs/demo2_ball_bounce.md) | v0→v10、鲁棒性基准、真机流程 |
| [Demo 3 对打（优化中）](docs/demo3_table_tennis.md) | 安全区、第一次真球、下一步 |
| [故障恢复](docs/troubleshooting.md) | 断电、相机被碰、换拍子 |
| [3D 打印文件](hardware/README.md) | STL / STEP / 3MF、打印参数、装配 |
| [已训练的策略](deploy/policies/README.md) | 每个文件是什么 |

## 仓库结构

```
rebot-b601-pingpong/
├── source/rebot_lab/          核心 Python 包（仿真和真机共用）
│   ├── spec.py                  唯一的参数来源
│   ├── tasks/                   Isaac Lab 环境 + PPO 配置（gym 注册名 Rebot-B601-*）
│   ├── mdp/                     动作（延迟 EMA）、观测、奖励
│   ├── perception/              BallEKF（ekf.py）、回球滤波器（return_kf.py）、双目找球
│   ├── balance.py               板球平衡控制律 + 滤波器（纯 numpy）
│   └── policy_io.py             真机侧对 Isaac Lab 观测 / 动作处理的 numpy 复刻
├── scripts/                   在 Isaac Lab 里运行：train / play / watch / eval / sysid
├── real/                      在普通电脑上运行：驱动（MuJoCo / 真机）、三个 demo、标定
├── tools/                     相机流、标定、分析、基准、导出（不需要 Isaac Lab）
├── tools_docs/                文档用的图、横幅、README 视频处理
├── assets/b601_rs/            训练用 URDF 和网格
├── deploy/policies/           已训练好的策略（.onnx / .npz / .pt）
├── hardware/                  球拍、探针、底座的 CAD 脚本和打印文件（CERN-OHL-W-2.0）
├── config/calib_example/      示例相机外参（对打的 MuJoCo / 训练用）
├── docs/                      文档和图片
└── external/                  需要自己 clone 的官方仓库（不在本仓库里）
```

**改参数的唯一规则**：只改 `source/rebot_lab/spec.py`，然后 `python3 tools/make_urdf.py --task bounce`（或 `return`），最后重新训练。

## 常见问题

<details>
<summary><b>程序停住不动 / 打印 “[type yes]”</b></summary>

每次机械臂动作前都要确认。MuJoCo 里加 `--yes`；真机上请有意识地输入 `yes`。
</details>

<details>
<summary><b><code>ModuleNotFoundError: No module named 'cv2'</code></b></summary>

`pip install opencv-python`。即使只跑 MuJoCo，感知模块也会导入 OpenCV。
</details>

<details>
<summary><b>跑对打时 <code>FileNotFoundError: … logs/calib/cams_to_base.json</code></b></summary>

对打需要一份相机位姿：用示例（`cp config/calib_example/cams_to_base.json logs/calib/`），或者标定你自己的相机。
</details>

<details>
<summary><b>找不到 MuJoCo 模型或 URDF</b></summary>

按级别 1 第 1 步，把两个官方仓库 clone 到 `external/`，文件夹名要完全一致。
</details>

<details>
<summary><b>相机挪了 / 换了拍子，要重新训练吗？</b></summary>

颠球不用：重新标定、重新调平就行（见[故障恢复](docs/troubleshooting.md)）。对打的训练会模拟相机视野，相机换位置后从当前模型接着训一段。
</details>

<details>
<summary><b>能换别的相机吗？</b></summary>

能，只要它能以 ≥ 60 fps、低延迟给出机器人底座系里球的 3D 位置和时间戳，按 `tools/ball_stream.py` 的格式 `{"t", "ball_base", "ray", "n"}` 发到 UDP 9870。最好是全局快门。
</details>

<details>
<summary><b>真机上一个球都认不出来</b></summary>

红外太暗：加卤素灯（灯管在画面外），或调大 `tools/ball_stream.py` 的 `--exposure` / `--gain`。
</details>

<details>
<summary><b>B601-DM 版本能用吗？</b></summary>

没测试过。电机、增益和 URDF 都不同：需要在 `real/drivers.py` 里加 DM 后端、改 `spec.py`、重新生成 URDF 并重新训练。
</details>

## 致谢

- [Seeed Studio reBot Arm](https://github.com/Seeed-Projects/reBot-DevArm)：机械臂；[reBotArm_control_py](https://github.com/Seeed-Projects/reBotArm_control_py)（电机 SDK、URDF）；[reBot-Isaacsim](https://github.com/Seeed-Projects/reBot-Isaacsim)；官方柔性夹爪底座模型（`hardware/vendor/`）。
- [ReBot_Arm_DigitalTwin_RS](https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS)：RS 版 MuJoCo 模型。
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[rsl-rl](https://github.com/leggedrobotics/rsl_rl)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[librealsense](https://github.com/IntelRealSense/librealsense)。

## 许可证

| 部分 | 许可证 |
|---|---|
| 软件（`hardware/` 和第三方文件以外的全部内容） | [Apache-2.0](LICENSE) |
| `hardware/` 里的硬件设计文件（CAD 脚本、STL / STEP / 3MF） | [CERN-OHL-W-2.0](hardware/LICENSE) |
| 第三方文件（`hardware/vendor/`、`assets/b601_rs/` 里来自 Seeed URDF 的网格） | CERN-OHL-W-2.0（来自 Seeed reBot-DevArm），见 [NOTICE](NOTICE) |

和 Seeed 官方 [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm) 的划分方式一致。本项目是社区项目，不是 Seeed Studio 官方产品。

## 引用

```bibtex
@misc{rebot_pingpong_2026,
  title        = {reBot Ping-Pong: Ball Balancing, Bouncing and Rally on the reBot Arm B601-RS},
  author       = {Yakamoz-27},
  year         = {2026},
  howpublished = {\url{https://github.com/Yakamoz-27/rebot-b601-pingpong}}
}
```

问题反馈：[GitHub Issues](https://github.com/Yakamoz-27/rebot-b601-pingpong/issues)；分享你的场景和视频：[Discussions](https://github.com/Yakamoz-27/rebot-b601-pingpong/discussions)。
