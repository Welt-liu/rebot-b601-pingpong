# B601-DM 指南

[English](en/dm_guide.md) | **中文**

[README](../README_zh.md) · [B601-RS](rs_guide.md) · **B601-DM**

B601-DM 用的是达妙电机（J1–J3 DM-4340P，J4–J6 DM-4310），走 USB-CAN 串口桥 `/dev/ttyACM0`。它和 RS 共用代码：每个终端（包括跑 MuJoCo 的）都要先 `export REBOT_ARM=dm`，否则脚本会把机械臂当成 `can0` 上的 RS。

DM 上真机跑的是颠球策略 **Scratch 120**。2026-12-18 实机最长一球 106 秒、295 击，由操作者结束。板球平衡也支持（MuJoCo 里验证过），对打和 Reach 会直接拒绝运行。本页把 DM 从头到尾的路径串起来，每一步的细节在各篇中文文档里。

<!-- DM 真机视频：在 GitHub 网页编辑器里打开本页，把 ≤ 10 MB 的 .mp4 拖到这条注释下面的空行。 -->

## 目录

- [整条路径一览](#整条路径一览)
- [1. 把代码移植到 DM](#1-把代码移植到-dm)
- [2. 实测机械臂和相机](#2-实测机械臂和相机)
- [3. 在 Isaac Lab 里训练 Scratch 120](#3-在-isaac-lab-里训练-scratch-120)
- [4. 筛选和交叉验证](#4-筛选和交叉验证)
- [5. 冻结权重](#5-冻结权重)
- [6. 上真机](#6-上真机)
- [7. 实机结果](#7-实机结果)
- [DM 文档](#dm-文档)

## 整条路径一览

Scratch 120 不是把 RS 的策略搬过来改改。先实测 DM 自己的动力学，再在这套动力学上、连同模拟的相机一起，从随机权重开始训练，在第二个物理引擎里也站得住之后才上真机。

```mermaid
flowchart LR
  P["1 · 移植<br/>REBOT_ARM=dm"] --> M["2 · 实测<br/>J2/J3 双惯量<br/>相机误差"]
  M --> T["3 · 训练<br/>Isaac Lab PPO<br/>从随机权重开始"]
  T --> S["4 · 筛选<br/>MuJoCo 筛选<br/>两个引擎留出测试"]
  S --> F["5 · 冻结<br/>scratch120_20261220"]
  F --> R["6 · 上真机<br/>影子、单球、连续"]
```

| 步骤 | 做什么 | 主要文件 | 产出 |
|---|---|---|---|
| 1. 移植 | `REBOT_ARM=dm` 切换 DM 的 URDF、连杆长度、关节方向、力矩和 kd 上限、串口总线 | `source/rebot_lab/spec.py`、`real/drivers.py`、`real/config/rebotarm_dm_arm_only.yaml`、`assets/b601_dm/` | RS 的代码能在 DM 上跑，先在 MuJoCo 里 |
| 2. 实测 | 用一段真机伺服记录拟合 14 个动力学参数；从真机录像实测相机延迟和误差 | `deploy/policies/scratch120_20261220/parameters.json`、`source/rebot_lab/dm_two_mass.py`、`tools/dm_scratch/profile.npz` | 仿真里的 DM 机械臂和仿真相机 |
| 3. 训练 | Isaac Lab 3 / PhysX 里跑 PPO，144 次更新，相机和球的滤波器都在回路里 | `tools/dm_scratch/train.py`、`arena.py`、`task.py`、`camera.py`、`learner.py` | 每 12 次更新存一个检查点 |
| 4. 筛选 | 训练中在 MuJoCo 里筛选，训练后在 Isaac Lab 和 MuJoCo 里做留出测试 | `tools/dm_scratch/screen.py`、`holdout.py`、`isaac_check.py`、`final_check.py` | 选定第 120 次更新 |
| 5. 冻结 | 权重、配置和校验和放进一个目录 | `deploy/policies/scratch120_20261220/` | `scratch.npz` 和 `SHA256SUMS` |
| 6. 上真机 | 打补丁的 MotorBridge、机械臂检查、眼在手外标定，然后影子、单球、连续 | `tools/dm_ball.sh`、`real/deploy_bounce.py`、`real/dm_monitored.py`、`tools/ball_stream.py` | 2026-12-18 的实机记录 |

在自己的 DM 上跑仓库里的策略，只需要第 1 步和第 6 步。第 2 到 5 步是这个策略怎么做出来的。第 3 到 5 步可以用本仓库重跑；第 2 步只有结果在仓库里，拟合脚本和原始记录没有附带。

## 1. 把代码移植到 DM

和机型有关的东西都由 `spec.py` 里的 `REBOT_ARM` 决定，其余就是 RS 的代码。

| | B601-RS | B601-DM | 代码里 |
|---|---|---|---|
| 电机 | J1–3 RS-06（36 Nm），J4–6 RS-00（14 Nm） | J1–3 DM-4340P（27 Nm），J4–6 DM-4310（7 Nm） | `spec.EFFORT_LIMIT` |
| 总线 | SocketCAN `can0` | USB-CAN 串口桥 `/dev/ttyACM0` | `real/config/rebotarm_dm_arm_only.yaml` |
| 关节方向 | | 六个关节都反向 | 关节角一律沿用 RS 的约定，驱动里乘 `spec.JOINT_SIGN` |
| 连杆 | 大臂 236 mm，小臂 228 mm | 大臂 264 mm，小臂 243 mm | `assets/b601_dm/urdf/b601_dm_bounce.urdf` |
| MIT kd（默认） | `[3, 10, 10, 5, 4, 4]` | `[3, 5, 5, 5, 4, 4]`，达妙 MIT 帧里 kd 只有 0–5 | 驱动发送前再限一次 |
| 末端坐标系 | `gripper_end` | `end_link` | `spec.EE_LINK` |

只做移植，RS 的策略（`bounce_v10_it7996`，球的观测平移到 DM 拍面）和 `bounce_dm_v1_it9995`（v10 在 DM URDF 上接着训练）就能在 MuJoCo 里颠球：

```bash
export REBOT_ARM=dm
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --yes
```

细节、这两个策略的 MuJoCo 结果和第一次上真机前的检查，见 [docs/b601_dm.md](b601_dm.md)。

## 2. 实测机械臂和相机

**机械臂。** DM 的 J2、J3 不能当刚性关节看：电机和连杆之间有一个测得出来的刚度。参数是在 MuJoCo 里对一段真机颠球的伺服记录拟合出来的（2026-12-17，200 Hz 的目标角和实测角，由 `--servo-log` 记录）。比较了三种模型：刚性关节、只有 J2 柔性、J2 和 J3 都柔性，最后选的是第三种。

| 参数 | J2 | J3 | J4 |
|---|---:|---:|---:|
| 转子惯量（kg·m²） | 0.0886 | 0.0796 | 0.0002 |
| 摩擦（N·m） | 0.729 | 0.721 | 0.065 |
| 阻尼（N·m·s/rad） | 0.216 | 0.359 | 0.109 |
| 电机–连杆刚度（N·m/rad） | 136.8 | 567.5 | – |
| 电机–连杆阻尼（N·m·s/rad） | 1.58 | 5.42 | – |

指令延迟 0.9 ms。数值在 [`parameters.json`](../deploy/policies/scratch120_20261220/parameters.json) 里，两个仿真器都用它：Isaac Lab 里是 `source/rebot_lab/dm_two_mass.py`，MuJoCo 里是 `tools/dm_identify/closed_mj.py`。

**相机。** 真机的双目链路也实测了：采样周期、延迟样本、球的三维残差，以及拍面附近漏检的时间段，存在 [`tools/dm_scratch/profile.npz`](../tools/dm_scratch/profile.npz) 里，不含图像和轨迹。训练时虚拟双目相机按这些数据，把仿真里的球变成真相机会给出的观测，再送进和部署相同的球滤波器（`tools/dm_scratch/camera.py`；`test_camera.py` 把它和部署代码逐项对比）。

## 3. 在 Isaac Lab 里训练 Scratch 120

- 两个分支并行，各 1024 个环境：**Scratch** 从随机权重开始，**Transfer** 从 `bounce_dm_v1_it9995` 开始。Scratch 120 来自 Scratch 分支。
- 物理 2000 Hz，伺服 200 Hz（J2/J3 用双惯量），策略 50 Hz。观测 24 维、动作 6 维，和 RS 策略相同。PD 增益 kp `[50,150,150,30,40,40]`，kd `[3,5,5,2,3,3]`。
- 目标顶点 17 cm。接触恢复系数 0.75，训练后期在 0.685–0.815 之间随机。
- 每 36 次更新提一次难度：先是中心落球，再加入偏心落球、不同起拍时刻、动力学散布和视觉误差。最后阶段每个新回合都只通过仿真相机和滤波器看到球。
- 奖励兼顾连续击球、居中、高度、动作平滑和限幅前的名义力矩需求。
- 共 144 次更新，每次 24 步。

先按[训练文档](dm_scratch_training.md)准备环境（三个 Python 环境：`M` 跑 MuJoCo，`P` 跑 Isaac Lab，`C` 只在首次生成 USD 时用，再加上 `PYTHONPATH`），然后：

```bash
RUN="logs/dm/train_$(date +%Y%m%d_%H%M%S)"
"$P" -Bu "$S/train.py" --envs 1024 --updates 144 --rollout 24 --save-every 12 \
  --seed 636127 --target-cm 17 --output "$RUN"
"$M" -B "$S/screen.py" "$RUN"
"$M" -B "$S/final_check.py" "$RUN" --isaac-python "$P" --balls 64 --jobs 5
"$M" -B "$S/report.py" "$RUN"
```

原始训练在第 73 次更新时从检查点恢复过一次，所以重跑得不到逐位相同的权重。

## 4. 筛选和交叉验证

- 每 12 次更新在 MuJoCo 里用 16 个球（种子 270593）给检查点排名。在打开任何测试数据之前把选择写进 `selection.json`：Scratch 选第 120 次，Transfer 选第 96 次。
- 留出测试：种子 809173，每个引擎 64 个球。主动段满 12 秒且至少连续 20 次有效击球才算成功。

| 留出测试 | DM v1 | Scratch 120 |
|---|---:|---:|
| Isaac Lab | 22/64 | 30/64 |
| MuJoCo | 17/64 | 62/64 |

- 两个引擎里，Scratch 120 每个 200 Hz 采样的六轴名义力矩都没有超过模型参考值，这是选它的重要原因。但这不能说明真机的限流行为或成功率。

MuJoCo 留出测试直接跑部署代码（`real/deploy_bounce.py` 里的 `Bouncer.episode` 和编码器 EKF），驱动和时钟是仿真的。所以过了这一关的策略，走的是和真机相同的代码路径。

不接机械臂自己复核：

```bash
export REBOT_ARM=dm
(cd deploy/policies/scratch120_20261220 && sha256sum -c SHA256SUMS)
python -B tests/test_dm_scratch120.py -v        # 冻结权重对照 9 组真机日志输入，只要 NumPy
```

MuJoCo 闭环单球（12 秒、36 击、平均顶点 17.0 cm）和 64 球对比的命令见[训练文档](dm_scratch_training.md#先复核冻结模型)。完整离线测试是 `python -B -m unittest discover -s tests -p 'test_*.py'`（262 项，缺少打过补丁的 MotorBridge 库或 Isaac Lab 解释器时，相应测试会跳过）。

## 5. 冻结权重

[`deploy/policies/scratch120_20261220/`](../deploy/policies/scratch120_20261220/README.md)，2026-12-20 冻结：

| 文件 | 是什么 |
|---|---|
| `scratch.npz` | 部署用的权重（NumPy 前向） |
| `scratch.pt` | PyTorch 检查点，用来接着训练 |
| `config.json`、`resume73_config.json` | 训练配置，第 73 次更新恢复前后各一份 |
| `parameters.json` | 拟合出来的双惯量参数 |
| `selection.json` | 两个分支的筛选结果 |
| `SHA256SUMS` | 校验和；`tools/dm_ball.sh` 每次上真机前都核对 `scratch.npz` |

2026-12-18 的实机场次从训练日志目录读取的是同样的字节。

## 6. 上真机

每一条会让机械臂动的命令，都由站在机械臂旁边、手放在急停上的人启动，其他人留在运动范围以外。脚本在使能前会要求输入 `yes`，由现场的人自己输入。

### 6.1 主机

- Linux，仓库根目录 `.venv/` 下的 Python 3.11：`pip install numpy pyyaml mujoco opencv-python pyrealsense2 zstandard "motorbridge==0.5.0"`。
- SDK 用 reBotArm_control_py 的 `131dcf2`，放在 `external/reBotArm_control_py`。
- DM 路径需要在主机端改过三处的 MotorBridge（逐轴反馈时效、串口处理、双帧）。从源码构建，仓库不带预编译库：

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/motorbridge/motorbridge.git external/motorbridge
bash tools/build_dm_pair.sh --check      # 只校验补丁和摘要，不需要 Rust
bash tools/build_dm_pair.sh              # Rust 构建 -> .local/dm_pair/libmotor_abi.so
```

细节和加载检查见 [docs/dm_motorbridge_build.md](dm_motorbridge_build.md)。

### 6.2 机械臂检查

零位、只读方向检查（`python real/read_joints.py`：抬大臂 J2 要变正，抬小臂 J3 要变正），然后第一次慢速运动（`python real/goto_pose.py --backend real --target bounce`）。逐步说明见[上真机的顺序](b601_dm.md#上真机的顺序)。

### 6.3 相机和拍面

DM 这套用固定的 D435i 和白色拍面。外参靠贴在拍面上的 ArUco 码（`DICT_4X4_50`），一边手拖机械臂一边采集：

1. `bash tools/dm_aruco.sh preview --serial <本机 D435i 序列号>`，再 `bash tools/dm_aruco.sh collect --serial <序列号> --id 1 --side-mm 37.5`，ID 和边长换成你实际贴的码和实测值。至少 12 个拟合姿态，另外 5 个用来检查。手拖需要你自己的关节数据发布程序，仓库只负责接收角度（`tools/dm_probe_drag.py`）。
2. `bash tools/dm_aruco.sh joint <采集目录>` 用 RGB 和双目联合求解；`python -B tools/dm_drop_check.py <采集目录>` 用自由落球检查。
3. 核对留出误差和一个已知位置的白球，然后手动把结果定为 `config/dm_aruco_joint.json`，并把它的 SHA-256 写进 `config/dm_aruco_joint.sha256`。摘要、D435i 序列号、内参或基线对不上时，相机进程会拒绝启动。
4. 调平拍面：`python real/goto_pose.py --backend real --target bounce --level-check`，再 `python tools/apply_level_check.py`。

相机或底座一动，就要重做 1 到 3 步。细节见 [docs/dm_calibration_port.md](dm_calibration_port.md)。

### 6.4 分阶段颠球

两个终端，一个跑相机，一个跑机械臂。`tools/dm_ball.sh` 会自己设 `REBOT_ARM=dm`，用的是 `.venv/bin/python`。

| 阶段 | 相机终端 | 机械臂终端 | 会发生什么 |
|---|---|---|---|
| 影子 | `bash tools/dm_ball.sh shadow camera` | `bash tools/dm_ball.sh shadow arm scratch120` | 机械臂使能、进工作位并保持；策略对着真实的球计算，但不击球；按 `q` 结束 |
| 单球 | `bash tools/dm_ball.sh trial camera` | `bash tools/dm_ball.sh trial arm scratch120` | 第二次输入 `yes` 后才会击球；等 `[READY]` 送一个球；结束后停在工作位，按 `q` 回程 |
| 连续 | `bash tools/dm_ball.sh continuous camera` | `bash tools/dm_ball.sh continuous arm scratch120` | 不限球数和单球时长；漏球后回工作位并保持使能；等 `[READY]` 再送下一个球；按 `q` 结束 |

- 相机终端以 90 fps 跑双目检测（曝光 1400 µs，增益 80），并把原始双目图像记录到 `logs/camera/white_<阶段>_<时间>/`。
- 可选的第三个终端：`bash tools/dm_ball.sh <阶段> usb` 用 usbmon 记录 USB-CAN 通信，需要 `sudo`，并把 `DM_USB_SERIAL` 设成本机转接器的序列号。
- 一场结束后，`bash tools/dm_ball.sh <阶段> report` 把伺服记录和 USB、双目记录对齐出报告。

### 6.5 机械臂进程在做什么

- 策略 50 Hz，J1–J6 的 MIT 指令 200 Hz（装着球拍时 J7 不参与），增益同上。
- 球的滤波器：BallEKF，拍面状态来自编码器正运动学（“A 组”）。双惯量观测器（“D 组”，`real/dm_paddle.py`）只在旁边跑，用来对照。滤波器的恢复系数是 0.82，和仿真器的接触参数分开。
- 起拍检查：落下的球水平速度低于 0.60 m/s 才会开始一个回合。这一条只在等球阶段起作用，分不出手和球。
- 受监控的驱动（`real/dm_monitored.py`）：每个轴的反馈不能老于 20 ms，主循环期限 45 ms，故障回程期限 25 ms。通信中断时停止击球，不会盲发回程；只有通信恢复并核验通过、操作者确认 HOME 之后才回程（`real/dm_link_stop.py`）。其他故障有各自的停止和失能路径。停发指令不能保证机械臂悬停，要有独立的防坠措施。
- 日志：`logs/bounce/*_live.bin` 和 `*_servo.npz`，记录目标角、实测角、力矩、温度和逐轴反馈时效。

## 7. 实机结果

2026-12-18 实机，白色拍面、固定 D435i，三场共九个回合：

| | |
|---|---|
| 最长一球 | **106.14 秒**，由操作者按 `q` 结束，不是漏球 |
| 这一球的击球数 | 在线估计 295 击；双目看到 293 个完整顶点 |
| 这一球的顶点高度 | 18.23 ± 3.58 cm（训练目标 17 cm） |
| 第二长 | 39.44 秒 |
| 九个回合整体 | 4 个至少 12 秒、2 个至少 30 秒，中位 7.70 秒；其余 8 个里有 5 个是有人伸手把球收走 |

逐回合数据见 [docs/dm_scratch120_results.csv](dm_scratch120_results.csv)，完整说明见 [docs/dm_scratch120.md](dm_scratch120.md)。

怎么看这些数字：

- 九个回合足以展示能力，但样本太少，估不出无人干预时的成功率。
- 有一场在漏球后回工作位时六轴反馈中断。当时有人碰到机械臂，原因尚未确认。
- J3 的名义力矩需求最高 35.6 N·m，出现在一个 0.52 秒的短回合里。J3 的实际限流和反馈越界编码还要核实。
- 首帧对照显示，Scratch 120 比之前更早调动 J4、J5 的横向动作更少。但机位和起拍方式也变了，不能把提升全部归因于策略。

## DM 文档

除 B601-DM 总览外都是中文：

- [B601-DM 总览](b601_dm.md)：和 RS 的区别、早期两个策略的 MuJoCo 结果、上真机的顺序
- [Scratch 120](dm_scratch120.md)：实机结果、代码导览、离线复核、现场入口（[逐回合 CSV](dm_scratch120_results.csv)）
- [Scratch 120 训练](dm_scratch_training.md)：环境、Isaac Lab 训练、MuJoCo 留出测试、跨引擎复核
- [DM 标定](dm_calibration_port.md)：ArUco 眼在手外双目外参、拍面调平
- [MotorBridge 构建](dm_motorbridge_build.md)：固定版本的 SDK、源码补丁、原生库
- [冻结权重](../deploy/policies/scratch120_20261220/README.md)
- [DM v1 颠球实验步骤](b601_dm_bounce.md)：最早的 DM 路线，用 `bounce_dm_v1_it9995`，只在 MuJoCo 里验证过。不要和 Scratch 120 的路线混用。
