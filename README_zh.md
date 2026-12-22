<p align="right">
  <a href="./README.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"/></a>
  <a href="./README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-1f6feb?style=for-the-badge"/></a>
</p>

# reBot Arm B601 乒乓球

在 Seeed reBot Arm B601 上打乒乓球，分两个版本：**B601-RS**（RobStride 电机）和 **B601-DM**（达妙电机）。夹爪手指换成一个 3D 打印球拍，桌边一台 RealSense D435i 看球，策略在 Isaac Lab 里训练。代码、训练好的策略、打印文件和标定工具都在这个仓库里。

<p align="center">
  <picture><img src="docs/images/banner.png" alt="reBot Arm B601 乒乓球" width="100%"/></picture>
</p>

<p align="center">
  <picture><img src="https://img.shields.io/badge/Robot-reBot%20Arm%20B601--RS%20%7C%20B601--DM-ff7a1a" alt="robot"/></picture>
  <picture><img src="https://img.shields.io/badge/Sim-Isaac%20Lab%203.0%20%7C%20MuJoCo-76b900" alt="sim"/></picture>
  <picture><img src="https://img.shields.io/badge/RL-PPO-1f6feb" alt="rl"/></picture>
  <picture><img src="https://img.shields.io/badge/Camera-RealSense%20D435i-0071c5" alt="camera"/></picture>
  <picture><img src="https://img.shields.io/badge/Software%20License-Apache--2.0-blue" alt="software license"/></picture>
  <picture><img src="https://img.shields.io/badge/Hardware%20License-CERN--OHL--W--2.0-green" alt="hardware license"/></picture>
</p>

## 选择你的机型

两个版本各有一份指南，从第一次 MuJoCo 运行一直讲到真机。

| | **[B601-RS 指南 →](docs/rs_guide.md)** | **[B601-DM 指南 →](docs/dm_guide.md)** |
|---|---|---|
| 电机 | J1–J3 RobStride RS-06，J4–J6 RS-00 | J1–J3 达妙 DM-4340P，J4–J6 DM-4310 |
| 总线 | USB-CAN，SocketCAN `can0`，1 Mbps | USB-CAN 串口桥 `/dev/ttyACM0` |
| 怎么选 | 默认 | 每个终端先 `export REBOT_ARM=dm` |
| 真机进度 | 板球平衡、颠球；对打的机械臂部分已跑通，其余还在优化 | 连续颠球：单球最长 **106 秒、295 击**，由操作者结束 |
| 颠球策略 | `bounce_v10_it7996`，在 Isaac Lab 里随机化延迟、摩擦和相机噪声训练 | `scratch120_20261220`（Scratch 120），按 DM 实测动力学、连同仿真相机从零训练 |
| 相机外参标定 | 拍面贴球，机械臂自己走约 20 个点 | 拍面贴 ArUco 码，手拖机械臂 |
| 不接机械臂先试 | [在 MuJoCo 里跑三个 demo](docs/rs_guide.md#级别-1在-mujoco-里跑三个-demo) | [冻结权重复核和 MuJoCo 留出测试](docs/dm_guide.md#4-筛选和交叉验证) |
| 指南里有什么 | 三个 demo、本地运行（MuJoCo、训练、真机）、场景与相机布置、硬件 | 一步步的路径：移植、实测、训练、筛选、冻结、上真机；实机结果 |

两个版本都能在普通 Linux 电脑上用 MuJoCo 跑，不用显卡，跑的就是控制真机的那套脚本。训练需要 NVIDIA RTX 显卡和 Isaac Lab 3.0。

浏览器仿真支持板球平衡、颠球和对打，用页面顶部的按钮切换。[在线体验](https://welt-liu.github.io/rebot-b601-pingpong/) · [本地启动方式](web_mujoco/README.md)

### 用 Claude Code、Codex、Cursor 这类编程 agent？直接让它读 [AGENTS.md](AGENTS.md)

里面按顺序写了两个版本的真机部署步骤，以及在真机上哪些事不能做。

## 整体结构

两个版本结构相同：

- 所有参数（关节、限位、增益、姿态、频率、观测顺序）都在 `source/rebot_lab/spec.py`，两个机型都在里面，训练和部署读的是同一份。
- 训练时把真机的各种毛病都加进去了：指令延迟、关节摩擦、零点误差、看不见的拍面倾斜、相机噪声，策略看到的球和真机上一样，来自同一个卡尔曼滤波器。DM 更进一步，把实测的双惯量关节和整条相机链路也放进了仿真。
- `--backend mujoco` 和 `--backend real` 只是换驱动。策略先在 MuJoCo 里跑通，再上真机跑影子模式，最后才真动。

```mermaid
flowchart TB
  SPEC["source/rebot_lab/spec.py<br/>（全部参数，REBOT_ARM=rs | dm）"]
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

DM 的 Scratch 120 改用 `tools/dm_scratch/train.py` 训练（1024 个环境），任务代码也在那个目录里。

训练和运行是两套程序，中间只共享 `spec.py`、导出的策略文件和 `policy_io.py`（Isaac Lab 观测、动作处理的 numpy 版），所以策略两边看到的输入一样。策略在 MuJoCo 里通过 `real/deploy_*.py` 能跑，上真机剩下的问题就只在物理和相机，不在代码。

运行时是两个进程。相机进程把每帧图像变成底座坐标系里的一个 3D 点，带上曝光时间，用 UDP 发 JSON 出去；它不管策略是什么，换别的相机只要发同样的 JSON 就行。控制进程 50 Hz 循环：用新测量更新滤波器、把球预测到当前时刻、拼观测、用 numpy 跑策略、平滑和限速、检查限位后发给电机。每个电机自己在 200 Hz 跑 MIT 模式 PD（RS 走 CAN 1 Mbps，DM 走 USB-CAN 串口）。

```mermaid
sequenceDiagram
  participant C as 相机进程<br/>tools/ball_stream.py
  participant D as 控制进程<br/>real/deploy_*.py
  participant M as 电机 / MuJoCo<br/>real/drivers.py
  C->>D: UDP JSON {t, ball_base, ray, n}
  loop 每 20 ms（50 Hz）
    D->>D: 滤波器更新，预测到当前时刻
    D->>D: 观测（policy_io.py）→ 策略（.npz）
    D->>D: EMA + 限速 + 安全检查
    D->>M: 关节目标
  end
  loop 每 5 ms（200 Hz）
    M->>M: 每个电机 MIT 模式 PD（RS：CAN 1 Mbps，DM：USB-CAN 串口）
  end
```

想读代码可以从这几处开始：参数看 `spec.py`；一次完整部署从 `real/deploy_bounce.py` 的 `main()` 往下看；球的滤波器在 `perception/ekf.py`；相机看 `tools/ball_stream.py`；后端在 `real/drivers.py`。之后接着看 [RS 指南](docs/rs_guide.md#demo-是怎么工作的) 或 [DM 指南](docs/dm_guide.md#整条路径一览)。

## 安全须知

> [!WARNING]
> 颠球和对打策略会让机械臂动得很快，关节最高 6 rad/s。机械臂够得到的地方不要有人和东西，手放在急停旁边。新策略先跑影子模式，不要关看门狗。颠球别连续跑太久，J3 会发热。使用本项目的风险由使用者自己承担。

DM 的连续模式不限时长，由操作者按 `q` 结束。停发指令不能保证机械臂悬停：要有独立的防坠措施，急停随手可按，整个运动范围内不要有人。

## 文档

- **B601-RS**：[RS 指南](docs/rs_guide.md)和[其中列出的文档](docs/rs_guide.md#rs-文档)（中英文）
- **B601-DM**：[DM 指南](docs/dm_guide.md)和[其中列出的文档](docs/dm_guide.md#dm-文档)（基本是中文）
- **通用**：[训练好的策略](deploy/policies/README_zh.md)、给编程 agent 看的 [AGENTS.md](AGENTS.md)（英文），以及 PPO 学习笔记：[从策略梯度到 PPO](docs/ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf)（10 页）、[得分函数估计](docs/ppo_notes/02_策略梯度的核心_得分函数估计.pdf)（6 页）、[PPO 数学推导（批注版）](docs/ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf)（38 页）

## 仓库结构

```
rebot-b601-pingpong/
├── source/rebot_lab/          仿真和真机共用的包
│   ├── spec.py                  全部参数，按 REBOT_ARM 选 RS 或 DM
│   ├── tasks/                   Isaac Lab 环境 + PPO 配置（gym id 为 Rebot-B601-*）
│   ├── mdp/                     动作、观测、奖励
│   ├── perception/              BallEKF、对打滤波器、双目找球
│   ├── balance.py               板球平衡控制器和滤波器（numpy）
│   ├── policy_io.py             Isaac Lab 观测 / 动作处理的 numpy 版
│   └── dm_two_mass.py           DM：J2/J3 双惯量模型
├── scripts/                   在 Isaac Lab 里跑的脚本（train.py）
├── real/                      普通电脑上跑：驱动、demo、标定
│   ├── config/                  只含机械臂的 SDK 配置，rebotarm_rs_arm_only.yaml / rebotarm_dm_arm_only.yaml
│   └── dm_*.py、bounce_session.py   DM：受监控驱动、反馈、失联停机、连续会话
├── tools/                     相机流、标定、导出等工具
│   ├── dm_ball.sh               DM：Scratch 120 入口（camera / arm / usb / report）
│   ├── dm_scratch/              DM：Scratch 120 训练、留出测试和检查
│   ├── dm_identify/             DM：动力学辨识、USD 转换
│   └── dm_*.py、build_dm_pair.sh    DM：标定、诊断、报告、MotorBridge 构建
├── tests/                     离线回归测试（DM，不接硬件）
├── tools_docs/                文档图片和 README 视频处理
├── assets/b601_rs/、b601_dm/  训练用 URDF 和网格
├── deploy/policies/           训练好的策略；scratch120_20261220/ 是 DM 的
├── hardware/                  球拍、探针、底座的 CAD 脚本和打印文件
├── config/                    示例相机外参，DM 检测和观测器参数
├── docs/                      文档、图片、ppo_notes/
└── external/                  自己 clone 的官方仓库（不在本仓库里）
```

参数都在 `source/rebot_lab/spec.py`。改了机器人或球拍相关的参数后，跑一下 `python3 tools/make_urdf.py --task bounce`（对打是先 `--task return` 再 `--task return_v4`；DM 要加 `REBOT_ARM=dm`），再重新训练。

## 许可证

代码用 [Apache-2.0](LICENSE)，`hardware/` 里的打印文件用 [CERN-OHL-W-2.0](hardware/LICENSE)。机械臂网格和夹爪底座模型来自 Seeed 的 [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)（CERN-OHL-W-2.0），见 [NOTICE](NOTICE)。`tools/motorbridge_pair.patch` 修改自 [MotorBridge](https://github.com/motorbridge/motorbridge)，开头附有其 MIT 许可。这是个人项目，不是 Seeed 官方产品。
