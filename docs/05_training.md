# 05 训练与 Sim2Real

板球平衡用经典控制（[Demo 1](demo1_ball_balance.md)），**颠球和对打用强化学习**：Isaac Lab 3.0 里 4096 个环境并行，rsl-rl 的 PPO，导出后在 MuJoCo 里走真机部署代码做 sim2sim，再上真机。

PPO 算法本身（策略梯度、GAE、重要性采样、clip）的推导见 [PPO 学习笔记](ppo_notes/)：先看 [01 原理主线](ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf)，再看 [03 详细推导](ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf)。

## 1. 整体流程

```mermaid
flowchart LR
  S["spec.py<br/>唯一参数来源"] --> U["tools/make_urdf.py<br/>SDK URDF + 球拍连杆<br/>（打印后的质量 / 惯量）"]
  U --> CK["scripts/check_fk.py<br/>关节顺序 / 限位 / 质量 / FK ≤ 2 mm"]
  CK --> T["scripts/train.py<br/>Isaac Lab，4096 环境，PPO"]
  T --> TB["TensorBoard<br/>逐项奖励"]
  T --> EX["tools/export_actor.py<br/>.pt → .onnx + .npz"]
  EX --> W["scripts/watch_bounce.py<br/>Isaac 窗口里看"]
  EX --> EV["scripts/eval_bounce.py<br/>Isaac 固定评估"]
  EX --> MJ["tools/bounce_benchmark.py<br/>MuJoCo + 真机部署代码<br/>11 种扰动 × 24 球"]
  MJ --> RS["真机：影子模式 → 运行"]
  RS -.->|"日志 / 系统辨识 / 实测误差"| S
```

**改参数的唯一规则**：只改 `source/rebot_lab/spec.py`（每个任务、每个版本一个类，后一版继承前一版只覆盖改动），再 `python3 tools/make_urdf.py --task bounce`（或 `return`），然后训练。仿真和真机都从这个文件读参数。

### 一次训练里发生了什么

```
bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
  ├─ il.sh                      切 conda 环境，cd 到项目根目录，用 Isaac Lab 的 Python 运行
  ├─ scripts/train.py           原样转交参数 → scripts/_isaaclab_runner.py
  │     import rebot_lab.tasks  → gym.register 登记 "Rebot-B601-Bounce-v10" 等任务名
  └─ Isaac Lab 自带的 rsl_rl 训练入口
        环境配置  tasks/bounce/bounce_v5_env_cfg.BounceV10EnvCfg（继承链一直到 bounce_env_cfg.BounceEnvCfg）
        PPO 配置  tasks/bounce/agents/rsl_rl_ppo_cfg.BouncePPORunnerCfg
        循环：① 每个环境采 24 步（每步 20 ms = 4 个 5 ms 物理步）
              ② critic 估价值，GAE 算优势    ③ PPO 更新    每 100 轮存 model_<轮数>.pt
```

代码里所有中文导读注释以 `# 【注】` 开头：`grep -rn "【注】" il.sh scripts tools/export_actor.py source/rebot_lab`。

## 2. 机器人模型

- **URDF**：`tools/make_urdf.py` 从官方 SDK 的 URDF（实测质量、SDK 关节正方向）生成训练用的 `assets/b601_rs/urdf/b601_rs_{reach,bounce,return}.urdf`，夹爪手指固定（质量保留），球拍作为一个连杆加上（质量 / 质心 / 惯量来自打印切片，见 [hardware](../hardware/README.md)）。
- **执行器**：`ImplicitActuator`，kp / kd 等于真机 MIT 增益——仿真里的 PD 就是电机里的 PD。
- **检查**（`bash il.sh scripts/check_fk.py`，必须 `RESULT: PASS`）：关节顺序 joint1…6；仿真关节限位 = spec；总质量 6.55 kg；随机关节角下 Isaac 末端位姿和 URDF 正运动学一致（≤ 2 mm / 1°）。MuJoCo 官方模型 vs SDK URDF：`python tools/check_mujoco_fk.py`（误差 0.000 mm）。

## 3. 颠球的 MDP

### 动作

- 6 维，每维 [−1, 1] → 线性映射到**初始姿态附近的关节窗口**（`spec.BOUNCE*.JOINT_LIMITS`，比硬件限位窄得多：窗口越窄动作分辨率越高、真机越安全）；
- **EMA 平滑**（α = 0.3）后作为关节目标，再经过**随机指令延迟**和**目标限速**（6 rad/s，部署用同一个限速）；
- 实现：`source/rebot_lab/mdp/actions.py`（延迟、零点偏差、限速、摩擦都在这里）。

### 观测（非对称 actor-critic）

| | 内容 | 维度 |
|---|---|---|
| **actor**（真机能拿到的） | 关节角（相对初始姿态）6、关节速度 6、球在底座系的位置 3、速度 3、上一步动作 6 | 24 |
| **critic**（只在训练时用） | 上面这些的**真值** + 球拍位置和法向 | 30 |

观测里不用世界坐标的 `ball_pos_world`（多环境并行时带着每个环境的原点偏移，没有意义）。actor 的球观测从 v8 起是“真机管线式”的估计（见 [04 视觉](04_vision_and_ekf.md#4-训练里用的是同一个滤波器)）。

### 奖励（v2 起的结构）

| 项 | 作用 |
|---|---|
| 存活 | 球没掉就持续加分 |
| **最高点事件**（主奖励） | 每次弹跳在最高点按离目标 0.20 m 的远近打分，最多 +1 |
| 击球事件 | 出拍速度 ≥ 1.4 m/s 的击球才算，每次 +0.5 |
| 球在拍正上方 | 只在球飞在空中时计算 |
| 球拍倾斜、偏离初始位置 | 惩罚 |
| 动作变化率、关节速度 | 惩罚，让动作平滑 |
| 关节偏离初始姿态（v6 起，L1） | 惩罚“换个构型颠球”（v5 平均 j5 偏 27.5°、90 % 时间顶在窗口边） |
| J3 力矩（v5） | v4 里 J3 长时间贴着额定力矩会发热 |
| 掉球 | −2 |
| 球停在拍面上 | 惩罚，防止学会“接住不动” |

**v1 的教训（奖励被钻空子）**：v1 是“每次击球 +1”，曲线“非常漂亮”（满 10 s、掉球 0.25 %），其实策略学会了让球贴着拍面只弹 2 cm、以 **8 Hz 高频运球**——击球次数最多。改成“最高点事件”主奖励 + 有门槛的击球奖励后，2 cm 运球拿不到分，弹到 20 cm 每秒约 3.4 分、10 cm 约 1.7 分，最优行为就是想要的颠球。**只看总奖励和回合长度会被骗：要看每一项奖励，并算一算策略实际在干什么，最好录视频看。**

![v1 reward hacking](images/fig_bounce_v1_reward_hacking.png)

### 开局（v5 起）

55 % 手放球（拍面上方 10–45 cm、水平 ±5 cm、带一点初速度）、15 % 小落差（3–6 cm）、30 % 球**静止躺在拍面上**（v7 起；策略要自己把它颠起来）。回合 12 s（600 步）。

## 4. 域随机化：把真机的“毛病”放进训练

| 类别 | 训练里的随机化（颠球 v5–v10） | 来源 |
|---|---|---|
| 球 | 实际恢复系数 0.70–0.90，质量 ±10 %，飞行中随机小扰动 ±0.1 m/s（旋转、气流） | 黑色拍面实测 0.73–0.89 |
| 球拍 | 质量 ±15 % | 打印件 74–116 g |
| 指令延迟 | 10–45 ms | Python → USB-CAN → 电机 |
| 关节摩擦 | 0–1.3 × 实测值（库仑 + 粘性，用目标偏移 −τ/kp 实现，对隐式 PD 是精确的） | 搬运日志辨识 |
| 电机 | PD 增益 ±20 %，转子惯量 × 0.5–2 | |
| 静态误差 | 每个关节常值偏差 std 0.6° | 零位、调平残差 |
| **看不见的拍面倾斜（v10）** | 零点误差 b：电机到 target + b，策略读到 q − b；手腕 J4 / J6 的 b 加大到 1.5°（拍面俯仰 / 横滚各 ~1.7°，最大 ~4°） | 真机上真正的水平未知（球说 0.7°、IMU 说 1.8°…） |
| 感知 | 剩余延迟 0–40 ms、位置噪声 4 mm、速度噪声 0.08 m/s、丢帧 5 %、标定偏差 6 mm；v8 起改为预测 / 卡尔曼滤波的观测，每局丢帧率 0–60 % | D435i 跟踪器 + EKF 实测 |

**Isaac Lab 的一个坑：名义恢复系数 ≠ 实际恢复系数**。v2 在 Isaac 里完美（100 % 撑满），放到 MuJoCo 里平均只撑 2.4 s。落球测试发现 Isaac 里名义 0.85 的球实际只有约 0.40：用随机化事件（张量接口）改写球的材质后，恢复系数的合成方式退回“取平均”，而 URDF 导入的球拍材质恢复系数是 0。修正：给球拍也加材质事件，实际恢复系数 = 0.945 × (e_球 + e_拍) / 2，用 `scripts/isaac_drop_test.py` 验证（预测和实测差 ≤ 0.005）。**每个关键物理量都要在每个仿真器里用和真机相同的实验测一遍。**

## 5. PPO 配置（所有颠球 / 对打版本共用结构）

| 参数 | 值 |
|---|---|
| actor / critic 网络 | MLP 256-128-64，ELU；actor 输出 6 维高斯均值（真机只用均值） |
| 观测归一化 | **关**（导出的 ONNX 直接吃原始观测，真机不用额外的均值 / 方差文件） |
| 每轮采样 | 4096 环境 × 24 步 ≈ 9.8 万条 |
| clip / epochs / mini-batches | 0.2 / 5 / 4 |
| 学习率 | 1e-3，自适应（desired_kl = 0.01） |
| γ / λ | 0.99 / 0.95 |
| 熵系数 | 颠球 0.005；对打 0.0005（v0 的 0.005 让动作噪声 0.72 → 1.45 失控） |
| 初始噪声 std | 1.0 |

训练速度（RTX 5080）：Reach 1500 轮约 18 分钟；颠球 v5 3000 轮约 27 分钟。

## 6. 颠球版本演进（`Rebot-B601-Bounce-v*`）

| 版本 | 改动 | 结果 / 原因 |
|---|---|---|
| v0 / v1 | 特权信息（球的真值），每次击球 +1 | 奖励被钻空子：2 cm 高频运球 |
| v2 | 最高点事件主奖励 + 有门槛的击球奖励 | 行为正确，但 Isaac 里恢复系数实际只有 0.4 → MuJoCo 里失败 |
| v3 | 修正球拍材质，实际恢复系数 0.75–0.88 | Isaac 和 MuJoCo 都能颠 |
| v4 | 球拍改装到夹爪 TCP 底座上（新 URDF） | Isaac / MuJoCo 100 % 撑满 10 s，约 31 次击球 / 局 |
| v5 | 真机的各种误差（延迟、摩擦、零位、感知噪声、两种开局） | MuJoCo 混合开局 67 % → 100 % |
| v6 | 关节偏离初始姿态的 L1 惩罚、动作变化率惩罚加倍 | 不再“换构型颠球”，关节偏离 ±5° 内 |
| v7 | 30 % 开局球静止躺在拍上 | 静止起颠 1/4 → 4/4 |
| v8 | 观测 = 真机管线式预测（从 v7 接着训 1500 轮） | 相机延迟 60 ms：17 % → 91 % |
| v9 | 观测 = 卡尔曼滤波输出（从 v8 接着训 1500 轮） | 所有标准条件 21–24 / 24 |
| **v10** | 拍面倾斜对策略隐藏（从 v9 接着训 2000 轮） | 倾斜 (2, −2)/(−3, 0)/(0, +3)° 全 24/24；**真机当前用这一版** |

完整的基准表见 [Demo 2](demo2_ball_bounce.md#鲁棒性基准)。

## 7. 对打的 MDP（简述，详见 [Demo 3](demo3_table_tennis.md)）

- **观测 25 维**：关节角（带隐藏零点误差）6 | 关节速度 6 | 球 (p, v, seen) 7 | 上一动作 6。球来自 `ReturnBallObservation`：按真实 D435i 视锥判断看不看得到 + 卡尔曼滤波（和部署同一个）。
- **动作**：同颠球（延迟 EMA 关节目标），α = 0.5（挥拍要快），限速 5 rad/s；v4 起有**动作区墙**：某一步的关节目标会让拍子中心出动作区就不执行（GPU 正运动学 `fk_torch.py`，部署里同样的判断）。
- **来球**：每局一个，人在 x 1.0–1.4 m，飞行 0.35–1.0 s，旋转 0–25 转/秒；用打靶法把空气阻力、马格努斯力、有效重力都算进去，飞行中由 `BallAeroAction` 每个物理步施加。
- **裁判**（`TableTennisJudge`）：击中 → 回出 12 cm 时预测它到人所在平面的位置 → 按离人手（高 0.55 m）的距离打分。
- **奖励**：击中 +1、回球最多 +5、漏球 −1；击中前的引导项（拍子对准来球轨迹、拍面朝向“能把球反射到目标”的方向）；平滑、靠近准备姿态；v3 起的安全惩罚（关节 > 3 rad/s、进窗口外侧 10 %、原始动作超 [−1, 1]）。

## 8. 评估与 sim2sim

| 步骤 | 命令 | 看什么 |
|---|---|---|
| 训练曲线 | `bash il.sh -m tensorboard.main --logdir logs/rsl_rl/rebot_b601_bounce` | `Episode_Reward/apex_event`、`hit` 上升；`Episode_Termination/ball_dropped` → 0；`Train/mean_episode_length` → 600；`Policy/mean_std` 慢慢变小 |
| 导出 | `python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_1999.pt deploy/policies/my_it1999` | 生成 `.onnx`（看 / 评估）和 `.npz`（真机，纯 numpy 前向） |
| Isaac 里看 | `bash il.sh scripts/watch_bounce.py --viz kit --onnx deploy/policies/my_it1999.onnx` | 动作是否自然、有没有怪构型 |
| Isaac 固定评估 | `bash il.sh scripts/eval_bounce.py --onnx deploy/policies/my_it1999.onnx` | 存活时间、满时长比例、每局击球数、最高点 |
| **MuJoCo 基准** | `python tools/bounce_benchmark.py deploy/policies/my_it1999.npz --repeats 3` | 11 种扰动，走**真机部署的同一套代码**（`real/deploy_bounce.py --backend mujoco`） |
| 对打 MuJoCo | `python tools/eval_return_conditions.py ...` | 击中 / 回到人手边 / 安全停止 / 最大关节速度 / 拍子加速度 |

**为什么一定要 sim2sim**：换一个物理引擎还能做到，才说明策略没有钻 PhysX 的空子（上面恢复系数的例子就是 sim2sim 发现的）。MuJoCo 端用官方 RS 版模型，电机按 MIT 模式模拟（kp / kd 和真机相同），延迟、摩擦、零位误差、相机误差都可以单独打开。

## 9. 系统辨识和“机械臂这一侧有没有差距”

- **阶跃测试**：`python real/sysid_real.py --joints 2 3 --amp 0.1` → `bash il.sh scripts/sysid_sim.py --real <csv>` → `python tools/compare_sysid.py logs/sysid/real.csv logs/sysid/sim.csv`。真机整体晚 = 延迟；快慢 / 超调不同 = 调转子惯量 / kd。
- **重放真机指令**（`tools/replay_sim2real.py`）：把对打时真机收到的指令放进部署用的 MuJoCo 机械臂重放，和真机实测比：各关节均方根 0.2–0.4°、最大 0.8–2.6°、时间差 ±5 ms，J4 跟随滞后真机 / 仿真 10.8° / 10.8°。最吻合的参数（延迟 5 ms、摩擦 ≈ 0、刚度 × 1.0）都在训练随机化范围里——**机械臂这一侧没有明显的 sim2real 差距**，剩下的差距在球（碰撞、旋转）和感知。

## 10. 复现当前策略

```bash
# 颠球：v5–v7 各从头训 3000 轮；v8 从 v7（model_2999）、v9 从 v8（model_4498）、v10 从 v9（model_5997）接着训
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000 \
    --run_name v10_hidden_tilt --resume --load_run <v9 的目录> --checkpoint model_5997.pt

# 对打（需要 logs/calib/cams_to_base.json，没有就先复制示例：config/calib_example/）
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Return-v4 --max_iterations 3000 --run_name lob_v4

# 放在命令最后可以用 Hydra 语法临时覆盖任意配置字段，例如：env.rewards.hit.weight=30
```

每次训练实际用的完整配置在 `logs/rsl_rl/<实验>/<run>/params/env.yaml`、`agent.yaml`。对打的训练链：v0 → v1（从 v0 第 300 轮，降低熵系数）；v2 从头训；v3 从 v2 第 1499 轮；v4 从 v3 第 2998 轮**扩展**而来（`tools/expand_return_ckpt.py`：动作缩放改到新窗口后对输出层和“上一动作”输入做等价变换，开始时给出的关节目标和 v3 完全一样）；当前的 `v4_explore` 从 v4 第 3300 轮接着训（探索噪声重设为 0.20）。
