# 05 训练与 Sim2Real

板球平衡用经典控制（[Demo 1](demo1_ball_balance.md)），颠球和对打用强化学习：在 Isaac Lab 3.0 里开 4096 个环境并行，用 rsl-rl 的 PPO 训练，导出后先在 MuJoCo 里用真机部署代码跑，再上真机。

PPO 算法本身（策略梯度、GAE、重要性采样、clip）的推导见 [PPO 学习笔记](ppo_notes/)：先看 [01 原理主线](ppo_notes/01_PPO原理笔记_从策略梯度到PPO.pdf)，再看 [03 详细推导](ppo_notes/03_PPO数学概念整理与详细推导_批注版.pdf)。

## 1. 整体流程

```mermaid
flowchart LR
  S["spec.py<br/>唯一参数来源"] --> U["tools/make_urdf.py<br/>SDK URDF + 球拍连杆<br/>（打印后的质量 / 惯量）"]
  U --> T["scripts/train.py<br/>Isaac Lab，4096 环境，PPO"]
  T --> EX["tools/export_actor.py<br/>.pt → .onnx + .npz"]
  EX --> MJ["MuJoCo<br/>真机部署的同一套代码"]
  MJ --> RS["真机：影子模式 → 运行"]
```

改参数只改 `source/rebot_lab/spec.py`，改完运行 `python3 tools/make_urdf.py --task bounce`（或 `return`），然后再训练。仿真和真机都从这个文件读参数。

### 一次训练里发生了什么

```
bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000
  ├─ il.sh                      切 conda 环境，cd 到项目根目录，用 Isaac Lab 的 Python 运行
  ├─ scripts/train.py           原样转交参数 → scripts/_isaaclab_runner.py
  │     import rebot_lab.tasks  → gym.register 登记任务名
  └─ Isaac Lab 自带的 rsl_rl 训练入口
        环境配置  source/rebot_lab/tasks/bounce/
        PPO 配置  tasks/bounce/agents/rsl_rl_ppo_cfg.BouncePPORunnerCfg
        循环：① 每个环境采 24 步（每步 20 ms = 4 个 5 ms 物理步）
              ② critic 估价值，GAE 算优势    ③ PPO 更新    每 100 轮存 model_<轮数>.pt
```

代码里的中文导读注释都以 `# 【注】` 开头：`grep -rn "【注】" il.sh scripts tools/export_actor.py source/rebot_lab`。

## 2. 机器人模型

- URDF：`tools/make_urdf.py` 以官方 SDK 的 URDF（实测质量、SDK 关节正方向）为基础，生成训练用的 `assets/b601_rs/urdf/b601_rs_{reach,bounce,return}.urdf`。夹爪手指固定（质量保留），球拍作为一个连杆加进去（质量 / 质心 / 惯量来自打印切片，见 [hardware](../hardware/README.md)）。
- 仓库里提交的 `b601_rs_bounce.urdf` 球拍是 88.5 g，`bounce_v10_it7996` 就是用它训出来的。现在重新运行 `make_urdf.py --task bounce` 会按 `hardware/out/paddle_print_props.json` 的切片数据写成约 99 g（加上了螺丝螺母，更接近实物）。两种都能用：只跑仓库里的策略不用重新生成；自己重训时建议先重新生成，再用你实际打印的拍子称一下重量对照。
- 执行器：`ImplicitActuator`，kp / kd 等于真机 MIT 增益，仿真里的 PD 和电机里的 PD 是同一个。

## 3. 颠球的 MDP

### 动作

- 6 维，每维 [−1, 1]，线性映射到初始姿态附近的关节窗口（`spec.BOUNCE*.JOINT_LIMITS`，比硬件限位窄得多。窗口越窄，动作分辨率越高，真机也越安全）；
- 经过 EMA 平滑（α = 0.3）后作为关节目标，再加上随机指令延迟和目标限速（6 rad/s，部署用同一个限速）；
- 实现在 `source/rebot_lab/mdp/actions.py`（延迟、零点偏差、限速、摩擦都在这里）。

### 观测（非对称 actor-critic）

| | 内容 | 维度 |
|---|---|---|
| actor（真机能拿到的） | 关节角（相对初始姿态）6、关节速度 6、球在底座系的位置 3、速度 3、上一步动作 6 | 24 |
| critic（只在训练时用） | 上面这些量的真值 + 球拍位置和法向 | 30 |

actor 看到的球是卡尔曼滤波器的输出，和真机部署用的是同一个滤波器（见 [04 视觉](04_vision_and_ekf.md#4-训练里用的是同一个滤波器)）。

### 奖励

| 项 | 作用 |
|---|---|
| 存活 | 球没掉就持续加分 |
| 最高点事件（主奖励） | 每次弹跳在最高点按离目标 0.20 m 的远近打分，最多 +1 |
| 击球事件 | 出拍速度 ≥ 1.4 m/s 的击球才算，每次 +0.5 |
| 球在拍正上方 | 只在球飞在空中时计算 |
| 球拍倾斜、偏离初始位置 | 惩罚 |
| 动作变化率、关节速度 | 惩罚，让动作平滑 |
| 关节偏离初始姿态（L1） | 惩罚，防止换一个构型去颠球 |
| J3 力矩 | 惩罚，J3 长时间贴着额定力矩会发热 |
| 掉球 | −2 |
| 球停在拍面上 | 惩罚，防止学会接住球不动 |

主奖励按最高点给，不按击球次数给。按击球次数给分的话，策略会让球贴着拍面高频小幅弹跳来刷次数。

### 开局

55 % 手放球（拍面上方 10–45 cm，水平 ±5 cm，带一点初速度），15 % 小落差（3–6 cm），30 % 球静止躺在拍面上（策略要自己把它颠起来）。回合 12 s（600 步）。

## 4. 域随机化：把真机的毛病放进训练

| 类别 | 训练里的随机化 | 来源 |
|---|---|---|
| 球 | 实际恢复系数 0.70–0.90，质量 ±10 %，飞行中随机小扰动 ±0.1 m/s（旋转、气流） | 黑色拍面实测 0.73–0.89 |
| 球拍 | 质量 ±15 % | 打印件 74–116 g |
| 指令延迟 | 10–45 ms | Python → USB-CAN → 电机 |
| 关节摩擦 | 0–1.3 × 实测值（库仑 + 粘性，用目标偏移 −τ/kp 实现，对隐式 PD 是精确的） | 搬运日志辨识 |
| 电机 | PD 增益 ±20 %，转子惯量 × 0.5–2 | |
| 静态误差 | 每个关节常值偏差 std 0.6° | 零位、调平残差 |
| 看不见的拍面倾斜 | 零点误差 b：电机到 target + b，策略读到 q − b；手腕 J4 / J6 的 b 加大到 1.5°（拍面俯仰 / 横滚各 ~1.7°，最大 ~4°） | 真机上真正的水平未知 |
| 感知 | 剩余延迟 0–40 ms、位置噪声 4 mm、速度噪声 0.08 m/s、标定偏差 6 mm；观测经过卡尔曼滤波，每局丢帧率 0–60 % | D435i 跟踪器 + EKF 实测 |

球拍也要加材质。用随机化事件（张量接口）改写球的材质后，Isaac 里的恢复系数是按球和拍取平均合成的，而 URDF 导入的球拍材质恢复系数是 0，所以球拍也要加一个材质事件。实际恢复系数 = 0.945 × (e_球 + e_拍) / 2。

## 5. PPO 配置

| 参数 | 值 |
|---|---|
| actor / critic 网络 | MLP 256-128-64，ELU；actor 输出 6 维高斯均值（真机只用均值） |
| 观测归一化 | 关（导出的 ONNX 直接吃原始观测，真机不用额外的均值 / 方差文件） |
| 每轮采样 | 4096 环境 × 24 步 ≈ 9.8 万条 |
| clip / epochs / mini-batches | 0.2 / 5 / 4 |
| 学习率 | 1e-3，自适应（desired_kl = 0.01） |
| γ / λ | 0.99 / 0.95 |
| 熵系数 | 颠球 0.005；对打 0.0005 |
| 初始噪声 std | 1.0 |

训练速度（RTX 5080）：颠球 3000 轮约 27 分钟。

## 6. 对打的 MDP（简述，详见 [Demo 3](demo3_table_tennis.md)）

- 观测 25 维：关节角（带隐藏零点误差）6 | 关节速度 6 | 球 (p, v, seen) 7 | 上一动作 6。球来自 `ReturnBallObservation`，按真实 D435i 视锥判断看不看得到，再经过卡尔曼滤波（和部署用的同一个）。
- 动作：同颠球（延迟、EMA 平滑的关节目标），α = 0.5（挥拍要快），限速 5 rad/s。另外有动作区墙：如果某一步的关节目标会让拍子中心出动作区，这一步就不执行（GPU 正运动学 `fk_torch.py`，部署里做同样的判断）。
- 来球：每局一个，人在 x 1.0–1.4 m，飞行 0.35–1.0 s，旋转 0–25 转/秒。用打靶法把空气阻力、马格努斯力、有效重力都算进去，飞行中由 `BallAeroAction` 每个物理步施加。
- 裁判（`TableTennisJudge`）：击中后球回出 12 cm 时，预测它到人所在平面的位置，按离人手（高 0.55 m）的距离打分。
- 奖励：击中 +1，回球最多 +5，漏球 −1；击中前有引导项（拍子对准来球轨迹，拍面朝向能把球反射到目标的方向）；平滑、靠近准备姿态；安全惩罚（关节 > 3 rad/s、进窗口外侧 10 %、原始动作超出 [−1, 1]）。

## 7. 训练和导出

```bash
# 颠球
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000

# 对打（读 logs/calib/cams_to_base.json 判断相机看得到哪里：用你自己真机标定出来的那份；
#      还没标定就先复制示例 config/calib_example/，但那是我的相机位置）
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Return-v4 --max_iterations 3000

# 在已有的 checkpoint 上接着训（也可以直接用仓库里的 deploy/policies/bounce_v10_it7996.pt）
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 2000 \
    --checkpoint logs/rsl_rl/rebot_b601_bounce/<run>/model_<轮数>.pt

# 导出成 .onnx + .npz（需要 torch，在 env_isaaclab3 里运行）
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_<轮数>.pt deploy/policies/my_bounce_v10
```

- 命令最后可以用 Hydra 语法临时覆盖任意配置字段，例如 `env.rewards.hit.weight=30`。改颠球高度和来球速度的完整做法见 [Demo 2](demo2_ball_bounce.md#改颠球高度和球速)。
- 每次训练实际用的完整配置在 `logs/rsl_rl/<实验>/<run>/params/env.yaml`、`agent.yaml`。
- 对打训练里的相机视锥来自 `logs/calib/cams_to_base.json`（一半回合换成更宽的通用视野），观测噪声按“深度沿 y 方向”设定。相机摆得和参考位置差很多、仓库里的对打策略又过不了 [Demo 3 的检测](demo3_table_tennis.md#复现路线)，就用自己的标定文件重新训练。颠球训练不读相机位姿，不受影响。
- 对打策略导出时文件名里要带 `v4`（例如 `my_return_lob_v4`），`deploy_return.py` 按名字选安全区和关节窗口参数。
- 导出的 `.npz` 直接给 `real/deploy_*.py` 用（MuJoCo 和真机一样），见 [README 的本地运行](../README_zh.md#本地运行)。
