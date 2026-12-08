# Demo 2：颠球

[English](en/demo2_ball_bounce.md) | **中文**

把球连续颠到拍面上方约 20 cm。球可以从手里放下（10–45 cm），也可以静止放在拍上，让策略自己把它颠起来。用的是在 Isaac Lab 里训练好的 PPO 策略，仓库里直接带了，不训练也能上真机。

<table>
<tr>
<td align="center"><img src="images/demo_bounce_isaac.gif" width="380"/><br/>Isaac Lab 3.0（训练环境）</td>
<td align="center"><img src="images/demo_bounce_mujoco.gif" width="380"/><br/>MuJoCo（和真机同一套部署代码）</td>
</tr>
</table>

![真机颠球](images/bounce_real.png)

*真机记录：橙点是 D435i 测到的球底高度，黑线是用关节编码器算出的拍面中心高度，最高点在拍面上方 10–20 cm。*

## 复现路线

> **可以直接运行仓库里的文件。** `deploy/policies/bounce_v10_it7996.npz` 就是我在真机上用的最终策略，部署脚本也不用改。机械臂是 B601-RS、球拍按仓库文件打印，相机满足第 4 步的视野要求、标定通过，就可以跳过训练（第 2 步）直接上真机。相机的位置只是建议，不用和我摆得一模一样，但每一步的检测都要做。

| 步骤 | 做什么 | 需要 |
|---|---|---|
| 1 | MuJoCo 里跑通 | 普通 Linux 电脑 |
| 2 | 训练自己的策略（可选） | NVIDIA 显卡 + Isaac Lab |
| 3 | 装真机依赖、拉起 CAN | USB-CAN |
| 4 | 装球拍、摆相机、检查视野 | 打印的球拍、D435i |
| 5 | 用机械臂标定相机 | 一个乒乓球、胶带、顶部 USB 相机 |
| 6 | 录一次认球参数 | |
| 7 | 拍面调平 | |
| 8 | 影子模式 | |
| 9 | 真机颠球 | |

### 1. MuJoCo 里跑通

环境按 [README 的级别 1](../README_zh.md#级别-1在-mujoco-里跑三个-demo) 装好，然后：

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz --yes --viewer   # 开窗口看
```

从 15–40 cm 放 5 个球，每个最多颠 30 s。正常每个球打印 `30.0 s, 90 hits, apex 19.7 +- 0.6 cm -> time` 这样的一行：坚持满时间、最高点在 20 cm 左右。

### 2. 训练自己的策略（可选）

仓库里的 `deploy/policies/bounce_v10_it7996.npz` 就是真机上用的最终策略，可以跳过这一步。想换颠球高度、来球速度，或者改了机械臂和球拍参数，才需要重新训练，见下面的[改颠球高度和球速](#改颠球高度和球速)和 [05 训练](05_training.md)。

### 3. 装真机依赖、拉起 CAN

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100    # 每次开机或重插 USB-CAN 后
python real/read_joints.py    # 只读，不使能电机：手动掰机械臂，六个关节角应该跟着变
python real/goto_pose.py --backend real                             # 第一次动：慢慢到颠球姿态，回车后回来
```

### 4. 装球拍、摆相机、检查视野

球拍按 [hardware/README_zh.md](../hardware/README_zh.md) 打印安装，拍面贴上哑光黑片（球更好认）。

相机的摆放是建议，不是硬性要求。策略本身看不到相机，它拿到的是底座坐标系里的球位置和速度，只要这个估计够准，相机放在哪都行。具体要满足这几条：

- 从拍面下方 5 cm 到上方 50 cm 这一段（`view_check.py` 检查的就是这一段），球始终在画面里，撞拍时也不被拍子或机械臂挡住。
- 高度方向不要靠深度来测。双目沿视线方向的误差最大（0.8 m 处约 1–2 cm），而颠球最需要的就是高度，所以相机要和拍面差不多高、平着看过去，不要从上往下看。
- 距离 0.6–1.0 m，红外 90 fps，曝光 1 ms 左右，画面里的球比背景亮。

参考位置是机械臂右前方、离拍面约 0.8 m、横放、基本水平、朝机器人 +y 方向看，详见 [02 场景与相机](02_scene_and_cameras.md)。

摆好后先检查视野，不需要标定。机械臂停在颠球姿态（另开一个终端跑 `python real/goto_pose.py --backend real`，到位后先别按回车），然后：

```bash
python tools/view_check.py
```

它会把拍面上方 0–50 cm 的那一列投到红外画面里，标出每个高度在画面中的位置、球的像素半径和背后的亮度。整列都要在画面里，背景不要太亮。

### 5. 用机械臂标定相机

把一个橙色乒乓球用胶带固定在拍面中心，关掉卤素灯、开房间白光：

```bash
python real/calibrate_cams.py                      # 拍面贴了黑片就加 --face-layer-mm 0.8
```

机械臂会带着球走约 20 个点（约 1 分钟），结果写进 `logs/calib/cams_to_base.json`。最后一段打印两台相机一起定位球的误差，要求中位 < 5 mm、最大 < 10 mm，会显示“通过”。不通过就看哪台相机的留一法误差大，重新摆或重新标。

目前标定脚本还需要一台顶部 USB 相机（任意型号，俯视拍面）。程序按名字 `5MP USB Camera` 找它，别的型号用 `--top-device N` 或环境变量 `REBOT_TOP_CAMERA=N` 指定 `/dev/videoN`（`ls /sys/class/video4linux/*/name` 能看到每个设备的名字）。

### 6. 录一次认球参数

`ball_stream.py` 认球用的亮度范围和球的像素大小，来自一次红外录制。第一次用、换了灯光或者换了相机位置时录一次：

```bash
python real/goto_pose.py --backend real --record 25
```

机械臂到颠球姿态并调平后，按终端提示操作：拍上不放球、手离开画面，回车；把球静止放在拍面中心，回车；再回车，从约 30 cm 高处丢几次球。录完存在 `logs/camera/two_cam/<时间>/`，`ball_stream.py` 会自动用最新的一次。录制同样需要顶部相机。

### 7. 拍面调平

断电、换拍子、换 TCP 底座之后都要重新做。球当水平仪用：

```bash
python real/goto_pose.py --backend real --target bounce --level-check
python tools/apply_level_check.py        # 写进 logs/bounce/camera_to_base.json
```

先点一下终端让它拿到键盘，把球轻放在拍面中心，往哪边滚就按哪边的方向键（1°）或 `w s a d`（0.2°），调到基本不滚按 `q`。详细说明见 [03 标定 §4](03_calibration.md#4-拍面调平用球滚动找真正的水平)。

### 8. 影子模式

```bash
# 终端 A：相机。启动后前 3 s 拍上别放球、手别进画面（它在拍空场景）
python tools/ball_stream.py --show
# 终端 B：机械臂停在初始姿态，策略照常计算但不发给电机
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --mode shadow --no-wrist
```

按提示输入 `yes` 移到初始姿态，拍上空 3 s，再 `yes`，然后在拍面中心上方 15–30 cm 放球。球在不动的拍子上弹几下，终端打印的击球次数和最高点应该和你看到的一致。

### 9. 真机颠球

影子模式没问题再真跑。先从 15 cm 放球，手放在急停旁边：

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --max-s 60 --episodes 3
```

## 运行时的进程和检测

运行时有两个进程。相机进程 `ball_stream.py` 把每帧红外图像变成底座坐标系里的一个球心坐标（带曝光时间），用 UDP 9870 发出去；控制进程 `deploy_bounce.py` 50 Hz 循环：更新 BallEKF、把球预测到当前时刻、拼观测、跑策略、限速后发给电机。

相机进程可以放到后台，控制进程留在前台，方便随时 Ctrl+C：

```bash
mkdir -p logs/bounce
nohup python tools/ball_stream.py > logs/bounce/ball_stream.log 2>&1 &
tail -f logs/bounce/ball_stream.log        # 另开终端看状态
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --mode shadow
pkill -f ball_stream.py                    # 结束后关掉相机进程
```

`ball_stream.py` 每 2 s 打印一行状态，球在画面里时应该是这样：

- “恰好一个球”接近 100 %，“几个候选”接近 0。候选多说明背景里有像球的亮点，挪开或遮住它们。
- 处理时间每帧 < 11 ms（90 fps 的预算），“曝光→发出”在 10–20 ms。
- “相机丢帧”的计数不再增长。USB 线或 USB 口不行时这里会一直涨。
- 启动时会检查相机和标定时比有没有动。动得少会自动修正，动太多会提示重新标定。

`deploy_bounce.py` 每个球结束打印一行：时长、击球次数、最高点均值和标准差、结束原因。结束原因有四种：`time`（坚持到了 `--max-s`）、`ball lost (camera)`（0.3 s 没有测量）、`ball below the paddle`（没接住）、`ball out of reach`（球水平偏出 25 cm）。经常是 `ball lost (camera)` 就先查相机，最高点明显偏离 20 cm 就先查标定和调平。

日志在 `logs/bounce/`：`*.csv` 是 50 Hz 的关节、目标、球、原始动作，`*_meas.csv` 是每一帧相机测量。

注意事项：

- 新策略一律先跑影子模式，手放在急停旁边，机械臂够得着的地方不要有人和东西。
- 关节目标限速 6 rad/s，和训练一致，不要调高。
- 别一直连续颠，J3 会发热。
- 拍面歪了或者相机被碰了，按[故障恢复](troubleshooting.md)处理。

## 部署链路

入口是 `real/deploy_bounce.py`，MuJoCo 和真机走的是同一套代码。

1. 球：`ball_stream.py` 发来带曝光时间戳的底座系 3D 点，进 BallEKF。EKF 处理飞行和撞拍，拍面位姿用编码器正运动学的历史值，输出补偿完延迟之后“现在”的球状态。测量协方差横向 4 mm、沿视线 20 mm（方向来自标定），重力取 9.59。
2. 调平：关节偏移 d 存在 `logs/bounce/camera_to_base.json` 的 `level_offset_deg` 里。策略看到的是 q + d，电机收到的是 target − d。重力下垂不补偿，训练时策略就是带着下垂学的。
3. 伺服：默认 `--servo train`，和 Isaac Lab 里一样，每 20 ms 一个阶跃目标、6 rad/s 限速、速度目标为 0（kd 相当于刹车）。别换成“样条 + 速度前馈”，动力学一变策略就不认识了。
4. 开局：拍上先空 3 s（顺便让 `ball_stream` 重拍一次空场景），连续 4 次检测到球后策略接管。球丢了或掉到拍子下面，就回到初始姿态等下一个球。

## 改颠球高度和球速

颠多高、来球多快都是训练时定的。策略的观测里没有“目标高度”这一项，所以换一个高度就要训练一个新策略；部署脚本不用改，换个 `.npz` 就行。

相关参数都在 `source/rebot_lab/spec.py`：

| 参数 | 所在类 | 默认值 | 管什么 |
|---|---|---|---|
| `TARGET_APEX` | `BOUNCE` | 0.20 m | 目标最高点（拍面上方）。奖励项 `apex_event` 在每次弹跳的最高点按离它多远打分 |
| `TARGET_APEX_STD` | `BOUNCE` | 0.05 m | 打分的宽度，偏 5 cm 还剩 0.37 分 |
| `HIT_MIN_UP_SPEED` | `BOUNCE` | 1.4 m/s | 击球后向上的速度超过它才算一次有效击球，防止策略贴着拍面快速小颠。取 √(g·TARGET_APEX) 比较合适 |
| `SPAWN_HIGH_RANGE` | `BOUNCE_V5` | (0.10, 0.45) m | 开局手放球的高度范围 |
| `SPAWN_VEL_Z` | `BOUNCE_V5` | (−0.5, 0.1) m/s | 开局球的竖直速度，想练接“往下扔”的快球就把下限调得更负 |
| `SPAWN_VEL_XY` | `BOUNCE_V5` | ±0.15 m/s | 开局球的水平速度 |
| `SPAWN_REST_PROB`、`SPAWN_LOW_PROB` | `BOUNCE_V7` | 0.30、0.15 | 球静止在拍上、球从 3–6 cm 落到拍上这两种开局的比例 |
| `MAX_TARGET_RATE` | `BOUNCE_V5` | 6 rad/s | 关节目标限速，训练和部署共用 |

几组参考值（`HIT_MIN_UP_SPEED` 按 √(g·h) 算）：

| 目标高度 | `TARGET_APEX` | `HIT_MIN_UP_SPEED` | `SPAWN_HIGH_RANGE` 建议 |
|---|---|---|---|
| 15 cm | 0.15 | 1.21 | (0.10, 0.35) |
| 20 cm（默认） | 0.20 | 1.40 | (0.10, 0.45) |
| 30 cm | 0.30 | 1.72 | (0.20, 0.55) |
| 40 cm | 0.40 | 1.98 | (0.25, 0.55) |

### 训练

想先试试，不用改代码，在训练命令后面直接覆盖配置项：

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 3000 --run_name apex30 \
    env.rewards.apex_event.params.target=0.30 \
    env.rewards.hit.params.min_up_speed=1.72 \
    'env.events.reset_ball.params.high_range=[0.20,0.55]' \
    'env.events.reset_ball.params.vel_z=[-1.0,0.1]'
```

实际生效的值会记在 `logs/rsl_rl/rebot_b601_bounce/<run>/params/env.yaml` 里，可以打开核对一下。

从仓库里训好的 20 cm 策略接着训，比从头训快得多，用 `--checkpoint` 指向它就行：

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Bounce-v10 --max_iterations 1500 --run_name apex30 \
    --checkpoint deploy/policies/bounce_v10_it7996.pt \
    env.rewards.apex_event.params.target=0.30 env.rewards.hit.params.min_up_speed=1.72
```

要长期用某个高度，直接改 `spec.py` 里对应的值，或者在 `source/rebot_lab/tasks/bounce/bounce_v5_env_cfg.py` 末尾加一个子类，再在同目录的 `__init__.py` 里注册一个新任务名：

```python
# bounce_v5_env_cfg.py
@configclass
class BounceApex30EnvCfg(BounceV10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.apex_event.params["target"] = 0.30
        self.rewards.hit.params["min_up_speed"] = 1.72
        self.events.reset_ball.params["high_range"] = (0.20, 0.55)

# __init__.py
gym.register(
    id="Rebot-B601-Bounce-Apex30",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceApex30EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)
```

TensorBoard 里看 `Episode_Reward/apex_event` 和 `Episode_Reward/hit`，前者涨上去、回合长度接近 12 s，基本就学会了。

### 导出和部署

```bash
python tools/export_actor.py logs/rsl_rl/rebot_b601_bounce/<run>/model_<轮数>.pt deploy/policies/bounce_apex30
# MuJoCo 里先看：放球高度和训练时一致，打印的 apex 应该在目标附近
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_apex30.npz --yes --drop-height 0.20 0.55
```

MuJoCo 每个球结束会打印一行 `apex 均值 +- 标准差 cm`，用来检查颠的高度对不对。没问题再上真机，命令和上面一样，换成新的 `.npz`，照样先跑影子模式。

注意几点：

- 改了 `MAX_TARGET_RATE` 的话，部署时用 `--max-joint-speed` 传同样的值。
- 相机视野有上限。`ball_stream.py` 只在拍面上方 −5 到 70 cm 的范围里找球（`tools/drop_analysis.py` 里的 `COLUMN_Z`），按默认摆放 D435i 大约能看到拍面上方 55 cm。目标高度超过 40 cm 左右，先确认最高点还在画面里，必要时把相机放远或抬高，再重新标定。
- 颠得越高，球落点越分散。训练和部署都会在球水平偏离拍面初始中心 25 cm 时判定丢球。

## 恢复系数

见 [01 硬件 §5](01_hardware.md#5-恢复系数最重要的-sim2real-参数之一)。训练用的是 0.70–0.90 的宽范围，换拍面材料一般不用重训，但要重新测一下，确认还在这个范围里。
