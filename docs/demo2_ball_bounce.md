# Demo 2：颠球

把球连续颠到拍面上方约 20 cm。球可以从手里放下（10–45 cm），也可以静止放在拍上，让策略自己把它颠起来。

<table>
<tr>
<td align="center"><img src="images/demo_bounce_isaac.gif" width="380"/><br/>Isaac Lab 3.0（训练环境）</td>
<td align="center"><img src="images/demo_bounce_mujoco.gif" width="380"/><br/>MuJoCo（和真机同一套部署代码）</td>
</tr>
</table>

![真机颠球](images/bounce_real.png)

*真机记录：橙点是 D435i 测到的球底高度，黑线是用关节编码器算出的拍面中心高度，最高点在拍面上方 10–20 cm。*

## 组成

策略是 `deploy/policies/bounce_v10_it7996.{onnx,npz,pt}`，训练过程见 [05 训练](05_training.md)。控制频率 50 Hz，输出经过 EMA 的关节位置目标，限速 6 rad/s，电机端是 MIT 模式 PD。球的位置来自 D435i 红外双目（90 fps），先变成底座系里的 3D 点，再进 BallEKF（见 [04](04_vision_and_ekf.md#3-ballekf颠球用的扩展卡尔曼滤波器)）。

## 部署链路

入口是 `real/deploy_bounce.py`，MuJoCo 和真机走的是同一套代码。

1. 球：`ball_stream.py` 发来带曝光时间戳的底座系 3D 点，进 BallEKF。EKF 处理飞行和撞拍，拍面位姿用编码器正运动学的历史值，输出补偿完延迟之后“现在”的球状态。测量协方差横向 4 mm、沿视线 20 mm，重力取 9.59。
2. 调平：关节偏移 d 存在 `logs/bounce/camera_to_base.json` 的 `level_offset_deg` 里，由[球滚动调平](03_calibration.md#4-拍面调平用球滚动找真正的水平)得到。策略看到的是 q + d，电机收到的是 target − d。重力下垂不补偿，训练时策略就是带着下垂学的。
3. 伺服：默认 `--servo train`，和 Isaac Lab 里一样，每 20 ms 一个阶跃目标、6 rad/s 限速、速度目标为 0（kd 相当于刹车）。别换成“样条 + 速度前馈”，动力学一变策略就不认识了。
4. 开局：拍上先空 3 s（顺便让 `ball_stream` 重拍一次空场景），连续 4 次检测到球后策略接管。球丢了或掉到拍子下面，就回到初始姿态等下一个球。

## 真机步骤

开始之前：球拍装好（[hardware](../hardware/README.md)），D435i 摆好，外参标定和调平做完（[02](02_scene_and_cameras.md)、[03](03_calibration.md)）。红外画面要够亮，卤素灯打开，灯管别进画面。

```bash
# 终端 A（相机）：启动后前 3 s 拍子上别放球，手别进画面
python tools/ball_stream.py --show
# 窗口里绿圈是球，红圈是有多个候选时的那几个（这一帧不用）

# 终端 B（机械臂）：先跑影子模式，机械臂停在初始姿态，策略只算不动
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --mode shadow --no-wrist
#   按提示：yes 移到初始姿态 → 拍上空 3 s → yes → 在拍子中心上方 15–30 cm 放球，看打印的击球次数和动作是否正常

# 影子模式没问题再真跑，先从 15 cm 放球，手放在急停旁边
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --max-s 60 --episodes 3
```

别一直连续颠，J3 会发热。拍面歪了或者相机被碰了，按[故障恢复](troubleshooting.md)处理。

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
