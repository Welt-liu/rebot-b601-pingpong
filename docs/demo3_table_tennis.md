# Demo 3：对打（高吊球回球），还在优化中

[English](en/demo3_table_tennis.md) | **中文**

> **对打还在开发中，建议在本地自己训练、部署，并等待后续版本更新。** 机械臂这边（安全区、看门狗、挥拍）已经在真机上跑通，击球附近的双目配对和来球分布还在改。仓库里的 `return_lob_v4_explore_it4500` 是按我的相机位置训练的，你的相机布置不同时不一定能直接用（原因见[相机对这个策略有多重要](#相机对这个策略有多重要)）。最好先完成真机标定，再用自己的标定在本地重新训练（第 2 步），然后按下面的路线一步步检测。第一次上真机只用很轻的吊球。

人站在机械臂正前方 1.0–1.4 m，把球斜着打或抛过来（吊球）。拍面朝人后仰约 30°，先收拍再从下往上托，把球同样以吊球送回人手边。没有球台，球不落地。

![MuJoCo 回球](images/demo_return_mujoco.gif)

*MuJoCo（真机部署代码，2× 慢放）。*

## 复现路线

| 步骤 | 做什么 | 需要 |
|---|---|---|
| 1 | MuJoCo 里跑通 | 普通 Linux 电脑 |
| 2 | 用自己的标定训练策略（建议） | NVIDIA 显卡 + Isaac Lab |
| 3 | 真机准备：依赖、CAN、球拍、相机、标定、认球参数、调平 | 和颠球一样 |
| 4 | 用自己的标定在 MuJoCo 里再跑一次 | |
| 5 | 虚拟来球：真机挥拍，不用相机 | |
| 6 | 影子模式：真球，机械臂不动 | |
| 7 | 真机对打 | |

第 5、6、7 步每跑完一次，都用 `tools/check_return_log.py` 检查一遍日志，见下面的[多个关节到达限制](#多个关节到达限制)。

### 1. MuJoCo 里跑通

对打仿真要知道 D435i 能看到哪段飞行，先拷一份示例相机位姿：

```bash
mkdir -p logs/calib && cp config/calib_example/cams_to_base.json logs/calib/
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --balls 20
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --video logs/return.mp4   # --video 要先 pip install imageio imageio-ffmpeg
```

每个球打印一行结果，最后有汇总。`skipped (path outside the hit zone)` 是正常的，只有预测轨迹穿过击球区的球才会打。汇总里 `safety stops: 0` 才对。

### 2. 用自己的标定训练策略（建议）

```bash
OMNI_KIT_ACCEPT_EULA=YES bash il.sh scripts/train.py --task Rebot-B601-Return-v4 --max_iterations 3000
python tools/export_actor.py logs/rsl_rl/rebot_b601_return/<run>/model_<轮数>.pt deploy/policies/my_return_lob_v4
```

训练会读 `logs/calib/cams_to_base.json` 里的相机位姿来决定球在哪段飞行能被看到，所以先做第 3 步里的相机标定，再回来用自己的相机位姿训练。只想先看看效果，也可以直接用仓库里的策略走第 4–6 步的检测。导出的文件名里要带 `v4`，`deploy_return.py` 按名字选安全区参数。训练细节见 [05 训练](05_training.md)。

### 3. 真机准备

和颠球完全一样，按 [Demo 2 的第 3–7 步](demo2_ball_bounce.md#复现路线)做：装依赖和 CAN、装球拍、摆相机并检查视野、用机械臂标定、录一次认球参数、拍面调平。

对打对相机的要求比颠球多一点，见下面的[相机对这个策略有多重要](#相机对这个策略有多重要)。

### 4. 用自己的标定在 MuJoCo 里再跑一次

标定完成后 `logs/calib/cams_to_base.json` 就是你自己的相机。MuJoCo 仿真会按这个位姿模拟 D435i 的视野、沿视线的噪声和延迟，所以再跑一次就能提前看出发布的策略在你的相机布置下表现怎么样：

```bash
python real/deploy_return.py --backend mujoco --policy deploy/policies/return_lob_v4_explore_it4500.npz --yes --balls 40
python tools/check_return_log.py
```

击中率和示例相机下差不多，检查也是 OK，就可以继续。差很多的话，先调整相机，或者用自己的标定重新训练。

### 5. 虚拟来球：真机挥拍

不需要相机和真球。软件按训练时的来球分布生成吊球，按 D435i 的视野、90 fps、延迟和沿视线噪声交给滤波器，球在真实的拍子上（实测关节角的正运动学）反弹并判分，机械臂是真的在挥拍：

```bash
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --phantom --balls 3
python tools/check_return_log.py
```

### 6. 影子模式：真球，机械臂不动

```bash
# 终端 A：相机，工作空间是从人到拍子的整条通道
python tools/ball_stream.py --show --volume return
# 终端 B：策略照常计算，机械臂停在准备姿态
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow
```

人站在正前方 1.0–1.4 m 轻轻抛吊球。影子模式下机械臂不动，但策略算出来的关节目标照样写进日志，所以跑完用 `python tools/check_return_log.py` 检查，就能在机械臂真动之前看出策略会不会把关节推到极限。

### 7. 真机对打

影子模式的日志检查是 OK 才去掉 `--mode shadow`。第一次只抛很轻、正对拍子的吊球，人站在急停旁边。每次结束后再跑一遍 `python tools/check_return_log.py`。

## 多个关节到达限制

这是真机上碰到过的问题：一次漏球之后，J2、J3、J4、J6 几个关节同时冲到各自窗口的极限，机械臂扭成一个别扭的角落姿态，策略的原始动作达到 12（训练时 95 % 的动作在 2.4 以内）。

原因是策略跑到了训练里从没见过的状态上，这时它的输出基本是乱的。会把它带到这种状态的情况有：

- 漏球以后，或者球已经过了拍子还在继续跑。早期训练在漏球时就结束回合，策略没学过漏球后怎么办。
- 球已经很近了才开始挥拍。
- 球的估计不对：击球附近双目配错、标定有误差、相机被碰过，策略在追一个不存在的球。
- 球不在击球区里，策略硬去够。
- 断电后零点变了，又没重新调平，策略以为的关节角和实际不一样。

现在训练和部署里已经加了这些处理：

- 训练时漏球或回球后回合再继续 0.3 s，让策略学会平稳收回；关节进入窗口外侧 10 % 有惩罚（`spec.RETURN` 的 `POST_EVENT_S`、`WINDOW_MARGIN`）。
- 部署时只在第一次跟踪到球时判断一次要不要打，之后不再改判，避免很晚才起拍。
- 球已经到了拍面后面或下面，这一拍立刻结束，平滑回准备姿态。
- 动作区是指令的墙：会让拍子中心出动作区的关节目标不执行。拍子实际出动作区 5 cm 就中止这一拍。
- 看门狗：任一关节落后指令 20° 以上且在往反方向走、或落后 50° 以上，连续 3 步；或任一关节超过 6 rad/s；或原始动作超过 5。满足任一条就安全停止，慢慢回准备姿态，结束这次运行。

检测用 `tools/check_return_log.py`，它读最新的 `logs/return/*.csv`（也可以指定文件），列出每个关节的目标和实测范围、在窗口边上的时间比例、原始动作的最大值。正常挥拍时最多一个关节短暂碰到窗口边（J5 挥拍时会贴边 0.2 s 左右），原始动作在 3 以内。出现下面任一情况会报 WARNING：

- 两个或更多关节同时在窗口边上；
- 某个关节在窗口边上停留超过 0.4 s；
- 原始动作超过 3。

报了 WARNING 就先别让机械臂真动，按顺序查：`ball_stream.py` 的状态行是否正常、相机有没有被碰（它启动时会检查）、标定误差是否通过、断电后有没有重新调平、抛的球是不是在击球区里。看门狗默认打开，不要关。

## 相机对这个策略有多重要

策略的输入是滤波器给出的球位置、速度和“看没看到”，加上关节状态，相机不直接进策略。但对打训练时用到了相机：

- 训练按 `logs/calib/cams_to_base.json` 里的相机位姿判断球在哪段飞行能被两个红外相机同时看到，看不到的帧就没有测量。发布的策略一半回合用的是作者的相机视野，另一半用一个更宽的通用视野（看得更早）。
- 测量噪声按“深度沿机器人 y 方向”设置（y 12 mm，x、z 2 mm），对应相机在机械臂侧面、朝 +y 看。

所以，相机也放在机械臂侧面、平着看、能看到球落向拍子的最后一段（越早看到越好），发布的策略可以直接用。如果相机放在正前方或正后方（深度沿来球方向），或者看到的飞行比示例少，策略就超出了训练时的情况，建议用自己的标定重新训练。不管怎样放，都先做第 4 步，用自己的标定在 MuJoCo 里跑一遍看结果。

## 运行时的进程和检测

运行时有两个进程。相机进程 `ball_stream.py --volume return` 在从人到拍子的整条通道里找球，用 UDP 9870 发出去；控制进程 `deploy_return.py` 50 Hz 循环，每个球的流程是：准备姿态等着 → 滤波器看到 2 帧、球朝机械臂来、预测轨迹穿过击球区 → 策略接管 → 碰到拍子后 0.1 s、球过了拍子或 0.3 s 没有测量 → 平滑回到准备姿态。

相机进程可以放到后台，控制进程留在前台，方便随时 Ctrl+C：

```bash
mkdir -p logs/return
nohup python tools/ball_stream.py --volume return > logs/return/ball_stream.log 2>&1 &
tail -f logs/return/ball_stream.log        # 另开终端看状态
python real/deploy_return.py --backend real --policy deploy/policies/return_lob_v4_explore_it4500.npz --mode shadow
pkill -f ball_stream.py                    # 结束后关掉相机进程
```

`ball_stream.py` 的状态行怎么看，见 [Demo 2 的运行时检测](demo2_ball_bounce.md#运行时的进程和检测)。

`deploy_return.py` 每个球打印一行：结果（`touched`、`passed`、`lost (camera)`、`skipped`，或者 `ABORT`、`SAFETY STOP`）、有没有打、有没有击中、回球得分。结束时打印汇总，重点看：

- `safety stops` 应该是 0。出现安全停止，程序会停下，先查原因再继续。
- `targets stopped by the wall` 偶尔有几步正常，很多说明策略老想往动作区外面走。
- `tracking lag (deg)`：关节落后指令的角度。正常挥拍 J4 最多落后 30° 左右，其它关节更小。
- `max joint speed`：MuJoCo 里最快的关节在 3.4 rad/s 左右，明显更快就要注意（看门狗在 6 rad/s 停机）。

日志在 `logs/return/`：`*.csv` 是 50 Hz 的关节、目标、球、原始动作，`*_meas.csv` 是相机测量，真机还有 200 Hz 的电机记录 `*_servo.npz` 和每个球的结果 `*_balls.jsonl`。

注意事项：

- 新策略一律先跑虚拟来球和影子模式，日志检查 OK 再真动。
- 人站在急停旁边，机械臂够得着的地方不要有东西。
- 只抛轻的吊球，击球区外的球机械臂不会打，不用去追。
- 断电、换拍子之后要重新调平，相机被碰了要看 `ball_stream.py` 的提示。

## 为什么是高吊球 + 现在的拍子

- 现在的拍子垂直于前臂安装，要让拍面朝前，只能把手腕折到离关节极限很近的别扭姿态，所以不打平飞球。拍面转 90° 的备选拍子在 `hardware/out/paddle_fwd.*`，暂时不用。
- 吊球更简单。球斜着落下来（约 50–60° 向下），拍面朝人后仰约 33° 时，静止反射就能把球以约 55° 的弧线送回去；恢复系数 0.8 损失的那部分，拍子沿法线以约 0.4 m/s 往上推一下就补回来了。
- 准备姿态：拍面中心 (0.45, 0.10, 0.35) m，法线 (0.5, 0, 0.866)，离关节极限 48°（`spec.RETURN.DEFAULT_JOINT_POS`）。比中线偏左 10 cm，离右侧的 D435i 远一点，能看到更长一段来球。

## 安全区

先根据机械臂自身的姿态和关节限制算出准备击球时的最大活动范围，再取安全阈值。所有动作都在阈值内，超出就不动；只打穿过安全区的球。

![工作空间](images/fig_return_workspace.png)

`tools/return_workspace.py` 在 2.5 cm 网格上对拍子中心做逆解（从准备姿态出发，保持同一分支，拍面法线和准备姿态的法线相同），用 MuJoCo 凸包算碰撞间隙（脚本要 scipy）。安全阈值：每个关节离硬件极限 ≥ 20°；离奇异位形够远（6×6 雅可比最小奇异值 ≥ 准备姿态的 0.35）；离桌面和自身各部件 ≥ 3 cm，拍沿离桌面 ≥ 6 cm；从准备姿态直线插值过去不碰撞；拍面还能往左 / 右 / 下各转 15° 来瞄准回球。

算出来是绕底座的一圈扇形环，只有约 15 cm 高（往下 J3 余量不够，往上 J4 接近 −90°，也接近奇异位形）：

| 区域 | 范围（r = 离底座竖轴的距离，φ = 从 +x 起的方位角，z = 拍子中心高度） |
|---|---|
| 击球区 | r 0.40–0.56 m、φ ±45°、z 0.30–0.35 m |
| 动作区（加收拍 / 送拍余量） | r 0.32–0.64 m、φ ±55°、z 0.20–0.45 m |
| 关节窗口（策略动作范围） | J1 −58~73°、J2 24~113°、J3 20~127°、J4 −67~35°、J5 −18~53°、J6 −40~46° |

训练和部署用同一套规则：动作区是指令的墙，推墙有惩罚；拍子实际出动作区 5 cm，训练里回合结束并扣分，部署里中止这一拍；只打穿过击球区的球，区外的球击中了也不给奖励，改为奖励关节保持在准备姿态；回球目标是人所在的位置（出手点的 x、y，高 0.55 m）。

## 训练要点

MDP 见 [05 训练](05_training.md) 第 6 节。主要设置：

- 来球分布（`spec.RETURN_V4`）：人站在 x 1.0–1.4、y −0.30…0.40 m，出手高度 0.20–0.75 m；飞行 0.35–1.0 s（从平推到高吊球）；旋转 0–25 转/秒（以上 / 下旋为主，带侧旋）；空气阻力、马格努斯力、有效重力都随机。瞄准点：45 % 正向（准备位置左右 6 cm 的竖条），30 % 击球区内任意位置，15 % 刚出区 0–12 cm，10 % 明显够不到（12–40 cm），算下来约 71 % 的球该打。
- 平稳挥拍：限速 5 rad/s，挥速奖励上限 0.8 m/s；惩罚关节 > 3 rad/s、拍子侧移、进窗口外侧 10 %、原始动作超出 [−1, 1]；击中或漏球后多跑 0.3 s，让策略学会收拍。
- 错误测量：训练时注入少量错误的球测量，滤波器门限 10 cm，策略不会被一帧错点带偏。
- 熵系数 0.0005（用 0.005 时动作噪声会失控变大）。
