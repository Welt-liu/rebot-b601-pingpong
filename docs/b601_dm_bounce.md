# B601-DM 颠球实验步骤

> **更新** · 本页保留作者 DM v1 的原始实验流程。Scratch 120 的模型、标定、通信库和停止逻辑见 [DM 实机交付说明](dm_scratch120.md)。请按使用版本阅读，避免混用两套入口。

在 B601-DM 上跑颠球，从装软件到真机颠球、再到把数据发回来的完整流程。机型差异、代码怎么处理、仿真结果，见 [B601-DM](b601_dm.md)。

用的策略是 `deploy/policies/bounce_dm_v1_it9995.npz`：原版 v10 在 DM 模型上接着训练得到。**它只在仿真里验证过，这是第一次上 DM 真机。** 所以每个阶段都有通过标准，没通过就停在那一步，把数据发回来。

| 阶段 | 做什么 | 机械臂会动吗 | 大约耗时 |
|---|---|---|---|
| 0 | 准备硬件和软件 | 不动 | 30 分钟 |
| 1 | MuJoCo 仿真 | 不动 | 10 分钟 |
| 2 | 关节方向、第一次运动、量拍面位置 | 慢速动 | 20 分钟 |
| 3 | 相机：视野、外参标定、录球、调平 | 慢速动 | 1–2 小时 |
| 4 | 影子模式：策略计算，机械臂不动 | 停在颠球姿态 | 30 分钟 |
| 5 | 真机颠球 | 快速动 | 30 分钟 |
| 6 | 系统辨识（可选，重训前做） | 小幅阶跃 | 10 分钟 |

## 安全

- 机械臂的每一次运动都由站在机械臂旁边的人启动：脚本要求输入 `yes` 时由这个人输入，手放在急停上。远程连进来的人只负责准备命令和看日志。
- 机械臂够得着的范围内，不要有人和杂物。
- 停机：在机械臂终端按 Ctrl+C，脚本会慢速回到颠球姿态、再回到折叠姿态，然后断开电机。来不及就直接拍急停。
- 出现下面任何一种情况，立刻停下，把日志发回来，不要改参数再试：
  - 关节抖动或有异响；
  - 关节明显跟不上；
  - 动作和 MuJoCo 里看到的不一样；
  - 拍子撞到东西；
  - 通信报错；
  - 电机明显发烫。
- 关节窗口、6 rad/s 限速这些安全参数保持仓库里的值。

## 0. 准备

**硬件**

- B601-DM。板球平衡已经跑通，说明电机通信和零位没问题。
- 打印的球拍，装在夹爪的两个 TCP 底座之间（[hardware/README_zh.md](../hardware/README_zh.md)）。拍面建议贴哑光黑片，球更好认。
- RealSense D435i（颠球用它的红外双目，90 fps），再加一台俯视拍面的 USB 相机（任意型号，标定和录球时用）。程序按名字 `5MP USB Camera` 找这台相机；别的型号用环境变量 `REBOT_TOP_CAMERA=N` 指定 `/dev/videoN`，设备名可以用 `ls /sys/class/video4linux/*/name` 查。
- ITTF 40+ 橙色乒乓球若干、卷尺、手机（拍慢动作）。

**软件**（Linux，Python 3.10 或 3.11）

用我们给的 bundle 文件取代码，`b601-dm` 分支就是 DM 版：

```bash
git clone -b b601-dm rebot-b601-pingpong_b601-dm.bundle rebot-b601-pingpong
cd rebot-b601-pingpong
mkdir -p external && git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py
python3 -m venv .venv && source .venv/bin/activate
pip install numpy pyyaml mujoco opencv-python matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
```

**每次打开新终端**都要先执行：

```bash
source .venv/bin/activate && export REBOT_ARM=dm
```

忘了设 `REBOT_ARM=dm` 的话，脚本会按 RS 去连 `can0`，连不上就停下，不会让机械臂动。

**串口**

- `ls -l /dev/ttyACM0` 要能看到设备，当前用户要有读写权限。没有权限就执行 `sudo usermod -aG dialout $USER`，然后重新登录。
- 串口不是 `/dev/ttyACM0` 的话，改 `real/config/rebotarm_dm_arm_only.yaml` 里的 `channel`。
- 同一时间只能有一个程序占用串口，跑平衡的程序要先关掉。

## 1. MuJoCo 仿真

```bash
python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --yes
```

**通过标准**：5 个球，每个都打印出类似 `30.0 s, 88 hits, apex 19.8 +- 0.6 cm -> time` 的一行，也就是撑满 30 s，最高点约 20 cm。加 `--viewer` 可以开窗口看。

## 2. 机械臂检查

**2.1 零位和关节方向**（只读，电机不上电）

```bash
python real/read_joints.py
```

- 机械臂在折叠姿态时，每个关节都应显示 OK（|角度| < 0.15 rad）。
- 用手把大臂往上抬（肘部升高），J2 的读数应该变成正数；再把小臂往上抬（末端升高），J3 也应该变成正数。

**通过标准**：方向都对，没有 `nan`。读数是负的说明方向反了，停下。最后把机械臂放回折叠姿态，按 Ctrl+C 退出。

**2.2 第一次运动，量拍面位置**

```bash
python real/goto_pose.py --backend real --target bounce
```

机械臂以 0.3 rad/s 慢慢走到颠球姿态，到位后打印两行：

```
reached: [...] rad, error [...] deg
paddle face centre from the measured joints (FK, b601_dm_bounce.urdf): [x, y, z] m in the base frame
```

先别按回车，在这个时候：

1. 看拍面是否基本水平，是否在机械臂正前方。
2. 用卷尺量拍面中心的位置，和第二行打印的 `[x, y, z]` 比。基座坐标系的原点在 J1 转轴和底座安装面的交点，x 朝机械臂正前方，z 竖直向上。
3. 拍几张照片：侧面一张、顶上一张、球拍安装处特写一张，画面里放上尺子。

**通过标准**：实测值和打印值在 x、z 方向各差不超过 2 cm。差得更多，说明球拍在 DM 夹爪上的实际位置和训练用的模型不一样，策略会一直打偏。这时停下，把实测值和照片发回来，我们按实际位置重新训练（约 20 分钟）。

按回车，机械臂回到折叠姿态。

## 3. 相机

各步骤的详细说明见 [Demo 2 复现路线](demo2_ball_bounce.md#复现路线)第 4–7 步和 [03 标定](03_calibration.md)，下面只列命令和通过标准。

**3.1 摆相机、查视野**

- D435i 放在机械臂右前方，离拍面约 0.8 m，和拍面差不多高，平着看过去。
- 机械臂停在颠球姿态：运行 `python real/goto_pose.py --backend real --target bounce`，到位后先别按回车。
- 另开一个终端运行 `python tools/view_check.py`。

**通过标准**：拍面上方 0–50 cm 这一整列都在红外画面里，背景不亮。

**3.2 外参标定**

把一个球用胶带固定在拍面中心，关掉卤素灯、开房间灯：

```bash
python real/calibrate_cams.py              # 贴了黑片就加 --face-layer-mm 0.8
```

机械臂会带着球走约 20 个点。

**通过标准**：最后打印"通过"，即中位误差 < 5 mm、最大 < 10 mm。

注意：DM 的标定一定要用这份 DM 版代码做。它是按 DM 的正运动学来算相机外参的，之前用别的模型做的标定不能沿用。

**3.3 录球的外观参数**

```bash
python real/goto_pose.py --backend real --record 25
```

按终端提示操作：

1. 拍上不放球、手离开画面，回车；
2. 把球静止放在拍面中心，回车；
3. 再回车，**从拍面上方约 30 cm 落球 5 次以上**。

这段录像同时用来测恢复系数。

**通过标准**：录完没有报错。数据存在 `logs/camera/two_cam/<时间>/`。

**3.4 拍面调平（J4 和 J6）**

```bash
python real/goto_pose.py --backend real --target bounce --level-check
python tools/apply_level_check.py
```

先点一下终端让它拿到键盘，把球轻放在拍面中心。球往哪边滚，就按那一边的方向键（1°）或 `w s a d`（0.2°），调到球基本不滚，按 `q` 退出。

**通过标准**：球放在拍面中心不滚；`apply_level_check.py` 把 J4、J6 的偏移写进了 `logs/bounce/camera_to_base.json`。仿真里在重压力条件下再加 2° 的调平误差，成功率会掉到 30% 左右，所以这一步要做细。

## 4. 影子模式

两个终端。

终端 A，相机。启动后的前 3 s，拍上不要放球、手不要进画面：

```bash
python tools/ball_stream.py --show
```

终端 B，机械臂。会停在颠球姿态，策略照常计算但不发给电机：

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --no-wrist --mode shadow --servo-log --episodes 10
```

按提示输入 `yes`，然后在拍面中心上方落 10 个球：其中 5 个从约 15 cm，5 个从约 30 cm。

**检查**：

- `ball_stream.py` 每 2 s 打印一行状态。球在画面里时，"恰好一个球"接近 100%，每帧处理时间 < 11 ms，"曝光→发出"在 10–20 ms，相机丢帧数不再增长。
- `deploy_bounce.py` 每个球打印的击球次数、最高点，要和你看到的一致。
- 跑完后用下面的命令看球的实际落点、拍面高度和倾斜：

  ```bash
  python3 tools/bounce_impacts.py bounce_real_shadow_<时间>
  ```

  `<时间>` 换成刚才那次的日志名。

**通过标准**：

- 每个球都检测得到；
- 击球次数和最高点与实际相符；
- `bounce_impacts.py` 显示的落点离模型拍面中心的平均偏差在 1 cm 以内；
- 最低点的球心高度接近球半径（约 20 mm）。

偏差明显的话先别进入第 5 阶段，把日志发回来。

## 5. 真机颠球

**5.1 第一次：短时间、少量球**

终端 A 的 `ball_stream.py` 保持运行。终端 B：

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --no-wrist --servo-log --max-s 20 --episodes 3
```

每个球都在拍面中心上方约 15 cm 处松手。每个球结束会打印一行，结束原因的含义：

| 结束原因 | 含义 | 先查什么 |
|---|---|---|
| `time` | 撑满了 `--max-s` | |
| `ball lost (camera)` | 0.3 s 没有相机测量 | 相机：视野、光线、录球参数 |
| `ball below the paddle` | 没接住 | 标定、调平、拍面位置 |
| `ball out of reach` | 球水平偏出 25 cm | 标定、调平、拍面位置 |

跑完后检查电机日志，看跟踪滞后、发送有没有超时：

```bash
python3 tools/servo_report.py logs/bounce/<日志名>_servo.npz
```

**通过标准**：

- 没有触发上面"安全"一节列的任何一种停止情况；
- 至少有一个球能连续颠好几下；
- 结束时打印的 `bad readings` 和 `overruns` 很少。

**5.2 正式记录**

5.1 正常的话：

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm --no-wrist --servo-log --max-s 60 --episodes 5
```

- 每轮最多连续颠 1–2 分钟，然后休息几分钟。
- J3、J4 摸着明显发烫，或者电机日志里的温度明显上升（比如超过 60 °C），就停下来等它降温。

**5.3 对照（可选）**

在同样的条件下，再用原版 v10 跑一轮：

```bash
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --servo-log --max-s 60 --episodes 5
```

不加 `--policy-arm` 时，脚本会自动做 RS→DM 的球坐标平移。仿真里两个策略都能颠满；真机上的差别，正好说明 DM 的哪些地方和模型不一样。

## 6. 系统辨识（可选，重新训练前做）

```bash
mkdir -p logs/sysid
python real/sysid_real.py --backend real --joints 2 3 4 6 --amp 0.1 --out logs/sysid/dm_real.csv
```

**注意，这个脚本不会问 `yes`。** 一运行，机械臂就会从当前位置以 0.4 rad/s 走到 Reach 姿态（拍面大约在基座前方 0.43 m、高 0.43 m），然后依次对 J2、J3、J4、J6 做 ±0.1 rad 的阶跃。运行前确认机械臂在折叠姿态，周围没有障碍，手放在急停上。

这份数据用来测 DM 的指令延迟、阻尼和摩擦，重新训练时就能用实测值，不用再靠猜。

## 要发回的数据

在仓库根目录打包：

```bash
tar czf dm_bounce_$(date +%Y%m%d).tar.gz logs/bounce logs/calib logs/sysid
```

另外附上：

- 第 2.2 步打印的拍面中心（FK 值）、卷尺实测值，以及照片；
- 第 4、5 阶段两个终端的完整输出（复制文字就行）；
- 下面这张记录表；
- 如果有的话，固定机位拍的侧面慢动作视频：手机放在机械臂侧面，镜头和机械臂的前后方向垂直。

打包进去的文件都是什么：

- `logs/bounce/bounce_real_<模式>_<时间>.csv`：50 Hz 的关节、目标、球的估计、策略原始输出。
- `logs/bounce/*_meas.csv`：每一帧相机测量。
- `logs/bounce/*_servo.npz`：200 Hz 的发送目标、实测关节、电机力矩和温度。
- `logs/bounce/camera_to_base.json`：调平偏移。
- `logs/calib/`：相机外参和标定图片。
- `logs/sysid/`：系统辨识。

## 实验记录表

| 时间 | 阶段 / 模式 | 策略 | 球数 | 每球时长 | 击球数 | 最高点 | 结束原因 | 温度、异常、备注 |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |
