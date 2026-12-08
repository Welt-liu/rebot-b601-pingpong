# Demo 1：板球平衡

[English](en/demo1_ball_balance.md) | **中文**

球放在拍面任意位置，机械臂倾斜拍面把它滚回中心并稳住；也可以从 10–30 cm 高处把球丢到拍上，控制器等它弹完再接住。球被拿走或掉下去，拍面回到水平等下一个球。只动 J4、J6 两个手腕关节。

这个 demo 用经典控制，不需要训练，也不需要相机外参标定，是三个里最容易在真机上复现的，建议从它开始。

![板球平衡真机数据](images/balance_real.png)

*真机记录：t = 0 前球被放到拍上（偏离中心 5–8 cm），约 1.5 s 回到 ±2 cm 以内，之后慢慢收进 1 cm。t ≈ 7.5 s 时球又偏出去约 3 cm，约 2 s 后被拉回。下图是控制器发出的拍面倾角，都在几度以内。*

## 复现路线

| 步骤 | 做什么 | 需要 |
|---|---|---|
| 1 | MuJoCo 里跑通 | 普通 Linux 电脑 |
| 2 | 装真机依赖、拉起 CAN | USB-CAN |
| 3 | 装球拍、摆相机 | 打印的球拍、D435i |
| 4 | 真机运行 | 以上全部 |

### 1. MuJoCo 里跑通

环境按 [README 的级别 1](../README_zh.md#级别-1在-mujoco-里跑三个-demo) 装好，然后：

```bash
python real/balance_ball.py --backend mujoco --yes --episodes 3
python real/balance_ball.py --backend mujoco --yes --episodes 3 --sim-drop-height 0.2   # 从 20 cm 丢球
python real/balance_ball.py --backend mujoco --yes --viewer                             # 开窗口看
```

延迟、传感器噪声、关节误差默认都开着。正常输出是每局一行 `ok: ... settled (<1 cm) after ... s`，最后一行类似 `3 episodes: 3 kept on the paddle`。有一局掉球就先别上真机，看看报错。

### 2. 装真机依赖、拉起 CAN

```bash
pip install matplotlib pillow imageio imageio-ffmpeg pyrealsense2 "motorbridge>=0.4.9"
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100    # 每次开机或重插 USB-CAN 后
python real/read_joints.py    # 只读，不使能电机：手动掰机械臂，六个关节角应该跟着变
```

### 3. 装球拍、摆相机

球拍按 [hardware/README_zh.md](../hardware/README_zh.md) 打印安装。这个 demo 的跟踪器要找白色的圆形拍面，所以拍面不要贴黑片。

相机位置没有硬性要求，只要能同时看清整个拍面和球就行，不用标外参。参考位置是机械臂右前方约 0.8 m、和拍面差不多高，见 [02 场景与相机](02_scene_and_cameras.md)。

### 4. 真机运行

两个终端，先开相机：

```bash
# 终端 A：相机（一直开着）
python tools/d435_ball_tracker.py --udp 127.0.0.1:9870
# 终端 B：控制
python real/balance_ball.py --backend real
```

每个动作前都要在终端 B 输入 `yes`：

1. 机械臂从折叠零位出发，以 0.3 rad/s 慢慢移到接球姿态。
2. 拍上先不放球。J4、J6 各转 3° 再回来，测出关节到拍面倾斜的 2×2 映射，再按相机 IMU 把拍面调平。
3. 把球放到拍面任意位置，或者从拍面中心上方 10–30 cm 松手丢下去，它会滚回中心停住。

任何时候 Ctrl+C，机械臂都会慢慢回零位再关电机。

## 运行时的进程和检测

运行时有两个进程。相机进程（`d435_ball_tracker.py`）每帧找到拍面和球，通过 UDP 9870 发给控制进程；控制进程（`balance_ball.py`）以 50 Hz 跑滤波器和 PID，把 J4、J6 的目标发给电机。

相机进程可以放到后台，控制进程留在前台，方便随时 Ctrl+C：

```bash
mkdir -p logs/balance
nohup python tools/d435_ball_tracker.py --udp 127.0.0.1:9870 --headless > logs/balance/tracker.log 2>&1 &
python real/balance_ball.py --backend real
pkill -f d435_ball_tracker.py      # 结束后关掉相机进程
```

第一次建议带窗口跑（不加 `--headless`），能直接看到拍面轮廓和球有没有被认出来。

每次启动都看一下这几处：

- 启动时打印 `paddle at the catch pose: tilt ... deg, normal noise ... deg`。法线噪声越小越好，到了几度说明拍面没认稳（光线不够、拍面不是白色、相机太远）。
- 接着打印 `tilt map d(delta)/d(q4,q6) = ...`。两个关节的倾斜方向应该大致垂直；不合理时程序会直接报 `implausible tilt map` 并停下。
- 放球后终端会打印 `ball on the paddle at (...) cm -> balancing`。球明明在拍上却一直没有这一行，说明球没被认出来。
- 日志在 `logs/balance/`，每 20 ms 一行：状态、偏差 ex / ey、速度、倾角指令。

注意事项：

- 拍面离水平最多倾斜 `--max-tilt` 度，只动 J4、J6，第 7 轴（夹爪）永远不碰。
- 丢球尽量对准拍面中心。球第一下就弹出拍面是接不住的。
- 贴了黑片的话，跟踪器找不到拍面，要先揭下贴片。用腕部相机（`--ball-source wrist|both`，见 `python real/balance_ball.py --help`）也一样：启动时的倾斜标定还是要 D435i 先找到拍面。
- 相机 IMU 可能有 1–3° 的偏差。积分项会让球自己找到真正的水平（最多补 5°），学到的修正存在 `logs/balance/level_correction.json`，下次启动直接用。

## 原理

```mermaid
flowchart LR
  C["D435i<br/>球 + 拍面"] -->|"UDP，90 Hz"| KF["卡尔曼滤波<br/>（知道发出去的倾角）"]
  KF -->|"e, ė（补偿延迟）"| PID["PID：期望球加速度"]
  PID -->|"δ = −(kp·e + kd·ė + ki·∫e) / (0.6 g)"| MAP["2×2 映射<br/>倾斜 → (J4, J6)"]
  MAP --> SH["平滑：二阶跟随<br/>限速 / 限加速度"]
  SH -->|"CAN"| ARM["J4 俯仰 / J6 横滚"]
  ARM -.->|"拍面倾斜"| C
```

小角度时球沿下坡方向加速，`ë = 0.6 · g · δ`。e 是球相对拍面中心的水平偏差，δ 是拍面法向的水平分量，0.6 = 1 / (1 + 2/3) 是薄壳球纯滚动的系数。控制律 `δ = −(kp·e + kd·ė + ki·∫e) / (0.6 g)`，默认 kp 6 s⁻²、kd 4 s⁻¹、ki 3 s⁻³，积分只在离中心 8 cm 内起作用并且有上限，拍面最多倾斜 8°。

卡尔曼滤波器把发出去的倾角指令当输入，所以速度估计比较干净，也能把相机和执行器加起来约 40 ms 的延迟预测掉。

在接球姿态下，J4 让拍面绕底座 y 轴俯仰，J6 让拍面绕 x 轴横滚，两者基本垂直，只用这两个关节就够了。J4 绕着约 0.34 m 外的轴转，倾斜太快会让拍面中心上下动，球会跳，所以倾角指令先过一个临界阻尼的二阶跟随器（限速 0.5 rad/s、限加速度 5 rad/s²）。

球的位置用左相机射线和“拍面平面抬高一个球半径”求交点，静止时抖动约 0.15 mm，比双目深度（2–3 mm）准得多。不需要外参，是因为启动时直接测了关节到拍面倾斜的映射，球的位置也是相对拍面测的。

从高处丢球时，球在空中那几帧的射线交点是错的。程序看双目给出的球心高度：高于拍面 45 mm 就当作还在空中，不动拍子；最后一次看到球在空中之后再等 0.2 s 才开始用测量（`balance_ball.py` 里的 `AIR_HEIGHT`、`AIR_HOLD`）。MuJoCo 里 10、20、30 cm 丢下来都能接住，10 cm 时大约 0.7 s 稳定。

## 已知情况

打印的拍面有纹理，静止的球会卡在 0.02–0.1 mm 深的小坑里，要倾斜 2.5–6° 才滚得出来，所以球有时会在离中心 1–2 cm 的地方停几秒（上图 1–4 s），靠积分项慢慢推回来。拍面贴一层光滑的贴片或胶带会好一些。

视觉上有几处专门处理：拍面区域不做背景过滤（否则静止的球会被学进背景）；球的影子会把球和暗区连成一块，所以要看球的边缘是不是自由的；跟踪只在小窗口里做，每帧约 1.2 ms；拍面半径用相机看到的轮廓（73.3 mm），这样静止的球正好在拍面上方 20 mm。
