# Demo 2：颠球

**把球连续颠到拍面上方约 20 cm。** 球可以从手里放下（10–45 cm），也可以静止放在拍上让策略自己颠起来。

<table>
<tr>
<td align="center"><img src="images/demo_bounce_isaac.gif" width="380"/><br/>Isaac Lab 3.0（训练环境）</td>
<td align="center"><img src="images/demo_bounce_mujoco.gif" width="380"/><br/>MuJoCo（真机部署的同一套代码）</td>
</tr>
</table>

![真机颠球](images/bounce_real.png)

*真机：橙点是 D435i 测到的球底高度，黑线是由关节编码器算出的拍面中心高度，最高点在拍面上方 10–20 cm。*

## 组成

| 项 | 内容 |
|---|---|
| 策略 | `deploy/policies/bounce_v10_it7996.{onnx,npz,pt}`，训练见 [05 训练](05_training.md) |
| 控制 | 50 Hz 策略，EMA 关节位置目标，限速 6 rad/s；电机 MIT PD |
| 感知 | D435i 红外双目 90 fps → 底座系 3D 点 → BallEKF（[04](04_vision_and_ekf.md#3-ballekf颠球用的扩展卡尔曼滤波器)） |

## 部署链路（`real/deploy_bounce.py`，MuJoCo 和真机同一套代码）

1. **球**：`ball_stream.py` 发来的底座系 3D 点（曝光时间戳）→ BallEKF（飞行 + 拍面碰撞，拍面位姿来自编码器正运动学的**历史**）→ 补偿延迟后的“当前”球状态；测量协方差横向 4 mm + 沿视线 20 mm，重力 9.59。
2. **调平**：关节偏移 d（`logs/bounce/camera_to_base.json` 的 `level_offset_deg`，由[球滚动调平](03_calibration.md#4-拍面调平用球滚动找真正的水平)得到）：策略看到 q + d，电机收到 target − d。**重力下垂本身不补偿**，策略训练时就带着它。
3. **伺服**：默认 `--servo train`，和 Isaac Lab 完全一致：每 20 ms 一个阶跃目标、6 rad/s 限速、速度目标 0（kd 起刹车作用）。不要换成“样条 + 速度前馈”，那会改变动力学，策略就不认识了。
4. **开局**：拍上无球 3 s（同时让 `ball_stream` 重拍无球画面）→ 看到球（4 次检测）→ 策略接管；球丢失 / 掉到拍下 → 回初始姿态等下一个球。

## 真机步骤

前提：球拍装好（[hardware](../hardware/README.md)）、D435i 摆好并完成外参标定和调平（[02](02_scene_and_cameras.md)、[03](03_calibration.md)）。红外画面要够亮（卤素灯开、灯管在画面外）。

```bash
# 终端 A（相机）：开始 3 s 拍子上不要有球、手不要在画面里
python tools/ball_stream.py --show
# 窗口里绿圈 = 球，红圈 = 几个候选（这一帧不用）

# 终端 B（机械臂）：1) 影子模式：机械臂停在初始姿态，策略只计算
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --mode shadow --no-wrist
#   依次：yes 移到初始姿态 → 拍上无球 3 s → yes → 从拍子中心上方 15–30 cm 放球，看打印的击球次数和动作是否合理

# 2) 真正运行：先从 15 cm 放球，手放在急停旁边
python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --max-s 60 --episodes 3
```

**每次连续颠球不要太久**（J3 会发热），人站在急停旁边。拍面歪了或相机被碰了，按[故障恢复](troubleshooting.md)处理。

## 恢复系数

见 [01 硬件 §5](01_hardware.md#5-恢复系数最重要的-sim2real-参数之一)。训练用 0.70–0.90 的宽范围，换拍面材料后一般不需要重新训练，但要重新测一下确认在范围内。
