# 故障恢复：硬件变动之后

断电、相机被碰 / 换位置、换 TCP 底座 / 拍子之后，按这里一步步恢复，然后用颠球验证。**这些情况都不需要重新训练**：策略用的是机器人底座坐标系里的球位置和关节角，只要相机标定、关节调平对得上就行（训练时已经加了标定偏差和看不见的零点误差）。

所有命令在仓库根目录运行。机械臂程序同一时间只能有一个占用 `can0`；相机同一时间也只能被一个程序打开。

| 发生了什么 | 做哪几步 |
|---|---|
| 断电 / 重插 USB-CAN | A → E |
| D435i 被碰了（大致还在原位） | B → E |
| 相机要换新位置 | C → E |
| 换了 TCP 底座 / 拍子，或颠球的击球点总偏到一边 | D → E |

**原则**：相机的位置以**机械臂和桌面**为参照，不以房间里的东西为参照；工作区里不放 ArUco 码（被碰了会带来误差）；精确位置一律由机械臂标定（C 第 2 步）给出。

## A. 断电 / 重插 USB-CAN

```bash
ip link show can0                        # 有 can0 才继续；没有就 ip link | grep can，看是不是变成了 can1
sudo ip link set can0 down
sudo ip link set can0 up type can bitrate 1000000 restart-ms 100
ip -details -statistics link show can0   # 应有 state UP、ERROR-ACTIVE、bitrate 1000000
```

断电后电机没有力矩，开机前用手把机械臂扶回零位（程序会检查，不在零位不启动）。零点不需要重新标定。断电后如果颠球的击球点偏了，做 D。

电机不应答 / 总线卡住（`No buffer space`）：检查电机电源、急停、CAN 线，然后 `down` 再 `up`。

## B. D435i 被碰了：摆回标定时的位置

1. 关掉 `tools/ball_stream.py`（相机只能一个程序用）。
2. `python tools/cam_align.py`：照提示（“往左移 x mm”“往上转 x°”）慢慢调，底部“球的位置误差”< 3 mm 就是对准了，`q` 退出。画面里：青色虚线 = 标定时画面的直线（桌边、墙），橙色虚线 = 机械臂在零位时应该在的地方（机械臂不用开），`b` 叠加标定时的画面。
3. 重开 `python tools/ball_stream.py --show`：启动时应打印“D435i 和标定时一致（转 0.x°、移 x mm）”。

不摆回去也能跑：`ball_stream.py` 启动时和每 5 s 会自动修正 D435i 的移动，但实测自动修正后击球点仍偏约 2 cm。要居中，就摆回去或重新标定。

顶部相机：`python tools/cam_align.py --cam top`，只能测转动（单个相机测不出平移），平移看机械臂的橙色虚线和桌边的青色虚线。

## C. 相机换到新位置

1. 把相机固定在新位置（建议见 [02 相机布置](02_scene_and_cameras.md#6-摆放步骤和建议)，引导工具 `tools/cam_place_guide.py`）。画面里不要有很亮的灯。
2. **机械臂标定外参**（几分钟，自动）：卤素灯关掉、房间白光开；用胶带把橙色球贴在拍子正中心；机械臂在零位；
   `python real/calibrate_cams.py`（拍面贴了黑片加 `--face-layer-mm 0.8`），按提示 `yes`，机械臂带着球走约 20 个点。看最后的误差：留一法中位 < 5 mm。结果写进 `logs/calib/cams_to_base.json`，同时存下新位置的参考画面。
3. 记录以机械臂为参照的位置：`python tools/cam_arm_reference.py` → `logs/calib/cam_refs/<时间>.json` 和两张检查图（洋红色轮廓必须落在画面里的机械臂上）。以后 B 就以这个位置为目标。
4. 揭下球，`python tools/ball_stream.py --show` 启动时应显示“一致”。
5. 对打的训练按相机视锥模拟“看得到 / 看不到”：相机换了位置，从当前模型接着训一段（不用从头来）。

## D. 拍面歪了 / 高度变了（换 TCP 底座、拍子、断电后）

症状：颠球还能颠，但击球点总偏向同一边。例子：换底座 + 断电后，拍面实际前低 2.1°、左低 1.0°，还比模型低约 9 mm，击球点离中心从 1.9 cm 变成 3.6 cm，全在前左。

1. 终端 A（可选，能顺便看到球偏）：`python tools/ball_stream.py --show`
2. 终端 B：`python real/goto_pose.py --backend real --target bounce --level-check`
   （已经知道大概歪了多少时加 `--level-start X Y`：+X = 前边更低，+Y = 左边更低。）
3. **先用鼠标点一下终端 B**（相机的图像窗口会把按键收走）。把球轻轻放在拍子中心，往哪边滚就按哪边：方向键一次 1°（↑ 往前滚、↓ 往后滚、← / → 往左 / 右滚），`w s a d` 一次 0.2°；每按一次会打印“收到按键”（1° 在拍沿只有 1.3 mm，肉眼看不出机械臂在动）。调到球放上去基本不滚，按 `q` 保存。
4. 写进水平补偿：`python tools/apply_level_check.py`（显示新旧补偿、模型拍子中心移动多少，输入 `yes` 写入 `logs/bounce/camera_to_base.json`，自动备份旧文件）。

## E. 验证：颠球 + 击球点分析

1. 终端 A：`python tools/ball_stream.py --show`（开始 3 s 拍子上不要有球）
2. 终端 B：`python real/deploy_bounce.py --backend real --policy deploy/policies/bounce_v10_it7996.npz --no-wrist --max-s 60 --episodes 3`
3. 分析最近一次：`python tools/bounce_impacts.py`

| 指标 | 正常 | 出问题时 | 修正后 |
|---|---|---|---|
| 击球点离模型拍子中心（中位） | 1.8–1.9 cm | 3.6 cm | 1.7 cm |
| 离中心 > 5 cm | 2–3 % | 15–18 % | 3 % |
| 击球时球心离模型拍面最低 | 34 mm | 25 mm | 39 mm |

击球点中位超过约 2.5 cm 或 > 5 cm 超过 5 %：拍面有问题（D）或相机偏了（B）。击球高度离 34 mm 差 1 cm 以上：拍子实际高度和模型不一致（D）。

## 其他常见问题

| 现象 | 原因 / 办法 |
|---|---|
| `ball_stream` 一个球都认不出 | 红外太暗：开卤素灯（灯管在画面外）或调 `--exposure`（µs）/ `--gain`；实测平均亮度 19 时认不出，36 以上可以 |
| 很多帧“几个候选” | 无球画面过时（相机被碰、桌上东西变了）：重启 `ball_stream`；画面里有过亮的灯 |
| 外参标定找不到球 / 圈套在影子上 | 卤素灯没关（彩色发紫）；暖黄暗光；拍面没贴黑（球的影子被染成橙色） |
| 第一次打开 Isaac 窗口像卡住了 | 在编译 RTX 着色器，等几分钟，系统提示“未响应”时点“等待” |
| Isaac Lab 2.3 / Isaac Sim 5.1 渲染时在 `librtx.scenedb` 崩溃 | 驱动 595 系列和 Isaac Sim 5.1 的 RTX 不兼容，升级到 Isaac Lab 3.0 / Isaac Sim 6.2（代码仍兼容 2.3：`source/rebot_lab/compat.py`） |
| 颠球真机动作很猛、手腕顶到极限 | 用了 v4 / v5 这种“换构型颠球”的旧策略；用 v6 以后（当前 v10） |
| 对打时关节被拧到窗口角落 | v2 的问题；用 v3 以后的策略，且不要关看门狗 |
