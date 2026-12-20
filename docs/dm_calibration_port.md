# DM 眼在手外标定与拍面调平

可以共用检测算法和 `config/dm_ir_box.json`。每套实机要自己生成相机外参和拍面调平文件。仓库不提供其他机器的序列号、外参、调平补偿或原始录像。**只做算法评审和离线单元测试可以跳过实机采集。**

## 1. 准备与采集

以下命令在仓库根目录运行。使用 Linux、仓库的 `.venv`、NumPy、带 GUI 与 `cv2.aruco.ArucoDetector` 的 OpenCV，以及采集用的 pyrealsense2。FK 依赖 `source/rebot_lab/urdf_fk.py` 和 SDK 的 `external/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf`，末端为 `end_link`。采集与求解应使用相同 URDF。

固定 D435i 和基座，保持照明不变。确认相机序列号。将 `DICT_4X4_50` 码牢固贴在拍面，实测黑框外边长，排除白边。下例使用 ID 1 和 37.5 mm，请替换为现场值。

```bash
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1
read -r -p '本机 D435i 序列号 ' SERIAL
bash tools/dm_aruco.sh preview --serial "$SERIAL"
# 预览确认编号后按 q 退出，再开采集。
bash tools/dm_aruco.sh collect --serial "$SERIAL" --id 1 --side-mm 37.5
```

采集只开相机并监听反馈。**需现场已有的手拖程序发布关节数据**。交付的 `tools/dm_probe_drag.py` 仅接收数据，不含手拖或电机控制。相机就绪后由操作者按本机流程单独启动手拖，先确认独立防坠、急停、清场和回程路径。仅使用 J1–J6。相机的 q 只关闭采集，手拖须在其自身终端退出。

发布接口为同机同用户的 Linux 抽象 Unix 数据报套接字。向地址 `f"\0dm_probe_{os.getuid()}"` 发送一次 `b"ready"` 清空历史，随后每次反馈向该地址发送如下数据。发送端在本机已有监视器内对接，无需第二个程序访问电机总线。

```python
payload = struct.pack("<d6d?", time.perf_counter(), *q_rad, status == "LOCKED")
```

`q_rad` 是 SDK 原生 J1–J6 实测弧度，J2、J3 沿 SDK 负向，未经策略坐标换向或拍面调平。时间取本次反馈采样时刻。采样间隙超过 50 ms、窗口内未一直锁定或任一轴波动超过 0.003 rad 会拒收。

- 采集 RGB 和双红外 848×480，30 Hz。等 LOCKED 和绿框稳定，按空格采拟合姿态，保持到显示已存。每个姿态取 8 帧。
- 至少 12 个拟合姿态，覆盖不同位置和多轴旋转，再用 V 采至少 5 个新姿态独立检查。两组都要有左右目同时能解码的姿态。只转 J6 难以充分约束外参。
- 手拖按本机流程退出，确认机械臂断能并有承托，再移除标记。记录采集终端打印的 `logs/calib/aruco_…` 目录。

## 2. 求解与核验

```bash
read -r -p '本次采集目录 ' SESSION
bash tools/dm_aruco.sh joint "$SESSION"
```

`joint` 自动先求 RGB 解 `candidate.json`，再用 RGB 与双目求 `joint_candidate.json`，同时生成 `stereo_report.json`。工作变换 `T_ir1_from_base` 把基座点变换到左红外坐标系。颠球使用原始视差。检查留出姿态的双目重投影和三维中心误差，另用工作区内可独立量测的白球位置核对绝对坐标。以下相机检查可观察自然落球覆盖和轨迹连续性，不发 UDP，无法单独证明绝对定位准确。

```bash
REBOT_ARM=dm .venv/bin/python -B tools/dm_drop_check.py "$SESSION"
sha256sum "$SESSION/joint_candidate.json"
```

## 3. 人工选定本机外参

独立复核采集场次、序列号、机位、留出误差和白球位置。核验后单独记录上一步摘要。以下安装命令只用于首次选定文件，已有文件先备份移走。不要编辑候选 JSON 或在启动脚本里自动生成摘要。

```bash
read -r -p '输入独立确认的 64 位 SHA-256 ' PIN
(
  set -euC
  test ! -e config/dm_aruco_joint.json
  test ! -e config/dm_aruco_joint.sha256
  printf '%s  %s\n' "$PIN" "$SESSION/joint_candidate.json" | sha256sum --check -
  cat "$SESSION/joint_candidate.json" > config/dm_aruco_joint.json
  printf '%s\n' "$PIN" > config/dm_aruco_joint.sha256
)
```

`tools/dm_ball.sh` 的相机入口显式选择 `--calibration joint`。直接使用 `tools/ball_stream.py` 时也需显式指定，DM 默认的历史 `wrist38` 文件未随包提供。实时检测用双红外 848×480、90 Hz，曝光 1400 µs，增益 80，灰度 95–255，参考半径按本机投影重算。文件摘要、D435i 序列号、内参和基线均需匹配。机位或基座一旦移动应重新标定，原锁文件无法识别物理移动。

## 4. 拍面调平单独处理

`logs/bounce/camera_to_base.json` 中的 `level_offset_deg` 是六轴角度补偿。相机求解不会生成该文件。现场调平入口为 `real/goto_pose.py` 的 `bounce` 工作位和 `--level-check`，涉及实际运动，只由操作者按本机实机流程执行。保存 `logs/calib/level_check_*.json` 后，用 `tools/apply_level_check.py` 指定本次记录，核对 J4、J6 后确认写入。首次缺文件可能回退为零偏移，请核实部署启动时显示的调平来源和数值。
