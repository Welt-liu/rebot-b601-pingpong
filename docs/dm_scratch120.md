# B601-DM 连续颠球 · Scratch 120

**2026-12-18 实机记录**　白色球拍、固定 D435i、A 组编码器 EKF。最长一球持续 106.14 秒，由操作者按 q 结束。第二长 39.44 秒。9 个主动回合中有 4 个达到 12 秒、2 个达到 30 秒，中位时长 7.70 秒。多次有人收球，另有一次回工作位时通信中断。这批记录适合展示能力和检查异常，样本不足以估计无人干预下的稳定成功率。

[逐回合数据](dm_scratch120_results.csv) · [模型与摘要](../deploy/policies/scratch120_20261220/README.md) · [训练与双引擎复核](dm_scratch_training.md) · [通信库](dm_motorbridge_build.md) · [相机和调平](dm_calibration_port.md)

## 最快的代码复核

在仓库根目录使用已安装 NumPy 的 Python 3.11。以下两条命令不打开相机、串口或仿真器。

```bash
(cd deploy/policies/scratch120_20261220 && sha256sum -c SHA256SUMS)
python -B tests/test_dm_scratch120.py -v
```

测试读取随包的 9 组输入和输出，来自三场实机策略日志各自的首、中、末帧。每组有 24 维观测和 6 维原始网络输出，无设备编号、图像或运动轨迹。它检查导出模型和仓库的 NumPy 推理能否对上。交付前另用原始 9,970 帧复算，最大绝对差为 0。想看一整球的闭环结果，可用[离线单球复核](dm_scratch_training.md#先复核冻结模型)。

## 评审顺序

| 关注点 | 主要文件 | 本次实机采用的路径 |
|---|---|---|
| 入口与策略 | [dm_ball.sh](../tools/dm_ball.sh)、[deploy_bounce.py](../real/deploy_bounce.py) | 指定 `scratch120` 时核验 `scratch.npz` 的 SHA-256。沿用原 DM 动作空间、EMA、目标速率限制及作者的 NumPy 推理。原 DM v1 文件原样保留 |
| 视觉和拍面 | [ball_stream.py](../tools/ball_stream.py)、[ekf.py](../source/rebot_lab/perception/ekf.py)、[dm_ir_cache.py](../tools/dm_ir_cache.py) | 双红外 90 Hz，联合外参变换到基座坐标，时间戳与拍面运动对齐。主动场采用编码器 FK。圆弧检测用于录制后分析，D 组估计器保留为影子对照 |
| 连续会话 | [bounce_session.py](../real/bounce_session.py)、[drivers.py](../real/drivers.py) | 进场前只读检查，确认后使能。正常漏球后受控恢复，稳定后等下一球。按 q 请求正常结束 |
| 电机与记录 | [dm_monitored.py](../real/dm_monitored.py)、[dm_feedback.py](../real/dm_feedback.py)、[dm_link_stop.py](../real/dm_link_stop.py)、[dm_telemetry.py](../real/dm_telemetry.py) | 纯 MIT，各缺失轴在原期限内至多补查一次。保留逐轴状态、反馈年龄、关节指令、温度、力矩与故障记录 |
| 训练与验证 | [train.py](../tools/dm_scratch/train.py)、[dm_two_mass.py](../source/rebot_lab/dm_two_mass.py)、[holdout.py](../tools/dm_scratch/holdout.py) | Isaac Lab 3 和 PhysX 从随机权重训练 PPO。J2、J3 双惯量，目标 17 cm，接触恢复系数基准 0.75，逐步加入视觉误差。MuJoCo 用于筛选和交叉验证 |

本次实机为 J1–J6，球拍安装时 J7 不参与。PPO 50 Hz、MIT 200 Hz，Kp 为 `[50,150,150,30,40,40]`，Kd 为 `[3,5,5,2,3,3]`。训练与部署均使用 24 维输入和 6 维动作。实机 EKF 的碰撞恢复系数为 0.82，和物理引擎的接触参数分开。启动判断额外检查球的水平速度不超过 0.60 m/s，只作用于等球阶段，不能识别人手。

## 从作者分支迁移

- 基线为 `b601-dm` 的 `82cb0b4745474c2e19e2c817a178a4bffcf92c31`。保留原作者策略、基本任务结构、URDF、网格及许可证。共用驱动的只读预检和释放接口有调整，`real/balance_ball.py`、`real/goto_pose.py`、`real/calibrate_cams.py` 及 `tools/two_camera_capture.py` 随调用链一起评审。本次实机结论只覆盖 DM 颠球。
- 新版入口从 `deploy/policies/scratch120_20261220/` 加载已冻结权重。原实机从训练日志目录加载相同字节。原场次的本机依赖在交付版改为仓库内的构建补丁、离线 USB 解析器及本机配置，实机控制参数保持不变。
- Linux 参考环境为仓库根目录 `.venv` 下的 Python 3.11，使用 NumPy、PyYAML、MuJoCo、支持 ArUco 的 OpenCV、pyrealsense2、zstandard 和 motorbridge 0.5.0。可视化另用 Matplotlib。训练环境另见训练页。先按[构建说明](dm_motorbridge_build.md)放置 SDK 并核验扩展 ABI。原生库从源码构建，仓库不附预编译库。
- 现场需依本机硬件核实 SDK、轴向、零位、接线、通信和保护。相机外参的 JSON 与独立摘要、拍面调平、手拖关节数据发布端由本机提供，详见[标定页](dm_calibration_port.md)。机位与基座位置改变后应重新标定。
- USB 旁路使用 Linux usbmon 和 tcpdump。在旁路终端核对 `/sys/class/tty/ttyACM0/device/../serial` 对应的实际转接器，再把本机序列号设为环境变量 `DM_USB_SERIAL`。保留 VID/PID 与序列号检查。旁路不占用电机串口。USB 完成事件无法单独证明电机收到 CAN 帧。

### 本地离线回归

准备上述依赖后，可运行以下命令。测试使用模拟驱动、本地伪终端、合成数据和记录片段。部分测试还需要 PyTorch。检查输出中的跳过项。

```bash
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MOTORBRIDGE_LIB="$PWD/.local/dm_pair/libmotor_abi.so"
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

### 现场入口索引

`tools/dm_ball.sh` 按阶段选择 `shadow`、`trial` 或 `continuous`，按终端选择 `camera`、`usb`、`arm scratch120` 或离线 `report`。成功场次使用 `continuous`。影子也会使能、进场和保持。单球结束后保持使能。连续模式不设球数和单球时长上限，USB 默认 300 秒仅为抓包时长。由操作者按本机实机流程逐段验证，独立防坠、急停、清场及现场确认须就绪。保持人员在整个运动区域外。q 仅请求正常收尾，设备异常按现场故障流程处置。

受监控的 DM 颠球路径使用逐轴反馈期限 20 ms、主循环期限 45 ms、故障回程期限 25 ms。通信中断时终止击球，持续失联不盲发回程。仅在恢复核验通过且操作者确认 HOME 后才可能执行受控回程。其他类型故障有独立的停止和失能路径。停发不能保证悬停。详见 [dm_link_stop.py](../real/dm_link_stop.py)。

## 结果如何解读

- 106.14 秒这一球在线估计 295 击。双目检出 293 个完整顶点，高度均值与标准差为 18.23 ± 3.58 cm。另按触拍前后轨迹和拍面几何筛选，277 次有双侧轨迹支持。三种口径分开报告。
- CSV 每行对应一次进入 RUN。时长按秒，顶点高度按厘米。六轴峰值为同周期 MIT 目标和关节反馈推算的限幅前名义需求。J3 另列驱动器反馈峰值。九回合最高名义需求 35.59 N·m，发生在 0.52 秒短球。J3 实际限流和越界编码仍需独立核实。
- 22:09:24 场第二球结束后，在回工作位阶段六轴反馈中断。主机未请求失能，未执行折叠，最终电机状态未确认。现场报告当时有人碰到机械臂，现有记录无法确定电气原因。
- 首帧对照显示新策略更早调动 J4、减少 J5 横向动作。机位、实球起拍条件也变了，现有实机样本不能把提升全部归因于 PPO。本文记录的是原实机结果。交付版的路径和构建改动仅做了离线验证。
