# 浏览器乒乓球仿真

打开页面默认使用 **B601-DM · Scratch 120**。点击「放球」或按空格开始颠球。顶部按钮可以切换到 RS 颠球、板球平衡、对打和双机对打。切换时会重置当前回合。

| 模式 | 操作 | 面板数据 |
| --- | --- | --- |
| 板球平衡 | 点击拍面放球，机械臂调整手腕使球滚向中心 | 偏离中心的距离、连续居中时间和最长居中时间 |
| DM 颠球 / RS 颠球 | 点击拍面上方的圆圈，从约 25 cm 高处放球 | 击球次数、最近峰值、最高纪录和持续时间 |
| 对打 | 在拍面高度的圆圈内移动鼠标瞄准，点击向预览点发出高抛球。点击「发球」则使用默认来球，机械臂尝试将球打回橙色目标 | 击球次数、回球得分、球穿过目标平面时的误差和本轮时长 |

按 `Space` 或 `Enter` 可在中心放球或发球，再次操作会替换当前球。按 `R` 或点「重置」可清空当前模式的数据。拖拽旋转视角，滚轮缩放，也可用顶部按钮切换默认、侧视和俯视。点击 `EN` 可切换到英文界面。

点击顶部「双机对打」进入独立页面。点「开球」或按空格，两台 B601-RS 用同一个 PPO v4 策略回击同一颗球。下一轮开球会发向另一台，面板记录双方击球次数、总拍数和本轮时长。

## 本地运行

需要 Node.js 20 和装有 NumPy、MuJoCo 的 Python 环境。DM 机身的彩色外观和碰撞网格来自 [reBotArm_control_py](https://github.com/Seeed-Projects/reBotArm_control_py)。从项目根目录启动，已有 `external/reBotArm_control_py/urdf/DM` 可以直接复用。导出脚本会分别加载两种机型，无需手动设置 `REBOT_ARM`。

```sh
# 在已安装 numpy、mujoco>=3.6,<4 的环境中运行
if [ ! -d external/reBotArm_control_py ]; then
    git clone --depth 1 https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py
fi
cd web_mujoco
npm ci
npm run dev
```

打开 Vite 打印的地址。首次加载需要下载 WASM 和机械臂模型，浏览器需要支持 WebGL 2。

`npm run build` 生成静态站点 `dist/`，可用 `npm run preview` 预览。GitHub Pages 工作流在 `main` 的相关文件更新后运行测试、构建并部署站点。

## 模型与验证

- DM 腕部使用 RS 的左右 CNC 滑块（`cnc_left.STL`、`cnc_right.STL`）连接球拍底座。导出器按 RS 夹爪闭合时的安装位置将两件固定到 DM 的 `end_link`，仅用于显示，不参与碰撞或质量计算。
- DM 颠球加载 [DM URDF](../assets/b601_dm/urdf/b601_dm_bounce.urdf) 和 [Scratch 120](../deploy/policies/scratch120_20261220/)，训练目标为 17 cm。导出时核对权重、模型和动力学参数的摘要。MuJoCo WASM 以 2 kHz 计算连杆和碰撞，浏览器按同一时间步积分 J2、J3 的电机转子，模拟指令延迟并以 200 Hz 更新反馈。策略以 50 Hz 读取电机角度、滤波后的角速度、仿真球状态和上一次动作。网页直接使用仿真球的位置与速度，未模拟相机和视觉估计误差。
- RS 板球平衡和 RS 颠球共用仓库的拍面与机械臂模型，对打使用 [对打 v4 URDF](../assets/b601_rs/urdf/b601_rs_return_v4.urdf)。球和拍面的碰撞均由 MuJoCo 计算。
- 平衡沿用 [PID 控制器](../source/rebot_lab/balance.py) 的增益和倾斜限幅，浏览器直接使用仿真中的球位和拍面姿态。连续居中时间在球保持在拍面中心 1 cm 内时累计。
- 颠球和对打以 50 Hz 执行仓库附带的 [PPO 策略](../deploy/policies/)。对打使用仿真中的球位和速度以及 v4 的击球区和运动区。瞄准发球和默认高抛球都包含空气阻力和有效重力。
- `npm run smoke` 使用 [9 组实测样本](../tests/dm_scratch120_vectors.json) 核对 Scratch 120 的六维动作，检查 DM 连续颠球、偏心放球和重置后的可重复性，同时验证 RS 策略输出、单机模式的物理回合、换球与重置，也验证双机页面从两侧开球后的交替击球。
