# 浏览器颠球仿真

在圆圈内移动鼠标瞄准，每点击一次就从拍面上方约 25 cm 处放一颗球。可以连续点击，同时在场最多 8 颗。连续点击同一位置时，系统会稍微错开落点，避免两颗球重叠。页面显示场上球数、累计击球次数、最近峰值和持续时间。点击「重置」可清空场景。

## 本地运行

开发机需要 Node.js 20，以及装有 NumPy 和 MuJoCo 的 Python 环境。若已能运行项目的 Python 颠球 demo，直接用同一个环境。

```sh
cd web_mujoco
python3 -m pip install numpy 'mujoco>=3.6'
npm ci
npm run dev
```

打开终端中 Vite 打印的地址。首次加载会下载 WASM 和机械臂模型，需要支持 WebGL 2 的浏览器。

`npm run build` 生成可部署到静态站点的 `dist/`。运行页面只需要浏览器，无需 Python 服务。用 `npm run preview` 预览构建结果。

## 模型与验证

- 启动和构建时，从 [MuJoCo 颠球场景](../tools/mujoco_bounce_scene.py) 导出同一个 B601-RS 模型、拍面和乒乓球。
- 浏览器以 50 Hz 执行 [bounce_v10_it7996.npz](../deploy/policies/bounce_v10_it7996.npz) 的原始权重，沿用 demo 的 24 维观测、EMA 目标和关节速度上限。球的观测直接取自 MuJoCo，无需相机标定。
- 每颗球点击后以零初速度进入 MuJoCo，球与球、球与拍的碰撞均由物理引擎计算。v10 策略每次只观察一颗球，页面优先选取预计最早抵达拍面且在可达范围内的球。
- `npm run smoke` 对照 Python actor 的输出，并验证单球颠球、多球投放、回合结束和重置。
