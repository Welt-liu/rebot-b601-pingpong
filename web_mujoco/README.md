# 浏览器颠球仿真

在拍面上方圆圈内移动鼠标瞄准，点击（或按 `Space` / `Enter` / 点击「放球」按钮）即可从拍面上方约 25 cm 处放置**单颗**乒乓球。画面支持鼠标拖拽旋转 3D 视角、滚轮缩放以及快捷视角切换（默认 / 侧视 / 俯视）；页面实时显示击球次数、最近峰值、最高纪录与持续时间，点击「重置」（或按 `R`）可清空当前回合。

## 本地运行

开发机需要 Node.js 20，以及装有 NumPy 和 MuJoCo 的 Python 环境。若已能运行项目的 Python 颠球 demo，直接用同一个环境。

```sh
conda activate rebot-wasm   # 已安装 numpy、mujoco>=3.6,<4、pyyaml
cd web_mujoco
npm ci
npm run dev
```

打开终端中 Vite 打印的地址。首次加载会下载 WASM 和机械臂模型，需要支持 WebGL 2 的浏览器。

`npm run build` 生成可部署到静态站点的 `dist/`。运行页面只需要浏览器，无需 Python 服务。用 `npm run preview` 预览构建结果。

## 模型与验证

- 启动和构建时，从 [MuJoCo 颠球场景](../tools/mujoco_bounce_scene.py) 导出同一个 B601-RS 模型、拍面与单颗乒乓球。
- 浏览器以 50 Hz 执行 [bounce_v10_it7996.npz](../deploy/policies/bounce_v10_it7996.npz) 的原始权重，沿用 demo 的 24 维观测、EMA 目标和关节速度上限。球的观测直接取自 MuJoCo，无需相机标定。
- 点击放球后，球以零初速度进入 MuJoCo，球与拍的碰撞由物理引擎计算；场上始终只保留一颗球，再次点击放球时上一颗球会立即消失并在新位置生成。
- `npm run smoke` 对照 Python actor 的输出，并验证单球替换、颠球回弹、回合结束与重置流程。
