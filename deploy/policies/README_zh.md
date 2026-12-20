# 已训练好的策略

[English](README.md) | **中文**

RS 的策略和 DM 的 v1 各有三个文件：`.onnx`（通用推理）、`.npz`（真机和 MuJoCo 部署用，纯 numpy 前向，不需要 onnxruntime）、`.pt`（rsl-rl checkpoint，用来接着训练）。导出命令：`python tools/export_actor.py <model_N.pt> deploy/policies/<名字>`。所有颠球策略的观测都是 24 维，输出 6 维关节目标。

## B601-RS

| 文件 | 任务 | 说明 |
|---|---|---|
| `bounce_v10_it7996.{onnx,npz,pt}` | 颠球 | RS 真机用的就是它；在 MuJoCo 里也能跑 DM（平移球的观测） |
| `return_lob_v4_explore_it4500.{onnx,npz,pt}` | 对打（优化中） | 安全区 + 墙 + 只打区内球；观测 25 维 |

`deploy_return.py` 按文件名里的 `v4` 选安全区和关节窗口参数，对打策略改名时要保留 `v4`。

## B601-DM

部署时设 `REBOT_ARM=dm`。

| 文件 | 任务 | 说明 |
|---|---|---|
| `scratch120_20261220/scratch.{npz,pt}` | 颠球，真机 | **Scratch 120**：按 DM 实测动力学、连同相机模型在 Isaac Lab 里从零训练。目录里还有训练配置、双惯量参数和 `SHA256SUMS`；`tools/dm_ball.sh` 启动前核对 `.npz` 摘要。见[目录说明](scratch120_20261220/README.md)和 [docs/dm_scratch120.md](../../docs/dm_scratch120.md) |
| `bounce_dm_v1_it9995.{onnx,npz,pt}` | 颠球（仅 MuJoCo） | v10 在 DM 模型上接着训练，接口相同；部署加 `--policy-arm dm`，见 [docs/b601_dm.md](../../docs/b601_dm.md) |
