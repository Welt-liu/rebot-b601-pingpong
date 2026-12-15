# 已训练好的策略

[English](README.md) | **中文**

每个策略有三个文件：`.onnx`（通用推理）、`.npz`（真机和 MuJoCo 部署用，纯 numpy 前向，不需要 onnxruntime）、`.pt`（rsl-rl checkpoint，用来接着训练）。导出命令：`python tools/export_actor.py <model_N.pt> deploy/policies/<名字>`。

| 文件 | 任务 | 说明 |
|---|---|---|
| `bounce_v10_it7996.{onnx,npz,pt}` | 颠球 | 观测 24 维、动作 6 维 |
| `bounce_dm_v1_it9995.{onnx,npz,pt}` | 颠球（B601-DM） | v10 在 DM 模型上接着训练，接口相同；部署加 `REBOT_ARM=dm` 和 `--policy-arm dm`，见 [docs/b601_dm.md](../../docs/b601_dm.md) |
| `return_lob_v4_explore_it4500.{onnx,npz,pt}` | 对打（优化中） | 安全区 + 墙 + 只打区内球；观测 25 维 |

`deploy_return.py` 按文件名里的 `v4` 选安全区和关节窗口参数，对打策略改名时要保留 `v4`。
