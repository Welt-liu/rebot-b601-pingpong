# 已训练好的策略

每个策略有三个文件：`.onnx`（Isaac / 可视化 / 通用推理）、`.npz`（真机和 MuJoCo 部署用：纯 numpy 前向，不需要 onnxruntime）、`.pt`（rsl-rl checkpoint，用来接着训练）。导出：`python tools/export_actor.py <model_N.pt> deploy/policies/<名字>`；只有 ONNX 时：`python tools/onnx_to_npz.py`。

| 文件 | 任务 | 说明 |
|---|---|---|
| `reach_v1_it1499.onnx` | Reach（入门） | 末端到达目标，误差 < 1 cm；用来打通“训练 → 导出 → MuJoCo → 真机”流程 |
| `bounce_v9_it5997.{onnx,npz}` | 颠球 | 卡尔曼滤波观测；保留作对照 |
| **`bounce_v10_it7996.{onnx,npz,pt}`** | **颠球（当前真机版本）** | v9 + 看不见的拍面倾斜；观测 24 维、动作 6 维 |
| `return_lob_v3_safe_it2998.{onnx,npz}` | 对打 | MuJoCo 击中 97 %、回到人手边 87 %；来球覆盖窄（只在准备位置附近） |
| **`return_lob_v4_explore_it4500.{onnx,npz,pt}`** | **对打（🚧 当前测试版本）** | 安全区 + 墙 + 只打区内球；真机虚拟来球 / 第一次真球用的版本；观测 25 维 |

部署脚本按文件名自动选对应的参数（例如 `deploy_return.py` 看到名字里有 `v4` 就用 `spec.RETURN_V4`），**改名时保留版本号**。
