# Trained policies

**English** | [中文](README_zh.md)

Each policy has three files: `.onnx` (generic inference), `.npz` (for deployment on the real robot and in MuJoCo, a pure numpy forward pass, no onnxruntime needed) and `.pt` (the rsl-rl checkpoint, for further training). Export command: `python tools/export_actor.py <model_N.pt> deploy/policies/<name>`.

| File | Task | Notes |
|---|---|---|
| `bounce_v10_it7996.{onnx,npz,pt}` | Bouncing | 24-D observation, 6-D action |
| `bounce_dm_v1_it9995.{onnx,npz,pt}` | Bouncing (B601-DM) | v10 trained further on the DM model, same interface; deploy with `REBOT_ARM=dm` and `--policy-arm dm`, see [docs/en/b601_dm.md](../../docs/en/b601_dm.md) |
| `return_lob_v4_explore_it4500.{onnx,npz,pt}` | Rally (work in progress) | safety zones + wall + only plays balls in the hit zone; 25-D observation |

`deploy_return.py` picks the safety zone and joint window settings from the `v4` in the file name, so keep `v4` when you rename a rally policy.
