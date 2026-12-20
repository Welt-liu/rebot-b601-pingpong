# Trained policies

**English** | [中文](README_zh.md)

The RS policies and the DM's v1 have three files each: `.onnx` (generic inference), `.npz` (for deployment on the real robot and in MuJoCo, a pure numpy forward pass, no onnxruntime needed) and `.pt` (the rsl-rl checkpoint, for further training). Export command: `python tools/export_actor.py <model_N.pt> deploy/policies/<name>`. All bounce policies take the same 24-D observation and give 6-D joint targets.

## B601-RS

| File | Task | Notes |
|---|---|---|
| `bounce_v10_it7996.{onnx,npz,pt}` | Bouncing | used on the real RS; also runs on the DM in MuJoCo, with a shifted ball observation |
| `return_lob_v4_explore_it4500.{onnx,npz,pt}` | Rally (work in progress) | safety zones + wall + only plays balls in the hit zone; 25-D observation |

`deploy_return.py` picks the safety zone and joint window settings from the `v4` in the file name, so keep `v4` when you rename a rally policy.

## B601-DM

Deploy with `REBOT_ARM=dm`.

| File | Task | Notes |
|---|---|---|
| `scratch120_20261220/scratch.{npz,pt}` | Bouncing, real robot | **Scratch 120**: trained from scratch in Isaac Lab on the DM's measured dynamics, with the camera modeled. The folder also holds the training configs, the two-mass parameters and `SHA256SUMS`; `tools/dm_ball.sh` checks the `.npz` digest before it starts. See [its README](scratch120_20261220/README.md) and [docs/dm_scratch120.md](../../docs/dm_scratch120.md) (Chinese) |
| `bounce_dm_v1_it9995.{onnx,npz,pt}` | Bouncing (MuJoCo only) | v10 trained further on the DM model, same interface; deploy with `--policy-arm dm`, see [docs/en/b601_dm.md](../../docs/en/b601_dm.md) |
