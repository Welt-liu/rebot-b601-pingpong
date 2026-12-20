# B601-DM · Scratch 120

2026-12-20 冻结为白板实机基线。保留原权重，后续实验另建版本。本交付版的 tools/dm_ball.sh 使用 scratch120 时从本目录读取 scratch.npz 并核对 SHA-256。原实机从训练日志目录读取相同权重。

- scratch.npz 为推理权重，scratch.pt 为对应的 PyTorch 训练检查点。两者均通过原始 freeze.sha256 核验。三场实机 2026-12-18 22:03:55、22:09:24、22:10:56 均记录同一个推理权重摘要。
- Isaac Lab 3 与 PhysX 推进物理，PyTorch 更新 PPO。Scratch 的 Actor 和 Critic 从随机权重开始。第 73 轮恢复的是本组第 72 轮。总计 144 轮，选用第 120 轮。MuJoCo 用于筛选及独立验证。
- config.json 和 resume73_config.json 保留训练配置，parameters.json 为双惯量参数，selection.json 为两组模型的原始选择记录。本目录只收录 Scratch 120 权重。训练目标 17 cm。
- 可在本目录执行 `sha256sum -c SHA256SUMS` 核验。配置中的 logs 路径和源码摘要是原训练记录，部署无需历史日志。参数说明及复核入口见 ../../../docs/dm_scratch_training.md。
