# Contributing / 参与贡献

Thanks for your interest! / 欢迎参与！

## Share your results / 分享你的成果
Built it on your own arm? Post a short video or photo in [Discussions → Show and tell](https://github.com/Yakamoz-27/rebot-b601-pingpong/discussions). Note your camera position, paddle and anything you changed.
在自己的机械臂上复现了？欢迎在 Discussions 的 Show and tell 里发视频 / 照片，注明相机位置、拍子和改动。

## Report a problem / 反馈问题
Use the bug-report template. Include the command, the last ~50 lines of output and whether it happens in MuJoCo, Isaac Lab or on the real robot.
请用问题模板，附上命令、输出最后约 50 行，并说明是在 MuJoCo、Isaac Lab 还是真机上。

## Pull requests / 提交代码
- Change parameters only in `source/rebot_lab/spec.py`, then re-run `python3 tools/make_urdf.py --task bounce` (or `return`). / 参数只改 `spec.py`，然后重新生成 URDF。
- Policy or environment changes: run the MuJoCo benchmark (`python tools/bounce_benchmark.py <policy> --repeats 3`) and paste the table. / 改策略或环境：附上 MuJoCo 基准表。
- Real-robot changes: test in shadow mode first; never remove the watchdog, the joint windows or the rate limits. / 真机相关：先影子模式；不要去掉看门狗、关节窗口和限速。
- Docs in Chinese or English are both welcome; English translations of `docs/` are especially welcome. / 中文或英文文档都欢迎，尤其欢迎 `docs/` 的英文翻译。

## Videos / 视频
`python tools_docs/make_readme_media.py <video> --name <name>` makes a small GIF for `docs/images/` and an MP4 (≤ 10 MB) to drag into the README in GitHub's web editor. Keep clips short, and do not include other people's faces or personal details without their consent.
`make_readme_media.py` 生成 `docs/images/` 用的 GIF 和可以拖进 GitHub README 的 MP4（≤ 10 MB）。片段尽量短；未经同意不要拍到他人的脸或个人信息。
