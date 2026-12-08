## What / 改了什么

## Why / 为什么

## Checked / 验证
- [ ] `python real/deploy_bounce.py --backend mujoco --policy deploy/policies/bounce_v10_it7996.npz` still runs
- [ ] Policy or env changes: `python tools/bounce_benchmark.py <policy> --repeats 3` (paste the table)
- [ ] Parameters changed only in `source/rebot_lab/spec.py` (+ `tools/make_urdf.py` re-run)
- [ ] Real robot (if applicable): shadow mode first, then a short run
- [ ] Docs updated (Chinese or English is fine)
