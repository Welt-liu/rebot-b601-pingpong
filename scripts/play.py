#!/usr/bin/env python3
"""Watch the latest checkpoint AND export it to logs/rsl_rl/<exp>/<run>/exported/policy.onnx:

    bash il.sh scripts/play.py --task Rebot-B601-Reach-Play-v0

Pick a checkpoint with --checkpoint logs/rsl_rl/<exp>/<run>/model_1499.pt (or latest).
"""

from _isaaclab_runner import run

run("play.py")
