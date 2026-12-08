#!/usr/bin/env bash
# Run a Python script of this project with Isaac Lab 3.0 / Isaac Sim 6.2 (conda env env_isaaclab3, ~/IsaacLab3).
#
#   bash il.sh scripts/check_fk.py
#   bash il.sh scripts/train.py --task Rebot-B601-Bounce-v0 --max_iterations 1500
#   bash il.sh scripts/watch_bounce.py --viz kit --onnx deploy/policies/bounce_v4_tcp_it1499.onnx
#   bash il.sh -m tensorboard.main --logdir logs/rsl_rl
#
# Isaac Lab 3.0 runs headless unless you pass --viz kit (there is no --headless flag any more).
# ISAACLAB_ENV / ISAACLAB_DIR point it at another install (the project code also runs on Isaac Lab 2.3).
#
set -euo pipefail
ENV_NAME=${ISAACLAB_ENV:-env_isaaclab3}
DIR=${ISAACLAB_DIR:-$HOME/IsaacLab3}
export CONDA_PREFIX="$HOME/miniforge3/envs/$ENV_NAME"
export PATH="$CONDA_PREFIX/bin:$PATH"
cd "$(dirname "$(readlink -f "$0")")"  # project root: training logs go to ./logs
exec "$DIR/isaaclab.sh" -p "$@"
