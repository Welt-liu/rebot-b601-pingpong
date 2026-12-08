#!/usr/bin/env bash
# Run a Python script of this project with Isaac Lab 3.0 / Isaac Sim 6.2 (conda env env_isaaclab3, ~/IsaacLab3).
#
#   bash il.sh scripts/check_fk.py
#   bash il.sh scripts/train.py --task Rebot-B601-Bounce-v0 --max_iterations 1500
#   bash il.sh -m tensorboard.main --logdir logs/rsl_rl
#
# Isaac Lab 3.0 runs headless unless you pass --viz kit (there is no --headless flag any more).
# ISAACLAB_ENV / ISAACLAB_DIR point it at another install (the project code also runs on Isaac Lab 2.3).
# ISAACLAB_ENV is an environment name under ~/miniforge3/envs, or the full path of the conda environment.
#
set -euo pipefail
ENV_NAME=${ISAACLAB_ENV:-env_isaaclab3}
DIR=${ISAACLAB_DIR:-$HOME/IsaacLab3}
case "$ENV_NAME" in
  */*) export CONDA_PREFIX="$ENV_NAME" ;;
  *) export CONDA_PREFIX="$HOME/miniforge3/envs/$ENV_NAME" ;;
esac
[ -x "$CONDA_PREFIX/bin/python" ] || { echo "il.sh: no Python in $CONDA_PREFIX (set ISAACLAB_ENV)" >&2; exit 1; }
unset VIRTUAL_ENV  # isaaclab.sh prefers an active venv (e.g. the level 1 .venv) over the conda env
export PATH="$CONDA_PREFIX/bin:$PATH"
cd "$(dirname "$(readlink -f "$0")")"  # project root: training logs go to ./logs
exec "$DIR/isaaclab.sh" -p "$@"
