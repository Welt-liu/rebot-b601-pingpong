#!/usr/bin/env bash
# The operator runs usb and arm in separate terminals. No retries or automatic confirmations.
set -euo pipefail
cd "$(dirname "$0")/.."
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  usb)
    exec .venv/bin/python tools/dm_usb_probe.py --passive-s "${2:-120}"
    ;;
  arm)
    export MOTORBRIDGE_LIB="$PWD/.local/dm_pair/libmotor_abi.so"
    export MOTORBRIDGE_TX_GAP_US=250
    exec .venv/bin/python real/deploy_bounce.py \
      --backend real --mode shadow --continuous --empty-paddle --servo-log \
      --policy deploy/policies/bounce_dm_v1_it9995.npz --policy-arm dm \
      --no-wrist --j56-p40-d3
    ;;
  report)
    shift
    exec .venv/bin/python tools/dm_empty_report.py "$@"
    ;;
  *)
    echo "用法  bash tools/dm_empty_paddle.sh usb [秒数] | arm | report [--file 日志.bin] [--usb 抓包目录]"
    exit 2
    ;;
esac
