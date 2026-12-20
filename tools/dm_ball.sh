#!/usr/bin/env bash
# Each command runs in the operator's terminal. No background motion or retry.
set -euo pipefail
cd "$(dirname "$0")/.."
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1
stage=${1:-}
mode=run
usage() {
  echo "用法  bash tools/dm_ball.sh shadow|trial|continuous|A usb|camera|arm|report"
  echo "Scratch 120 连续颠球使用 continuous arm scratch120，普通丢球回工作位，按 q 结束。"
  exit 2
}
case "$stage" in
  shadow) mode=shadow; options=(--paddle-state compare); seconds=180 ;;
  trial) options=(--single-ball); seconds=180 ;;
  continuous) options=(); seconds=300 ;;
  A) options=(); seconds=600 ;;
  *) usage ;;
esac
case "${2:-}" in
  usb)
    exec .venv/bin/python tools/dm_usb_probe.py --passive-s "${3:-$seconds}"
    ;;
  camera)
    folder="logs/camera/white_${stage}_$(date +%Y%m%d_%H%M%S_%N)"
    echo "双目记录 $folder"
    exec .venv/bin/python tools/ball_stream.py --show --calibration joint \
      --box config/dm_ir_box.json --exposure 1400 --gain 80 --dm-ir-cache "$folder"
    ;;
  arm)
    policy=deploy/policies/bounce_dm_v1_it9995.npz
    if (( $# > 3 )); then echo "arm 只接受一个可选参数"; exit 2; fi
    if [[ "$stage" == continuous && "${3:-}" != scratch120 ]]; then usage; fi
    if [[ "${3:-}" == scratch120 && "$stage" != A ]]; then
      policy=deploy/policies/scratch120_20261220/scratch.npz
      digest=04bdcab8292799063f3b91d1dd638b8df3f731de4a6ec3ee909bebc71fcc443f
      printf '%s  %s\n' "$digest" "$policy" | sha256sum --check -
      options+=(--drop-vxy-max 0.60)
      echo "Scratch 120 冻结权重已核对，A 组编码器 EKF。"
      if [[ "$stage" == trial ]]; then
        echo "[主动单球] 第二次确认后会快速击球。回工作位保持使能，按 q 请求回程。"
      elif [[ "$stage" == continuous ]]; then
        echo "[主动连续] 不限球数、击球次数和单球时长。普通丢球回工作位后仍使能，等 READY 再送球，按 q 结束。"
      fi
    elif [[ "$stage" == shadow ]]; then
      if (( $# != 2 )); then echo "影子用法  bash tools/dm_ball.sh shadow arm [scratch120]"; exit 2; fi
    else
      case "${3:-encoder}" in
        encoder) ;;
        compare|observer) options+=(--paddle-state "$3") ;;
        *) echo "拍面状态可选 encoder、compare 或 observer"; exit 2 ;;
      esac
    fi
    if [[ "$stage" == shadow ]]; then
      echo "[影子对照] 进场后保持工作位，A 组计算，D 组仅旁路，不主动击球。按 q 正常结束。"
    fi
    export MOTORBRIDGE_LIB="$PWD/.local/dm_pair/libmotor_abi.so"
    export MOTORBRIDGE_TX_GAP_US=250
    exec .venv/bin/python real/deploy_bounce.py \
      --backend real --mode "$mode" --j56-p40-d3 --continuous --servo-log \
      --policy "$policy" --policy-arm dm --no-wrist "${options[@]}"
    ;;
  report)
    shift 2
    exec .venv/bin/python tools/dm_empty_report.py --stage "$stage" "$@"
    ;;
  *) usage ;;
esac
