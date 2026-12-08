#!/usr/bin/env bash
# Unattended wrapper for the 9-run multi-seed control + Gaussian suite:
#   Phase 1 (Steps 1..6): SEED2=7854 & SEED3=80644 x {deploy_vanilla, cap10_vanilla, cap10_queue}
#   Phase 2 (Steps 7..9): SEED1=42, SEED2=7854, SEED3=80644 x {cap10_queue_gauss015}
#
# Shuts down the metered GPU host on suite completion or failure.
# Manual Ctrl-C / SIGTERM stops cleanly without shutting down.
#
# Usage:
#   bash scripts/k1_multi/run_k1_multiseed_control_suite_autoshutdown.sh
#   STEPS=1-6 bash scripts/k1_multi/run_k1_multiseed_control_suite_autoshutdown.sh
#   STEPS=7-9 bash scripts/k1_multi/run_k1_multiseed_control_suite_autoshutdown.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_SCRIPT="${SCRIPT_DIR}/run_k1_multiseed_control_suite.sh"
STEPS="${STEPS:-1-9}"
SEED1="${SEED1:-42}"
SEED2="${SEED2:-7854}"
SEED3="${SEED3:-80644}"
ITERATIONS="${ITERATIONS:-32000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-4000}"
CAP_K="${CAP_K:-10}"
INIT_ACTION_STD="${INIT_ACTION_STD:-0.15}"
COMPILE_MODE="${COMPILE_MODE:-default}"
KEEP_INTERMEDIATE_CKPTS="${KEEP_INTERMEDIATE_CKPTS:-0}"
RESUME_STEP="${RESUME_STEP:-}"
RESUME_CKPT="${RESUME_CKPT:-}"
STAMP="${1:-${STAMP:-$(date +%Y%m%d-%H%M%S)}}"

mkdir -p "$RUN_ROOT"
WRAP_LOG="${RUN_ROOT}/k1_multiseed_control_suite_${STEPS//,/_}_${STAMP}_autoshutdown.log"
exec > >(tee -a "$WRAP_LOG") 2>&1

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练 $(date -Iseconds)" >&2
    exit 1
fi

export SHUTDOWN_KEY="$(python3 -c 'import sys; data=open("/proc/1/environ","rb").read().split(b"\0"); vals=[x.split(b"=",1)[1] for x in data if x.startswith(b"SHUTDOWN_KEY=")]; sys.stdout.buffer.write(vals[0] if vals else b"")')"
if [ -z "$SHUTDOWN_KEY" ]; then
    echo "关机密钥不可用，不开始训练 $(date -Iseconds)" >&2
    exit 1
fi
if [ ! -x /usr/local/sbin/shutdown ]; then
    echo "关机命令不可用，不开始训练 $(date -Iseconds)" >&2
    exit 1
fi

child=0
on_signal() {
    echo "收到中断，停止且不关机 $(date -Iseconds)" >&2
    if [ "$child" -ne 0 ]; then
        kill "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    exit 130
}
trap on_signal INT TERM

echo "===== 启动多随机种子对照套件 (STEPS=${STEPS}, SEED1=${SEED1}, SEED2=${SEED2}, SEED3=${SEED3}, ITERATIONS=${ITERATIONS}, SAVE_INTERVAL=${SAVE_INTERVAL}) $(date -Iseconds)"
STEPS="$STEPS" SEED1="$SEED1" SEED2="$SEED2" SEED3="$SEED3" \
    ITERATIONS="$ITERATIONS" SAVE_INTERVAL="$SAVE_INTERVAL" \
    CAP_K="$CAP_K" INIT_ACTION_STD="$INIT_ACTION_STD" \
    COMPILE_MODE="$COMPILE_MODE" KEEP_INTERMEDIATE_CKPTS="$KEEP_INTERMEDIATE_CKPTS" \
    RESUME_STEP="$RESUME_STEP" RESUME_CKPT="$RESUME_CKPT" \
    STAMP="$STAMP" \
    bash "$TRAIN_SCRIPT" "$STAMP" &
child=$!
status=0
wait "$child" || status=$?
child=0

echo "流程结束 (status=${status})，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$status"
