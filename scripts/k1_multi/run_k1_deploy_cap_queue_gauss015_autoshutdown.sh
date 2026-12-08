#!/usr/bin/env bash
# Run supplementary Exp C (deploy config + hard cap k=10 + action-queue WM +
# Gaussian policy init std=0.15) and 4-way paired PhysX evaluation (Deploy vs A vs B vs C),
# then shut down the metered GPU host on success or failure.
# Manual Ctrl-C / SIGTERM stops cleanly without shutting down.
#
#   bash scripts/k1_multi/run_k1_deploy_cap_queue_gauss015_autoshutdown.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_SCRIPT="${SCRIPT_DIR}/run_k1_deploy_cap_queue_gauss015.sh"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-32000}"
INIT_ACTION_STD="${INIT_ACTION_STD:-0.15}"
STD_TAG="${STD_TAG:-$(echo "$INIT_ACTION_STD" | tr -d '.')}"
STAMP="${1:-${STAMP:-$(date +%Y%m%d-%H%M%S)}}"

mkdir -p "$RUN_ROOT"
WRAP_LOG="${RUN_ROOT}/k1_deploy_cap_queue_gauss${STD_TAG}_s${SEED}_${STAMP}_autoshutdown.log"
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

echo "===== 启动补充实验 C (gauss${STD_TAG}, SEED=${SEED}, ITERATIONS=${ITERATIONS}) $(date -Iseconds)"
SEED="$SEED" ITERATIONS="$ITERATIONS" INIT_ACTION_STD="$INIT_ACTION_STD" STAMP="$STAMP" \
    bash "$TRAIN_SCRIPT" "$STAMP" &
child=$!
status=0
wait "$child" || status=$?
child=0

echo "流程结束 (status=${status})，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$status"
