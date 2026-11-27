#!/bin/bash
# Train then shutdown. Requires /usr/local/sbin/shutdown + SHUTDOWN_KEY on this host.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_SCRIPT="${SCRIPT_DIR}/run_k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_seed42.sh"
LOG="${RUN_ROOT}/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_autoshutdown.log"
mkdir -p "$RUN_ROOT"
exec > >(tee -a "$LOG") 2>&1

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

wait_until_started() {
    local pid="$1" status_file="$2" label="$3"
    for _ in $(seq 1 180); do
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"; exit $?
        fi
        if [ -f "$status_file" ]; then return 0; fi
        sleep 2
    done
    echo "${label} 仍无 status.json，结束且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 1
}

STAMP="$(date +%Y%m%d-%H%M%S)"
NAME="k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_${STAMP}"
echo "训练 ${NAME} $(date -Iseconds)"
bash "$TRAIN_SCRIPT" "$STAMP" &
pid=$!
wait_until_started "$pid" "${RUN_ROOT}/${NAME}/status.json" "DR train"
echo "已启动，结束后关机 $(date -Iseconds)"
trap 'echo "脚本退出，调用关机 $(date -Iseconds)"; /usr/local/sbin/shutdown' EXIT
wait "$pid"
status=$?
echo "训练退出码 ${status} $(date -Iseconds)"
exit "$status"
