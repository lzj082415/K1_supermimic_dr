#!/usr/bin/env bash
# rho_multi b1024/k3 (cap → drop → 3 noisy rollouts → rho weighting) train, then
# shutdown on success or failure. Manual Ctrl-C / SIGTERM stops without shutting
# down.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_SCRIPT="${SCRIPT_DIR}/run_lafan1_rho_multi_b1024_k3_det01_seed42.sh"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-32000}"
RHO_K="${RHO_K:-3}"
POLICY_BATCH="${POLICY_BATCH:-1024}"
mkdir -p "$RUN_ROOT"
WRAP_LOG="${RUN_ROOT}/k1_lafan1_rho_multi_b${POLICY_BATCH}_k${RHO_K}_det01_s${SEED}_autoshutdown.log"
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

STAMP="$(date +%Y%m%d-%H%M%S)"
NAME="k1_lafan1_rho_multi_b${POLICY_BATCH}_k${RHO_K}_det01_s${SEED}_i${ITERATIONS}_${STAMP}"
STATUS_FILE="${RUN_ROOT}/${NAME}/status.json"
echo "训练 ${NAME} $(date -Iseconds)"

bash "$TRAIN_SCRIPT" "$STAMP" &
pid=$!

on_signal() {
    echo "收到中断，停止且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 130
}
trap on_signal INT TERM

for _ in $(seq 1 300); do
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" || true
        echo "训练在写出 status 前退出，不关机 $(date -Iseconds)" >&2
        exit 1
    fi
    if [ -f "$STATUS_FILE" ]; then
        echo "已启动（${STATUS_FILE}），结束后关机 $(date -Iseconds)"
        break
    fi
    sleep 2
done
if [ ! -f "$STATUS_FILE" ]; then
    echo "长时间无 status.json，结束且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 1
fi

status=0
wait "$pid" || status=$?
echo "训练退出码 ${status} $(date -Iseconds)"
echo "流程结束，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$status"
