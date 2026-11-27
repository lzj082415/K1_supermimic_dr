#!/bin/bash
# Resume Scheme B from existing H@15k + softcap: H 15k→30k then S 15k→30k, then shutdown.
# Fixes: wait must not abort under set -e before shutdown.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split

export SHUTDOWN_KEY="$(python3 -c 'import sys; data=open("/proc/1/environ","rb").read().split(b"\0"); vals=[x.split(b"=",1)[1] for x in data if x.startswith(b"SHUTDOWN_KEY=")]; sys.stdout.buffer.write(vals[0] if vals else b"")')"
if [ -z "$SHUTDOWN_KEY" ]; then
    echo "关机密钥不可用，不开始 $(date -Iseconds)" >&2
    exit 1
fi
if [ ! -x /usr/local/sbin/shutdown ]; then
    echo "关机命令不可用，不开始 $(date -Iseconds)" >&2
    exit 1
fi

if [ -z "${EXPERIMENT_DIR:-}" ]; then
    echo "请设置 EXPERIMENT_DIR 指向已有 scheme B 目录" >&2
    exit 1
fi
export EXPERIMENT_DIR
mkdir -p "$EXPERIMENT_DIR"

CKPT="${H15K_CKPT:-${EXPERIMENT_DIR}/h_15k/model_15000.pt}"
SOFTCAP_JSON="${SOFTCAP_JSON:-${EXPERIMENT_DIR}/softcap_${CALIB_NOISE}.json}"
if [ ! -f "$CKPT" ]; then
    echo "缺少 checkpoint: $CKPT" >&2
    exit 1
fi
if [ ! -f "$SOFTCAP_JSON" ]; then
    echo "缺少 softcap: $SOFTCAP_JSON" >&2
    exit 1
fi

WRAP_LOG="${EXPERIMENT_DIR}/hs_continue_autoshutdown.log"
exec > >(tee -a "$WRAP_LOG") 2>&1
echo "H/S continue + autoshutdown ${EXPERIMENT_DIR} $(date -Iseconds)"
echo "ckpt=${CKPT} softcap=${SOFTCAP_JSON} compile_mode=${COMPILE_MODE}"

run_remaining() {
    bash "${SCRIPT_DIR}/run_04_h_continue_30k.sh"
    bash "${SCRIPT_DIR}/run_05_s_continue_30k.sh"
    echo "=== H/S continue done $(date -Iseconds) ==="
}

run_remaining &
pid=$!

on_signal() {
    echo "收到中断，停止且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 130
}
trap on_signal INT TERM

# Wait for first status from h_30k (or existing), else abort without shutdown.
status_file=""
for _ in $(seq 1 300); do
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" || true
        echo "续训在写出 status 前退出，不关机 $(date -Iseconds)" >&2
        exit 1
    fi
    status_file="$(find "$EXPERIMENT_DIR" -mindepth 2 -maxdepth 2 -name status.json 2>/dev/null | rg 'h_30k|s_30k' | head -1 || true)"
    if [ -n "$status_file" ]; then
        echo "已启动（${status_file}），结束后关机 $(date -Iseconds)"
        break
    fi
    sleep 2
done
if [ -z "$status_file" ]; then
    echo "长时间无 h_30k/s_30k status.json，结束且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 1
fi

# Critical: under set -e (from common.sh), bare `wait` on failure would skip shutdown.
status=0
wait "$pid" || status=$?
echo "H/S continue 退出码 ${status} $(date -Iseconds)"
echo "流程结束，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$status"
