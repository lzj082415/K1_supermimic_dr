#!/bin/bash
# Run Scheme B then shutdown ONLY after the experiment process finishes.
# Do NOT use EXIT trap — killing this wrapper must not power off the host.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
require_eval_split

export SHUTDOWN_KEY="$(python3 -c 'import sys; data=open("/proc/1/environ","rb").read().split(b"\0"); vals=[x.split(b"=",1)[1] for x in data if x.startswith(b"SHUTDOWN_KEY=")]; sys.stdout.buffer.write(vals[0] if vals else b"")')"
if [ -z "$SHUTDOWN_KEY" ]; then
    echo "关机密钥不可用，不开始实验 $(date -Iseconds)" >&2
    exit 1
fi
if [ ! -x /usr/local/sbin/shutdown ]; then
    echo "关机命令不可用，不开始实验 $(date -Iseconds)" >&2
    exit 1
fi

STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
export EXPERIMENT_DIR="${EXPERIMENT_DIR:-${RUN_ROOT}/k1_mixed_cap_scheme_b_s${SEED}_${STAMP}}"
mkdir -p "$EXPERIMENT_DIR"
WRAP_LOG="${EXPERIMENT_DIR}/autoshutdown.log"
exec > >(tee -a "$WRAP_LOG") 2>&1

echo "Scheme B + autoshutdown ${EXPERIMENT_DIR} $(date -Iseconds)"
echo "compile_mode=${COMPILE_MODE}"

bash "${SCRIPT_DIR}/run_all_scheme_b.sh" &
pid=$!

# If wrapper is interrupted, stop children but do NOT shutdown.
on_signal() {
    echo "收到中断，停止实验且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 130
}
trap on_signal INT TERM

# Wait until first run writes status.json (C0), else abort without shutdown.
status_file=""
for _ in $(seq 1 300); do
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" || true
        echo "实验在写出 status 前退出，不关机 $(date -Iseconds)" >&2
        exit 1
    fi
    status_file="$(find "$EXPERIMENT_DIR" -mindepth 2 -maxdepth 2 -name status.json 2>/dev/null | head -1)"
    if [ -n "$status_file" ]; then
        echo "已启动（${status_file}），实验结束后关机 $(date -Iseconds)"
        break
    fi
    sleep 2
done
if [ -z "$status_file" ]; then
    echo "长时间无 status.json，结束且不关机 $(date -Iseconds)" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 1
fi

# Under set -e (from common.sh), bare `wait` on non-zero would skip shutdown.
status=0
wait "$pid" || status=$?
echo "Scheme B 退出码 ${status} $(date -Iseconds)"
echo "实验流程结束，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$status"
