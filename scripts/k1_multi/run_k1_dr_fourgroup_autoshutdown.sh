#!/usr/bin/env bash
# Four-group DR ablation, then shutdown on success or failure.
# Manual Ctrl-C / SIGTERM stops without shutting down.
#
#   GROUP=A|B|C|D bash run_k1_dr_fourgroup_autoshutdown.sh
#   CHAIN=A,B,C,D   # optional: run several groups back to back, shutdown at the end
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_SCRIPT="${SCRIPT_DIR}/run_k1_dr_fourgroup.sh"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-20000}"
# NOTE: avoid the name GROUPS -- this shell ships a pre-declared array GROUPS=([0]="0").
unset -v DONE_GROUPS 2>/dev/null || true
if [ -n "${CHAIN+set}" ] && [ -z "${CHAIN}" ]; then
    echo "CHAIN 被设置为空字符串，请显式给定 A/B/C/D 或 unset CHAIN" >&2
    exit 1
fi
DONE_GROUPS="${CHAIN:-${GROUP:-A}}"
if ! [[ "$DONE_GROUPS" =~ ^[ABCDE](,[ABCDE])*$ ]]; then
    echo "CHAIN/GROUP 必须是 A/B/C/D 的逗号列表，收到: '$DONE_GROUPS'" >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"
WRAP_LOG="${RUN_ROOT}/k1_dr_fourgroup_${DONE_GROUPS//,/-}_autoshutdown.log"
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

overall=0
started=0
for group in ${DONE_GROUPS//,/ }; do
    echo "===== 开始组 ${group} $(date -Iseconds)"
    # Verify the group is accepted before we commit to anything.
    case "$group" in
        A|B|C|D|E) ;;
        *) echo "内部错误: 非法组名 '$group'，不关机直接退出" >&2; exit 1 ;;
    esac
    GROUP="$group" bash "$TRAIN_SCRIPT" &
    child=$!
    started=1
    status=0
    wait "$child" || status=$?
    child=0
    echo "===== 组 ${group} 退出码 ${status} $(date -Iseconds)"
    if [ "$status" -ne 0 ]; then
        overall=$status
        echo "组 ${group} 失败，停止后续组" >&2
        break
    fi
done

if [ "$started" -ne 1 ]; then
    echo "没有任何组真正启动，不关机 $(date -Iseconds)" >&2
    exit 1
fi

echo "流程结束 (status=${overall})，调用关机 $(date -Iseconds)"
/usr/local/sbin/shutdown
exit "$overall"
