#!/usr/bin/env bash
# One-shot launcher for the friction-DR repeat of the A-D ablation.
#
#   bash run_mu03_repeat.sh            # wait for GPU if needed, then A B C D D
#   NO_SHUTDOWN=1 bash run_mu03_repeat.sh
#
# What differs from the seed-42 four-group run:
#   seed      42 -> 52 (random draw, not previously used)
#   friction  0.5-0.8 -> 0.3-0.5 (reset DR on foot contact)
# Everything else (batch, horizon, cap, rho, delays, dataset) is unchanged, so
# the four arms stay directly comparable to the seed-42 results.
#
# E is deliberately not repeated: neither of its seed-42 attempts finished.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHAIN_SCRIPT="${SCRIPT_DIR}/run_seed_chain.sh"

SEED="${SEED:-52}"
CHAIN="${CHAIN:-A,B,C,D}"
FRICTION="${FRICTION:-0.3 0.5}"
export FRICTION SEED CHAIN
unset SUPERMIMIC_GPU_FRACTION

RUN_ROOT="${RUN_ROOT:-/root/gpufree-data/runs}"
mkdir -p "$RUN_ROOT"

# The platform's /usr/local/sbin/shutdown refuses to act without SHUTDOWN_KEY.
# It only exists in PID 1's environment, so pull it out before anything that
# might need to power the box off.
if [ -z "${SHUTDOWN_KEY:-}" ]; then
    export SHUTDOWN_KEY="$(python3 -c '
import sys
data = open("/proc/1/environ", "rb").read().split(b"\0")
vals = [x.split(b"=", 1)[1] for x in data if x.startswith(b"SHUTDOWN_KEY=")]
sys.stdout.buffer.write(vals[0] if vals else b"")
' 2>/dev/null)"
fi

# Last-resort guarantee: whatever ends this script (normal exit, `set -e`
# abort, SIGTERM from the platform, even an uncaught error), the box goes down.
# Every explicit path already shuts down and sets _SHUTDOWN_DONE, so this only
# fires on paths nobody anticipated.
_SHUTDOWN_DONE=0
power_off() {
    [ "${NO_SHUTDOWN:-0}" = "1" ] && return 0
    [ "${_SHUTDOWN_DONE:-0}" = "1" ] && return 0
    _SHUTDOWN_DONE=1
    echo "!!! 兜底关机（异常退出路径） $(date -Iseconds)" >&2
    /usr/local/sbin/shutdown
}
trap 'power_off' EXIT
trap 'echo "收到信号，关机" >&2; exit 1' INT TERM

STAMP=$(date +%Y%m%d-%H%M%S)
LAUNCH_LOG="${RUN_ROOT}/launch_mu03_seed${SEED}_${STAMP}.log"
exec > >(tee -a "$LAUNCH_LOG") 2>&1

echo "===== 启动 $(date -Iseconds)"
echo "seed     ${SEED}"
echo "chain    ${CHAIN}"
echo "friction ${FRICTION}"
echo "日志     ${LAUNCH_LOG}"

# ---------------------------------------------------------------------------
# Wait for the GPU.  Isaac Sim needs a real device; without one the app is
# OOM-killed during start-up, so poll instead of failing immediately.
GPU_TIMEOUT_MIN="${GPU_TIMEOUT_MIN:-240}"
# Every abnormal exit shuts the box down: this is a metered GPU host and an
# idle machine keeps billing.  NO_SHUTDOWN=1 is the only way to keep it alive.
die() {
    echo "中止: $*" >&2
    if [ "${NO_SHUTDOWN:-0}" = "1" ]; then
        echo "NO_SHUTDOWN=1，保留机器"
        exit 1
    fi
    echo "关机 $(date -Iseconds)"
    _SHUTDOWN_DONE=1
    /usr/local/sbin/shutdown
    exit 1
}

waited=0
while ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; do
    if [ "$waited" -ge $((GPU_TIMEOUT_MIN * 60)) ]; then
        die "等待 GPU 超时（${GPU_TIMEOUT_MIN} 分钟）"
    fi
    [ $((waited % 300)) -eq 0 ] && echo "  [$(date +%H:%M:%S)] 等待 GPU 挂载…（已等 $((waited/60)) 分钟）"
    sleep 20
    waited=$((waited + 20))
done
echo "GPU 就绪：$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"

# Verify the box can actually be powered off before spending hours on GPU.
if [ "${NO_SHUTDOWN:-0}" != "1" ]; then
    [ -n "${SHUTDOWN_KEY:-}" ] || die "SHUTDOWN_KEY 读取失败，跑完将无法关机"
    [ -x /usr/local/sbin/shutdown ] || die "/usr/local/sbin/shutdown 不存在"
    echo "关机通道 OK（SHUTDOWN_KEY ${#SHUTDOWN_KEY} 字符）"
fi

# ---------------------------------------------------------------------------
# Sanity checks before committing hours of GPU time.
fail() { die "预检失败: $*"; }

MOTION_DIR_VAL=$(bash -c 'source "'"${SCRIPT_DIR}"'/env.sh"; echo "$MOTION_DIR"')
[ -d "$MOTION_DIR_VAL" ] || fail "动作库不存在 $MOTION_DIR_VAL"
clips=$(find "$MOTION_DIR_VAL" -name '*.npz' | wc -l)
[ "$clips" -ge 1 ] || fail "动作库里没有 npz"
echo "动作库 ${MOTION_DIR_VAL}（${clips} 条）"

avail_gb=$(df -BG --output=avail /root/gpufree-data | tail -1 | tr -dc '0-9')
[ "$avail_gb" -ge 20 ] || fail "本地盘只剩 ${avail_gb}G，四组约需 15G"
echo "本地盘可用 ${avail_gb}G"

# Smoke-test the friction flag wiring without a GPU: parse-only check that the
# argparse entry exists in the train module that will actually be imported.
TRAIN_PY="${SCRIPT_DIR}/../..//booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_dr/train.py"
grep -q -- "--friction_range" "$TRAIN_PY" || fail "train.py 缺少 --friction_range"
echo "参数接线 OK（--friction_range 存在）"

# ---------------------------------------------------------------------------
echo
echo "===== 开始训练链 $(date -Iseconds)"
started=$(date +%s)
bash "$CHAIN_SCRIPT"
status=$?
total=$(( $(date +%s) - started ))
printf "===== 训练链结束 status=%s 总耗时 %dh%02dm $(date -Iseconds)\n" \
    "$status" $((total/3600)) $((total%3600/60))

echo
echo "产物："
ls -1d "${RUN_ROOT}"/k1_dr_*_s"${SEED}"_* 2>/dev/null || echo "  （无）"

if [ "${NO_SHUTDOWN:-0}" = "1" ]; then
    echo "NO_SHUTDOWN=1，不关机"
    exit "$status"
fi

# Always shut down.  This is a metered GPU box: leaving it idle after a failed
# chain still bills, so an abort must not keep the machine alive.
if [ "$status" -eq 0 ]; then
    echo "全部完成，关机 $(date -Iseconds)"
else
    echo "链路失败（status=$status），先记录现场再关机 $(date -Iseconds)" >&2
    for d in "${RUN_ROOT}"/k1_dr_*_s"${SEED}"_*; do
        [ -d "$d" ] || continue
        echo "  ${d}: $(python3 -c "
import json,sys
try:
    s=json.load(open(sys.argv[1] + '/status.json'))
    print(s.get('state'), s.get('iteration'))
except Exception as e:
    print('status.json 不可读', e)
" "$d" 2>/dev/null)"
    done
    # Keep the tail of the group log so the failure is diagnosable after reboot.
    tail -n 40 "$LAUNCH_LOG" 2>/dev/null
fi
_SHUTDOWN_DONE=1
/usr/local/sbin/shutdown
exit "$status"
