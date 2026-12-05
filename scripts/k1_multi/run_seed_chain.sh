#!/usr/bin/env bash
# Run the full ablation chain (A, B, C, D, F) for one seed, back to back.
#
#   SEED=7 bash run_seed_chain.sh              # A B C D F
#   SEED=7 CHAIN=A,B,F bash run_seed_chain.sh  # pick a subset
#
# E (paired-start probe) is intentionally NOT in the default chain: it never
# reached 20000 steps in the seed-42 run.  Add it with CHAIN=...,E if needed.
#
# Speed settings used for every group here:
#   * outputs, checkpoints and the Inductor cache go to the local data disk
#   * TensorBoard events buffer in $TB_ROOT locally, then sync into the run dir
#   * Isaac kit caches are kept off $HOME
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

SEED="${SEED:?请设置 SEED，例如 SEED=7 bash run_seed_chain.sh}"
CHAIN="${CHAIN:-A,B,C,D,F}"   # E is not repeated
ITERATIONS="${ITERATIONS:-20000}"
POLICY_BATCH="${POLICY_BATCH:-4096}"
# Horizon/batch for the F arm only; A-E stay at 4096 x 32.
F_BATCH="${F_BATCH:-2048}"
# Reset-DR foot friction.  The seed-42 runs used 0.5 0.8; this chain defaults to
# a lower range so the same ablation is repeated on a more slippery floor.
FRICTION="${FRICTION:-0.3 0.5}"
export FRICTION

SHELL_DIR="${REPO_ROOT}/booster_k1_train/scripts"
F_SCRIPT="${SHELL_DIR}/run_F_horizon64.sh"
DR_SCRIPT="${SCRIPT_DIR}/run_k1_dr_fourgroup.sh"

export RUN_ROOT="${RUN_ROOT:-/root/gpufree-data/runs}"
export TB_ROOT="${TB_ROOT:-${RUN_ROOT}/.tb}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export ISAAC_CACHE="${ISAAC_CACHE:-/root/gpufree-data/.isaac_cache}"
export OV_CACHE_DIR="${OV_CACHE_DIR:-${ISAAC_CACHE}/ov}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUN_ROOT" "$TB_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$ISAAC_CACHE" "$OV_CACHE_DIR"

STAMP=$(date +%Y%m%d-%H%M%S)
CHAIN_LOG="${RUN_ROOT}/chain_seed${SEED}_${CHAIN//,/-}_${STAMP}.log"
exec > >(tee -a "$CHAIN_LOG") 2>&1

echo "===== 链路开始 seed=${SEED} chain=${CHAIN} $(date -Iseconds)"
echo "摩擦域随机化 μ ∈ [${FRICTION}]"
echo "RUN_ROOT=${RUN_ROOT}"
echo "TB_ROOT=${TB_ROOT}"
echo "日志 ${CHAIN_LOG}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi

overall=0
started=0
for group in ${CHAIN//,/ }; do
    echo
    echo "########## 组 ${group} 开始 $(date -Iseconds)"
    group_start=$(date +%s)
    status=0
    case "$group" in
        A|B|C|D|E)
            GROUP="$group" SEED="$SEED" ITERATIONS="$ITERATIONS" \
                POLICY_BATCH="$POLICY_BATCH" \
                bash "$DR_SCRIPT" "$STAMP" || status=$?
            ;;
        F)
            SEED="$SEED" BATCH="$F_BATCH" \
                bash "$F_SCRIPT" || status=$?
            ;;
        *)
            echo "未知组名 '$group'" >&2
            status=1
            ;;
    esac
    started=1
    dur=$(( $(date +%s) - group_start ))
    printf "########## 组 %s 退出码 %s，耗时 %dh%02dm $(date -Iseconds)\n" \
        "$group" "$status" $((dur/3600)) $((dur%3600/60))
    if [ "$status" -ne 0 ]; then
        overall=$status
        echo "组 ${group} 失败，停止后续组" >&2
        break
    fi
done

if [ "$started" -ne 1 ]; then
    echo "没有任何组真正启动" >&2
    exit 1
fi

echo
echo "===== 链路结束 status=${overall} $(date -Iseconds)"
echo "产物目录:"
ls -1d "${RUN_ROOT}"/k1_dr_*_s"${SEED}"_* 2>/dev/null || true
exit "$overall"
