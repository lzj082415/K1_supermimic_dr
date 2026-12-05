#!/usr/bin/env bash
# Tau-modulated cap: the repeatability table sets the cap level per rollout
# instead of scaling the weight by rho_hat.
#
#   w_b = min(1, tau_b * med(G) / G_b),   tau_b = k * rho_hat_b / max(rho_hat)
#
# The 1-D table rho_hat(log10(G/median)) removes the critic-value axis.  The
# most repeatable band keeps k = 10 exactly, so low-norm rollouts the paper's
# tests call real are untouched, and the band with the least support (from the
# s8486 table: 0.28 against 0.82 at the bottom) is capped at ~3.4x instead.
# A flat table degenerates to the plain hard cap.
#
# Pairs 1:1 against k1_dr_C_cap_rrho_det_mu0.3-0.8_s8486: same seed, friction
# range, probe size, batch, horizon and learning rate.
#
# Usage:  bash run_k1_rho_tau.sh [stamp]
# Env:    SEED=8486 FRICTION="0.3 0.8" ITERATIONS=20000 POLICY_BATCH=4096
set -euo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="Booster-K1-MultiMotion-SuperMimicDr-v0"
SEED="${SEED:-8486}"
ITERATIONS="${ITERATIONS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
POLICY_BATCH="${POLICY_BATCH:-4096}"
RHO_PROBE="${RHO_PROBE:-512}"
CAP_K="${CAP_K:-10}"
LR="${LR:-2e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
DELAY_STEPS="${DELAY_STEPS:-2 6}"   # x5 ms => 10-30 ms
FRICTION="${FRICTION:-0.3 0.8}"
FRICTION_TAG="${FRICTION_TAG:-$(echo $FRICTION | tr ' ' '-')}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: $MOTION_DIR （请在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
CLIPS="$(find "$MOTION_DIR" -name '*.npz' | wc -l)"
if [ "$CLIPS" -lt 1 ]; then
    echo "动作库无 npz: $MOTION_DIR" >&2
    exit 1
fi

# cap whose level is set by the 1-D repeatability table (not multiplied by it)
ALGO=( --cap_mode hard --cap_k "$CAP_K" --deterministic_policy
       --policy_batch_size "$POLICY_BATCH" --action_noise_std 0.1
       --rho_table --rho_probe_size "$RHO_PROBE" --rho_probe_interval 1
       --rho_no_value --rho_mode tau )
LABEL="cap_rrho_tau_1d"

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_dr_T_${LABEL}_mu${FRICTION_TAG}_s${SEED}_i${ITERATIONS}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
LOG="${RUN_ROOT}/${NAME}.log"
mkdir -p "$RUN_ROOT"
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi

exec > >(tee -a "$LOG") 2>&1
echo "组别 T (${LABEL})  -- ρ 表决定 cap 阈值，而不是乘在权重上"
echo "名称 ${NAME}"
echo "动作库 ${MOTION_DIR} (${CLIPS} 条)"
echo "延迟 ${DELAY_STEPS} 步 (x5ms)  batch ${POLICY_BATCH}  probe ${RHO_PROBE}  k ${CAP_K}"
echo "摩擦域随机化 ${FRICTION}"
echo "输出 ${OUT}"
echo "开始 $(date -Iseconds)"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ISAAC_CACHE="${ISAAC_CACHE:-/root/gpufree-data/.isaac_cache}"
export OV_CACHE_DIR="${OV_CACHE_DIR:-${ISAAC_CACHE}/ov}"
mkdir -p "$ISAAC_CACHE" "$OV_CACHE_DIR"
export SUPERMIMIC_TB_DIR="${SUPERMIMIC_TB_DIR:-${TB_ROOT:-${RUN_ROOT}/.tb}/${NAME}}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$SUPERMIMIC_TB_DIR"
echo "TensorBoard 本地目录 ${SUPERMIMIC_TB_DIR}"

# shellcheck disable=SC2086
"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task "$TASK" \
    --num_envs 4096 --seed "$SEED" --iterations "$ITERATIONS" \
    --save_interval "$SAVE_INTERVAL" \
    --actuator_delay_steps $DELAY_STEPS \
    --friction_range $FRICTION \
    --compile_mode "$COMPILE_MODE" \
    --learning_rate "$LR" \
    --device "$DEVICE" \
    --motion_dir "$MOTION_DIR" \
    "${ALGO[@]}" \
    --output "$OUT"
status=$?
echo "训练进程退出码 ${status} $(date -Iseconds)"
exit "$status"
