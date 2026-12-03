#!/usr/bin/env bash
# Deterministic policy + hard cap + drop capped starts + K noisy rollouts → rho weighting.
# Second sweep: 1024 main-rollout starts, repeatability measured with 3 x 1024
# noisy rollouts (K=3), otherwise identical to the k7/512 run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicAligned-v0}"
TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/train.py"
MOTION_DIR_LAFAN="${MOTION_DIR_LAFAN:-/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-32000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
CAP_K="${CAP_K:-10}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
POLICY_BATCH="${POLICY_BATCH:-1024}"
RHO_K="${RHO_K:-3}"
RHO_SIGMA="${RHO_SIGMA:-0.1}"
RHO_FLOOR="${RHO_FLOOR:-0.0}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR_LAFAN" ]; then
    echo "LAFAN1 数据不存在: $MOTION_DIR_LAFAN" >&2
    exit 1
fi

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_lafan1_rho_multi_b${POLICY_BATCH}_k${RHO_K}_det01_s${SEED}_i${ITERATIONS}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
mkdir -p "$RUN_ROOT"
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi

echo "启动 rho_multi det+${RHO_SIGMA} K=${RHO_K} batch=${POLICY_BATCH} (探测 $((POLICY_BATCH*RHO_K)) 行) ${NAME} $(date -Iseconds)"

# TorchInductor cache lives outside the run dir so repeated runs reuse kernels.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
echo "compile_mode=${COMPILE_MODE} inductor_cache=${TORCHINDUCTOR_CACHE_DIR}"

"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --device "$DEVICE" \
    --task "$TASK" \
    --motion_dir "$MOTION_DIR_LAFAN" \
    --num_envs "$NUM_ENVS" \
    --seed "$SEED" \
    --iterations "$ITERATIONS" \
    --save_interval "$SAVE_INTERVAL" \
    --actor_obs proprio \
    --actuator_delay_steps 0 0 \
    --compile_mode "$COMPILE_MODE" \
    --cap_mode hard \
    --cap_k "$CAP_K" \
    --policy_batch_size "$POLICY_BATCH" \
    --rho_multi \
    --rho_multi_k "$RHO_K" \
    --rho_multi_sigma "$RHO_SIGMA" \
    --rho_multi_floor "$RHO_FLOOR" \
    --learning_rate "$LEARNING_RATE" \
    --output "$OUT"

echo "结束 ${NAME} $(date -Iseconds) out=$OUT"
