#!/usr/bin/env bash
# Speed probe for rho_multi at production scale: real batch/horizon, few iters.
# Measures steady-state sec/step and the cap drop rate before committing days.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicAligned-v0}"
TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/train.py"
MOTION_DIR_LAFAN="${MOTION_DIR_LAFAN:-/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
ITERS="${ITERS:-60}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
RHO_K="${RHO_K:-7}"
RHO_SIGMA="${RHO_SIGMA:-0.1}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_lafan1_rho_multi_speed_s${SEED}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
mkdir -p "$RUN_ROOT"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
echo "speed probe iters=${ITERS} compile=${COMPILE_MODE} out=${OUT} $(date -Iseconds)"

"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --device "$DEVICE" \
    --task "$TASK" \
    --motion_dir "$MOTION_DIR_LAFAN" \
    --num_envs "$NUM_ENVS" \
    --seed "$SEED" \
    --iterations "$ITERS" \
    --save_interval "$ITERS" \
    --actor_obs proprio \
    --actuator_delay_steps 0 0 \
    --compile_mode "$COMPILE_MODE" \
    --cap_mode hard \
    --cap_k 10 \
    --policy_batch_size 512 \
    --rho_multi \
    --rho_multi_k "$RHO_K" \
    --rho_multi_sigma "$RHO_SIGMA" \
    --rho_multi_floor 0.0 \
    --learning_rate 2e-4 \
    --output "$OUT"

echo "speed probe 结束 $(date -Iseconds) out=$OUT"
