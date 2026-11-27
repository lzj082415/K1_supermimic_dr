#!/usr/bin/env bash
# Paper Ours + post-cap gradient KF (LAFAN1 proprio, 32k, seed 42).
# hard cap + start_draw + model_ranked_reset + LR 4e-4 + grad_kf; delay 0 0.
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
LEARNING_RATE="${LEARNING_RATE:-4e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR_LAFAN" ]; then
    echo "LAFAN1 数据不存在: $MOTION_DIR_LAFAN" >&2
    exit 1
fi
n_npz="$(find "$MOTION_DIR_LAFAN" -name '*.npz' | wc -l)"
if [ "$n_npz" -lt 1 ]; then
    echo "LAFAN1 无 npz: $MOTION_DIR_LAFAN" >&2
    exit 1
fi

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_lafan1_official_proprio_paper_ours_grad_kf_s${SEED}_i${ITERATIONS}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
mkdir -p "$RUN_ROOT"
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi

echo "启动 paper Ours + grad_kf ${NAME} $(date -Iseconds)"
echo "motion=${MOTION_DIR_LAFAN} (${n_npz} clips) lr=${LEARNING_RATE} compile=${COMPILE_MODE}"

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
    --start_draw \
    --model_ranked_reset \
    --grad_kf \
    --learning_rate "$LEARNING_RATE" \
    --output "$OUT"

echo "结束 ${NAME} $(date -Iseconds) out=$OUT"
