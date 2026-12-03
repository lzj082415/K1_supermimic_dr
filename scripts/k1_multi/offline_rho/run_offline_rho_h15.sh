#!/usr/bin/env bash
# Stage-1 offline rho check on the mixed H15 checkpoint.
# No training: 512 states, two action-noise rollouts each; saves G/rho/V.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicAligned-v0}"
OFFLINE_PY="${REPO_ROOT}/booster_k1_train/scripts/offline_rho.py"
CKPT="${1:-${CKPT:-/root/gpufree-data/k1/runs/k1_mixed_cap_scheme_b_s42_20261126-170106/h_15k/model_final.pt}}"
MOTION_TRAIN="${MOTION_TRAIN:-/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_train}"
STATES="${STATES:-512}"
NOISE="${NOISE:-act}"
SIGMA="${SIGMA:-0.05}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
STAMP="${2:-$(date +%Y%m%d-%H%M%S)}"
OUT="${RUN_ROOT}/offline_rho_h15_${NOISE}_s${SEED}_${STAMP}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "checkpoint 不存在: $CKPT" >&2
    exit 1
fi
if [ ! -d "$MOTION_TRAIN" ]; then
    echo "训练数据不存在: $MOTION_TRAIN" >&2
    exit 1
fi

echo "offline rho: ckpt=${CKPT}"
echo "motion=${MOTION_TRAIN} states=${STATES} noise=${NOISE} sigma=${SIGMA}"
echo "out=${OUT}"

# No --headless on this Isaac Lab AppLauncher; kit runs headless by default here.
"$ISAAC_LAUNCHER" "$OFFLINE_PY" \
    --device "${DEVICE:-cuda:0}" \
    --task "$TASK" \
    --checkpoint "$CKPT" \
    --motion_dir "$MOTION_TRAIN" \
    --actor_obs rep_state \
    --num_envs "$NUM_ENVS" \
    --states "$STATES" \
    --noise "$NOISE" \
    --sigma "$SIGMA" \
    --seed "$SEED" \
    --output "$OUT"

echo "done: $OUT"
