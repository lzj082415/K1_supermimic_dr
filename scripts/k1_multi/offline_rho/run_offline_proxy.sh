#!/usr/bin/env bash
# Stage-A offline proxy check: cheap within-rollout proxy vs true rho.
# No training. 512 states, one main rollout + two independent rho rollouts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicAligned-v0}"
PROXY_PY="${REPO_ROOT}/booster_k1_train/scripts/offline_proxy.py"
CKPT="${1:-${CKPT:-}}"
STAMP="${2:-$(date +%Y%m%d-%H%M%S)}"
MOTION_TRAIN="${MOTION_TRAIN:-/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz}"
ACTOR_OBS="${ACTOR_OBS:-proprio}"
STOCHASTIC="${STOCHASTIC:-0}"
SIGMA="${SIGMA:-0.1}"
STATES="${STATES:-512}"
REPLAY_STEPS="${REPLAY_STEPS:-}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
OUT="${OUT:-${RUN_ROOT}/offline_proxy_${ACTOR_OBS}_stoch${STOCHASTIC}_s${SEED}_${STAMP}}"

if [ -z "$CKPT" ]; then
    echo "用法: $0 <checkpoint> [stamp]" >&2
    echo "或:   CKPT=/path/to/model.pt $0" >&2
    exit 1
fi
if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "checkpoint 不存在: $CKPT" >&2
    exit 1
fi
if [ ! -d "$MOTION_TRAIN" ]; then
    echo "数据不存在: $MOTION_TRAIN" >&2
    exit 1
fi

echo "offline proxy: ckpt=${CKPT}"
echo "motion=${MOTION_TRAIN} actor_obs=${ACTOR_OBS} stochastic=${STOCHASTIC}"
echo "states=${STATES} sigma=${SIGMA} replay=${REPLAY_STEPS:-cfg} out=${OUT}"

EXTRA=()
if [ "$STOCHASTIC" = "1" ]; then
    EXTRA+=(--stochastic)
fi
if [ -n "$REPLAY_STEPS" ]; then
    EXTRA+=(--replay_steps "$REPLAY_STEPS")
fi

# No --headless on this Isaac Lab AppLauncher; kit runs headless by default here.
"$ISAAC_LAUNCHER" "$PROXY_PY" \
    --device "${DEVICE:-cuda:0}" \
    --task "$TASK" \
    --checkpoint "$CKPT" \
    --motion_dir "$MOTION_TRAIN" \
    --actor_obs "$ACTOR_OBS" \
    --num_envs "$NUM_ENVS" \
    --states "$STATES" \
    --noise auto \
    --sigma "$SIGMA" \
    --seed "$SEED" \
    --output "$OUT" \
    "${EXTRA[@]}"

echo "done: $OUT"
echo "分析: python scripts/k1_multi/offline_rho/analyze_offline_proxy.py --npz $OUT/proxy_states.npz"
