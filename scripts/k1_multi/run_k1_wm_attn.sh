#!/usr/bin/env bash
# World-model ablation: aligned algorithm, attention world model.
#
#   bash run_k1_wm_attn.sh                     # d_model 512, aligned arm B flags
#   WM_D_MODEL=256 WM_TAG=d256 bash run_k1_wm_attn.sh
#
# Deliberately reuses arm B (hard cap k=10, action noise 0.1, 20-40 ms delay)
# flag-for-flag: the only thing that differs from
#   ARM=B bash run_k1_adaptive_cap_4arm.sh
# is the world-model module, so Train/episode_norm_return and energy are a
# like-for-like comparison.
set -uo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-WmAttn-v0}"
TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_wmattn/train.py"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
LR="${LR:-2e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DELAY_STEPS="${DELAY_STEPS:-4 8}"
NOISE_STD="${NOISE_STD:-0.1}"
# The cfg carries the block dims (wm_d_model / wm_n_heads / wm_ff_mult /
# wm_read).  They are read from the WmAttnCfg dataclass, not from argv, so the
# CLI and the checkpoint format stay byte-compatible with the aligned trainer.
WM_TAG="${WM_TAG:-d256g13}"
WM_ARCH="${WM_ARCH:-joint}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_wmattn_${WM_ARCH}_${WM_TAG}_cap_k10_s${SEED}_i${ITERATIONS}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
LOG="${RUN_ROOT}/${NAME}.log"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: $MOTION_DIR （请在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SUPERMIMIC_TB_DIR="${TB_ROOT:-${RUN_ROOT}/.tb}/${NAME}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$SUPERMIMIC_TB_DIR"

echo "===== 世界模型=attention(${WM_TAG}) 其余=臂B -> ${OUT} $(date -Iseconds)" | tee -a "$LOG"
# shellcheck disable=SC2086
"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task "$TASK" \
    --num_envs 4096 --seed "$SEED" --iterations "$ITERATIONS" \
    --save_interval "$SAVE_INTERVAL" \
    --actuator_delay_steps $DELAY_STEPS \
    --compile_mode "$COMPILE_MODE" \
    --learning_rate "$LR" \
    --device "$DEVICE" \
    --motion_dir "$MOTION_DIR" \
    --cap_mode hard --cap_k 10 --action_noise_std "$NOISE_STD" \
    --output "$OUT" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
echo "退出码 ${status} $(date -Iseconds)" | tee -a "$LOG"
exit "$status"
