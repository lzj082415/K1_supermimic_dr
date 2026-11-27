#!/usr/bin/env bash
# Shared settings for Scheme B (C0 / H / calibrate / H-cont / S-cont) on mixed CMU+LAFAN+ACCAD.
# shellcheck disable=SC2034
set -euo pipefail

_CAP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${_CAP_DIR}/../env.sh"

# Aligned official-vanilla protocol (CAP_USAGE §1 / §9)
# Force aligned entry (env.sh defaults TRAIN_PY to supermimic_dr).
TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicAligned-v0}"
TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/train.py"
ACTOR_OBS="${ACTOR_OBS:-rep_state}"
DELAY_LO="${DELAY_LO:-0}"
DELAY_HI="${DELAY_HI:-0}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-42}"
CAP_K="${CAP_K:-10}"
# default: safer than reduce-overhead with hard/soft second backward
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
ITERS_15K="${ITERS_15K:-15000}"
ITERS_30K="${ITERS_30K:-30000}"
CALIB_STATES="${CALIB_STATES:-512}"
CALIB_NOISE="${CALIB_NOISE:-obs}"
CALIB_SIGMA="${CALIB_SIGMA:-0.05}"

DATASETS_ROOT="${DATASETS_ROOT:-$(dirname "$MOTION_DIR")}"
MOTION_DIR_TRAIN="${MOTION_DIR_TRAIN:-${DATASETS_ROOT}/k1_cmu_lafan1_accad_50hz_train}"
MOTION_DIR_EVAL="${MOTION_DIR_EVAL:-${DATASETS_ROOT}/k1_cmu_lafan1_accad_50hz_eval}"

require_gpu() {
    if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
        echo "未挂载显卡，不开始" >&2
        exit 1
    fi
}

require_train_split() {
    if [ ! -d "$MOTION_DIR_TRAIN" ]; then
        echo "训练划分不存在: $MOTION_DIR_TRAIN" >&2
        echo "请先: bash ${_CAP_DIR}/../prepare_k1_mixed_train_eval_split.sh" >&2
        exit 1
    fi
    local n
    n="$(find "$MOTION_DIR_TRAIN" -name '*.npz' | wc -l)"
    if [ "$n" -lt 1 ]; then
        echo "训练划分无 npz: $MOTION_DIR_TRAIN" >&2
        exit 1
    fi
    echo "训练划分 ${MOTION_DIR_TRAIN} (${n} clips)"
}

require_eval_split() {
    if [ ! -d "$MOTION_DIR_EVAL" ]; then
        echo "评测划分不存在: $MOTION_DIR_EVAL" >&2
        exit 1
    fi
}

ensure_experiment_dir() {
    # Prefer caller-provided EXPERIMENT_DIR (orchestrator). Else create a fresh stamp.
    if [ -z "${EXPERIMENT_DIR:-}" ]; then
        local stamp="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
        EXPERIMENT_DIR="${RUN_ROOT}/k1_mixed_cap_scheme_b_s${SEED}_${stamp}"
    fi
    mkdir -p "$EXPERIMENT_DIR" "$RUN_ROOT"
    export EXPERIMENT_DIR
    echo "实验目录 ${EXPERIMENT_DIR}"
}

run_aligned() {
    # Usage: run_aligned <output_dir> [extra train.py args...]
    local out="$1"
    shift
    if [ -e "$out" ]; then
        echo "输出目录已存在: $out" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$out")"
    echo "启动 $(date -Iseconds) -> $out"
    # No --headless on this Isaac Lab AppLauncher; kit runs headless by default here.
    local status=0
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --device "$DEVICE" \
        --task "$TASK" \
        --motion_dir "$MOTION_DIR_TRAIN" \
        --num_envs "$NUM_ENVS" \
        --seed "$SEED" \
        --actor_obs "$ACTOR_OBS" \
        --actuator_delay_steps "$DELAY_LO" "$DELAY_HI" \
        --compile_mode "$COMPILE_MODE" \
        --save_interval "$SAVE_INTERVAL" \
        --output "$out" \
        "$@" || status=$?
    echo "结束 exit=${status} $(date -Iseconds) out=$out"
    return "$status"
}
