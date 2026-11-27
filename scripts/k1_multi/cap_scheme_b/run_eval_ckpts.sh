#!/bin/bash
# Full-clip eval on MOTION_DIR_EVAL for C0/H15k/H30k/S30k checkpoints.
# Reports overall + lafan__/cmu__/accad__ groups via summarize_eval.py.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_eval_split

if [ -z "${EXPERIMENT_DIR:-}" ]; then
    echo "请设置 EXPERIMENT_DIR=.../k1_mixed_cap_scheme_b_s42_<stamp>" >&2
    exit 1
fi

EVAL_ROOT="${EXPERIMENT_DIR}/eval"
mkdir -p "$EVAL_ROOT"
LOG="${EVAL_ROOT}/eval.log"
exec > >(tee -a "$LOG") 2>&1

eval_one() {
    local label="$1" ckpt="$2"
    if [ ! -f "$ckpt" ]; then
        echo "跳过 ${label}: 无 checkpoint ${ckpt}"
        return 0
    fi
    local out="${EVAL_ROOT}/${label}"
    local report="${EVAL_ROOT}/${label}.json"
    if [ -e "$out" ]; then
        echo "已存在 ${out}，跳过训练入口目录；若需重跑请先删除"
        return 0
    fi
    echo "=== eval ${label} ckpt=${ckpt} ==="
    # Eval uses held-out MOTION_DIR_EVAL (not train).
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --device "$DEVICE" \
        --task "$TASK" \
        --motion_dir "$MOTION_DIR_EVAL" \
        --seed "$SEED" \
        --actor_obs "$ACTOR_OBS" \
        --actuator_delay_steps "$DELAY_LO" "$DELAY_HI" \
        --compile_mode "$COMPILE_MODE" \
        --checkpoint "$ckpt" \
        --eval \
        --eval_max_steps 20000 \
        --eval_output "$report" \
        --output "$out"
    python3 "${SCRIPT_DIR}/summarize_eval.py" "$report" | tee "${EVAL_ROOT}/${label}_summary.txt"
}

eval_one c0_15k   "${EXPERIMENT_DIR}/c0_15k/model_15000.pt"
eval_one h_15k    "${EXPERIMENT_DIR}/h_15k/model_15000.pt"
eval_one h_30k    "${EXPERIMENT_DIR}/h_30k/model_30000.pt"
eval_one s_30k    "${EXPERIMENT_DIR}/s_30k/model_30000.pt"

echo "=== eval done $(date -Iseconds) ==="
