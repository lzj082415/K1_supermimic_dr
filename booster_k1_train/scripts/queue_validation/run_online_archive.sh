#!/usr/bin/env bash
# Original DR training loop, matched warm-start arms, then paired PhysX evaluation.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash $0 OUTPUT [EXTRA_VECTOR_STEPS]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
TRAIN_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
RUNNER="$TRAIN_ROOT/source/booster_train/booster_train/tasks/manager_based/supermimic_dr/train.py"
LAUNCH=(bash "$TRAIN_ROOT/run_isaacsim_python.sh")
export ISAACLAB_PATH="${ISAACLAB_PATH:-/root/isaaclab}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-data}"
ARCHIVE="${ARCHIVE:-$DATA_ROOT/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548}"
MOTION_DIR="${MOTION_DIR:-$DATA_ROOT/k1/datasets/k1_cmu_lafan1_accad_50hz_union}"
COHORT_DATA="${COHORT_DATA:-$DATA_ROOT/runs/queue_validation_followup_20261207-121220/data}"
DEVICE="${DEVICE:-cuda:0}"

OUT="$(realpath -m -- "$1")"
ARCHIVE="$(realpath -- "$ARCHIVE")"
if [[ "$OUT" == "$ARCHIVE" || "$OUT" == "$ARCHIVE/"* ]]; then
    echo "OUTPUT must be outside the deployed archive" >&2
    exit 2
fi
[[ -s "$ARCHIVE/model_final.pt" && -s "$ARCHIVE/agent.json" && -d "$MOTION_DIR" \
   && -s "$COHORT_DATA/transitions.pt" && -s "$COHORT_DATA/pulses.pt" ]] || {
    echo "Missing archive, motion library, or paired PhysX cohort data" >&2
    exit 2
}

extra=()
steps="${2:-32000}"
save_interval="${SAVE_INTERVAL:-4000}"
eval_envs="${EVAL_ENVS:-128}"
if [[ "${SMOKE:-0}" == 1 ]]; then
    extra=(--smoke)
    steps="${2:-12}"
    save_interval="${SAVE_INTERVAL:-12}"
    eval_envs="${EVAL_ENVS:-8}"
fi
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || ! "$save_interval" =~ ^[1-9][0-9]*$ ]]; then
    echo "Extra vector steps and checkpoint interval must be positive integers" >&2
    exit 2
fi

"$ISAACLAB_PATH/.venv/bin/python" -c '
import sys, torch
d = torch.device(sys.argv[1])
if d.type != "cuda" or (d.index or 0) >= torch.cuda.device_count():
    sys.exit(f"PhysX training requires a mounted CUDA GPU; {d} is unavailable.")
print("Training GPU:", torch.cuda.get_device_name(d))
' "$DEVICE"

mkdir -- "$OUT"
for mode in vanilla queue; do
    "${LAUNCH[@]}" "$RUNNER" --device "$DEVICE" --visualizer none \
        --archive-config "$ARCHIVE/agent.json" --checkpoint "$ARCHIVE/model_final.pt" \
        --motion_dir "$MOTION_DIR" --online-world "$mode" --output "$OUT/$mode" \
        --extra_iterations "$steps" --save_interval "$save_interval" "${extra[@]}"
    test -s "$OUT/$mode/model_final.pt"
done

"${LAUNCH[@]}" "$SCRIPT_DIR/evaluate_finetune.py" --device "$DEVICE" --visualizer none \
    --archive "$ARCHIVE" --motion-dir "$MOTION_DIR" --data-dir "$COHORT_DATA" \
    --vanilla-checkpoint "$OUT/vanilla/model_final.pt" --queue-checkpoint "$OUT/queue/model_final.pt" \
    --num-envs "$eval_envs" --output "$OUT/eval"
test -s "$OUT/eval/report.json"
