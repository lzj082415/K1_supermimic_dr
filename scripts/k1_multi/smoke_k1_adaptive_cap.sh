#!/usr/bin/env bash
# Short end-to-end smoke of the adaptive cap before spending GPU hours.
#
#   bash smoke_k1_adaptive_cap.sh            # train 40 iters with cap_mode=adaptive
#   CALIBRATE=1 bash smoke_k1_adaptive_cap.sh  # also run the probe calibration
#
# It answers three questions in ~10 minutes:
#   1. does arm D start (probe shapes, compile, step time)?
#   2. does the probe read run (Policy/adaptive_* keys appear in metrics.jsonl)?
#   3. does --eval/--evo produce evaluation.json from a checkpoint?
set -uo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
DEVICE="${DEVICE:-cuda:0}"
ITERS="${ITERS:-40}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
OUT="${RUN_ROOT}/k1_smoke_adaptive_${STAMP}"
CALIBRATE="${CALIBRATE:-0}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "smoke -> ${OUT} ($ITERS iters, cap_mode=adaptive, delay 4 8)"
"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task "$TASK" \
    --num_envs 256 --seed 42 --iterations "$ITERS" --save_interval 20 \
    --actuator_delay_steps 4 8 \
    --device "$DEVICE" \
    --motion_dir "$MOTION_DIR" \
    --action_noise_std 0.1 \
    --cap_mode adaptive \
    --adaptive_beta 0.5 --adaptive_repeat 3 --adaptive_probe_size 64 \
    --adaptive_warmup 1 \
    --output "$OUT"
status=$?
echo "训练退出码 ${status}"

echo "---- 探针指标 (metrics.jsonl)"
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in (Path(sys.argv[1]) / 'metrics.jsonl').read_text().splitlines() if line.strip()]
keys = [k for k in rows[-1] if k.startswith('Policy/adaptive')]
print('keys:', sorted(keys))
for row in rows[-3:]:
    print({k: round(v, 4) for k, v in row.items() if k.startswith('Policy/adaptive') and isinstance(v, (int, float))})
PY

if [ "$CALIBRATE" = "1" ]; then
    echo "---- 探针标定"
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" --num_envs 256 --seed 42 \
        --device "$DEVICE" --motion_dir "$MOTION_DIR" \
        --checkpoint "${OUT}/model_${ITERS}.pt" \
        --calibrate_adaptive --calibrate_states 128 \
        --eval_output "${OUT}/adaptive_calibration.json" \
        --output "${OUT}_calib"
fi

echo "---- 评测 (eval 切片)"
EVAL_DIR="${MOTION_DIR_EVAL:-/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_eval}"
if [ -d "$EVAL_DIR" ]; then
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" --num_envs 8 --seed 42 \
        --device "$DEVICE" --motion_dir "$EVAL_DIR" \
        --checkpoint "${OUT}/model_${ITERS}.pt" \
        --eval --eval_output "${OUT}/evaluation.json" \
        --output "${OUT}_eval"
else
    echo "没有评测切片 ${EVAL_DIR}，跳过"
fi
echo "smoke 结束 $(date -Iseconds)"
