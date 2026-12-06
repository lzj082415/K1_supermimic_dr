#!/usr/bin/env bash
# ~5 minute pre-flight for the attention world model on real hardware.
#
#   bash smoke_k1_wm_attn.sh
#
# It answers: does the task register, does AttnDynamics survive torch.compile
# with a static (B, 2, d) shape, does fit_world/improve step time stay in the
# aligned ballpark, and does an eval checkpoint round-trip?
set -uo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-WmAttn-v0}"
TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_wmattn/train.py"
DEVICE="${DEVICE:-cuda:0}"
ITERS="${ITERS:-30}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
OUT="${RUN_ROOT}/k1_smoke_wmattn_${STAMP}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始" >&2
    exit 1
fi
mkdir -p "$RUN_ROOT"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "smoke wm-attn -> ${OUT} (${ITERS} iters)"
time "$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task "$TASK" \
    --num_envs 256 --seed 42 --iterations "$ITERS" --save_interval "$ITERS" \
    --actuator_delay_steps 4 8 \
    --device "$DEVICE" \
    --motion_dir "$MOTION_DIR" \
    --cap_mode hard --cap_k 10 --action_noise_std 0.1 \
    --output "$OUT"
status=$?
echo "训练退出码 ${status}"

echo "---- 指标 (metrics.jsonl)"
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in (Path(sys.argv[1]) / 'metrics.jsonl').read_text().splitlines() if l.strip()]
for row in rows[-2:]:
    keep = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
            if k in ('iteration', 'World/loss', 'Train/episode_norm_return',
                     'Policy/grad_norm', 'Time/step')}
    print(keep)
PY

echo "smoke 结束 $(date -Iseconds)"
exit "$status"
