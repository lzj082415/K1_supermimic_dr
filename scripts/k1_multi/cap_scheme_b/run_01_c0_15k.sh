#!/bin/bash
# Scheme B step 1: C0 baseline, mixed train split, 15k (cap_mode=off).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
ensure_experiment_dir

OUT="${EXPERIMENT_DIR}/c0_15k"
LOG="${EXPERIMENT_DIR}/c0_15k.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== C0 15k seed=${SEED} ==="
run_aligned "$OUT" \
    --iterations "$ITERS_15K" \
    --cap_mode off
