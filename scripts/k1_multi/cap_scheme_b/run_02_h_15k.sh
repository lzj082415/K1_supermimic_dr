#!/bin/bash
# Scheme B step 2: hard cap to 15k; produces model_15000.pt for calibrate + continue.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
ensure_experiment_dir

OUT="${EXPERIMENT_DIR}/h_15k"
LOG="${EXPERIMENT_DIR}/h_15k.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== H 15k seed=${SEED} cap_k=${CAP_K} ==="
run_aligned "$OUT" \
    --iterations "$ITERS_15K" \
    --cap_mode hard \
    --cap_k "$CAP_K"
