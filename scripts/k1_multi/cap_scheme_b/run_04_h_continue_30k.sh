#!/bin/bash
# Scheme B step 4: H continue 15k→30k from the same model_15000.pt.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
ensure_experiment_dir

CKPT="${H15K_CKPT:-${EXPERIMENT_DIR}/h_15k/model_15000.pt}"
if [ ! -f "$CKPT" ]; then
    echo "缺少 H 15k checkpoint: $CKPT" >&2
    exit 1
fi

OUT="${EXPERIMENT_DIR}/h_30k"
LOG="${EXPERIMENT_DIR}/h_30k.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== H continue 15k→30k from ${CKPT} ==="
run_aligned "$OUT" \
    --checkpoint "$CKPT" \
    --iterations "$ITERS_30K" \
    --cap_mode hard \
    --cap_k "$CAP_K"
