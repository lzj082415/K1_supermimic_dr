#!/bin/bash
# Scheme B step 3: calibrate softcap on H's model_15000.pt (no training).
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

OUT="${EXPERIMENT_DIR}/calib_${CALIB_NOISE}"
SOFTCAP_JSON="${SOFTCAP_JSON:-${EXPERIMENT_DIR}/softcap_${CALIB_NOISE}.json}"
LOG="${EXPERIMENT_DIR}/calib_${CALIB_NOISE}.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== calibrate softcap from ${CKPT} -> ${SOFTCAP_JSON} ==="
run_aligned "$OUT" \
    --checkpoint "$CKPT" \
    --calibrate \
    --calib_states "$CALIB_STATES" \
    --calib_noise "$CALIB_NOISE" \
    --calib_sigma "$CALIB_SIGMA" \
    --calib_output "$SOFTCAP_JSON"
