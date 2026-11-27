#!/bin/bash
# Scheme B step 5: S continue 15k→30k from the SAME model_15000.pt + softcap.json.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
ensure_experiment_dir

CKPT="${H15K_CKPT:-${EXPERIMENT_DIR}/h_15k/model_15000.pt}"
SOFTCAP_JSON="${SOFTCAP_JSON:-${EXPERIMENT_DIR}/softcap_${CALIB_NOISE}.json}"
if [ ! -f "$CKPT" ]; then
    echo "缺少 H 15k checkpoint: $CKPT" >&2
    exit 1
fi
if [ ! -f "$SOFTCAP_JSON" ]; then
    echo "缺少 softcap JSON: $SOFTCAP_JSON （先跑 run_03_calibrate.sh）" >&2
    exit 1
fi

OUT="${EXPERIMENT_DIR}/s_30k"
LOG="${EXPERIMENT_DIR}/s_30k.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== S continue 15k→30k from ${CKPT} softcap=${SOFTCAP_JSON} ==="
run_aligned "$OUT" \
    --checkpoint "$CKPT" \
    --iterations "$ITERS_30K" \
    --cap_mode soft \
    --softcap_json "$SOFTCAP_JSON"
