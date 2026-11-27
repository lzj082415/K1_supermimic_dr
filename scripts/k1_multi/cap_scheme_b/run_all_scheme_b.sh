#!/bin/bash
# Scheme B orchestrator: C0 15k → H 15k → calibrate → H 15k→30k → S 15k→30k.
# Four trainings + one calibration. Same MOTION_DIR_TRAIN / seed / protocol.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_gpu
require_train_split
require_eval_split

STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
export EXPERIMENT_DIR="${EXPERIMENT_DIR:-${RUN_ROOT}/k1_mixed_cap_scheme_b_s${SEED}_${STAMP}}"
mkdir -p "$EXPERIMENT_DIR"
MASTER_LOG="${EXPERIMENT_DIR}/scheme_b.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

cat > "${EXPERIMENT_DIR}/protocol.json" <<EOF
{
  "scheme": "B",
  "seed": ${SEED},
  "motion_dir_train": "${MOTION_DIR_TRAIN}",
  "motion_dir_eval": "${MOTION_DIR_EVAL}",
  "actor_obs": "${ACTOR_OBS}",
  "actuator_delay_steps": [${DELAY_LO}, ${DELAY_HI}],
  "num_envs": ${NUM_ENVS},
  "cap_k": ${CAP_K},
  "compile_mode": "${COMPILE_MODE}",
  "iters_15k": ${ITERS_15K},
  "iters_30k": ${ITERS_30K},
  "calib_noise": "${CALIB_NOISE}",
  "calib_sigma": ${CALIB_SIGMA},
  "steps": ["c0_15k", "h_15k", "calibrate", "h_30k", "s_30k"]
}
EOF

echo "=== Scheme B start ${EXPERIMENT_DIR} $(date -Iseconds) ==="
bash "${SCRIPT_DIR}/run_01_c0_15k.sh"
bash "${SCRIPT_DIR}/run_02_h_15k.sh"
bash "${SCRIPT_DIR}/run_03_calibrate.sh"
bash "${SCRIPT_DIR}/run_04_h_continue_30k.sh"
bash "${SCRIPT_DIR}/run_05_s_continue_30k.sh"
echo "=== Scheme B train+calib done $(date -Iseconds) ==="
echo "评测示例:"
echo "  EXPERIMENT_DIR=${EXPERIMENT_DIR} bash ${SCRIPT_DIR}/run_eval_ckpts.sh"
