#!/usr/bin/env bash
# Machine-local paths. Copy to env.local.sh and edit, or export before launch.
# shellcheck disable=SC2034

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Isaac Lab (server default)
ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"

# Code roots (default: this git checkout)
BOOSTER_ASSETS_SRC="${BOOSTER_ASSETS_SRC:-${REPO_ROOT}/booster_assets/src}"
BOOSTER_TRAIN_SRC="${BOOSTER_TRAIN_SRC:-${REPO_ROOT}/booster_k1_train/source/booster_train}"
ISAAC_LAUNCHER="${ISAAC_LAUNCHER:-${REPO_ROOT}/booster_k1_train/run_isaacsim_python.sh}"
TRAIN_PY="${TRAIN_PY:-${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_dr/train.py}"

# Data (NOT in git — set to your copies)
MOTION_DIR="${MOTION_DIR:-/root/gpufree-share/datasets/k1_cmu_lafan1_accad_50hz_union}"
RUN_ROOT="${RUN_ROOT:-/root/gpufree-data/k1_multi/seed42}"

# Optional: source overrides
if [ -f "$(dirname "${BASH_SOURCE[0]}")/env.local.sh" ]; then
    # shellcheck disable=SC1091
    source "$(dirname "${BASH_SOURCE[0]}")/env.local.sh"
fi

export ISAACLAB_PATH BOOSTER_ASSETS_SRC BOOSTER_TRAIN_SRC
