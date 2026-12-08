#!/usr/bin/env bash
# Launch Isaac Sim Python with Isaac Lab + this repo's packages.
# Override with env: ISAACLAB_PATH, BOOSTER_ASSETS_SRC, BOOSTER_TRAIN_SRC
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"
BOOSTER_ASSETS_SRC="${BOOSTER_ASSETS_SRC:-${REPO_ROOT}/booster_assets/src}"
if [ ! -d "${BOOSTER_ASSETS_SRC}" ]; then
    # assets are a sibling of booster_k1_train in this checkout layout
    BOOSTER_ASSETS_SRC="$(cd "${REPO_ROOT}/.." && pwd)/booster_assets/src"
fi
BOOSTER_TRAIN_SRC="${BOOSTER_TRAIN_SRC:-${REPO_ROOT}/booster_k1_train/source/booster_train}"

export ISAACLAB_PATH
export LD_LIBRARY_PATH="${ISAACLAB_PATH}/_isaac_sim/kit/python/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

if [ ! -x "${ISAACLAB_PATH}/_isaac_sim/python.sh" ]; then
    echo "Isaac Sim python not found under ISAACLAB_PATH=${ISAACLAB_PATH}" >&2
    exit 1
fi
if [ ! -d "${BOOSTER_ASSETS_SRC}/booster_assets" ] && [ ! -d "${BOOSTER_ASSETS_SRC}" ]; then
    echo "booster_assets src missing: ${BOOSTER_ASSETS_SRC}" >&2
    exit 1
fi
if [ ! -d "${BOOSTER_TRAIN_SRC}/booster_train" ]; then
    echo "booster_train src missing: ${BOOSTER_TRAIN_SRC}" >&2
    exit 1
fi

source_paths="$(find "${ISAACLAB_PATH}/source" -mindepth 1 -maxdepth 1 -type d -printf '%p:')"
export PYTHONPATH="${source_paths}${ISAACLAB_PATH}/.venv/lib/python3.12/site-packages:${BOOSTER_ASSETS_SRC}:${BOOSTER_TRAIN_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
unset VIRTUAL_ENV

exec "${ISAACLAB_PATH}/_isaac_sim/python.sh" "$@"
