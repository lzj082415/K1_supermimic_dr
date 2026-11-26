#!/usr/bin/env bash
# Launch the bundled Isaac Sim Python with the Isaac Lab sources and installed project packages.
set -euo pipefail

ISAACLAB_PATH=/workspace/isaaclab
export ISAACLAB_PATH
export LD_LIBRARY_PATH="${ISAACLAB_PATH}/_isaac_sim/kit/python/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

source_paths="$(find "${ISAACLAB_PATH}/source" -mindepth 1 -maxdepth 1 -type d -printf '%p:')"
export PYTHONPATH="${source_paths}${ISAACLAB_PATH}/.venv/lib/python3.12/site-packages:/root/booster_assets/src:/root/booster_k1_train-booster_train/source/booster_train${PYTHONPATH:+:${PYTHONPATH}}"
unset VIRTUAL_ENV

exec "${ISAACLAB_PATH}/_isaac_sim/python.sh" "$@"
