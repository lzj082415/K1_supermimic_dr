#!/usr/bin/env bash
# F: B's recipe with the imagined rollout doubled, 32 -> 64 ticks.
#
# Why this is a single-variable comparison against B:
#   every flag below is copied from B's agent.json, and only --horizon differs.
#   If any other value is changed, B and F stop being comparable and the run is
#   worthless as evidence.
#
# Why gamma stays at 0.99:
#   gamma^H is 0.73 at H=32 and 0.53 at H=64, and 1/(1-gamma)=100 ticks, so the
#   doubled horizon still sits inside the effective horizon.  Raising gamma to
#   compensate would move two variables at once and confound the comparison.
#
# Why nothing else needs to change:
#   cap.py / learner.py read cfg.horizon for every rollout, the GAE sweep, the
#   bootstrap discount and the Imagined_Reward normaliser, so one config value
#   moves them together.  The goal window is rebuilt relative to the current
#   phase each tick, so it cannot run off the end of the clip.
#
# Cost: rougly 2x the policy-side time per step.  Earlier profiling put the
#   policy/critic BPTT at ~70-80% of a step, so expect ~1.6-1.8x wall clock.
#   At 20000 iterations plan for a proportionally longer run than B.
#
# Memory decides the batch, not taste.  The policy-side graph is held for the
#   whole rollout, so activations scale as batch x horizon.  Counting the saved
#   layer outputs of the 2048-wide trunks (~30k floats/sample/tick) and allowing
#   1.5x for fragmentation and workspace:
#
#     1024 x 32  ~  6 GB      4096 x 32  ~ 23 GB   (what the archived B ran)
#     2048 x 32  ~ 12 GB      2048 x 64  ~ 23 GB
#     1024 x 64  ~ 12 GB      4096 x 64  ~ 47 GB   (dead on a 48 GB card)
#
#   F runs 2048 x 64: ~23 GB on a 48 GB card, leaving room for the Isaac sim,
#   the critic update and optimizer state.  It also matches the archived B's
#   batch x horizon (131072), so per-step gradient noise is comparable.
#
# The comparison this implies: F is single-variable ONLY against a B rerun at
#   2048 x 32.  The archived B is 4096 x 32, so quoting F against it would
#   change batch as well as horizon.  Use the 2048 x 32 rerun for the ablation.
set -euo pipefail

# 2048 x 64 is the largest batch that comfortably fits 48 GB.  4096 x 64 is
# known to run out of memory; drop to 1024 if the box turns out to be smaller.
BATCH=${BATCH:-2048}
SEED=${SEED:-42}
# Reset-DR foot friction (seed-42 default was 0.5 0.8).
FRICTION=${FRICTION:-0.5 0.8}
FRICTION_TAG=${FRICTION_TAG:-$(echo $FRICTION | tr ' ' '-')}

# Everything now lives on the local data disk (/root/gpufree-data), so there is
# no network mount to avoid: OUT_ROOT and LOCAL_OUT are the same directory.
OUT_ROOT=${OUT_ROOT:-/root/gpufree-data/runs}
LOCAL_OUT=${LOCAL_OUT:-/root/gpufree-data/runs}
STAMP=$(date +%Y%m%d-%H%M%S)
RUN_NAME=k1_dr_F_horizon64_b${BATCH}_mu${FRICTION_TAG}_s${SEED}_i20000_${STAMP}
OUT=${LOCAL_OUT}/${RUN_NAME}
REMOTE_OUT=${OUT_ROOT}/${RUN_NAME}
# train.py creates $OUT itself with exist_ok=False, so only the parent is made.
mkdir -p "$LOCAL_OUT"

# Share the compiler cache with the A-E launcher so the second group onward does
# not pay the full torch.compile warmup again.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${LOCAL_OUT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ISAAC_CACHE="${ISAAC_CACHE:-/root/gpufree-data/.isaac_cache}"
export OV_CACHE_DIR="${OV_CACHE_DIR:-${ISAAC_CACHE}/ov}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$ISAAC_CACHE" "$OV_CACHE_DIR"

# --- Isaac Sim environment ------------------------------------------------
# Isaac Sim lives at /isaac-sim (a downloaded Kit package), while the Python
# side of Isaac Lab is the uv venv at /workspace/isaaclab/.venv.  Neither is
# usable on its own:
#   * /isaac-sim/kit/python is broken (ctypes ABI mismatch, cannot import).
#   * the venv ships a stub `isaacsim` namespace without SimulationApp.
# The combination works: source the Kit env file so carb/omni/kernel paths are
# on PYTHONPATH, point CARB_APP_PATH at Kit, then run the venv interpreter.
# `./isaaclab.sh` and `_isaac_sim/setup_conda_env.sh` both refuse to do this.
ISAAC_SIM_ROOT=${ISAAC_SIM_ROOT:-/isaac-sim}
VENV_PYTHON=${VENV_PYTHON:-/workspace/isaaclab/.venv/bin/python}

if [[ ! -f "${ISAAC_SIM_ROOT}/setup_python_env.sh" ]]; then
  echo "[F] ERROR: Isaac Sim not found at ${ISAAC_SIM_ROOT}" >&2
  exit 1
fi
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "[F] ERROR: Isaac Lab venv python not found at ${VENV_PYTHON}" >&2
  exit 1
fi

export CARB_APP_PATH="${ISAAC_SIM_ROOT}/kit"
export ISAAC_PATH="${ISAAC_SIM_ROOT}"
export EXP_PATH="${ISAAC_SIM_ROOT}/apps"
# setup_python_env.sh appends to $PYTHONPATH, which trips `set -u` when unset.
export PYTHONPATH="${PYTHONPATH:-}"
# shellcheck disable=SC1090
source "${ISAAC_SIM_ROOT}/setup_python_env.sh"
export LD_PRELOAD="${ISAAC_SIM_ROOT}/kit/libcarb.so${LD_PRELOAD:+:${LD_PRELOAD}}"

PYTHON=${PYTHON:-$VENV_PYTHON}

TASK=Booster-K1-MultiMotion-SuperMimicDr-v0
MOTION_DIR=/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_union

# The package lives under source/booster_train and is not pip-installed, so the
# module search path has to be exported or `-m booster_train...` fails.
# booster_assets is a sibling checkout and is imported by the legacy env cfg.
SRC_DIR=${SRC_DIR:-/root/gpufree-data/K1_supermimic_dr/booster_k1_train/source/booster_train}
ASSETS_SRC=${ASSETS_SRC:-/root/gpufree-data/K1_supermimic_dr/booster_assets/src}
export PYTHONPATH="${ASSETS_SRC}:${SRC_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Fail fast with a clear message rather than halfway through Kit startup.
if ! "$PYTHON" -c 'from isaacsim import SimulationApp' >/dev/null 2>&1; then
  echo "[F] ERROR: $PYTHON cannot import isaacsim.SimulationApp" >&2
  exit 1
fi

echo "[F] python : $PYTHON"
echo "[F] isaac  : $ISAAC_SIM_ROOT"
echo "[F] output : ${OUT}"

# Tee all output next to the run directory, matching how A-D were logged.
exec > >(tee -a "${OUT}.log") 2>&1

# Optional smoke pass: SMOKE=1 runs 50 iterations first so a shape bug surfaces
# in minutes instead of after a day of training.
if [[ "${SMOKE:-0}" == "1" ]]; then
  SMOKE_OUT="${LOCAL_OUT}/k1_dr_F_smoke_h64_b${BATCH}_${STAMP}"
  echo "[F] smoke run -> ${SMOKE_OUT}"
  "$PYTHON" -m booster_train.tasks.manager_based.supermimic_dr.train \
    --task "$TASK" \
    --num_envs 256 \
    --iterations 20 \
    --save_interval 10 \
    --seed "$SEED" \
    --output "${SMOKE_OUT}" \
    --motion_dir "$MOTION_DIR" \
    --actuator_delay_steps 2 6 \
    --friction_range $FRICTION \
    --horizon 64 \
    --policy_batch_size 64 \
    --cap_mode hard \
    --cap_k 10.0 \
    --no_rho_table \
    --deterministic_policy \
    --action_noise_std 0.1 \
    --compile_mode default
  exit 0
fi

# F: identical to B apart from --horizon 64.
set +e
"$PYTHON" -m booster_train.tasks.manager_based.supermimic_dr.train \
  --task "$TASK" \
  --num_envs 4096 \
  --iterations 20000 \
  --save_interval 1000 \
  --seed "$SEED" \
  --output "$OUT" \
  --motion_dir "$MOTION_DIR" \
  --actuator_delay_steps 2 6 \
  --friction_range $FRICTION \
  --horizon 64 \
  --policy_batch_size "$BATCH" \
  --cap_mode hard \
  --cap_k 10.0 \
  --no_rho_table \
  --deterministic_policy \
  --action_noise_std 0.1 \
  --compile_mode default

status=$?
# OUT_ROOT is a local directory now, so only copy when the two differ.
if [[ -d "$OUT" && "$(readlink -f "$OUT")" != "$(readlink -f "$REMOTE_OUT")" ]]; then
  echo "[F] copying results -> ${REMOTE_OUT}"
  mkdir -p "$REMOTE_OUT"
  cp -a "${OUT}/." "${REMOTE_OUT}/" 2>/dev/null || echo "[F] WARNING: result copy failed" >&2
  cp -a "${OUT}.log" "${REMOTE_OUT}.log" 2>/dev/null || true
fi
exit $status
