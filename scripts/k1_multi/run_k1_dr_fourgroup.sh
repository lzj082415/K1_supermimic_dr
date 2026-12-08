#!/usr/bin/env bash
# Four-way ablation on the multi-dataset deploy-DR setup (CMU + LAFAN1 + ACCAD).
#
#   GROUP=A  no cap, no rho          (raw baseline)
#   GROUP=B  cap only                (isolates the cap)
#   GROUP=C  cap + rho table, det    (full method, deterministic actor)
#   GROUP=D  cap + rho table, gauss  (policy-type control)
#
# Usage:  GROUP=C bash run_k1_dr_fourgroup.sh [stamp]
# Env:    ITERATIONS=20000 POLICY_BATCH=4096 RHO_K=3 RHO_SIGMA=0.1 SEED=42
set -euo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

GROUP="${GROUP:-A}"
TASK="Booster-K1-MultiMotion-SuperMimicDr-v0"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
POLICY_BATCH="${POLICY_BATCH:-4096}"
RHO_K="${RHO_K:-3}"
RHO_SIGMA="${RHO_SIGMA:-0.1}"
RHO_PROBE="${RHO_PROBE:-512}"
# E: probe size for the probe-weighted full-batch update (half of the batch).
E_PROBE="${E_PROBE:-2048}"
CAP_K="${CAP_K:-10}"
LR="${LR:-2e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
DELAY_STEPS="${DELAY_STEPS:-2 6}"   # x5 ms => 10-30 ms
# Reset-DR foot friction.  Seed-42 runs used 0.5 0.8; the re-run lowers it to
# model a more slippery floor, so it is carried in the run name.
FRICTION="${FRICTION:-0.5 0.8}"
FRICTION_TAG="${FRICTION_TAG:-$(echo $FRICTION | tr ' ' '-')}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: $MOTION_DIR （请在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
CLIPS="$(find "$MOTION_DIR" -name '*.npz' | wc -l)"
if [ "$CLIPS" -lt 1 ]; then
    echo "动作库无 npz: $MOTION_DIR" >&2
    exit 1
fi

# ---- group -> algorithm flags ------------------------------------------------
case "$GROUP" in
    A)  ALGO=( --cap_mode off --deterministic_policy --policy_batch_size "$POLICY_BATCH"
               --action_noise_std 0.1 )
        LABEL="noccap_norrho" ;;
    B)  ALGO=( --cap_mode hard --cap_k "$CAP_K" --deterministic_policy
               --policy_batch_size "$POLICY_BATCH" --action_noise_std 0.1 )
        LABEL="cap_norrho" ;;
    C)  ALGO=( --cap_mode hard --cap_k "$CAP_K" --deterministic_policy
               --policy_batch_size "$POLICY_BATCH" --action_noise_std 0.1
               --rho_table --rho_probe_size "$RHO_PROBE" --rho_probe_interval 1 )
        LABEL="cap_rrho_det" ;;
    D)  ALGO=( --cap_mode hard --cap_k "$CAP_K" --stochastic_policy
               --policy_batch_size "$POLICY_BATCH" --action_noise_std 0.0
               --rho_table --rho_probe_size "$RHO_PROBE" --rho_probe_interval 1 )
        LABEL="cap_rrho_gauss" ;;
    E)  # 2048 starts rolled out twice inside the policy batch: the repeats both
        # estimate rho and get updated (one capped weight per start, never
        # dropped). No table, Gaussian policy like D.
        E_STARTS=$(( POLICY_BATCH / 2 ))
        ALGO=( --cap_mode hard --cap_k "$CAP_K" --stochastic_policy
               --policy_batch_size "$POLICY_BATCH" --action_noise_std 0.0
               --rho_probe_weighted --rho_probe_size "$E_STARTS" --rho_repeats 2 )
        LABEL="cap_rho_probe_gauss" ;;
    *)  echo "GROUP 必须是 A/B/C/D/E，收到: $GROUP" >&2; exit 1 ;;
esac

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_dr_${GROUP}_${LABEL}_mu${FRICTION_TAG}_s${SEED}_i${ITERATIONS}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
LOG="${RUN_ROOT}/${NAME}.log"
mkdir -p "$RUN_ROOT"
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi

exec > >(tee -a "$LOG") 2>&1
echo "组别 ${GROUP} (${LABEL})"
echo "名称 ${NAME}"
echo "动作库 ${MOTION_DIR} (${CLIPS} 条)"
echo "延迟 ${DELAY_STEPS} 步 (x5ms)  batch ${POLICY_BATCH}  K ${RHO_K}  probe ${RHO_PROBE}  E_PROBE ${E_PROBE}"
echo "摩擦域随机化 ${FRICTION}"
echo "输出 ${OUT}"
echo "开始 $(date -Iseconds)"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Isaac writes kit caches under $HOME by default; keep them off the network share.
export ISAAC_CACHE="${ISAAC_CACHE:-/root/gpufree-data/.isaac_cache}"
export OV_CACHE_DIR="${OV_CACHE_DIR:-${ISAAC_CACHE}/ov}"
mkdir -p "$ISAAC_CACHE" "$OV_CACHE_DIR"
# TensorBoard does tiny appends every log step; on the network share each one
# costs seconds and dominates the step time. Buffer locally, copy at the end.
export SUPERMIMIC_TB_DIR="${SUPERMIMIC_TB_DIR:-${TB_ROOT:-${RUN_ROOT}/.tb}/${NAME}}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$SUPERMIMIC_TB_DIR"
echo "TensorBoard 本地目录 ${SUPERMIMIC_TB_DIR}"

# shellcheck disable=SC2086
"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task "$TASK" \
    --num_envs 4096 --seed "$SEED" --iterations "$ITERATIONS" \
    --save_interval "$SAVE_INTERVAL" \
    --actuator_delay_steps $DELAY_STEPS \
    --friction_range $FRICTION \
    --compile_mode "$COMPILE_MODE" \
    --learning_rate "$LR" \
    --device "$DEVICE" \
    --motion_dir "$MOTION_DIR" \
    "${ALGO[@]}" \
    --output "$OUT"
status=$?
echo "训练进程退出码 ${status} $(date -Iseconds)"
exit "$status"
