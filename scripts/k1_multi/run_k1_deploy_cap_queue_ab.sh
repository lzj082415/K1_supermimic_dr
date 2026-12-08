#!/usr/bin/env bash
# Formal two-arm ablation on the deployed K1 DR configuration (CMU + LAFAN1 + ACCAD):
#
#   EXP=1  deployed config + paper hard cap (k=10) + vanilla world model
#   EXP=2  EXP=1 + explicit 4-substep actuator action queue in the world model
#
# Both arms start from scratch with identical archive DR/physics config, seed,
# initial actor/critic weights, goal layout (deploy-compatible block-major),
# radian encoder bias, and hard-cap policy gradient truncation.
#
# Usage:
#   bash scripts/k1_multi/run_k1_deploy_cap_queue_ab.sh           # Exp 1 -> Exp 2 (+ paired eval)
#   EXP=1 bash scripts/k1_multi/run_k1_deploy_cap_queue_ab.sh     # Exp 1 only
#   EXP=2 bash scripts/k1_multi/run_k1_deploy_cap_queue_ab.sh     # Exp 2 only
#   SMOKE=1 bash scripts/k1_multi/run_k1_deploy_cap_queue_ab.sh   # 4-env / 12-iter GPU smoke check
#
# Overrides: EXPS, EXP, SEED, ITERATIONS, SAVE_INTERVAL, CAP_K, COMPILE_MODE,
#            DEVICE, ARCHIVE_DIR, ARCHIVE_CONFIG, COHORT_DATA, RUN_EVAL, EVAL_ENVS, SMOKE
set -euo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-data}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${DATA_ROOT}/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548}"
ARCHIVE_CONFIG="${ARCHIVE_CONFIG:-${ARCHIVE_DIR}/agent.json}"
COHORT_DATA="${COHORT_DATA:-${DATA_ROOT}/runs/queue_validation_followup_20261207-121220/data}"
EVAL_PY="${REPO_ROOT}/booster_k1_train/scripts/queue_validation/evaluate_finetune.py"

EXPS="${EXPS:-${EXP:-1,2}}"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-32000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
CAP_K="${CAP_K:-10}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
RUN_EVAL="${RUN_EVAL:-}"
EVAL_ENVS="${EVAL_ENVS:-128}"
SMOKE="${SMOKE:-0}"
STAMP="${1:-${STAMP:-$(date +%Y%m%d-%H%M%S)}}"

EXTRA_ARGS=()
TAG_PREFIX="k1_deploy_cap${CAP_K}"
if [ "$SMOKE" = "1" ]; then
    EXTRA_ARGS+=(--smoke)
    ITERATIONS="${SMOKE_ITERATIONS:-12}"
    SAVE_INTERVAL="${SMOKE_SAVE_INTERVAL:-12}"
    COMPILE_MODE="${SMOKE_COMPILE_MODE:-none}"
    EVAL_ENVS="${SMOKE_EVAL_ENVS:-8}"
    RUN_EVAL="${RUN_EVAL:-0}"
    TAG_PREFIX="k1_deploy_cap${CAP_K}_smoke"
else
    RUN_EVAL="${RUN_EVAL:-1}"
fi

if ! [[ "$EXPS" =~ ^[12](,[12])*$ ]]; then
    echo "EXPS/EXP 必须是 1 或 2（逗号分隔，如 1,2），收到: '${EXPS}'" >&2
    exit 1
fi
if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi
if [ ! -f "$ARCHIVE_CONFIG" ]; then
    echo "部署配置不存在: ${ARCHIVE_CONFIG}" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: ${MOTION_DIR} （请在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
CLIPS="$(find "$MOTION_DIR" -name '*.npz' | wc -l)"
if [ "$CLIPS" -lt 1 ]; then
    echo "动作库无 npz: ${MOTION_DIR}" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ISAAC_CACHE="${ISAAC_CACHE:-${DATA_ROOT}/.isaac_cache}"
export OV_CACHE_DIR="${OV_CACHE_DIR:-${ISAAC_CACHE}/ov}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$ISAAC_CACHE" "$OV_CACHE_DIR"

OUT_1=""
OUT_2=""

run_exp() {
    local exp="$1"
    local world label
    case "$exp" in
        1) world="vanilla"; label="vanilla" ;;
        2) world="queue";   label="queue" ;;
        *) echo "未知实验编号: ${exp}" >&2; return 1 ;;
    esac

    local name="${TAG_PREFIX}_${label}_s${SEED}_i${ITERATIONS}_${STAMP}"
    local out="${RUN_ROOT}/${name}"
    local log="${RUN_ROOT}/${name}.log"
    if [ -e "$out" ]; then
        echo "输出目录已存在: ${out}" >&2
        return 1
    fi
    if [ "$exp" = "1" ]; then OUT_1="$out"; else OUT_2="$out"; fi

    export SUPERMIMIC_TB_DIR="${TB_ROOT:-${RUN_ROOT}/.tb}/${name}"
    mkdir -p "$SUPERMIMIC_TB_DIR"

    {
        echo "===== 实验 ${exp} (${label}) 开始 $(date -Iseconds)"
        echo "基准配置 ${ARCHIVE_CONFIG}"
        echo "世界模型 ${world} | cap_mode=hard cap_k=${CAP_K} | compile=${COMPILE_MODE}"
        echo "动作库   ${MOTION_DIR} (${CLIPS} 条)"
        echo "超参     seed=${SEED} iterations=${ITERATIONS} save_interval=${SAVE_INTERVAL} device=${DEVICE} smoke=${SMOKE}"
        echo "输出目录 ${out}"
        echo "TB 目录  ${SUPERMIMIC_TB_DIR}"
    } | tee -a "$log"

    local t0 status
    t0=$(date +%s)
    set +e
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" \
        --archive-config "$ARCHIVE_CONFIG" \
        --online-world "$world" \
        --cap_mode hard --cap_k "$CAP_K" \
        --compile_mode "$COMPILE_MODE" \
        --seed "$SEED" \
        --iterations "$ITERATIONS" \
        --save_interval "$SAVE_INTERVAL" \
        --device "$DEVICE" \
        --visualizer none \
        --motion_dir "$MOTION_DIR" \
        "${EXTRA_ARGS[@]}" \
        --output "$out" 2>&1 | tee -a "$log"
    status=${PIPESTATUS[0]}
    set -e

    local dur=$(( $(date +%s) - t0 ))
    printf "===== 实验 %s (%s) 退出码 %s，耗时 %dh%02dm %s\n" \
        "$exp" "$label" "$status" $((dur/3600)) $((dur%3600/60)) "$(date -Iseconds)" | tee -a "$log"
    if [ "$status" -ne 0 ]; then
        return "$status"
    fi
    if [ ! -s "${out}/model_final.pt" ]; then
        echo "未找到最终权重: ${out}/model_final.pt" >&2
        return 1
    fi
    return 0
}

for exp in ${EXPS//,/ }; do
    run_exp "$exp"
done

if [ "$RUN_EVAL" = "1" ] && [ -n "$OUT_1" ] && [ -n "$OUT_2" ] \
   && [ -s "${ARCHIVE_DIR}/model_final.pt" ] \
   && [ -s "${COHORT_DATA}/transitions.pt" ] && [ -s "${COHORT_DATA}/pulses.pt" ]; then
    EVAL_OUT="${RUN_ROOT}/${TAG_PREFIX}_vanilla_vs_queue_eval_s${SEED}_i${ITERATIONS}_${STAMP}"
    EVAL_LOG="${EVAL_OUT}.log"
    echo "===== 启动配对 PhysX 闭环对照（部署原版 vs 实验1 vs 实验2）-> ${EVAL_OUT}" | tee -a "$EVAL_LOG"
    "$ISAAC_LAUNCHER" "$EVAL_PY" \
        --device "$DEVICE" --visualizer none \
        --archive "$ARCHIVE_DIR" \
        --motion-dir "$MOTION_DIR" \
        --data-dir "$COHORT_DATA" \
        --vanilla-checkpoint "${OUT_1}/model_final.pt" \
        --queue-checkpoint "${OUT_2}/model_final.pt" \
        --num-envs "$EVAL_ENVS" \
        --output "$EVAL_OUT" 2>&1 | tee -a "$EVAL_LOG"
    test -s "${EVAL_OUT}/report.json"
    echo "===== 闭环对照报告: ${EVAL_OUT}/report.json" | tee -a "$EVAL_LOG"
fi
