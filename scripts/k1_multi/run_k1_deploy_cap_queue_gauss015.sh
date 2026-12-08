#!/usr/bin/env bash
# Supplementary Exp C on the deployed K1 DR configuration (CMU + LAFAN1 + ACCAD):
#
#   Deploy : deployed baseline (no cap, vanilla WM, det01)            [archived]
#   Exp A  : deploy config + hard cap (k=10) + vanilla WM, det01      [completed]
#   Exp B  : deploy config + hard cap (k=10) + action-queue WM, det01 [completed]
#   Exp C  : Exp B + Gaussian stochastic policy (init std = 0.15)     [this run]
#
# Exp C reuses the exact deployed DR/physics/push/delay20_40 config (--archive-config),
# explicit 4-substep action-queue world model (--online-world queue), hard cap k=10,
# radian encoder bias, deploy-compatible block-major goals, and seed=42, switching only
# the actor to diagonal Gaussian sampling with initial std=0.15 (log_std_init=ln(0.15),
# action_noise_std=0.0, entropy_alpha=0.0).
#
# After training completes, if Deploy + Exp A + Exp B final checkpoints and the PhysX
# cohort data are present, this script automatically runs a 4-way paired PhysX closed-loop
# evaluation (Deploy vs A vs B vs C) on the same 128 clips under Clean and Push profiles.
#
# Usage:
#   bash scripts/k1_multi/run_k1_deploy_cap_queue_gauss015.sh
#   SMOKE=1 bash scripts/k1_multi/run_k1_deploy_cap_queue_gauss015.sh
#   EVAL_ONLY=1 EXP_C_CKPT=/path/to/model_final.pt bash scripts/k1_multi/run_k1_deploy_cap_queue_gauss015.sh
#
# Overrides: SEED, ITERATIONS, SAVE_INTERVAL, CAP_K, INIT_ACTION_STD, COMPILE_MODE,
#            DEVICE, ARCHIVE_DIR, ARCHIVE_CONFIG, EXP_A_CKPT, EXP_B_CKPT, EXP_C_CKPT,
#            COHORT_DATA, RUN_EVAL, EVAL_ONLY, EVAL_ENVS, SMOKE, STAMP
set -euo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-data}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${DATA_ROOT}/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548}"
ARCHIVE_CONFIG="${ARCHIVE_CONFIG:-${ARCHIVE_DIR}/agent.json}"
EXP_A_CKPT="${EXP_A_CKPT:-${RUN_ROOT}/k1_deploy_cap10_vanilla_s42_i32000_20261207-150656/model_final.pt}"
EXP_B_CKPT="${EXP_B_CKPT:-${RUN_ROOT}/k1_deploy_cap10_queue_s42_i32000_20261207-150656/model_final.pt}"
EXP_C_CKPT="${EXP_C_CKPT:-}"
COHORT_DATA="${COHORT_DATA:-${DATA_ROOT}/runs/queue_validation_followup_20261207-121220/data}"
EVAL_PY="${REPO_ROOT}/booster_k1_train/scripts/queue_validation/evaluate_finetune.py"

SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-32000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
CAP_K="${CAP_K:-10}"
INIT_ACTION_STD="${INIT_ACTION_STD:-0.15}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
RUN_EVAL="${RUN_EVAL:-}"
EVAL_ONLY="${EVAL_ONLY:-0}"
EVAL_ENVS="${EVAL_ENVS:-128}"
SMOKE="${SMOKE:-0}"
STAMP="${1:-${STAMP:-$(date +%Y%m%d-%H%M%S)}}"

# Format 0.15 -> 015 for archive-style naming (e.g., gauss015).
STD_TAG="${STD_TAG:-$(echo "$INIT_ACTION_STD" | tr -d '.')}"
EXTRA_ARGS=()
SMOKE_TAG=""
if [ "$SMOKE" = "1" ]; then
    EXTRA_ARGS+=(--smoke)
    ITERATIONS="${SMOKE_ITERATIONS:-12}"
    SAVE_INTERVAL="${SMOKE_SAVE_INTERVAL:-12}"
    COMPILE_MODE="${SMOKE_COMPILE_MODE:-none}"
    EVAL_ENVS="${SMOKE_EVAL_ENVS:-8}"
    RUN_EVAL="${RUN_EVAL:-0}"
    SMOKE_TAG="_smoke"
else
    RUN_EVAL="${RUN_EVAL:-1}"
fi

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练/评测" >&2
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

# Follow archive naming convention:
#   k1_<dataset>_<obs>_<policy_out>_s<seed>_i<iters>_<dr_and_method>_<stamp>
NAME="k1_cmu_lafan_accad_proprio_gauss${STD_TAG}_s${SEED}_i${ITERATIONS}_dr_push_delay20_40_cap${CAP_K}_queue${SMOKE_TAG}_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
LOG="${RUN_ROOT}/${NAME}.log"

if [ "$EVAL_ONLY" != "1" ]; then
    if [ -e "$OUT" ]; then
        echo "输出目录已存在: ${OUT}" >&2
        exit 1
    fi
    export SUPERMIMIC_TB_DIR="${TB_ROOT:-${RUN_ROOT}/.tb}/${NAME}"
    mkdir -p "$SUPERMIMIC_TB_DIR"

    {
        echo "===== 实验 C (queue + hard cap k=${CAP_K} + Gaussian init_std=${INIT_ACTION_STD}) 开始 $(date -Iseconds)"
        echo "基准配置 ${ARCHIVE_CONFIG}"
        echo "世界模型 queue | cap_mode=hard cap_k=${CAP_K} | policy=Gaussian init_std=${INIT_ACTION_STD} | compile=${COMPILE_MODE}"
        echo "动作库   ${MOTION_DIR} (${CLIPS} 条)"
        echo "超参     seed=${SEED} iterations=${ITERATIONS} save_interval=${SAVE_INTERVAL} device=${DEVICE} smoke=${SMOKE}"
        echo "输出目录 ${OUT}"
        echo "TB 目录  ${SUPERMIMIC_TB_DIR}"
    } | tee -a "$LOG"

    t0=$(date +%s)
    set +e
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" \
        --archive-config "$ARCHIVE_CONFIG" \
        --online-world queue \
        --cap_mode hard --cap_k "$CAP_K" \
        --init_action_std "$INIT_ACTION_STD" \
        --compile_mode "$COMPILE_MODE" \
        --seed "$SEED" \
        --iterations "$ITERATIONS" \
        --save_interval "$SAVE_INTERVAL" \
        --device "$DEVICE" \
        --visualizer none \
        --motion_dir "$MOTION_DIR" \
        "${EXTRA_ARGS[@]}" \
        --output "$OUT" 2>&1 | tee -a "$LOG"
    status=${PIPESTATUS[0]}
    set -e

    dur=$(( $(date +%s) - t0 ))
    printf "===== 实验 C (queue_gauss%s) 退出码 %s，耗时 %dh%02dm %s\n" \
        "$STD_TAG" "$status" $((dur/3600)) $((dur%3600/60)) "$(date -Iseconds)" | tee -a "$LOG"
    if [ "$status" -ne 0 ]; then
        exit "$status"
    fi
    if [ ! -s "${OUT}/model_final.pt" ]; then
        echo "未找到最终权重: ${OUT}/model_final.pt" >&2
        exit 1
    fi
    EXP_C_CKPT="${OUT}/model_final.pt"
else
    if [ -z "$EXP_C_CKPT" ] || [ ! -s "$EXP_C_CKPT" ]; then
        echo "EVAL_ONLY=1 需要指定有效的 EXP_C_CKPT" >&2
        exit 1
    fi
fi

if [ "$RUN_EVAL" = "1" ]; then
    if [ -s "${ARCHIVE_DIR}/model_final.pt" ] \
       && [ -s "$EXP_A_CKPT" ] \
       && [ -s "$EXP_B_CKPT" ] \
       && [ -s "$EXP_C_CKPT" ] \
       && [ -s "${COHORT_DATA}/transitions.pt" ] \
       && [ -s "${COHORT_DATA}/pulses.pt" ]; then
        EVAL_OUT="${RUN_ROOT}/k1_cmu_lafan_accad_proprio_deploy_vs_A_vs_B_vs_C_gauss${STD_TAG}_eval_s${SEED}_i${ITERATIONS}_${STAMP}"
        EVAL_LOG="${EVAL_OUT}.log"
        {
            echo "===== 启动四方配对 PhysX 闭环对照（部署原版 vs A vs B vs C_gauss${STD_TAG}）$(date -Iseconds)"
            echo "Deploy: ${ARCHIVE_DIR}/model_final.pt"
            echo "Exp A : ${EXP_A_CKPT}"
            echo "Exp B : ${EXP_B_CKPT}"
            echo "Exp C : ${EXP_C_CKPT}"
            echo "输出  : ${EVAL_OUT}"
        } | tee -a "$EVAL_LOG"
        "$ISAAC_LAUNCHER" "$EVAL_PY" \
            --device "$DEVICE" --visualizer none \
            --archive "$ARCHIVE_DIR" \
            --motion-dir "$MOTION_DIR" \
            --data-dir "$COHORT_DATA" \
            --vanilla-checkpoint "$EXP_A_CKPT" \
            --queue-checkpoint "$EXP_B_CKPT" \
            --gauss-checkpoint "$EXP_C_CKPT" \
            --num-envs "$EVAL_ENVS" \
            --output "$EVAL_OUT" 2>&1 | tee -a "$EVAL_LOG"
        test -s "${EVAL_OUT}/report.json"
        echo "===== 四方闭环对照报告: ${EVAL_OUT}/report.json" | tee -a "$EVAL_LOG"
    else
        echo "[WARN] 跳过四方闭环对照：未同时找到 Deploy / Exp A / Exp B / Exp C 最终权重或 cohort 数据" >&2
    fi
fi
