#!/usr/bin/env bash
# P1: online adaptive cap constant vs fixed kappa -- four arms, one setup.
#
#   ARM=A  no cap                          (DR baseline, the reference return)
#   ARM=B  hard cap, k = 10                (Trust What Repeats' setting)
#   ARM=C  hard cap, k = 3                 (nablaMimic's setting)
#   ARM=D  cap with kappa(t) fitted online (this change)
#
# Every arm trains the SAME task, data, seed, batch, delays and learning rate;
# the only difference is where the cap constant comes from.  A, B and C are the
# existing code paths and are unchanged; D adds one probe per update.
#
# Usage:
#   ARM=D bash run_k1_adaptive_cap_4arm.sh              # one arm
#   ARMS=A,B,C,D bash run_k1_adaptive_cap_4arm.sh       # several, back to back
#   BETA=0.5 SEED=42 ITERATIONS=20000 bash ...          # knobs
#
# Env: ITERATIONS, SAVE_INTERVAL, POLICY_BATCH, SEED, LR, COMPILE_MODE, DEVICE,
#      BETA (D only), ADAPTIVE_REPEAT, ADAPTIVE_PROBE, ADAPTIVE_EVERY,
#      ADAPTIVE_WARMUP, ADAPTIVE_GAIN, ADAPTIVE_DECAY, ADAPTIVE_KMIN/MAX,
#      MOTION_DIR (from env.local.sh), STAMP
set -uo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
SEED="${SEED:-42}"
ITERATIONS="${ITERATIONS:-20000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
POLICY_BATCH="${POLICY_BATCH:-4096}"
LR="${LR:-2e-4}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
DELAY_STEPS="${DELAY_STEPS:-4 8}"        # 20-40 ms, the official DR setting
NOISE_STD="${NOISE_STD:-0.1}"            # execution noise the probe measures
ARMS="${ARMS:-${ARM:-D}}"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"

# --- D only: the probe and the controller ------------------------------------
BETA="${BETA:-0.5}"
ADAPTIVE_REPEAT="${ADAPTIVE_REPEAT:-3}"      # independent draws per probed start
ADAPTIVE_PROBE="${ADAPTIVE_PROBE:-512}"      # starts per probe (batch / 8)
ADAPTIVE_EVERY="${ADAPTIVE_EVERY:-1}"        # probe every N policy updates
ADAPTIVE_WARMUP="${ADAPTIVE_WARMUP:-5}"      # probes before the first cap
ADAPTIVE_GAIN="${ADAPTIVE_GAIN:-0.1}"        # EMA memory of the level
ADAPTIVE_DECAY="${ADAPTIVE_DECAY:-0.7}"      # EMA memory of the agreement
ADAPTIVE_KMIN="${ADAPTIVE_KMIN:-1.0}"
ADAPTIVE_KMAX="${ADAPTIVE_KMAX:-10.0}"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi
if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: $MOTION_DIR （请在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
if ! [[ "$ARMS" =~ ^[ABCD](,[ABCD])*$ ]]; then
    echo "ARMS/ARM 必须是 A/B/C/D 的逗号列表，收到: '$ARMS'" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"

run_arm() {
    local arm="$1"
    local algo=() label
    case "$arm" in
        A) # Uncapped: the DR baseline.  Noise stays on so the batch matches D.
           algo=( --cap_mode off --action_noise_std "$NOISE_STD" )
           label="noccap" ;;
        B) algo=( --cap_mode hard --cap_k 10 --action_noise_std "$NOISE_STD" )
           label="cap_k10" ;;
        C) algo=( --cap_mode hard --cap_k 3 --action_noise_std "$NOISE_STD" )
           label="cap_k3" ;;
        D) algo=( --cap_mode adaptive --action_noise_std "$NOISE_STD"
                  --adaptive_beta "$BETA"
                  --adaptive_repeat "$ADAPTIVE_REPEAT"
                  --adaptive_probe_size "$ADAPTIVE_PROBE"
                  --adaptive_probe_every "$ADAPTIVE_EVERY"
                  --adaptive_warmup "$ADAPTIVE_WARMUP"
                  --adaptive_gain "$ADAPTIVE_GAIN"
                  --adaptive_decay "$ADAPTIVE_DECAY"
                  --adaptive_k_min "$ADAPTIVE_KMIN"
                  --adaptive_k_max "$ADAPTIVE_KMAX" )
           label="cap_adaptive_b${BETA}" ;;
    esac
    local name="k1_dr_adaptive_${arm}_${label}_s${SEED}_i${ITERATIONS}_${STAMP}"
    local out="${RUN_ROOT}/${name}"
    local log="${RUN_ROOT}/${name}.log"
    if [ -e "$out" ]; then
        echo "输出目录已存在: $out" >&2
        return 1
    fi
    echo "===== 臂 ${arm} (${label}) -> ${out} $(date -Iseconds)" | tee -a "$log"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${RUN_ROOT}/.inductor_cache}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export SUPERMIMIC_TB_DIR="${TB_ROOT:-${RUN_ROOT}/.tb}/${name}"
    mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$SUPERMIMIC_TB_DIR"
    # shellcheck disable=SC2086
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" \
        --num_envs 4096 --seed "$SEED" --iterations "$ITERATIONS" \
        --save_interval "$SAVE_INTERVAL" \
        --actuator_delay_steps $DELAY_STEPS \
        --compile_mode "$COMPILE_MODE" \
        --learning_rate "$LR" \
        --device "$DEVICE" \
        --motion_dir "$MOTION_DIR" \
        "${algo[@]}" \
        --output "$out" 2>&1 | tee -a "$log"
    local status=${PIPESTATUS[0]}
    echo "臂 ${arm} 退出码 ${status} $(date -Iseconds)" | tee -a "$log"
    return "$status"
}

overall=0
for arm in ${ARMS//,/ }; do
    run_arm "$arm" || { overall=$?; echo "臂 ${arm} 失败，停止后续臂" >&2; break; }
done
exit "$overall"
