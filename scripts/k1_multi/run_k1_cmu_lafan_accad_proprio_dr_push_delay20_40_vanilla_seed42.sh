#!/bin/bash
# Multi-dataset DR train (CMU+LAFAN1+ACCAD). Paths come from env.sh / env.local.sh.
set -uo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

if ! nvidia-smi -L 2>/dev/null | grep -q 'NVIDIA'; then
    echo "未挂载显卡，不开始训练" >&2
    exit 1
fi

if [ ! -d "$MOTION_DIR" ]; then
    echo "动作库不存在: $MOTION_DIR （请自行拷贝并在 env.local.sh 设置 MOTION_DIR）" >&2
    exit 1
fi
CLIPS="$(find "$MOTION_DIR" -name '*.npz' | wc -l)"
if [ "$CLIPS" -lt 1 ]; then
    echo "动作库无 npz: $MOTION_DIR" >&2
    exit 1
fi

STAMP="${1:-$(date +%Y%m%d-%H%M%S)}"
NAME="k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_${STAMP}"
OUT="${RUN_ROOT}/${NAME}"
LOG="${RUN_ROOT}/${NAME}.log"
mkdir -p "$RUN_ROOT"
if [ -e "$OUT" ]; then
    echo "输出目录已存在: $OUT" >&2
    exit 1
fi

exec > >(tee -a "$LOG") 2>&1
echo "名称 ${NAME}"
echo "代码 ${REPO_ROOT}"
echo "动作库 ${MOTION_DIR} (${CLIPS} 条)"
echo "输出 ${OUT}"
echo "开始 $(date -Iseconds)"

"$ISAAC_LAUNCHER" "$TRAIN_PY" \
    --task Booster-K1-MultiMotion-SuperMimicDr-v0 \
    --num_envs 4096 --seed 42 --iterations 32000 \
    --actuator_delay_steps 4 8 \
    --device cuda \
    --motion_dir "$MOTION_DIR" \
    --output "$OUT"
status=$?
echo "训练进程退出码 ${status} $(date -Iseconds)"
exit "$status"
