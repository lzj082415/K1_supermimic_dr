#!/usr/bin/env bash
# Full-clip deterministic evaluation of an adaptive-cap run, per checkpoint.
#
#   RUN=/root/gpufree-data/runs/k1_dr_adaptive_D_... bash eval_k1_adaptive_cap.sh
#   RUN=... CKPTS="2000 6000 10000 14000 20000" bash eval_k1_adaptive_cap.sh
#
# For every checkpoint this writes <run>/eval/model_<step>/evaluation.json:
# normalized_return, worst1 (worst-1% clip), fall_rate and per-clip rows, on
# the held-out clip split (MOTION_DIR_EVAL, prepare_k1_mixed_train_eval_split.sh).
# None of this touches training; it only rolls the stored actor out.
#
# With CALIBRATE_ADAPTIVE=1 the last checkpoint also gets the probe
# calibration report (adaptive_calibration.json): that is what says whether the
# estimator's assumption holds on this task, so run it once before trusting D.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TRAIN_PY="${REPO_ROOT}/booster_k1_train/source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/train.py"
TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
DEVICE="${DEVICE:-cuda:0}"
EVAL_DIR="${MOTION_DIR_EVAL:-/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_eval}"
CKPTS="${CKPTS:-}"
RUN="${RUN:-}"
CALIBRATE_ADAPTIVE="${CALIBRATE_ADAPTIVE:-0}"

if [ -z "$RUN" ] || [ ! -d "$RUN" ]; then
    echo "用法: RUN=<训练输出目录> bash eval_k1_adaptive_cap.sh" >&2
    exit 1
fi
if [ ! -d "$EVAL_DIR" ]; then
    echo "评测切片不存在: $EVAL_DIR （先跑 prepare_k1_mixed_train_eval_split.sh）" >&2
    exit 1
fi

# Default: every saved checkpoint, in step order.
FILES=()
if [ -z "$CKPTS" ]; then
    while IFS= read -r f; do FILES+=("$f"); done < <(ls -1 "$RUN"/model_*.pt 2>/dev/null | sort -V)
else
    for step in $CKPTS; do
        FILES+=("${RUN}/model_${step}.pt")
    done
fi
if [ "${#FILES[@]}" -eq 0 ]; then
    echo "没有找到 ${RUN}/model_*.pt" >&2
    exit 1
fi

overall=0
for ckpt in "${FILES[@]}"; do
    [ -f "$ckpt" ] || { echo "跳过缺失的 ${ckpt}" >&2; continue; }
    step="$(basename "$ckpt" .pt)"; step="${step#model_}"
    out="${RUN}/eval/model_${step}"
    mkdir -p "$out"
    echo "===== 评测 ${ckpt} -> ${out}/evaluation.json $(date -Iseconds)"
    # The train CLI builds the evaluation env itself (one env per clip, no
    # truncation, no action noise) when --eval is given, so this is the same
    # rollout the paper reports.
    "$ISAAC_LAUNCHER" "$TRAIN_PY" \
        --task "$TASK" \
        --num_envs 64 --seed 42 \
        --device "$DEVICE" \
        --motion_dir "$EVAL_DIR" \
        --checkpoint "$ckpt" \
        --eval --eval_output "${out}/evaluation.json" \
        --output "$out" \
        || { overall=$?; echo "评测失败 ${ckpt}" >&2; continue; }
    if [ "$CALIBRATE_ADAPTIVE" = "1" ]; then
        "$ISAAC_LAUNCHER" "$TRAIN_PY" \
            --task "$TASK" \
            --num_envs 4096 --seed 42 \
            --device "$DEVICE" \
            --motion_dir "$MOTION_DIR" \
            --checkpoint "$ckpt" \
            --calibrate_adaptive --calibrate_states 512 \
            --eval_output "${RUN}/adaptive_calibration_${step}.json" \
            --output "${RUN}/calib_${step}" \
            || echo "探针标定失败(不影响评测)" >&2
    fi
done

echo "汇总 $(date -Iseconds)"
python3 - "$RUN" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
rows = []
for path in sorted(run.glob('eval/model_*/evaluation.json'),
                   key=lambda p: int(p.parent.name.split('_')[-1])):
    data = json.loads(path.read_text())
    rows.append([int(path.parent.name.split('_')[-1]), data.get('normalized_return'),
                 data.get('worst1'), data.get('fall_rate'), data.get('finished')])
print(f"{'step':>7} {'norm_return':>12} {'worst1':>8} {'fall_rate':>10} {'finished':>9}")
for step, ret, w1, fall, fin in rows:
    fmt = lambda x, spec: format(x, spec) if isinstance(x, (int, float)) else 'n/a'
    print(f'{step:>7} {fmt(ret, "12.4f")} {fmt(w1, "8.4f")} {fmt(fall, "10.4f")} {fin!s:>9}')
(run / 'eval_summary.json').write_text(json.dumps(rows))
PY
exit "$overall"
