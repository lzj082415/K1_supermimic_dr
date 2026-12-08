#!/usr/bin/env bash
# Multi-seed controlled training suite on the deployed K1 DR configuration
# (CMU + LAFAN1 + ACCAD, proprio + obs_noise + push + delay 20-40ms + DR):
#
# Seeds:
#   SEED1 = 42     (existing archive deploy / cap10_vanilla / cap10_queue; trains Gaussian in Phase 2)
#   SEED2 = 7854   (random 4-digit seed; trains deploy -> cap -> queue in Phase 1, Gaussian in Phase 2)
#   SEED3 = 80644  (random 5-digit seed; trains deploy -> cap -> queue in Phase 1, Gaussian in Phase 2)
#
# Execution order (9 runs total):
#   Phase 1 — 6 control runs (two new random seeds x {deploy, cap, queue}):
#     1) s7854   deploy_vanilla      (--online-world vanilla --cap_mode off)               [det01]
#     2) s7854   cap10_vanilla       (--online-world vanilla --cap_mode hard --cap_k 10)   [det01]
#     3) s7854   cap10_queue         (--online-world queue   --cap_mode hard --cap_k 10)   [det01]
#     4) s80644  deploy_vanilla      (--online-world vanilla --cap_mode off)               [det01]
#     5) s80644  cap10_vanilla       (--online-world vanilla --cap_mode hard --cap_k 10)   [det01]
#     6) s80644  cap10_queue         (--online-world queue   --cap_mode hard --cap_k 10)   [det01]
#   Phase 2 — 3 Gaussian runs after all 6 control runs finish (all 3 seeds):
#     7) s42     cap10_queue_gauss   (--online-world queue --cap_mode hard --cap_k 10 --init_action_std 0.15)
#     8) s7854   cap10_queue_gauss   (--online-world queue --cap_mode hard --cap_k 10 --init_action_std 0.15)
#     9) s80644  cap10_queue_gauss   (--online-world queue --cap_mode hard --cap_k 10 --init_action_std 0.15)
#
# All 9 runs share the exact deployed --archive-config, OnlineDrRunner deploy-compatible
# block-major goals, radian encoder bias, and startup actuator-delay buffer reset, so
# within each seed the only controlled variables across arms are:
#   deploy -> cap (+hard cap k=10) -> queue (+4-substep action queue WM) -> gauss (+Gaussian init_std=0.15).
#
# Disk protection:
#   By default SAVE_INTERVAL=4000 and KEEP_INTERMEDIATE_CKPTS=0: once a step finishes
#   with status.json state=="complete" and non-empty model_final.pt, its intermediate
#   model_[0-9]*.pt checkpoints are deleted (~200 MB kept per completed run instead of ~6 GB).
#   On failure or interrupt, intermediate checkpoints are preserved for debugging/resume.
#
# Usage:
#   bash scripts/k1_multi/run_k1_multiseed_control_suite.sh                   # Steps 1..9
#   STEPS=1-6 bash scripts/k1_multi/run_k1_multiseed_control_suite.sh         # Phase 1 only
#   STEPS=7-9 bash scripts/k1_multi/run_k1_multiseed_control_suite.sh         # Phase 2 only
#   STEPS=1,2,3 STAMP=20261208-221500 bash scripts/k1_multi/run_k1_multiseed_control_suite.sh
#   SMOKE=1 STEPS=1,2,3,7 bash scripts/k1_multi/run_k1_multiseed_control_suite.sh
#
# Overrides:
#   STEPS, SEED1, SEED2, SEED3, ITERATIONS, SAVE_INTERVAL, CAP_K, INIT_ACTION_STD,
#   COMPILE_MODE, DEVICE, ARCHIVE_DIR, ARCHIVE_CONFIG, KEEP_INTERMEDIATE_CKPTS,
#   MIN_FREE_GB, SMOKE, STAMP
set -euo pipefail
unset SUPERMIMIC_GPU_FRACTION

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

TASK="${TASK:-Booster-K1-MultiMotion-SuperMimicDr-v0}"
DATA_ROOT="${DATA_ROOT:-/root/gpufree-data}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${DATA_ROOT}/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548}"
if [ -z "${ARCHIVE_CONFIG:-}" ]; then
    if [ -f "${ARCHIVE_DIR}/agent.json" ]; then
        ARCHIVE_CONFIG="${ARCHIVE_DIR}/agent.json"
    else
        ARCHIVE_CONFIG="${SCRIPT_DIR}/k1_deploy_vanilla_s42_agent.json"
    fi
fi

SEED1="${SEED1:-42}"
SEED2="${SEED2:-7854}"
SEED3="${SEED3:-80644}"
STEPS="${STEPS:-1-9}"
RESUME_STEP="${RESUME_STEP:-}"
RESUME_CKPT="${RESUME_CKPT:-}"

ITERATIONS="${ITERATIONS:-32000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-4000}"
CAP_K="${CAP_K:-10}"
INIT_ACTION_STD="${INIT_ACTION_STD:-0.15}"
COMPILE_MODE="${COMPILE_MODE:-default}"
DEVICE="${DEVICE:-cuda:0}"
KEEP_INTERMEDIATE_CKPTS="${KEEP_INTERMEDIATE_CKPTS:-0}"
MIN_FREE_GB="${MIN_FREE_GB:-4}"
SMOKE="${SMOKE:-0}"
STAMP="${1:-${STAMP:-$(date +%Y%m%d-%H%M%S)}}"

# Validate seeds: positive integers, pairwise distinct.
for pair in "SEED1:${SEED1}" "SEED2:${SEED2}" "SEED3:${SEED3}"; do
    key="${pair%%:*}"
    val="${pair#*:}"
    if ! [[ "$val" =~ ^[1-9][0-9]*$ ]]; then
        echo "${key} 必须是正整数，收到: '${val}'" >&2
        exit 1
    fi
done
if [ "$SEED1" = "$SEED2" ] || [ "$SEED1" = "$SEED3" ] || [ "$SEED2" = "$SEED3" ]; then
    echo "三个种子必须互不相同: SEED1=${SEED1}, SEED2=${SEED2}, SEED3=${SEED3}" >&2
    exit 1
fi

# Parse STEPS (supports comma-separated numbers and ranges like 1-6,7,8-9).
STEP_LIST="$(python3 - "$STEPS" <<'PY'
import sys
spec = sys.argv[1].strip()
if not spec:
    sys.exit("STEPS 不能为空")
out = []
seen = set()
for token in spec.split(","):
    token = token.strip()
    if not token:
        sys.exit(f"STEPS 格式错误: {spec!r}")
    if "-" in token:
        parts = token.split("-")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            sys.exit(f"STEPS 范围格式错误: {token!r}")
        lo, hi = int(parts[0]), int(parts[1])
        if lo < 1 or hi > 9 or lo > hi:
            sys.exit(f"STEPS 范围超出 1..9: {token!r}")
        vals = range(lo, hi + 1)
    else:
        if not token.isdigit():
            sys.exit(f"STEPS 必须为 1..9 的整数或范围: {token!r}")
        v = int(token)
        if v < 1 or v > 9:
            sys.exit(f"STEPS 超出 1..9: {token!r}")
        vals = [v]
    for v in vals:
        if v not in seen:
            seen.add(v)
            out.append(str(v))
print(" ".join(out))
PY
)"

STD_TAG="${STD_TAG:-$(echo "$INIT_ACTION_STD" | tr -d '.')}"
EXTRA_ARGS=()
SMOKE_TAG=""
if [ "$SMOKE" = "1" ]; then
    EXTRA_ARGS+=(--smoke)
    ITERATIONS="${SMOKE_ITERATIONS:-12}"
    # Use half of SMOKE_ITERATIONS so smoke also exercises intermediate checkpoint cleanup.
    SAVE_INTERVAL="${SMOKE_SAVE_INTERVAL:-6}"
    COMPILE_MODE="${SMOKE_COMPILE_MODE:-none}"
    MIN_FREE_GB="${SMOKE_MIN_FREE_GB:-1}"
    SMOKE_TAG="_smoke"
fi

if [ -n "$RESUME_STEP" ] || [ -n "$RESUME_CKPT" ]; then
    if ! [[ "$RESUME_STEP" =~ ^[1-9]$ ]]; then
        echo "RESUME_STEP 必须为 1..9 的整数，收到: '${RESUME_STEP}'" >&2
        exit 1
    fi
    if [ -z "$RESUME_CKPT" ] || [ ! -s "$RESUME_CKPT" ]; then
        echo "RESUME_CKPT 权重不存在或为空: '${RESUME_CKPT}'" >&2
        exit 1
    fi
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

MASTER_LOG="${RUN_ROOT}/k1_multiseed_control_suite${SMOKE_TAG}_${STAMP}_master.log"
MANIFEST_JSON="${RUN_ROOT}/k1_multiseed_control_suite${SMOKE_TAG}_${STAMP}_manifest.json"

log_master() {
    printf "%s\n" "$*" | tee -a "$MASTER_LOG"
}

step_spec() {
    # Outputs: phase|seed|arm_id|world|cap_mode|policy_tag|method_tag|desc
    local step="$1"
    case "$step" in
        1) echo "phase1|${SEED2}|deploy_vanilla|vanilla|off|det01|deploy_vanilla|部署版 (vanilla WM, cap=off, det01)" ;;
        2) echo "phase1|${SEED2}|cap${CAP_K}_vanilla|vanilla|hard|det01|cap${CAP_K}_vanilla|cap版 (vanilla WM, cap=hard k=${CAP_K}, det01)" ;;
        3) echo "phase1|${SEED2}|cap${CAP_K}_queue|queue|hard|det01|cap${CAP_K}_queue|queue版 (queue WM, cap=hard k=${CAP_K}, det01)" ;;
        4) echo "phase1|${SEED3}|deploy_vanilla|vanilla|off|det01|deploy_vanilla|部署版 (vanilla WM, cap=off, det01)" ;;
        5) echo "phase1|${SEED3}|cap${CAP_K}_vanilla|vanilla|hard|det01|cap${CAP_K}_vanilla|cap版 (vanilla WM, cap=hard k=${CAP_K}, det01)" ;;
        6) echo "phase1|${SEED3}|cap${CAP_K}_queue|queue|hard|det01|cap${CAP_K}_queue|queue版 (queue WM, cap=hard k=${CAP_K}, det01)" ;;
        7) echo "phase2|${SEED1}|cap${CAP_K}_queue_gauss${STD_TAG}|queue|hard|gauss${STD_TAG}|cap${CAP_K}_queue|高斯版 (queue WM, cap=hard k=${CAP_K}, gauss init_std=${INIT_ACTION_STD})" ;;
        8) echo "phase2|${SEED2}|cap${CAP_K}_queue_gauss${STD_TAG}|queue|hard|gauss${STD_TAG}|cap${CAP_K}_queue|高斯版 (queue WM, cap=hard k=${CAP_K}, gauss init_std=${INIT_ACTION_STD})" ;;
        9) echo "phase2|${SEED3}|cap${CAP_K}_queue_gauss${STD_TAG}|queue|hard|gauss${STD_TAG}|cap${CAP_K}_queue|高斯版 (queue WM, cap=hard k=${CAP_K}, gauss init_std=${INIT_ACTION_STD})" ;;
        *) echo "未知步骤编号: ${step}" >&2; return 1 ;;
    esac
}

run_name_for_step() {
    local step="$1"
    local spec phase seed arm_id world cap_mode policy_tag method_tag desc
    spec="$(step_spec "$step")"
    IFS='|' read -r phase seed arm_id world cap_mode policy_tag method_tag desc <<< "$spec"
    # Naming convention:
    #   k1_<dataset>_<obs>_<policy_out>_s<seed>_i<iters>_<dr_and_method>_<stamp>
    echo "k1_cmu_lafan_accad_proprio_${policy_tag}_s${seed}_i${ITERATIONS}_dr_push_delay20_40_${method_tag}${SMOKE_TAG}_${STAMP}"
}

is_step_complete() {
    local out="$1"
    if [ ! -s "${out}/model_final.pt" ] || [ ! -f "${out}/status.json" ]; then
        return 1
    fi
    python3 - "${out}/status.json" <<'PY'
import json, sys
try:
    data = json.loads(open(sys.argv[1]).read())
except Exception:
    sys.exit(1)
sys.exit(0 if data.get("state") == "complete" else 1)
PY
}

disk_free_gb() {
    python3 - "$RUN_ROOT" <<'PY'
import shutil, sys
usage = shutil.disk_usage(sys.argv[1])
print(f"{usage.free / (1024 ** 3):.2f}")
PY
}

check_disk_space() {
    local free_gb
    free_gb="$(disk_free_gb)"
    python3 - "$free_gb" "$MIN_FREE_GB" <<'PY'
import sys
free_gb, min_gb = float(sys.argv[1]), float(sys.argv[2])
if free_gb < min_gb:
    sys.stderr.write(f"[ERROR] 磁盘剩余空间不足: {free_gb:.2f} GiB < 最低阈值 {min_gb:.2f} GiB\n")
    sys.exit(1)
PY
}

cleanup_intermediate_ckpts() {
    local out="$1"
    if [ "$KEEP_INTERMEDIATE_CKPTS" = "1" ]; then
        return 0
    fi
    python3 - "$out" <<'PY'
from pathlib import Path
import re, sys

out = Path(sys.argv[1])
pattern = re.compile(r"^model_\d+\.pt$")
removed = 0
freed = 0
for p in sorted(out.iterdir()):
    if p.is_file() and pattern.match(p.name):
        freed += p.stat().st_size
        p.unlink()
        removed += 1
if removed:
    print(f"[DISK] 已清理 {removed} 个中间权重，释放 {freed / (1024 ** 2):.1f} MiB（保留 model_final.pt）")
else:
    print("[DISK] 无需清理中间权重（model_final.pt 已保留）")
PY
}

update_manifest() {
    local step="$1"
    local state="$2"
    local out="$3"
    local exit_code="$4"
    local duration_s="$5"
    local spec phase seed arm_id world cap_mode policy_tag method_tag desc
    spec="$(step_spec "$step")"
    IFS='|' read -r phase seed arm_id world cap_mode policy_tag method_tag desc <<< "$spec"
    python3 - "$MANIFEST_JSON" "$STAMP" "$SEED1" "$SEED2" "$SEED3" "$STEPS" \
        "$ITERATIONS" "$SAVE_INTERVAL" "$CAP_K" "$INIT_ACTION_STD" "$COMPILE_MODE" \
        "$KEEP_INTERMEDIATE_CKPTS" "$SMOKE" "$ARCHIVE_CONFIG" "$MOTION_DIR" "$RUN_ROOT" \
        "$step" "$phase" "$seed" "$arm_id" "$world" "$cap_mode" "$policy_tag" \
        "$state" "$out" "$exit_code" "$duration_s" <<'PY'
from datetime import datetime
import json, os, shutil, sys
from pathlib import Path

(manifest_path, stamp, s1, s2, s3, steps_spec,
 iterations, save_interval, cap_k, init_std, compile_mode,
 keep_inter, smoke, archive_cfg, motion_dir, run_root,
 step, phase, seed, arm_id, world, cap_mode, policy_tag,
 state, out_dir, exit_code, duration_s) = sys.argv[1:]

mp = Path(manifest_path)
if mp.exists():
    data = json.loads(mp.read_text())
else:
    data = {
        "stamp": stamp,
        "created": datetime.now().isoformat(),
        "seeds": {"seed1": int(s1), "seed2": int(s2), "seed3": int(s3)},
        "steps_requested": steps_spec,
        "config": {
            "iterations": int(iterations),
            "save_interval": int(save_interval),
            "cap_k": float(cap_k),
            "init_action_std": float(init_std),
            "compile_mode": compile_mode,
            "keep_intermediate_ckpts": keep_inter == "1",
            "smoke": smoke == "1",
            "archive_config": archive_cfg,
            "motion_dir": motion_dir,
        },
        "steps": {},
    }

metrics_summary = None
metrics_file = Path(out_dir) / "metrics.jsonl"
if metrics_file.is_file() and metrics_file.stat().st_size > 0:
    try:
        last_line = ""
        with metrics_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last_line = line
        if last_line:
            row = json.loads(last_line)
            metrics_summary = {
                k: row.get(k) for k in (
                    "iteration", "updates", "elapsed_s",
                    "Train/episode_norm_return", "Train/mean_episode_length",
                    "Train/fall_rate", "Loss/state", "Policy/entropy",
                    "Tracking/joint_position_rmse_rad", "Tracking/root_position_rmse_m",
                ) if k in row
            }
    except Exception:
        metrics_summary = None

free_gb = round(shutil.disk_usage(run_root).free / (1024 ** 3), 2)
data["updated"] = datetime.now().isoformat()
data["disk_free_gb"] = free_gb
data["steps"][str(step)] = {
    "step": int(step),
    "phase": phase,
    "seed": int(seed),
    "arm": arm_id,
    "world": world,
    "cap_mode": cap_mode,
    "policy": policy_tag,
    "output_dir": out_dir,
    "state": state,
    "exit_code": int(exit_code) if exit_code != "" else None,
    "duration_s": int(duration_s) if duration_s != "" else None,
    "updated": datetime.now().isoformat(),
    "final_metrics": metrics_summary,
}

tmp = mp.with_suffix(".json.tmp")
tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, mp)
PY
}

log_master "================================================================================"
log_master "K1 多随机种子对照 + 高斯版训练套件 启动 $(date -Iseconds)"
log_master "STAMP=${STAMP} | STEPS=${STEPS} -> [${STEP_LIST}] | SMOKE=${SMOKE}"
log_master "SEED1=${SEED1} (仅阶段2高斯), SEED2=${SEED2} (4位), SEED3=${SEED3} (5位)"
log_master "基准配置: ${ARCHIVE_CONFIG}"
log_master "动作库  : ${MOTION_DIR} (${CLIPS} 条)"
log_master "公共超参: iterations=${ITERATIONS} save_interval=${SAVE_INTERVAL} cap_k=${CAP_K} init_std=${INIT_ACTION_STD} compile=${COMPILE_MODE} device=${DEVICE}"
log_master "磁盘策略: KEEP_INTERMEDIATE_CKPTS=${KEEP_INTERMEDIATE_CKPTS} MIN_FREE_GB=${MIN_FREE_GB} 当前可用=$(disk_free_gb) GiB"
log_master "主日志  : ${MASTER_LOG}"
log_master "状态清单: ${MANIFEST_JSON}"
log_master "--------------------------------------------------------------------------------"
for s in $STEP_LIST; do
    spec="$(step_spec "$s")"
    IFS='|' read -r phase seed arm_id world cap_mode policy_tag method_tag desc <<< "$spec"
    name="$(run_name_for_step "$s")"
    log_master "  [Step ${s}/9 | ${phase}] seed=${seed} | ${desc} -> ${name}"
done
log_master "================================================================================"

run_step() {
    local step="$1"
    local spec phase seed arm_id world cap_mode policy_tag method_tag desc
    spec="$(step_spec "$step")"
    IFS='|' read -r phase seed arm_id world cap_mode policy_tag method_tag desc <<< "$spec"

    local name out log tb_dir
    name="$(run_name_for_step "$step")"
    out="${RUN_ROOT}/${name}"
    log="${RUN_ROOT}/${name}.log"
    tb_dir="${TB_ROOT:-${RUN_ROOT}/.tb}/${name}"

    if [ -e "$out" ]; then
        if is_step_complete "$out"; then
            log_master "[SKIP] Step ${step}/9 (seed=${seed}, ${arm_id}) 已完成，直接跳过: ${out}"
            update_manifest "$step" "skipped_complete" "$out" "0" "0"
            return 0
        fi
        log_master "[ERROR] Step ${step}/9 输出目录已存在但未完成: ${out}（请先清理或更换 STAMP）"
        update_manifest "$step" "conflict_incomplete" "$out" "1" "0"
        return 1
    fi

    check_disk_space
    mkdir -p "$tb_dir"
    export SUPERMIMIC_TB_DIR="$tb_dir"

    local cmd=(
        "$ISAAC_LAUNCHER" "$TRAIN_PY"
        --task "$TASK"
        --archive-config "$ARCHIVE_CONFIG"
        --online-world "$world"
        --cap_mode "$cap_mode"
        --compile_mode "$COMPILE_MODE"
        --seed "$seed"
        --iterations "$ITERATIONS"
        --save_interval "$SAVE_INTERVAL"
        --device "$DEVICE"
        --visualizer none
        --motion_dir "$MOTION_DIR"
    )
    if [ "$cap_mode" != "off" ]; then
        cmd+=(--cap_k "$CAP_K")
    fi
    if [[ "$policy_tag" == gauss* ]]; then
        cmd+=(--init_action_std "$INIT_ACTION_STD")
    fi
    local resume_note="scratch"
    if [ -n "$RESUME_STEP" ] && [ "$step" = "$RESUME_STEP" ]; then
        cmd+=(--checkpoint "$RESUME_CKPT")
        resume_note="${RESUME_CKPT}"
    fi
    if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
        cmd+=("${EXTRA_ARGS[@]}")
    fi
    cmd+=(--output "$out")

    update_manifest "$step" "running" "$out" "" ""
    {
        echo "===== [Step ${step}/9 | ${phase}] 开始 $(date -Iseconds)"
        echo "实验说明: seed=${seed} | ${desc}"
        echo "世界模型: ${world} | cap_mode=${cap_mode} (cap_k=${CAP_K}) | policy=${policy_tag} | compile=${COMPILE_MODE}"
        echo "起始权重: ${resume_note}"
        echo "动作库  : ${MOTION_DIR} (${CLIPS} 条)"
        echo "超参    : iterations=${ITERATIONS} save_interval=${SAVE_INTERVAL} device=${DEVICE} smoke=${SMOKE}"
        echo "输出目录: ${out}"
        echo "TB 目录 : ${tb_dir}"
        echo "磁盘剩余: $(disk_free_gb) GiB"
    } | tee -a "$log" | tee -a "$MASTER_LOG"

    local t0 status dur
    t0=$(date +%s)
    set +e
    "${cmd[@]}" 2>&1 | tee -a "$log"
    status=${PIPESTATUS[0]}
    set -e
    dur=$(( $(date +%s) - t0 ))

    if [ "$status" -ne 0 ]; then
        printf "===== [Step %s/9 | %s] 失败/中断 exit=%s 耗时 %dh%02dm %s\n" \
            "$step" "$arm_id" "$status" $((dur/3600)) $((dur%3600/60)) "$(date -Iseconds)" \
            | tee -a "$log" | tee -a "$MASTER_LOG"
        update_manifest "$step" "failed" "$out" "$status" "$dur"
        return "$status"
    fi

    if ! is_step_complete "$out"; then
        log_master "[ERROR] Step ${step}/9 进程退出码为 0，但未检测到完整产物 (model_final.pt + status=complete): ${out}"
        update_manifest "$step" "incomplete_after_exit" "$out" "1" "$dur"
        return 1
    fi

    cleanup_intermediate_ckpts "$out" | tee -a "$log" | tee -a "$MASTER_LOG"
    printf "===== [Step %s/9 | %s] 完成 exit=0 耗时 %dh%02dm 磁盘剩余 %s GiB %s\n" \
        "$step" "$arm_id" $((dur/3600)) $((dur%3600/60)) "$(disk_free_gb)" "$(date -Iseconds)" \
        | tee -a "$log" | tee -a "$MASTER_LOG"
    update_manifest "$step" "complete" "$out" "0" "$dur"
    return 0
}

SUITE_T0=$(date +%s)
for s in $STEP_LIST; do
    run_step "$s"
done
SUITE_DUR=$(( $(date +%s) - SUITE_T0 ))

log_master "================================================================================"
log_master "套件全部选中步骤完成！STEPS=${STEPS} 总耗时 $((SUITE_DUR/3600))h$(printf '%02d' $((SUITE_DUR%3600/60)))m 磁盘剩余 $(disk_free_gb) GiB $(date -Iseconds)"
log_master "汇总清单: ${MANIFEST_JSON}"
log_master "================================================================================"
