#!/usr/bin/env bash
set -euo pipefail

repo_root="/home/zxq/lzj_projects/booster_train"
python_bin="/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python"
manifest="${repo_root}/outputs/phase11_1_large_scale/manifest_optimized.json"
output_root="${repo_root}/outputs/phase11_1_large_scale"

# Each result file contains the same 24 initially-passed source groups.  These
# per-shard targets therefore yield 255 + 269 - 24 = 500 unique passed groups.
targets=(255 269)

for shard in 0 1; do
    session="phase11_opt${shard}"
    results="${output_root}/shard_parallel_${shard}.json"
    log="${output_root}/shard_optimized_${shard}.log"
    if tmux has-session -t "${session}" 2>/dev/null; then
        continue
    fi
    command="cd ${repo_root} && ${python_bin} scripts/phase11_1_counterfactual_experiment.py run --manifest ${manifest} --results ${results} --shard_index ${shard} --shard_count 2 --max_valid_sources ${targets[${shard}]} --worker_timeout_seconds 900 --python ${python_bin} 2>&1 | tee -a ${log}"
    tmux new-session -d -s "${session}" "bash -lc '${command}'"
done
