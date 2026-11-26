#!/usr/bin/env bash
set -euo pipefail

repo=/home/zxq/lzj_projects/booster_train
python_bin=/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python
collector_pid=${1:?collector PID required}
dataset="$repo/outputs/phase12_g_delta_dataset/pilot_20/dataset.pt"
report="$repo/outputs/phase12_g_delta_dataset/pilot_20/dataset_report.json"
output="$repo/outputs/phase12_g_delta_predictor/pilot_20"

while kill -0 "$collector_pid" 2>/dev/null; do
  sleep 30
done

if [[ ! -s "$dataset" || ! -s "$report" ]]; then
  echo "Phase 12-G collection did not produce a complete dataset/report" >&2
  exit 1
fi

"$python_bin" - "$report" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["source_groups"] == 20, report
assert report["samples"] == 540, report
assert report["all_exact"] is True, report
print("Phase 12-G collection gate passed", report)
PY

cd "$repo"
exec "$python_bin" scripts/train_phase12_g_delta_predictor.py \
  --datasets "$dataset" \
  --output_dir "$output" \
  --seeds 42 43 44 \
  --epochs 100 \
  --patience 15 \
