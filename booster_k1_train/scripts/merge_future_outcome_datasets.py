"""Merge and validate Phase 10-B NPZ shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from future_outcome_dataset_utils import merge_datasets, validate_dataset


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inputs", nargs="+", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()


def main() -> None:
    paths = [Path(value).expanduser().resolve() for value in args.inputs]
    shards = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            shards.append({name: archive[name] for name in archive.files})
    merged = merge_datasets(shards)
    report = validate_dataset(merged)
    report["metadata"] = {
        "input_shards": [str(path) for path in paths],
        "input_samples": [int(shard["state_history"].shape[0]) for shard in shards],
        "format": "npz",
        "label_validity_order": [
            "landing_distance", "landing_velocity", "max_com_height", "stable_landing", "fall"
        ],
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **merged)
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("MERGED_FUTURE_OUTCOME_REPORT=" + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
