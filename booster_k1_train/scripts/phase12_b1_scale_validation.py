#!/usr/bin/env python3
"""Run and aggregate Phase 12-B.1 independent-source candidate ranking."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
SINGLE = ROOT / "scripts/phase12_online_candidate_smoke.py"
REFERENCE = ROOT / "outputs/phase12_b_online_smoke/online_smoke_report.json"


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default=str(ROOT / "outputs/phase12_b1_20_source"))
    parser.add_argument("--target_sources", type=int, default=20)
    parser.add_argument("--new_source_slots", type=int, default=19)
    parser.add_argument("--base_seed", type=int, default=26000)
    parser.add_argument("--max_source_parallel", type=int, default=2)
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=12121)
    return parser.parse_args()


def runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    roots = [ROOT / "source/booster_train", ROOT.parent / "booster_assets/src"]
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(path.resolve()) for path in roots), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_source(output: Path, index: int, base_seed: int) -> dict[str, Any]:
    source_dir = output / "sources" / f"source_{index:02d}"
    report_path = source_dir / "online_smoke_report.json"
    if report_path.is_file():
        return {"index": index, "status": "reused", "report": str(report_path)}
    source_dir.mkdir(parents=True, exist_ok=True)
    first_seed = base_seed + index * 20
    seeds = list(range(first_seed, first_seed + 10))
    prefix = (0.05, 0.1, 0.2)[(index - 1) % 3]
    command = [
        str(PYTHON), str(SINGLE), "--output_dir", str(source_dir),
        "--source_seeds", *(str(seed) for seed in seeds),
        "--prefix_action_noise_scale", str(prefix), "--max_parallel", "1",
    ]
    log_path = source_dir / "runner.log"
    with log_path.open("w") as stream:
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=runtime_env(), check=False)
    return {
        "index": index,
        "status": "completed" if completed.returncode == 0 and report_path.is_file() else "failed",
        "returncode": completed.returncode,
        "report": str(report_path),
        "log": str(log_path),
        "prefix_action_noise_scale": prefix,
        "candidate_seeds": seeds,
    }


def bootstrap(values: np.ndarray, resamples: int, seed: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"mean": math.nan, "low": math.nan, "high": math.nan, "n": 0}
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return {
        "mean": float(values.mean()), "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)), "n": int(len(values)),
    }


def method_error(rows: list[dict[str, Any]], method: str) -> float:
    return float(np.mean([row[f"{method}_error"] for row in rows]))


def paired_stats(reports: list[dict[str, Any]], baseline: str, resamples: int, seed: int) -> dict[str, Any]:
    base = np.asarray([method_error(report["targets"], baseline) for report in reports])
    predictor = np.asarray([method_error(report["targets"], "predictor") for report in reports])
    improvement = base - predictor
    signed = wilcoxon(predictor, base, zero_method="wilcox") if np.any(np.abs(improvement) > 1e-12) else None
    paired = ttest_rel(predictor, base)
    result = bootstrap(improvement, resamples, seed)
    result.update({
        "unit": "independent_source_averaged_over_targets",
        "baseline_mean": float(base.mean()), "predictor_mean": float(predictor.mean()),
        "relative_improvement": float(improvement.mean() / base.mean()),
        "source_improved_fraction": float((predictor < base).mean()),
        "paired_t_pvalue": float(paired.pvalue),
        "wilcoxon_pvalue": float(signed.pvalue) if signed is not None else math.nan,
    })
    return result


def safety(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    outcomes = [row.get(f"{method}_outcome") for row in rows]
    outcomes = [outcome for outcome in outcomes if outcome is not None]
    if not outcomes:
        return {"status": "unavailable_for_legacy_source", "support": 0}
    return {
        "status": "available", "support": len(outcomes),
        "qualified_takeoff_rate": float(np.mean([row["takeoff_detected"] for row in outcomes])),
        "landing_rate": float(np.mean([row["landing_detected"] for row in outcomes])),
        "stable_landing_rate": float(np.mean([row["stable_landing"] for row in outcomes])),
        "fall_rate": float(np.mean([row["fall"] for row in outcomes])),
    }


def aggregate(cfg: argparse.Namespace, output: Path, run_status: list[dict[str, Any]]) -> dict[str, Any]:
    paths = [REFERENCE]
    paths += sorted((output / "sources").glob("source_*/online_smoke_report.json"))
    reports = [json.loads(path.read_text()) for path in paths]
    unique: dict[str, dict[str, Any]] = {}
    duplicates = []
    for report in reports:
        digest = report["source_anchor_context_sha256"]
        if digest in unique:
            duplicates.append(digest)
        else:
            unique[digest] = report
    reports = list(unique.values())
    rows = [row for report in reports for row in report["targets"]]
    source_target_improved = np.asarray([
        row["predictor_error"] < row["nominal_error"] - 1e-12 for row in rows
    ], dtype=np.float64)
    predictor_source = np.asarray([method_error(report["targets"], "predictor") for report in reports])
    nominal_source = np.asarray([method_error(report["targets"], "nominal") for report in reports])
    random_source = np.asarray([method_error(report["targets"], "random") for report in reports])
    oracle_source = np.asarray([method_error(report["targets"], "oracle") for report in reports])
    per_target = {}
    for target in (0.03, 0.05, 0.07):
        selected = [row for row in rows if abs(row["target_distance"] - target) < 1e-9]
        per_target[str(target)] = {
            method: bootstrap(np.asarray([row[f"{method}_error"] for row in selected]),
                              cfg.bootstrap_resamples, cfg.bootstrap_seed + index)
            for index, method in enumerate(("nominal", "predictor", "random", "oracle"))
        }
        per_target[str(target)]["improved_fraction"] = float(np.mean([
            row["predictor_error"] < row["nominal_error"] - 1e-12 for row in selected
        ]))
    paired_nominal = paired_stats(reports, "nominal", cfg.bootstrap_resamples, cfg.bootstrap_seed + 20)
    paired_random = paired_stats(reports, "random", cfg.bootstrap_resamples, cfg.bootstrap_seed + 21)
    predictor_safety = safety(rows, "predictor")
    enough = len(reports) >= cfg.target_sources and not duplicates
    passed = bool(
        enough and paired_nominal["mean"] > 0 and paired_nominal["low"] > 0
        and paired_nominal["paired_t_pvalue"] < 0.05 and paired_nominal["wilcoxon_pvalue"] < 0.05
        and source_target_improved.mean() > 0.5
        and predictor_safety.get("fall_rate", 1.0) <= 0.1
    )
    return {
        "phase": "12-B.1-small-scale-online-candidate-validation",
        "decision": "PASS" if passed else "INCOMPLETE" if not enough else "FAIL",
        "independent_sources": len(reports), "source_target_pairs": len(rows),
        "duplicate_anchor_contexts": duplicates,
        "methods": {
            "nominal": bootstrap(nominal_source, cfg.bootstrap_resamples, cfg.bootstrap_seed + 1),
            "predictor": bootstrap(predictor_source, cfg.bootstrap_resamples, cfg.bootstrap_seed + 2),
            "random": bootstrap(random_source, cfg.bootstrap_resamples, cfg.bootstrap_seed + 3),
            "oracle": bootstrap(oracle_source, cfg.bootstrap_resamples, cfg.bootstrap_seed + 4),
        },
        "source_target_improved_fraction": float(source_target_improved.mean()) if len(rows) else math.nan,
        "oracle_regret": bootstrap(predictor_source - oracle_source, cfg.bootstrap_resamples, cfg.bootstrap_seed + 5),
        "paired_tests": {"predictor_vs_nominal": paired_nominal, "predictor_vs_random": paired_random},
        "per_target": per_target,
        "safety": {
            "nominal": safety(rows, "nominal"), "predictor": predictor_safety,
            "random": safety(rows, "random"), "oracle": safety(rows, "oracle"),
        },
        "gate": {
            "target_sources": cfg.target_sources, "enough_independent_sources": enough,
            "improvement_ci_above_zero": paired_nominal["low"] > 0 if reports else False,
            "paired_tests_significant": (
                paired_nominal["paired_t_pvalue"] < 0.05 and paired_nominal["wilcoxon_pvalue"] < 0.05
            ) if reports else False,
            "phase12_c_recommendation": passed,
        },
        "run_status": run_status,
        "scope": "fixed one-shot 20-step candidate selection; not receding-horizon control",
    }


def main() -> None:
    cfg = args()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_status = []
    with ThreadPoolExecutor(max_workers=cfg.max_source_parallel) as pool:
        jobs = {
            pool.submit(run_source, output, index, cfg.base_seed): index
            for index in range(1, cfg.new_source_slots + 1)
        }
        for future in as_completed(jobs):
            result = future.result()
            run_status.append(result)
            print(f"[phase12-b1] source={result['index']} status={result['status']}", flush=True)
            interim = aggregate(cfg, output, run_status)
            (output / "interim_report.json").write_text(
                json.dumps(interim, indent=2, sort_keys=True, allow_nan=True) + "\n"
            )
    report = aggregate(cfg, output, run_status)
    (output / "final_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(json.dumps(report, sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
