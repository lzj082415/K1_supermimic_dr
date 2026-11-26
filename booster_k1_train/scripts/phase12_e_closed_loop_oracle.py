#!/usr/bin/env python3
"""Phase 12-E exhaustive closed-loop Oracle bottleneck diagnosis.

For each frozen source context this evaluates the complete 5 x 5 two-block
candidate tree in PhysX.  Oracle selection is retrospective and target-specific;
it is never used to control a rollout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
D_SCRIPT = ROOT / "scripts/phase12_d_true_online_validation.py"
D_OUTPUT = ROOT / "outputs/phase12_d_true_online_v2"
D_REPORT = D_OUTPUT / "final_report.json"
CANDIDATES = (
    "nominal", "hip_pitch_full_a0.1_minus", "hip_pitch_full_a0.1_plus",
    "knee_pitch_full_a0.1_minus", "knee_pitch_full_a0.1_plus",
)
PREREGISTERED_DIAGNOSIS = {
    "candidate_capacity_relative_improvement_min": 0.10,
    "predictor_oracle_gain_capture_min": 0.50,
    "oracle_improvement_ci_must_exclude_zero": True,
    "landing_rate_min": 0.95,
    "stable_landing_rate_min": 0.90,
    "fall_rate_max": 0.05,
    "statistical_unit": "independent source context averaged over 3/5/7cm targets",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", default=str(ROOT / "outputs/phase12_e_closed_loop_oracle"))
    p.add_argument("--sources", type=int, default=1)
    p.add_argument("--run_diagnosis", action="store_true",
                   help="Required for more than the one-source grid smoke.")
    p.add_argument("--targets", nargs="+", type=float, default=(0.03, 0.05, 0.07))
    p.add_argument("--max_parallel", type=int, default=2)
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--bootstrap_seed", type=int, default=12014)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def worker_cfg(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(horizon=20, device=args.device)


def load_run(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)["run"]


def d_source_dir(source: dict[str, Any]) -> Path:
    return D_OUTPUT / "sources" / f"source_{source['index']:02d}_{source['uid'][:8]}"


def exact_outcome(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = (
        "forward_distance", "max_height", "landing_vz", "takeoff_detected",
        "landing_detected", "stable_landing", "fall", "success",
    )
    return all(left[key] == right[key] for key in keys)


def source_rows(d_report: dict[str, Any], uid: str) -> list[dict[str, Any]]:
    for report in d_report["source_reports"]:
        if report["source"]["uid"] == uid:
            return report["rows"]
    raise KeyError(f"Phase 12-D report has no source {uid}")


def result_item(run: dict[str, Any], target: float) -> dict[str, Any]:
    out = run["outcome"]
    return {
        "distance": float(out["forward_distance"]),
        "target_error": abs(float(out["forward_distance"]) - target),
        "qualified_takeoff": bool(out["takeoff_detected"]),
        "landing": bool(out["landing_detected"]),
        "stable": bool(out["stable_landing"]),
        "fall": bool(out["fall"]),
    }


def run_worker_with_startup_retry(
    phase_d: Any, *, output: Path, retries: int = 3, **kwargs: Any
) -> dict[str, Any]:
    """Retry only native Isaac exits that produce no output artifact."""
    for attempt in range(retries):
        try:
            return phase_d.run_worker(output=output, **kwargs)
        except RuntimeError:
            if output.is_file() or attempt + 1 >= retries:
                raise
            log = output.with_suffix(".log")
            if log.is_file():
                archived = output.with_suffix(f".startup_failure_attempt{attempt + 1}.log")
                log.replace(archived)
            print(
                f"[phase12-e] native startup produced no artifact; retry "
                f"{attempt + 2}/{retries}: {output}",
                flush=True,
            )
    raise AssertionError("unreachable")


def process_source(
    source: dict[str, Any], args: argparse.Namespace, phase_d: Any,
    std: torch.Tensor, d_report: dict[str, Any], output: Path,
) -> dict[str, Any]:
    cfg = worker_cfg(args)
    source_out = output / f"source_{source['index']:02d}_{source['uid'][:8]}"
    cached_d = d_source_dir(source)
    initial_digest = phase_d.tensor_sha(source["initial_prefix"])
    plan0_path = cached_d / f"plans/step07_initial_{initial_digest[:16]}.pt"
    if not plan0_path.is_file():
        raise RuntimeError(f"missing validated Phase 12-D initial plan: {plan0_path}")
    plan0 = load_run(plan0_path)
    candidates0 = phase_d.build_candidates(plan0, std)
    grid: dict[tuple[int, int], dict[str, Any]] = {}
    plan1_records = {}

    for first in range(len(CANDIDATES)):
        prefix1 = torch.cat([source["initial_prefix"], candidates0[first, :5]], dim=0)
        digest1 = phase_d.tensor_sha(prefix1)
        prefix1_path = phase_d.save_prefix(
            source_out / f"prefixes/step012_{digest1[:16]}.pt", prefix1,
            {"phase": "12-E", "source_uid": source["uid"], "first_candidate": first},
        )
        cached_plan1 = cached_d / f"plans/step012_{digest1[:16]}.pt"
        plan1_path = (
            cached_plan1 if cached_plan1.is_file()
            else source_out / f"plans/step012_{digest1[:16]}.pt"
        )
        plan1 = run_worker_with_startup_retry(
            phase_d, mode="online_plan", output=plan1_path, source=source, cfg=cfg,
            prefix=prefix1_path, planning_step=12,
        )
        if not plan1["action_prefix_exact"]:
            raise RuntimeError(f"non-exact block-1 plan for {source['uid']} candidate {first}")
        candidates1 = phase_d.build_candidates(plan1, std)
        plan1_records[first] = {
            "path": str(plan1_path), "prefix_sha256": digest1,
            "current_state_online_nominal": True,
        }
        for second in range(len(CANDIDATES)):
            prefix2 = torch.cat([prefix1, candidates1[second, :5]], dim=0)
            digest2 = phase_d.tensor_sha(prefix2)
            prefix2_path = phase_d.save_prefix(
                source_out / f"prefixes/final_{digest2[:16]}.pt", prefix2,
                {
                    "phase": "12-E", "source_uid": source["uid"],
                    "schedule": [first, second],
                },
            )
            cached_episode = cached_d / f"episodes/final_{digest2[:16]}.pt"
            episode_path = (
                cached_episode if cached_episode.is_file()
                else source_out / f"episodes/final_{digest2[:16]}.pt"
            )
            final = run_worker_with_startup_retry(
                phase_d, mode="prefix_execute", output=episode_path, source=source, cfg=cfg,
                prefix=prefix2_path,
            )
            exact = bool(
                final["action_prefix_exact"]
                and phase_d.state_prefix_exact(plan0, final, 7)
                and phase_d.state_prefix_exact(plan1, final, 12)
            )
            if not exact:
                raise RuntimeError(
                    f"non-exact final branch {source['uid']} schedule {(first, second)}"
                )
            grid[(first, second)] = {
                "path": str(episode_path), "prefix_sha256": digest2,
                "outcome": final["outcome"],
            }

    d_rows = source_rows(d_report, source["uid"])
    comparisons = []
    for target in args.targets:
        nominal_row = next(
            row for row in d_rows if row["method"] == "nominal" and abs(row["target"] - target) < 1e-9
        )
        predictor_row = next(
            row for row in d_rows if row["method"] == "predictor" and abs(row["target"] - target) < 1e-9
        )
        predictor_schedule = tuple(predictor_row["selections"])
        nominal_grid = grid[(0, 0)]
        predictor_grid = grid[predictor_schedule]
        if not exact_outcome(nominal_grid["outcome"], {
            "forward_distance": nominal_row["result"]["distance"],
            "max_height": nominal_grid["outcome"]["max_height"],
            "landing_vz": nominal_grid["outcome"]["landing_vz"],
            "takeoff_detected": nominal_row["result"]["qualified_takeoff"],
            "landing_detected": nominal_row["result"]["landing"],
            "stable_landing": nominal_row["result"]["stable"],
            "fall": nominal_row["result"]["fall"],
            "success": nominal_grid["outcome"]["success"],
        }):
            raise RuntimeError("Phase 12-D nominal result does not reproduce in Oracle grid")
        if abs(
            float(predictor_grid["outcome"]["forward_distance"])
            - predictor_row["result"]["distance"]
        ) > 0.0:
            raise RuntimeError("Phase 12-D predictor schedule does not reproduce in Oracle grid")
        oracle_schedule, oracle_grid = min(
            grid.items(),
            key=lambda pair: abs(float(pair[1]["outcome"]["forward_distance"]) - target),
        )
        nominal = result_item({"outcome": nominal_grid["outcome"]}, target)
        predictor = result_item({"outcome": predictor_grid["outcome"]}, target)
        oracle = result_item({"outcome": oracle_grid["outcome"]}, target)
        comparisons.append({
            "source_uid": source["uid"], "target": float(target),
            "nominal": nominal, "predictor": predictor, "oracle": oracle,
            "predictor_schedule": list(predictor_schedule),
            "oracle_schedule": list(oracle_schedule),
            "oracle_regret": predictor["target_error"] - oracle["target_error"],
            "oracle_improvement": nominal["target_error"] - oracle["target_error"],
            "predictor_improvement": nominal["target_error"] - predictor["target_error"],
        })

    all_outcomes = [row["outcome"] for row in grid.values()]
    grid_path = source_out / "oracle_grid_manifest.pt"
    torch.save({
        "source_uid": source["uid"], "candidate_names": CANDIDATES,
        "grid": grid, "comparisons": comparisons, "plan1": plan1_records,
    }, grid_path)
    return {
        "source": {
            "index": source["index"], "uid": source["uid"],
            "initial_condition_uid": source["initial_condition_uid"],
            "seed": source["seed"], "initial_prefix_sha256": initial_digest,
        },
        "grid_size": len(grid), "plan1_contexts": len(plan1_records),
        "all_prefix_and_state_replays_exact": True,
        "phase12_d_reproduction_exact": True,
        "grid_safety": {
            "qualified_takeoff_rate": float(np.mean([x["takeoff_detected"] for x in all_outcomes])),
            "landing_rate": float(np.mean([x["landing_detected"] for x in all_outcomes])),
            "stable_landing_rate": float(np.mean([x["stable_landing"] for x in all_outcomes])),
            "fall_rate": float(np.mean([x["fall"] for x in all_outcomes])),
        },
        "comparisons": comparisons, "grid_manifest": str(grid_path),
    }


def bootstrap(values: np.ndarray, resamples: int, seed: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return {
        "mean": float(values.mean()), "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)), "n": int(len(values)),
    }


def paired_test(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    if len(left) < 2:
        return {"paired_t_pvalue": math.nan, "wilcoxon_pvalue": math.nan}
    ttest = ttest_rel(left, right)
    signed = wilcoxon(left, right, zero_method="wilcox") if np.any(abs(left-right) > 1e-12) else None
    return {
        "paired_t_pvalue": float(ttest.pvalue),
        "wilcoxon_pvalue": math.nan if signed is None else float(signed.pvalue),
    }


def aggregate(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    rows = [row for source in results for row in source["comparisons"]]
    uids = sorted({row["source_uid"] for row in rows})
    methods = {}
    source_errors = {}
    for method in ("nominal", "predictor", "oracle"):
        source_errors[method] = np.asarray([
            np.mean([row[method]["target_error"] for row in rows if row["source_uid"] == uid])
            for uid in uids
        ])
        methods[method] = bootstrap(
            source_errors[method], args.bootstrap_resamples,
            args.bootstrap_seed + len(methods),
        )
    oracle_gain = source_errors["nominal"] - source_errors["oracle"]
    predictor_gain = source_errors["nominal"] - source_errors["predictor"]
    regret = source_errors["predictor"] - source_errors["oracle"]
    nominal_mean = float(source_errors["nominal"].mean())
    oracle_relative = float(oracle_gain.mean() / nominal_mean)
    capture = float(predictor_gain.mean() / oracle_gain.mean()) if oracle_gain.mean() > 0 else math.nan
    oracle_ci = bootstrap(oracle_gain, args.bootstrap_resamples, args.bootstrap_seed + 10)
    regret_ci = bootstrap(regret, args.bootstrap_resamples, args.bootstrap_seed + 11)

    per_target = {}
    for target in args.targets:
        selected = [row for row in rows if abs(row["target"] - target) < 1e-9]
        per_target[str(target)] = {}
        for method in ("nominal", "predictor", "oracle"):
            values = np.asarray([row[method]["target_error"] for row in selected])
            distances = np.asarray([row[method]["distance"] for row in selected])
            per_target[str(target)][method] = {
                "mae": float(values.mean()), "actual_distance_mean": float(distances.mean()),
                "actual_distance_std": float(distances.std()),
            }
        per_target[str(target)]["oracle_improved_fraction"] = float(np.mean([
            row["oracle"]["target_error"] < row["nominal"]["target_error"] - 1e-12
            for row in selected
        ]))
        per_target[str(target)]["predictor_oracle_schedule_match"] = float(np.mean([
            row["predictor_schedule"] == row["oracle_schedule"] for row in selected
        ]))

    selected_oracle = [row["oracle"] for row in rows]
    oracle_safety = {
        "qualified_takeoff_rate": float(np.mean([row["qualified_takeoff"] for row in selected_oracle])),
        "landing_rate": float(np.mean([row["landing"] for row in selected_oracle])),
        "stable_landing_rate": float(np.mean([row["stable"] for row in selected_oracle])),
        "fall_rate": float(np.mean([row["fall"] for row in selected_oracle])),
    }
    capacity = bool(
        oracle_relative >= PREREGISTERED_DIAGNOSIS["candidate_capacity_relative_improvement_min"]
        and oracle_ci["low"] > 0
    )
    safety = bool(
        oracle_safety["landing_rate"] >= PREREGISTERED_DIAGNOSIS["landing_rate_min"]
        and oracle_safety["stable_landing_rate"] >= PREREGISTERED_DIAGNOSIS["stable_landing_rate_min"]
        and oracle_safety["fall_rate"] <= PREREGISTERED_DIAGNOSIS["fall_rate_max"]
    )
    directional = bool(
        per_target["0.05"]["oracle"]["mae"] < per_target["0.05"]["nominal"]["mae"]
        and per_target["0.07"]["oracle"]["mae"] < per_target["0.07"]["nominal"]["mae"]
        and per_target["0.03"]["oracle"]["mae"] >= per_target["0.03"]["nominal"]["mae"]
    ) if all(key in per_target for key in ("0.03", "0.05", "0.07")) else False
    if not capacity:
        diagnosis = "CANDIDATE_SPACE_BOTTLENECK"
    elif capture < PREREGISTERED_DIAGNOSIS["predictor_oracle_gain_capture_min"]:
        diagnosis = "PREDICTOR_RANKING_BOTTLENECK"
    else:
        diagnosis = "PREDICTOR_NEAR_CURRENT_CANDIDATE_LIMIT"
    if directional:
        diagnosis += "_WITH_ONE_WAY_BIAS"

    return {
        "phase": "12-E-closed-loop-oracle-bottleneck-diagnosis",
        "scope": "diagnostic" if len(uids) >= 5 else "one-source grid smoke",
        "diagnosis": diagnosis if len(uids) >= 5 else "SMOKE_ONLY",
        "independent_source_contexts": len(uids),
        "source_target_pairs": len(rows), "closed_loop_schedules_per_source": 25,
        "preregistered_diagnosis": PREREGISTERED_DIAGNOSIS,
        "truthfulness": {
            "all_prefix_and_state_replays_exact": all(
                result["all_prefix_and_state_replays_exact"] for result in results
            ),
            "phase12_d_results_reproduced_exact": all(
                result["phase12_d_reproduction_exact"] for result in results
            ),
            "mid_episode_physx_restore_used": False,
        },
        "target_error": methods,
        "oracle_capacity": {
            "mean_improvement": float(oracle_gain.mean()),
            "relative_improvement_vs_nominal": oracle_relative,
            "improvement_ci": oracle_ci,
            **paired_test(source_errors["oracle"], source_errors["nominal"]),
        },
        "predictor_oracle_regret": {
            "mean": float(regret.mean()), "ci": regret_ci,
            "oracle_gain_captured_fraction": capture,
            **paired_test(source_errors["predictor"], source_errors["oracle"]),
        },
        "oracle_safety": oracle_safety, "oracle_safety_gate_pass": safety,
        "per_target": per_target, "one_way_control_bias_detected": directional,
        "source_reports": results,
        "interpretation_guardrail": (
            "Oracle is retrospective and is only a candidate-space upper bound, not a deployable controller."
        ),
    }


def main() -> None:
    args = parse_args()
    if args.sources > 1 and not args.run_diagnosis:
        raise SystemExit("--run_diagnosis is required beyond one-source smoke")
    if args.sources not in range(1, 11):
        raise SystemExit("Phase 12-E is frozen to 1-10 source contexts")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prereg = {
        "rules": PREREGISTERED_DIAGNOSIS, "sources": args.sources,
        "targets": list(args.targets), "candidate_names": CANDIDATES,
        "K": 5, "blocks": 2, "handoff_step": 17,
        "predictor_or_candidate_parameters_changed": False,
    }
    prereg_path = output / "preregistered_diagnosis.json"
    if prereg_path.is_file() and json.loads(prereg_path.read_text()) != json.loads(json.dumps(prereg)):
        raise RuntimeError("existing preregistration differs")
    prereg_path.write_text(json.dumps(prereg, indent=2, sort_keys=True) + "\n")

    phase_d = load_module("phase12_e_phase_d", D_SCRIPT)
    sources = phase_d.discover_sources(args.sources, 7)
    std = phase_d.action_std()
    d_report = json.loads(D_REPORT.read_text())
    results = []
    with ThreadPoolExecutor(max_workers=min(args.max_parallel, len(sources))) as pool:
        futures = {
            pool.submit(process_source, source, args, phase_d, std, d_report,
                        output / "sources"): source for source in sources
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            interim = aggregate(results, args)
            (output / "interim_report.json").write_text(
                json.dumps(interim, indent=2, sort_keys=True, allow_nan=True) + "\n"
            )
            print(f"[phase12-e] source={result['source']['uid']} grid=25 complete", flush=True)
    report = aggregate(results, args)
    (output / "final_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(json.dumps({
        "diagnosis": report["diagnosis"], "sources": report["independent_source_contexts"],
        "oracle_capacity": report["oracle_capacity"],
        "predictor_oracle_regret": report["predictor_oracle_regret"],
        "oracle_safety": report["oracle_safety"],
    }, sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
