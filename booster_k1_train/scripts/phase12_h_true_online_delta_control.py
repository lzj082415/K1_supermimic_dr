#!/usr/bin/env python3
"""Phase 12-H true-online predictor-guided multi-goal control validation.

Each source is replayed from a fresh reset.  PPO produces an online nominal plan
at step 7, five nominal actions are committed, and PPO is rolled out again from
the replay-reached state at step 12.  A frozen Delta-Outcome ensemble ranks a
physics-constrained candidate basis; the active 10-step correction is committed,
then nominal PPO owns landing and recovery.  All candidates are executed for a
simulator-backed Oracle without any mid-episode PhysX state write.
"""
from __future__ import annotations
import argparse
import glob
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
D_PATH = ROOT / "scripts/phase12_d_true_online_validation.py"
ABS_PATH = ROOT / "scripts/phase12_candidate_ranking.py"
DELTA_PATH = ROOT / "scripts/phase12_g_delta_ranking.py"
ABS_GLOB = ROOT / "outputs/phase11_2_final_500/validation/state_future_action/seed_*/best.pt"
# G.2 did not improve 3 cm regret, so the preregistered G.1 ensemble stays frozen.
DELTA_GLOB = ROOT / "outputs/phase12_g_delta_predictor/formal_100/seed_*/best.pt"

GATE = {
    "independent_sources_min": 20,
    "relative_improvement_vs_nominal_min": 0.10,
    "source_target_improved_fraction_min": 0.65,
    "paired_pvalue_max": 0.05,
    "goal_response_slope_min": 0.30,
    "landing_rate_min": 0.95,
    "stable_landing_rate_min": 0.90,
    "fall_rate_max": 0.05,
}
TARGETS = (0.03, 0.05, 0.07)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def specs() -> list[dict[str, Any]]:
    """Conservative physics-derived envelope; learned safety is not used."""
    rows = [{"name": "nominal", "hip": 0.0, "knee": 0.0}]
    rows += [
        {"name": "hip-0.20", "hip": -0.20, "knee": 0.0},
        {"name": "hip-0.10", "hip": -0.10, "knee": 0.0},
        {"name": "knee-0.10", "hip": 0.0, "knee": -0.10},
    ]
    rows += [
        {"name": f"hip+{alpha:.2f}", "hip": alpha, "knee": 0.0}
        for alpha in (0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.51)
    ]
    for row in rows:
        row.update({"start": 0, "duration": 10, "family": "phase12_h_safe_envelope"})
    return rows


def hard_safe(spec: dict[str, Any]) -> bool:
    """Candidate-parameter envelope frozen before simulator outcomes are seen."""
    hip, knee = float(spec["hip"]), float(spec["knee"])
    if hip < -0.20 or hip > 0.51:
        return False
    if knee not in (0.0, -0.10):
        return False
    if knee < 0.0 and hip != 0.0:
        return False
    return int(spec["start"]) == 0 and int(spec["duration"]) == 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", default=str(ROOT / "outputs/phase12_h_true_online_delta_control/smoke_1"))
    p.add_argument("--sources", type=int, default=1)
    p.add_argument("--run_statistical", action="store_true")
    p.add_argument("--targets", nargs="+", type=float, default=TARGETS)
    p.add_argument("--max_parallel", type=int, default=2)
    p.add_argument("--planning_start", type=int, default=7)
    p.add_argument("--replan_interval", type=int, default=5)
    p.add_argument("--active_execute_steps", type=int, default=10)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--random_seed", type=int, default=12012)
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--bootstrap_seed", type=int, default=12014)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def build_candidates(plan: dict[str, Any], std: torch.Tensor, d: Any):
    nominal = plan["online_nominal_future_actions"].float()
    groups = d.resolve_joint_groups(list(plan["joint_names_runtime_order"]))
    candidates, params = [], []
    for spec in specs():
        candidate = nominal.clone()
        if spec["name"] != "nominal":
            phase = torch.arange(1, spec["duration"] + 1, dtype=nominal.dtype)
            weight = torch.sin(torch.pi * phase / (spec["duration"] + 1))
            for group, key in (("hip_pitch", "hip"), ("knee_pitch", "knee")):
                if spec[key]:
                    idx = groups[group]
                    candidate[:spec["duration"], idx] += spec[key] * weight[:, None] * std[idx][None]
        candidates.append(candidate)
        params.append([spec["hip"], spec["knee"], 0.0, spec["duration"] / 20.0])
    allowed = torch.tensor([hard_safe(x) for x in specs()], dtype=torch.bool)
    if not allowed[0] or not allowed.any():
        raise RuntimeError("invalid frozen hard safety envelope")
    return torch.stack(candidates), torch.tensor(params), allowed


def execute_candidate(source, cfg, d, root, committed, candidate, plan):
    prefix = torch.cat((committed, candidate[:cfg.active_execute_steps]), 0)
    digest = d.tensor_sha(prefix)
    prefix_path = d.save_prefix(root / "prefixes" / f"{digest[:20]}.pt", prefix, {
        "phase": "12-H", "source_uid": source["uid"], "hard_safety_envelope": True,
    })
    output = root / "episodes" / f"{digest[:20]}.pt"
    run = d.run_worker(
        mode="prefix_execute", output=output, source=source,
        cfg=SimpleNamespace(horizon=cfg.horizon, device=cfg.device), prefix=prefix_path,
    )
    exact = bool(run["action_prefix_exact"] and d.state_prefix_exact(plan, run, len(committed)))
    if not exact:
        raise RuntimeError(f"non-exact Phase 12-H replay {source['uid']} {digest}")
    return run, prefix_path


def outcome(run: dict[str, Any], target: float) -> dict[str, Any]:
    value = run["outcome"]
    distance = float(value["forward_distance"])
    return {
        "distance": distance, "target_error": abs(distance - target),
        "qualified_takeoff": bool(value["takeoff_detected"]),
        "landing": bool(value["landing_detected"]),
        "stable": bool(value["stable_landing"]), "fall": bool(value["fall"]),
    }


def process_source(source, cfg, d, abs_ranker, abs_models, delta_ranker, delta_models, std, output):
    root = output / f"source_{source['index']:02d}_{source['uid'][:8]}"
    initial = source["initial_prefix"].clone()
    initial_path = d.save_prefix(root / "prefixes" / f"initial_{d.tensor_sha(initial)[:20]}.pt", initial, {
        "phase": "12-H", "stage": "initial_online_plan", "source_uid": source["uid"],
    })
    plan0_path = root / "plans" / "step007.pt"
    plan0 = d.run_worker(
        mode="online_plan", output=plan0_path, source=source,
        cfg=SimpleNamespace(horizon=cfg.horizon, device=cfg.device),
        prefix=initial_path, planning_step=cfg.planning_start,
    )
    # The first K steps are a nominal preload/push-off approach.  Replanning at
    # step 12 makes the active correction depend on the newly reached state.
    committed = torch.cat((initial, plan0["online_nominal_future_actions"][:cfg.replan_interval]), 0)
    committed_path = d.save_prefix(root / "prefixes" / f"replan_{d.tensor_sha(committed)[:20]}.pt", committed, {
        "phase": "12-H", "stage": "active_replan", "source_uid": source["uid"],
    })
    active_step = cfg.planning_start + cfg.replan_interval
    plan1_path = root / "plans" / "step012.pt"
    plan1 = d.run_worker(
        mode="online_plan", output=plan1_path, source=source,
        cfg=SimpleNamespace(horizon=cfg.horizon, device=cfg.device),
        prefix=committed_path, planning_step=active_step,
    )
    if not (plan0["action_prefix_exact"] and plan1["action_prefix_exact"]):
        raise RuntimeError(f"online PPO prefix mismatch for {source['uid']}")
    candidates, params, allowed_mask = build_candidates(plan1, std, d)
    allowed = np.flatnonzero(allowed_mask.numpy())

    # Absolute distance is estimated at the in-distribution step-7 anchor.
    # At step 12 only action-induced deltas are recomputed.
    absolute_nominal, absolute_seed = abs_ranker.predict_candidates(
        abs_models, plan0["planning_state"], plan0["planning_past_actions"],
        plan0["online_nominal_future_actions"][None], torch.device(cfg.device),
    )
    delta, delta_seed, diagnostic_safety = delta_ranker.predict_delta(
        delta_models, plan1["planning_state"], plan1["online_nominal_future_actions"],
        candidates, params, torch.device(cfg.device),
    )
    # Delta(nominal) is identically zero by definition.  Subtracting the
    # ensemble's OOD intercept preserves only candidate-to-nominal effects.
    calibrated_delta = delta[:, 0] - delta[0, 0]
    predicted_distance = float(absolute_nominal[0, 0]) + calibrated_delta

    executions = []
    for index, candidate in enumerate(candidates):
        run, prefix_path = execute_candidate(source, cfg, d, root, committed, candidate, plan1)
        executions.append({"run": run, "prefix": str(prefix_path), "index": index})
    actual_distance = np.asarray([float(x["run"]["outcome"]["forward_distance"]) for x in executions])
    actual_safe = np.asarray([
        bool(x["run"]["outcome"]["landing_detected"] and x["run"]["outcome"]["stable_landing"]
             and not x["run"]["outcome"]["fall"])
        for x in executions
    ])

    rows = []
    names = [x["name"] for x in specs()]
    for target in cfg.targets:
        predictor = int(allowed[np.argmin(np.abs(predicted_distance[allowed] - target))])
        random = int(allowed[abs_ranker.stable_hash_index(source["uid"], target, len(allowed), cfg.random_seed)])
        safe_oracle = allowed[actual_safe[allowed]]
        if not len(safe_oracle):
            safe_oracle = allowed
        oracle = int(safe_oracle[np.argmin(np.abs(actual_distance[safe_oracle] - target))])
        fixed = names.index("hip+0.40")
        selected = {"nominal": 0, "random": random, "predictor": predictor, "oracle": oracle, "fixed_hip": fixed}
        rows.append({
            "source_uid": source["uid"], "target": float(target),
            "selected_indices": selected,
            "selected_candidates": {key: names[value] for key, value in selected.items()},
            "results": {key: outcome(executions[value]["run"], target) for key, value in selected.items()},
            "predicted_distance": predicted_distance.tolist(),
            "predicted_delta": calibrated_delta.tolist(),
            "raw_predicted_delta": delta[:, 0].tolist(),
            "actual_distance": actual_distance.tolist(),
            "actual_safe": actual_safe.tolist(),
        })
    changed = [float(torch.linalg.vector_norm(candidates[i, :cfg.active_execute_steps] - candidates[0, :cfg.active_execute_steps])) for i in range(len(candidates))]
    if max(changed[1:]) <= 0.0:
        raise RuntimeError("all non-nominal candidates are action-identical during committed K steps")
    return {
        "source": {"index": source["index"], "uid": source["uid"], "seed": source["seed"]},
        "truthfulness": {
            "initial_plan_exact": bool(plan0["action_prefix_exact"]),
            "active_replan_exact": bool(plan1["action_prefix_exact"]),
            "all_candidate_prefixes_exact": True,
            "mid_episode_physx_restore_used": False,
            "online_nominal_generated_from_current_branch_state": True,
        },
        "planning": {"initial_step": cfg.planning_start, "active_replan_step": active_step,
                     "K_pre": cfg.replan_interval, "K_active": cfg.active_execute_steps,
                     "H": cfg.horizon, "candidate_action_l2_committed": changed},
        "prediction": {"nominal_absolute": float(absolute_nominal[0, 0]),
                       "nominal_absolute_seed_std": float(np.std(absolute_seed[:, 0, 0])),
                       "delta_seed_std_mean": float(np.std(delta_seed[:, :, 0], axis=0).mean()),
                       "learned_safety_used_for_gate": False,
                       "diagnostic_safety_score": diagnostic_safety.tolist()},
        "candidate_names": names, "hard_allowed": allowed.tolist(), "rows": rows,
    }


def bootstrap(values, draws, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return {"mean": float(values.mean()), "low": float(np.quantile(samples, .025)),
            "high": float(np.quantile(samples, .975)), "n": int(len(values))}


def aggregate(reports, cfg):
    rows = [row for report in reports for row in report["rows"]]
    methods = ("nominal", "random", "predictor", "oracle", "fixed_hip")
    uids = sorted({row["source_uid"] for row in rows})
    per_source = {method: np.asarray([
        np.mean([row["results"][method]["target_error"] for row in rows if row["source_uid"] == uid])
        for uid in uids
    ]) for method in methods}
    improvement = per_source["nominal"] - per_source["predictor"]
    random_improvement = per_source["random"] - per_source["predictor"]
    available = per_source["nominal"] - per_source["oracle"]
    captured = per_source["nominal"] - per_source["predictor"]
    def tests(left, right):
        diff = left - right
        t = ttest_rel(left, right) if len(left) > 1 else None
        w = wilcoxon(left, right) if len(left) > 1 and np.any(np.abs(diff) > 1e-12) else None
        return {"paired_t_pvalue": math.nan if t is None else float(t.pvalue),
                "wilcoxon_pvalue": math.nan if w is None else float(w.pvalue)}
    safety = {}
    for method in methods:
        values = [row["results"][method] for row in rows]
        safety[method] = {
            "qualified_takeoff_rate": float(np.mean([x["qualified_takeoff"] for x in values])),
            "landing_rate": float(np.mean([x["landing"] for x in values])),
            "stable_landing_rate": float(np.mean([x["stable"] for x in values])),
            "fall_rate": float(np.mean([x["fall"] for x in values])),
        }
    slopes = {}
    targets = np.asarray(cfg.targets)
    for method in methods:
        values = []
        for uid in uids:
            distance = [next(row for row in rows if row["source_uid"] == uid and row["target"] == target)["results"][method]["distance"] for target in cfg.targets]
            values.append(float(np.polyfit(targets, distance, 1)[0]))
        slopes[method] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                          "positive_fraction": float(np.mean(np.asarray(values) > 0))}
    selected = [row["selected_candidates"]["predictor"] for row in rows]
    counts = {name: selected.count(name) for name in [x["name"] for x in specs()]}
    nominal_mean = float(per_source["nominal"].mean())
    relative = float(improvement.mean() / nominal_mean) if nominal_mean else math.nan
    improved_fraction = float(np.mean([
        row["results"]["predictor"]["target_error"] < row["results"]["nominal"]["target_error"] - 1e-12
        for row in rows
    ]))
    truth = all(
        report["truthfulness"]["initial_plan_exact"]
        and report["truthfulness"]["active_replan_exact"]
        and report["truthfulness"]["all_candidate_prefixes_exact"]
        and report["truthfulness"]["online_nominal_generated_from_current_branch_state"]
        and not report["truthfulness"]["mid_episode_physx_restore_used"]
        for report in reports
    )
    statistical = len(uids) >= GATE["independent_sources_min"]
    ptests = tests(per_source["predictor"], per_source["nominal"])
    psafety = safety["predictor"]
    gate_checks = {
        "source_support": statistical,
        "target_mae_below_nominal": per_source["predictor"].mean() < per_source["nominal"].mean(),
        "relative_improvement": relative >= GATE["relative_improvement_vs_nominal_min"],
        "improved_fraction": improved_fraction >= GATE["source_target_improved_fraction_min"],
        "paired_t": ptests["paired_t_pvalue"] <= GATE["paired_pvalue_max"],
        "wilcoxon": ptests["wilcoxon_pvalue"] <= GATE["paired_pvalue_max"],
        "goal_response_slope": slopes["predictor"]["mean"] >= GATE["goal_response_slope_min"],
        "landing": psafety["landing_rate"] >= GATE["landing_rate_min"],
        "stable": psafety["stable_landing_rate"] >= GATE["stable_landing_rate_min"],
        "fall": psafety["fall_rate"] <= GATE["fall_rate_max"],
        "truthfulness": truth,
    }
    gate_checks = {key: bool(value) for key, value in gate_checks.items()}
    decision = "PASS" if statistical and all(gate_checks.values()) else "FAIL" if statistical else "SMOKE_PASS" if truth else "SMOKE_FAIL"
    return {
        "phase": "12-H-true-online-delta-outcome-control", "decision": decision,
        "independent_sources": len(uids), "source_target_pairs": len(rows),
        "gate": GATE, "gate_checks": gate_checks,
        "protocol": {
            "nominal": "fresh-process PPO rollout from replay-reached current state",
            "planning_steps": [cfg.planning_start, cfg.planning_start + cfg.replan_interval],
            "active_correction_blocks": 1, "K_pre": cfg.replan_interval,
            "K_active": cfg.active_execute_steps, "H": cfg.horizon,
            "correction_stop_step": cfg.planning_start + cfg.replan_interval + cfg.active_execute_steps,
            "recovery": "nominal PPO", "learned_safety_hard_gate": False,
            "physics_hard_envelope": specs(), "excluded_boundary": ["hip+0.52", "hip+0.53", "positive knee"],
            "delta_predictor": str(DELTA_GLOB), "g2_retraining_selected": False,
        },
        "truthfulness": {"all_exact": truth, "mid_episode_physx_restore_used": False},
        "target_error": {method: bootstrap(per_source[method], cfg.bootstrap_resamples, cfg.bootstrap_seed + i) for i, method in enumerate(methods)},
        "relative_improvement_vs_nominal": relative,
        "source_target_improved_fraction": improved_fraction,
        "available_oracle_gain": bootstrap(available, cfg.bootstrap_resamples, cfg.bootstrap_seed + 20),
        "captured_predictor_gain": bootstrap(captured, cfg.bootstrap_resamples, cfg.bootstrap_seed + 21),
        "oracle_gain_capture_ratio": float(captured.mean() / available.mean()) if abs(available.mean()) > 1e-12 else math.nan,
        "paired_tests": {"predictor_vs_nominal": ptests,
                         "predictor_vs_random": tests(per_source["predictor"], per_source["random"])},
        "goal_response_slope": slopes, "safety_by_method": safety,
        "predictor_candidate_counts": counts, "rows": rows, "source_reports": reports,
    }


def main():
    cfg = parse_args()
    if cfg.sources > 1 and not cfg.run_statistical:
        raise SystemExit("--run_statistical is required beyond the one-source smoke")
    if (cfg.planning_start != 7 or cfg.replan_interval != 5
            or cfg.active_execute_steps != 10 or cfg.horizon != 20):
        raise SystemExit("Phase 12-H protocol is frozen to start=7, K_pre=5, K_active=10, H=20")
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    frozen = {"gate": GATE, "targets": list(cfg.targets), "candidate_specs": specs(),
              "delta_predictor": str(DELTA_GLOB), "absolute_nominal_predictor": str(ABS_GLOB),
              "learned_safety_hard_gate": False, "K_pre": cfg.replan_interval,
              "K_active": cfg.active_execute_steps}
    protocol = out / "preregistered_protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text()) != frozen:
        raise RuntimeError("existing Phase 12-H protocol differs")
    protocol.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    d = load_module("phase12_h_d", D_PATH)
    abs_ranker = load_module("phase12_h_abs", ABS_PATH)
    delta_ranker = load_module("phase12_h_delta", DELTA_PATH)
    device = torch.device(cfg.device)
    abs_models = abs_ranker.load_models([Path(x) for x in sorted(glob.glob(str(ABS_GLOB)))], device)
    delta_models = delta_ranker.load_models([Path(x) for x in sorted(glob.glob(str(DELTA_GLOB)))], device)
    sources = d.discover_sources(cfg.sources, cfg.planning_start)
    std = d.action_std(); reports = []
    with ThreadPoolExecutor(max_workers=min(cfg.max_parallel, len(sources))) as pool:
        futures = [pool.submit(process_source, source, cfg, d, abs_ranker, abs_models,
                               delta_ranker, delta_models, std, out / "sources") for source in sources]
        for future in as_completed(futures):
            report = future.result(); reports.append(report); reports.sort(key=lambda x: x["source"]["index"])
            interim = aggregate(reports, cfg)
            (out / "interim_report.json").write_text(json.dumps(interim, indent=2, sort_keys=True, allow_nan=True) + "\n")
            print(f"[phase12-h] source={report['source']['uid']} complete", flush=True)
    final = aggregate(reports, cfg)
    (out / "final_report.json").write_text(json.dumps(final, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print(json.dumps({key: final[key] for key in ("decision", "independent_sources", "source_target_pairs", "relative_improvement_vs_nominal", "source_target_improved_fraction", "goal_response_slope", "safety_by_method")}, sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
