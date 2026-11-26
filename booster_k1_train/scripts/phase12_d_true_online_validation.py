#!/usr/bin/env python3
"""Phase 12-D true-online PPO nominal, multi-source closed-loop validation.

The planner never restores a mid-episode PhysX snapshot.  Each disposable branch
starts from the same fresh-reset initial condition, exactly replays the committed
action prefix, and then rolls the frozen PPO forward for H steps from the reached
current state.  The selected first K actions are committed; late landing/recovery
is handed back to PPO.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]


def resolve_joint_groups(joint_names: list[str]) -> dict[str, list[int]]:
    """Pure-tensor copy of the frozen Phase 11/12 runtime joint grouping."""
    lowered = [name.lower() for name in joint_names]
    groups = {
        "hip_pitch": [i for i, name in enumerate(lowered) if "hip_pitch" in name],
        "knee_pitch": [i for i, name in enumerate(lowered) if "knee_pitch" in name],
    }
    if any(not indices for indices in groups.values()):
        raise ValueError(f"could not resolve frozen candidate groups from {joint_names}")
    return groups


def build_candidate_action_sequence(
    nominal: torch.Tensor, action_std: torch.Tensor, joint_indices: list[int],
    *, alpha: float, sign: int, intervention_kind: str,
    temporal_window: str, sequence_profile: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact group_scale/full/cosine specialization used by Phase 12-C."""
    if intervention_kind != "group_scale" or temporal_window != "full":
        raise ValueError("Phase 12-D candidate protocol is frozen to group_scale/full")
    horizon = nominal.shape[0]
    active = torch.arange(horizon)
    phase = torch.arange(1, horizon + 1, dtype=nominal.dtype)
    weights = torch.sin(torch.pi * phase / (horizon + 1))
    delta = torch.zeros_like(nominal)
    delta[:, joint_indices] = (
        float(sign) * float(alpha) * weights[:, None] * action_std[joint_indices][None]
    )
    mask = torch.ones(horizon, dtype=torch.bool)
    return nominal + delta, delta, mask

PYTHON = Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
WORKER = ROOT / "scripts/process_isolated_replay_worker.py"
RANKER_PATH = ROOT / "scripts/phase12_candidate_ranking.py"
CHECKPOINT = ROOT / "logs/rsl_rl/strict_goal_phase8_005/2026-08-24_13-36-43_phase8_005/model_1998.pt"
FIXED_DATASET = ROOT / "outputs/phase10_b_future_outcome_dataset/shards/phase8_1_nominal.npz"
PREDICTOR_GLOB = ROOT / "outputs/phase11_2_final_500/validation/state_future_action/seed_*/best.pt"
REFERENCE_SOURCE = ROOT / "outputs/phase12_b_online_smoke/discovery/source_seed_25001"
B1_SOURCES = ROOT / "outputs/phase12_b1_20_source/sources"
CANDIDATE_NAMES = (
    "nominal", "hip_pitch_full_a0.1_minus", "hip_pitch_full_a0.1_plus",
    "knee_pitch_full_a0.1_minus", "knee_pitch_full_a0.1_plus",
)
PREREGISTERED_GATE = {
    "predictor_target_mae_below_nominal": True,
    "relative_improvement_min": 0.10,
    "source_target_improved_fraction_min": 0.65,
    "paired_t_pvalue_max": 0.05,
    "wilcoxon_pvalue_max": 0.05,
    "landing_rate_min": 0.95,
    "stable_landing_rate_min": 0.90,
    "fall_rate_max": 0.05,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", default=str(ROOT / "outputs/phase12_d_true_online_v2"))
    p.add_argument("--sources", type=int, default=1)
    p.add_argument("--run_statistical", action="store_true",
                   help="Required to run more than the one-source truth gate.")
    p.add_argument("--targets", nargs="+", type=float, default=(0.03, 0.05, 0.07))
    p.add_argument("--max_parallel", type=int, default=2)
    p.add_argument("--planning_start", type=int, default=7)
    p.add_argument("--replan_interval", type=int, default=5)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--random_seed", type=int, default=12012)
    p.add_argument("--bootstrap_resamples", type=int, default=10000)
    p.add_argument("--bootstrap_seed", type=int, default=12013)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT / "source/booster_train"), str(ROOT.parent / "booster_assets/src"),
        env.get("PYTHONPATH", ""),
    ]).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(actions: torch.Tensor) -> str:
    value = actions.detach().cpu().contiguous().numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def discover_sources(limit: int, planning_start: int) -> list[dict[str, Any]]:
    directories = [REFERENCE_SOURCE]
    directories += [
        path.parent for path in
        sorted(B1_SOURCES.glob("source_*/discovery/source_seed_*/initial_condition.pt"))
    ]
    result, seen = [], set()
    for directory in directories:
        ic_path = directory / "initial_condition.pt"
        baseline_path = directory / "baseline.pt"
        ic_payload = torch.load(ic_path, map_location="cpu", weights_only=False)
        raw_ic = ic_payload.get("initial_condition", ic_payload)
        baseline = torch.load(baseline_path, map_location="cpu", weights_only=False)["run"]
        prefix = baseline["executed_actions"][:planning_start].float().contiguous()
        if prefix.shape != (planning_start, 22):
            raise RuntimeError(f"incomplete source prefix in {baseline_path}: {tuple(prefix.shape)}")
        identity = hashlib.sha256()
        identity.update(file_sha(ic_path).encode())
        identity.update(prefix.numpy().tobytes())
        uid = identity.hexdigest()
        if uid in seen:
            continue
        seen.add(uid)
        seed = int(directory.name.rsplit("_", 1)[-1])
        result.append({
            "index": len(result), "uid": uid, "initial_condition_uid": str(raw_ic["uid"]),
            "seed": seed, "ic": ic_path, "baseline": baseline_path,
            "initial_prefix": prefix,
        })
        if len(result) == limit:
            break
    if len(result) != limit:
        raise RuntimeError(f"requested {limit} independent source contexts, found {len(result)}")
    return result


def worker_command(
    *, mode: str, output: Path, source: dict[str, Any], cfg: argparse.Namespace,
    prefix: Path | None = None, planning_step: int | None = None,
) -> list[str]:
    command = [
        str(PYTHON), str(WORKER), "--mode", mode,
        "--task", "Booster-K1-LongJump-GoalDistance005-Eval-v0",
        "--checkpoint", str(CHECKPOINT), "--output", str(output),
        "--ic", str(source["ic"]), "--seed", str(source["seed"]),
        "--sequence_horizon", str(cfg.horizon), "--startup_warmup_max_steps", "250",
        "--device", cfg.device, "--headless",
    ]
    if prefix is not None:
        command += ["--action_prefix", str(prefix)]
    if planning_step is not None:
        command += ["--planning_step", str(planning_step),
                    "--horizon", str(planning_step + cfg.horizon)]
    else:
        command += ["--horizon", "180"]
    return command


def run_worker(
    *, mode: str, output: Path, source: dict[str, Any], cfg: argparse.Namespace,
    prefix: Path | None = None, planning_step: int | None = None,
) -> dict[str, Any]:
    if not output.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        log = output.with_suffix(".log")
        with log.open("w") as stream:
            done = subprocess.run(
                worker_command(mode=mode, output=output, source=source, cfg=cfg,
                               prefix=prefix, planning_step=planning_step),
                stdout=stream, stderr=subprocess.STDOUT, env=runtime_env(), check=False,
            )
        if done.returncode or not output.is_file():
            tail = log.read_text(errors="replace").splitlines()[-30:]
            raise RuntimeError(f"worker failed ({done.returncode}) {output}: {tail}")
    return torch.load(output, map_location="cpu", weights_only=False)["run"]


def save_prefix(path: Path, actions: torch.Tensor, metadata: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing = torch.load(path, map_location="cpu", weights_only=False)
        if not torch.equal(existing["actions"], actions):
            raise RuntimeError(f"prefix collision at {path}")
    else:
        torch.save({"actions": actions.detach().cpu().contiguous(), "metadata": metadata}, path)
    return path


def action_std() -> torch.Tensor:
    with np.load(FIXED_DATASET, allow_pickle=False) as archive:
        values = torch.from_numpy(archive["action_history"]).float().reshape(-1, 22)
    return values.std(dim=0)


def build_candidates(plan: dict[str, Any], std: torch.Tensor) -> torch.Tensor:
    future = plan["online_nominal_future_actions"].float()
    groups = resolve_joint_groups(list(plan["joint_names_runtime_order"]))
    result = [future]
    for group in ("hip_pitch", "knee_pitch"):
        for sign in (-1, 1):
            candidate, _, _ = build_candidate_action_sequence(
                future, std, groups[group], alpha=0.1, sign=sign,
                intervention_kind="group_scale", temporal_window="full",
                sequence_profile="cosine",
            )
            result.append(candidate)
    return torch.stack(result)


def state_prefix_exact(plan: dict[str, Any], final: dict[str, Any], step: int) -> bool:
    if len(final["executed_actions"]) < step:
        return False
    if not torch.equal(plan["executed_actions"][:step], final["executed_actions"][:step]):
        return False
    return all(
        torch.equal(plan["trajectory"][name][:step + 1], final["trajectory"][name][:step + 1])
        for name in plan["trajectory"]
    )


def choose(
    method: str, source_uid: str, target: float, block: int,
    predicted: np.ndarray, ranker: Any, cfg: argparse.Namespace,
) -> int:
    if method == "nominal":
        return 0
    if method == "random":
        return ranker.stable_hash_index(
            f"{source_uid}:block{block}", target, len(CANDIDATE_NAMES), cfg.random_seed
        )
    return ranker.select_candidate(predicted[:, 0], target)


def item(run: dict[str, Any], target: float) -> dict[str, Any]:
    outcome = run["outcome"]
    return {
        "distance": float(outcome["forward_distance"]),
        "target_error": abs(float(outcome["forward_distance"]) - target),
        "qualified_takeoff": bool(outcome["takeoff_detected"]),
        "landing": bool(outcome["landing_detected"]),
        "stable": bool(outcome["stable_landing"]),
        "fall": bool(outcome["fall"]),
    }


def process_source(
    source: dict[str, Any], cfg: argparse.Namespace, models: Any, ranker: Any,
    std: torch.Tensor, root: Path,
) -> dict[str, Any]:
    source_dir = root / f"source_{source['index']:02d}_{source['uid'][:8]}"
    plan_cache: dict[str, tuple[dict[str, Any], Path]] = {}
    final_cache: dict[str, dict[str, Any]] = {}

    initial_prefix = source["initial_prefix"].clone()
    initial_path = save_prefix(
        source_dir / f"prefixes/initial_{tensor_sha(initial_prefix)[:16]}.pt", initial_prefix,
        {
            "source_uid": source["uid"], "planning_step": cfg.planning_start,
            "source_baseline": str(source["baseline"]),
        },
    )
    plan0_path = source_dir / f"plans/step07_initial_{tensor_sha(initial_prefix)[:16]}.pt"
    plan0 = run_worker(
        mode="online_plan", output=plan0_path, source=source, cfg=cfg,
        prefix=initial_path, planning_step=cfg.planning_start,
    )

    def get_plan(prefix: torch.Tensor, step: int) -> tuple[dict[str, Any], Path]:
        digest = tensor_sha(prefix)
        if digest not in plan_cache:
            path = save_prefix(
                source_dir / f"prefixes/{step:03d}_{digest[:16]}.pt", prefix,
                {"source_uid": source["uid"], "planning_step": step, "sha256": digest},
            )
            output = source_dir / f"plans/step{step:03d}_{digest[:16]}.pt"
            plan_cache[digest] = (
                run_worker(mode="online_plan", output=output, source=source, cfg=cfg,
                           prefix=path, planning_step=step),
                path,
            )
        return plan_cache[digest]

    def execute(prefix: torch.Tensor) -> tuple[dict[str, Any], Path]:
        digest = tensor_sha(prefix)
        if digest not in final_cache:
            path = save_prefix(
                source_dir / f"prefixes/final_{digest[:16]}.pt", prefix,
                {"source_uid": source["uid"], "handoff_step": len(prefix), "sha256": digest},
            )
            output = source_dir / f"episodes/final_{digest[:16]}.pt"
            final_cache[digest] = run_worker(
                mode="prefix_execute", output=output, source=source, cfg=cfg, prefix=path,
            )
        else:
            path = source_dir / f"prefixes/final_{digest[:16]}.pt"
        return final_cache[digest], path

    rows = []
    decision_records = []
    for target in cfg.targets:
        for method in ("nominal", "random", "predictor"):
            prefix = initial_prefix.clone()
            parent_plan = plan0
            selections = []
            records = []
            correction_norms = []
            for block in range(cfg.blocks):
                step = cfg.planning_start + block * cfg.replan_interval
                if block:
                    parent_plan, _ = get_plan(prefix, step)
                candidates = build_candidates(parent_plan, std)
                predicted, per_seed = ranker.predict_candidates(
                    models, parent_plan["planning_state"],
                    parent_plan["planning_past_actions"], candidates,
                    torch.device(cfg.device),
                )
                selected = choose(method, source["uid"], target, block, predicted, ranker, cfg)
                correction_norms.append(float(torch.linalg.vector_norm(
                    candidates[selected, :cfg.replan_interval]
                    - candidates[0, :cfg.replan_interval]
                ).item()))
                prefix = torch.cat([prefix, candidates[selected, :cfg.replan_interval]], dim=0)
                selections.append(selected)
                records.append({
                    "block": block, "planning_step": step, "selected_index": selected,
                    "selected_candidate": CANDIDATE_NAMES[selected],
                    "predicted_distance": predicted[:, 0].tolist(),
                    "prediction_seed_std": np.asarray(per_seed)[:, :, 0].std(axis=0).tolist(),
                    "plan_prefix_exact": bool(parent_plan["action_prefix_exact"]),
                    "plan_file": str(
                        plan0_path if block == 0
                        else source_dir / f"plans/step{step:03d}_{tensor_sha(prefix[:-cfg.replan_interval])[:16]}.pt"
                    ),
                })
            final, prefix_path = execute(prefix)
            exact = bool(final["action_prefix_exact"])
            exact &= state_prefix_exact(plan0, final, cfg.planning_start)
            # Validate every later online planning branch against final execution.
            replay_prefix = initial_prefix.clone()
            for block, selected in enumerate(selections[:-1]):
                plan_for_block = plan0 if block == 0 else get_plan(
                    replay_prefix, cfg.planning_start + block * cfg.replan_interval
                )[0]
                candidates = build_candidates(plan_for_block, std)
                replay_prefix = torch.cat(
                    [replay_prefix, candidates[selected, :cfg.replan_interval]], dim=0
                )
                next_plan = get_plan(
                    replay_prefix, cfg.planning_start + (block + 1) * cfg.replan_interval
                )[0]
                exact &= state_prefix_exact(
                    next_plan, final,
                    cfg.planning_start + (block + 1) * cfg.replan_interval,
                )
            row = {
                "source_uid": source["uid"], "target": float(target), "method": method,
                "selections": selections, "selected_candidates": [CANDIDATE_NAMES[x] for x in selections],
                "replans": records, "prefix_file": str(prefix_path),
                "true_online_prefix_and_state_exact": exact,
                "result": item(final, target),
                "correction_l2_by_block": correction_norms,
                "correction_l2_total": float(sum(correction_norms)),
            }
            rows.append(row)
            decision_records.extend(records)

    return {
        "source": {
            "index": source["index"], "uid": source["uid"],
            "initial_condition_uid": source["initial_condition_uid"],
            "seed": source["seed"], "ic": str(source["ic"]),
            "ic_sha256": file_sha(source["ic"]),
            "baseline": str(source["baseline"]),
            "baseline_sha256": file_sha(source["baseline"]),
            "initial_prefix_sha256": tensor_sha(initial_prefix),
        },
        "initial_plan_file": str(plan0_path),
        "initial_prefix_file": str(initial_path),
        "initial_online_plan_valid": bool(
            plan0["action_prefix_exact"]
            and plan0["online_nominal_generated_from_current_branch_state"]
            and not plan0["mid_episode_state_restore_used"]
            and plan0["online_nominal_future_actions"].shape == (cfg.horizon, 22)
        ),
        "rows": rows,
        "planning_branches": 1 + len(plan_cache),
        "executed_unique_prefixes": len(final_cache),
        "decision_records": decision_records,
    }


def bootstrap(values: np.ndarray, resamples: int, seed: int) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()), "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)), "n": int(len(values))}


def aggregate(results: list[dict[str, Any]], cfg: argparse.Namespace) -> dict[str, Any]:
    rows = [row for result in results for row in result["rows"]]
    by_key = {(row["source_uid"], row["target"], row["method"]): row for row in rows}
    pairs = []
    for uid in sorted({row["source_uid"] for row in rows}):
        for target in cfg.targets:
            entry = {"source_uid": uid, "target": target}
            for method in ("nominal", "random", "predictor"):
                entry[method] = by_key[(uid, target, method)]["result"]
            pairs.append(entry)
    errors = {
        method: np.asarray([row[method]["target_error"] for row in pairs])
        for method in ("nominal", "random", "predictor")
    }
    source_uids = sorted({row["source_uid"] for row in pairs})
    source_errors = {
        method: np.asarray([
            np.mean([row[method]["target_error"] for row in pairs if row["source_uid"] == uid])
            for uid in source_uids
        ]) for method in errors
    }
    improvement = source_errors["nominal"] - source_errors["predictor"]
    random_improvement = source_errors["random"] - source_errors["predictor"]
    ttest = ttest_rel(source_errors["predictor"], source_errors["nominal"]) if len(source_uids) > 1 else None
    signed = (
        wilcoxon(source_errors["predictor"], source_errors["nominal"], zero_method="wilcox")
        if len(source_uids) > 1 and np.any(np.abs(improvement) > 1e-12) else None
    )
    random_ttest = (
        ttest_rel(source_errors["predictor"], source_errors["random"])
        if len(source_uids) > 1 else None
    )
    random_signed = (
        wilcoxon(source_errors["predictor"], source_errors["random"], zero_method="wilcox")
        if len(source_uids) > 1 and np.any(np.abs(random_improvement) > 1e-12) else None
    )
    relative = float(improvement.mean() / source_errors["nominal"].mean())
    improved_fraction = float(np.mean(errors["predictor"] < errors["nominal"] - 1e-12))
    safety_by_method = {}
    for method in ("nominal", "random", "predictor"):
        method_rows = [row[method] for row in pairs]
        safety_by_method[method] = {
            "qualified_takeoff_rate": float(np.mean([row["qualified_takeoff"] for row in method_rows])),
            "landing_rate": float(np.mean([row["landing"] for row in method_rows])),
            "stable_landing_rate": float(np.mean([row["stable"] for row in method_rows])),
            "fall_rate": float(np.mean([row["fall"] for row in method_rows])),
        }
    safety = safety_by_method["predictor"]
    truth = bool(
        all(result["initial_online_plan_valid"] for result in results)
        and all(row["true_online_prefix_and_state_exact"] for row in rows)
    )
    statistical = len(source_uids) >= 20
    statistical_pass = bool(
        statistical
        and errors["predictor"].mean() < errors["nominal"].mean()
        and relative >= PREREGISTERED_GATE["relative_improvement_min"]
        and improved_fraction >= PREREGISTERED_GATE["source_target_improved_fraction_min"]
        and ttest is not None and ttest.pvalue <= PREREGISTERED_GATE["paired_t_pvalue_max"]
        and signed is not None and signed.pvalue <= PREREGISTERED_GATE["wilcoxon_pvalue_max"]
        and safety["landing_rate"] >= PREREGISTERED_GATE["landing_rate_min"]
        and safety["stable_landing_rate"] >= PREREGISTERED_GATE["stable_landing_rate_min"]
        and safety["fall_rate"] <= PREREGISTERED_GATE["fall_rate_max"]
    )
    slopes = {}
    targets = np.asarray(cfg.targets)
    for method in ("nominal", "random", "predictor"):
        per_source = []
        for uid in source_uids:
            distance = np.asarray([
                next(row for row in pairs if row["source_uid"] == uid and row["target"] == target)[method]["distance"]
                for target in cfg.targets
            ])
            per_source.append(float(np.polyfit(targets, distance, 1)[0]))
        slopes[method] = {"mean": float(np.mean(per_source)), "std": float(np.std(per_source)),
                          "positive_fraction": float(np.mean(np.asarray(per_source) > 0))}
    selection_rows = [row for row in rows if row["method"] == "predictor"]
    counts = {name: 0 for name in CANDIDATE_NAMES}
    for row in selection_rows:
        for name in row["selected_candidates"]:
            counts[name] += 1
    return {
        "phase": "12-D-true-online-nominal-multi-source-closed-loop",
        "decision": (
            "PASS" if statistical_pass else "FAIL" if statistical
            else "PASS_TRUTH_GATE" if truth else "FAIL_TRUTH_GATE"
        ),
        "scope": "statistical" if statistical else "single-source truth gate only",
        "independent_sources": len(source_uids), "source_target_pairs": len(pairs),
        "preregistered_gate": PREREGISTERED_GATE,
        "truthfulness": {
            "all_online_plans_and_prefix_state_replays_exact": truth,
            "mid_episode_physx_restore_used": False,
            "nominal_future_source": "frozen PPO rollout from replay-reached current branch state",
        },
        "target_error": {
            method: bootstrap(source_errors[method], cfg.bootstrap_resamples,
                              cfg.bootstrap_seed + index)
            for index, method in enumerate(("nominal", "random", "predictor"))
        },
        "relative_improvement_vs_nominal": relative,
        "source_target_improved_fraction": improved_fraction,
        "paired_tests": {
            "unit": "independent source averaged over targets",
            "predictor_vs_nominal": {
                "mean_improvement": float(improvement.mean()),
                "improvement_ci": bootstrap(
                    improvement, cfg.bootstrap_resamples, cfg.bootstrap_seed + 10
                ),
                "paired_t_pvalue": math.nan if ttest is None else float(ttest.pvalue),
                "wilcoxon_pvalue": math.nan if signed is None else float(signed.pvalue),
            },
            "predictor_vs_random": {
                "mean_improvement": float(random_improvement.mean()),
                "improvement_ci": bootstrap(
                    random_improvement, cfg.bootstrap_resamples, cfg.bootstrap_seed + 11
                ),
                "paired_t_pvalue": math.nan if random_ttest is None else float(random_ttest.pvalue),
                "wilcoxon_pvalue": math.nan if random_signed is None else float(random_signed.pvalue),
            },
        },
        "safety_by_method": safety_by_method,
        "predictor_safety": safety,
        "goal_response_slope": slopes,
        "predictor_candidate_counts": counts,
        "control_cost": {
            "replans_per_episode": cfg.blocks,
            "execute_steps_per_plan": cfg.replan_interval,
            "predictor_nominal_selection_rate": float(
                counts["nominal"] / max(1, sum(counts.values()))
            ),
            "predictor_correction_l2_mean_per_episode": float(np.mean([
                row["correction_l2_total"] for row in selection_rows
            ])),
            "predictor_correction_l2_mean_per_block": float(np.mean([
                value for row in selection_rows for value in row["correction_l2_by_block"]
            ])),
        },
        "rows": pairs,
        "source_reports": results,
        "limitations": [
            "Fresh-process prefix replay is statistically faithful but not real-time deployable latency.",
            "Stable/fall predictor heads are not used for ranking.",
            "Oracle closed-loop evaluation is optional and not part of this default gate.",
        ],
    }


def main() -> None:
    cfg = parse_args()
    if cfg.sources > 1 and not cfg.run_statistical:
        raise SystemExit("--run_statistical is required beyond the one-source truth gate")
    if cfg.blocks != 2 or cfg.replan_interval != 5 or cfg.horizon != 20:
        raise SystemExit("Phase 12-D frozen protocol requires blocks=2, K=5, H=20")
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prereg = output / "preregistered_gate.json"
    frozen = {
        "gate": PREREGISTERED_GATE, "targets": list(cfg.targets), "candidate_names": CANDIDATE_NAMES,
        "planning_start": cfg.planning_start, "K": cfg.replan_interval,
        "blocks": cfg.blocks, "H": cfg.horizon,
        "stable_fall_heads_used": False, "candidate_protocol_frozen": True,
    }
    if prereg.is_file() and json.loads(prereg.read_text()) != json.loads(json.dumps(frozen)):
        raise RuntimeError("existing preregistered gate differs from requested protocol")
    prereg.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")

    sources = discover_sources(cfg.sources, cfg.planning_start)
    ranker = load_module("phase12_d_ranker", RANKER_PATH)
    device = torch.device(cfg.device)
    models = ranker.load_models([Path(path) for path in sorted(glob.glob(str(PREDICTOR_GLOB)))], device)
    std = action_std()
    results = []
    with ThreadPoolExecutor(max_workers=min(cfg.max_parallel, len(sources))) as pool:
        futures = {
            pool.submit(process_source, source, cfg, models, ranker, std,
                        output / "sources"): source for source in sources
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            interim = aggregate(results, cfg)
            (output / "interim_report.json").write_text(
                json.dumps(interim, indent=2, sort_keys=True, allow_nan=True) + "\n"
            )
            print(f"[phase12-d] source {result['source']['uid']} complete", flush=True)
    report = aggregate(results, cfg)
    (output / "final_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(json.dumps({key: report[key] for key in (
        "decision", "independent_sources", "source_target_pairs", "relative_improvement_vs_nominal",
        "source_target_improved_fraction", "predictor_safety", "truthfulness",
    )}, sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
