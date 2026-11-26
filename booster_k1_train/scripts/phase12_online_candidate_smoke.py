#!/usr/bin/env python3
"""Phase 12-B one-source online-generated candidate ranking smoke test.

The ranking manifest is frozen before the evaluation code reads any candidate
outcomes.  All non-nominal candidates are then executed in independent fresh
Isaac/PhysX processes from the same reset-boundary initial condition.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/zxq/miniconda3/envs/lzj-isaac_lab/bin/python")
WORKER = ROOT / "scripts/process_isolated_replay_worker.py"
DISCOVERY = ROOT / "scripts/run_process_isolated_counterfactuals.py"
RANKER = ROOT / "scripts/phase12_candidate_ranking.py"
CORE_ROOT = ROOT / "source/booster_train/booster_train/tasks/manager_based/beyond_mimic/mdp"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_core():
    package_name = "phase12_b_pure"
    package = types.ModuleType(package_name)
    package.__path__ = [str(CORE_ROOT)]
    sys.modules[package_name] = package
    return load_module(f"{package_name}.branch_rollouts_core", CORE_ROOT / "branch_rollouts_core.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "logs/rsl_rl/strict_goal_phase8_005/2026-08-24_13-36-43_phase8_005/model_1998.pt"),
    )
    parser.add_argument(
        "--fixed_dataset",
        default=str(ROOT / "outputs/phase10_b_future_outcome_dataset/shards/phase8_1_nominal.npz"),
    )
    parser.add_argument("--task", default="Booster-K1-LongJump-GoalDistance005-Eval-v0")
    parser.add_argument("--output_dir", default=str(ROOT / "outputs/phase12_b_online_smoke"))
    parser.add_argument("--source_seeds", nargs="+", type=int, default=tuple(range(25001, 25011)))
    parser.add_argument("--targets", nargs="+", type=float, default=(0.03, 0.05, 0.07))
    parser.add_argument("--alphas", nargs="+", type=float, default=(0.1, 0.2))
    parser.add_argument("--windows", nargs="+", choices=("mid", "full"), default=("mid", "full"))
    parser.add_argument("--groups", nargs="+", choices=("hip_pitch", "knee_pitch"), default=("hip_pitch", "knee_pitch"))
    parser.add_argument("--anchor", type=int, default=-5)
    parser.add_argument("--sequence_horizon", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=180)
    parser.add_argument("--max_parallel", type=int, default=2)
    parser.add_argument("--prefix_action_noise_scale", type=float, default=0.0)
    parser.add_argument("--worker_timeout_seconds", type=int, default=900)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--phase11_dataset", default=str(ROOT / "outputs/phase11_2_final_500/final_dataset.pt")
    )
    parser.add_argument(
        "--checkpoint_glob",
        default=str(ROOT / "outputs/phase11_2_final_500/validation/state_future_action/seed_*/best.pt"),
    )
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(child) for child in value]
    return value


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    roots = [ROOT / "source/booster_train", ROOT.parent / "booster_assets/src"]
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(path.resolve()) for path in roots), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def candidate_specs(groups: tuple[str, ...], windows: tuple[str, ...], alphas: tuple[float, ...]) -> list[dict[str, Any]]:
    specs = [{"name": "nominal", "nominal": True}]
    for window in windows:
        for group in groups:
            for alpha in alphas:
                for sign in (-1, 1):
                    specs.append({
                        "name": f"{group}_{window}_a{alpha:g}_{'plus' if sign > 0 else 'minus'}",
                        "nominal": False,
                        "joint_group": group,
                        "temporal_window": window,
                        "alpha": float(alpha),
                        "sign": int(sign),
                    })
    return specs


def discover_source(cfg: argparse.Namespace, output: Path) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    discovery = output / "discovery"
    command = [
        str(PYTHON), str(DISCOVERY), "--checkpoint", cfg.checkpoint,
        "--fixed_dataset", cfg.fixed_dataset, "--output_dir", str(discovery),
        "--task", cfg.task, "--source_seeds", *(str(seed) for seed in cfg.source_seeds),
        "--max_valid_sources", "1", "--horizon", str(cfg.horizon),
        "--anchor_relative_to_baseline_takeoff", str(cfg.anchor),
        "--joint_group", "hip_pitch", "--alpha", str(cfg.alphas[0]),
        "--sequence_horizon", str(cfg.sequence_horizon), "--sequence_profile", "cosine",
        "--intervention_kind", "group_scale", "--temporal_window", cfg.windows[0],
        "--prefix_action_noise_scale", str(cfg.prefix_action_noise_scale), "--worker_python", str(PYTHON),
        "--worker_timeout_seconds", str(cfg.worker_timeout_seconds), "--headless", "--reuse_existing",
    ]
    log = output / "discovery.log"
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=runtime_env(), check=False)
    if result.returncode != 0:
        raise RuntimeError("source discovery failed\n" + "\n".join(log.read_text(errors="replace").splitlines()[-50:]))
    report = json.loads((discovery / "phase11_report.json").read_text())
    valid = [row for row in report["source_reports"] if row["source_valid"]]
    if len(valid) != 1:
        raise RuntimeError(f"expected one strict source, got {len(valid)}")
    seed = int(valid[0]["seed"])
    source_dir = discovery / f"source_seed_{seed}"
    pair = torch.load(discovery / "paired_process_interventions.pt", map_location="cpu", weights_only=False)
    return source_dir, pair["samples"], valid[0]


def build_candidates(cfg: argparse.Namespace, source_dir: Path, probe_rows: list[dict[str, Any]]):
    core = load_core()
    baseline = torch.load(source_dir / "baseline.pt", map_location="cpu", weights_only=False)["run"]
    names = baseline["joint_names_runtime_order"]
    groups = core.resolve_joint_groups(names)
    with np.load(cfg.fixed_dataset, allow_pickle=False) as archive:
        action_std = torch.from_numpy(archive["action_history"]).float().reshape(-1, len(names)).std(dim=0)
    specs = candidate_specs(tuple(cfg.groups), tuple(cfg.windows), tuple(cfg.alphas))
    nominal = probe_rows[0]["nominal_future_actions"].float()
    tensors = [nominal]
    for spec in specs[1:]:
        candidate, _, _ = core.build_candidate_action_sequence(
            nominal, action_std, groups[spec["joint_group"]], alpha=spec["alpha"], sign=spec["sign"],
            intervention_kind="group_scale", temporal_window=spec["temporal_window"],
            sequence_profile="cosine",
        )
        tensors.append(candidate)
    # The discovery pair is the first generated +/- pair. This equality gate
    # verifies that offline generation exactly matches worker-side generation.
    lookup = {int(row["intervention_sign"]): row["candidate_future_actions"] for row in probe_rows}
    expected_minus, expected_plus = tensors[1], tensors[2]
    if not torch.equal(expected_minus, lookup[-1]) or not torch.equal(expected_plus, lookup[1]):
        raise RuntimeError("offline candidate generation does not match the fresh-process worker")
    return specs, torch.stack(tensors), baseline, action_std


def freeze_ranking(cfg: argparse.Namespace, output: Path, probe_rows: list[dict[str, Any]], specs, futures):
    state = probe_rows[0]["context_state_history"][-1].float()
    past = probe_rows[0]["context_action_history"].float()
    tensor_path = output / "frozen_candidate_inputs.pt"
    manifest_path = output / "frozen_ranking_manifest.json"
    if tensor_path.is_file() and manifest_path.is_file():
        frozen = torch.load(tensor_path, map_location="cpu", weights_only=False)
        if (
            frozen["specs"] != specs
            or not torch.equal(frozen["state"], state)
            or not torch.equal(frozen["past"], past)
            or not torch.equal(frozen["futures"], futures)
        ):
            raise RuntimeError("existing frozen ranking inputs do not match the discovered source")
        manifest = json.loads(manifest_path.read_text())
        if manifest["candidate_input_sha256"] != sha256(tensor_path):
            raise RuntimeError("existing frozen candidate input SHA-256 mismatch")
        return manifest

    ranker = load_module("phase12_ranker_online", RANKER)
    import glob
    paths = [Path(path) for path in sorted(glob.glob(cfg.checkpoint_glob))]
    device = torch.device(cfg.device)
    models = ranker.load_models(paths, device)
    state = probe_rows[0]["context_state_history"][-1].float()
    past = probe_rows[0]["context_action_history"].float()
    predicted, per_seed = ranker.predict_candidates(models, state, past, futures, device)
    selections = {
        str(target): {
            "target_distance": float(target),
            "predictor_index": ranker.select_candidate(predicted[:, 0], target),
            "predictor_candidate": specs[ranker.select_candidate(predicted[:, 0], target)]["name"],
        }
        for target in cfg.targets
    }
    tensor_path = output / "frozen_candidate_inputs.pt"
    torch.save({"state": state, "past": past, "futures": futures, "specs": specs}, tensor_path)
    manifest = {
        "phase": "12-B-online-generated-candidate-ranking",
        "protocol": "ranking frozen before evaluation outcome loading",
        "outcomes_used_for_ranking": False,
        "selection_score": "abs(predicted_forward_distance-target_distance)",
        "stable_fall_predictions_used": False,
        "candidate_input_sha256": sha256(tensor_path),
        "predictor_checkpoints": [{"path": str(path.resolve()), "sha256": sha256(path)} for path in paths],
        "predicted_outcomes_ensemble": predicted.tolist(),
        "predicted_outcomes_per_seed": per_seed.tolist(),
        "candidate_names": [spec["name"] for spec in specs],
        "selections": selections,
    }
    manifest_path = output / "frozen_ranking_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tensor_path.chmod(0o444)
    manifest_path.chmod(0o444)
    return manifest


def branch_command(cfg: argparse.Namespace, source_dir: Path, spec: dict[str, Any], output: Path, intervention_step: int, seed: int):
    return [
        str(PYTHON), str(WORKER), "--mode", "intervention", "--task", cfg.task,
        "--checkpoint", cfg.checkpoint, "--output", str(output), "--seed", str(seed),
        "--horizon", str(cfg.horizon), "--device", cfg.device, "--startup_warmup_max_steps", "250",
        "--ic", str(source_dir / "initial_condition.pt"), "--baseline", str(source_dir / "baseline.pt"),
        "--fixed_dataset", cfg.fixed_dataset, "--intervention_step", str(intervention_step),
        "--anchor_relative_to_baseline_takeoff", str(cfg.anchor), "--joint_group", spec["joint_group"],
        "--alpha", str(spec["alpha"]), "--sign", str(spec["sign"]),
        "--sequence_horizon", str(cfg.sequence_horizon), "--sequence_profile", "cosine",
        "--intervention_kind", "group_scale", "--temporal_window", spec["temporal_window"],
        "--prefix_action_noise_scale", str(cfg.prefix_action_noise_scale), "--headless",
    ]


def execute_one(cfg, source_dir, spec, index, output, intervention_step, seed):
    branch_path = output / "branches" / f"{index:02d}_{spec['name']}.pt"
    log_path = branch_path.with_suffix(".log")
    branch_path.parent.mkdir(parents=True, exist_ok=True)
    command = branch_command(cfg, source_dir, spec, branch_path, intervention_step, seed)
    with log_path.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=runtime_env(), check=False,
                                timeout=cfg.worker_timeout_seconds)
    if result.returncode != 0:
        raise RuntimeError(f"{spec['name']} failed\n" + "\n".join(log_path.read_text(errors="replace").splitlines()[-40:]))
    return index, torch.load(branch_path, map_location="cpu", weights_only=False)["run"]


def execute_candidates(cfg, output, source_dir, source_report, specs, futures, baseline):
    actual: dict[int, dict[str, Any]] = {0: baseline}
    # Reuse the discovery pair only as evaluated outcomes after ranking is frozen.
    for index, spec in enumerate(specs[1:3], start=1):
        name = "minus.pt" if spec["sign"] < 0 else "plus.pt"
        actual[index] = torch.load(source_dir / name, map_location="cpu", weights_only=False)["run"]
    pending = [(index, spec) for index, spec in enumerate(specs) if index >= 3]
    with ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
        jobs = {
            pool.submit(execute_one, cfg, source_dir, spec, index, output,
                        int(source_report["intervention_step"]), int(source_report["seed"])): index
            for index, spec in pending
        }
        for future in as_completed(jobs):
            index, run = future.result()
            actual[index] = run
            print(f"[phase12-b] completed {index + 1}/{len(specs)} {specs[index]['name']}", flush=True)
    gates = []
    for index, spec in enumerate(specs):
        run = actual[index]
        if index == 0:
            gates.append(not run["invalid_resample"] and not run["terminated_before_outcome"])
            continue
        executed_steps = min(max(int(run["steps"]) - int(run["intervention_step"]), 0), cfg.sequence_horizon)
        gates.append(bool(
            run["pre_intervention"]["passed"] and not run["invalid_resample"]
            and not run["terminated_before_outcome"] and executed_steps == cfg.sequence_horizon
            and torch.equal(run["candidate_future_actions"], futures[index])
        ))
    if not all(gates):
        raise RuntimeError(f"candidate execution gates failed: {[i for i, ok in enumerate(gates) if not ok]}")
    return actual


def evaluate(cfg, specs, frozen, actual, unseen_source: bool):
    ranker = load_module("phase12_ranker_eval", RANKER)
    distances = np.asarray([float(actual[index]["outcome"]["forward_distance"]) for index in range(len(specs))])
    rows = []
    for target in cfg.targets:
        predictor_index = int(frozen["selections"][str(target)]["predictor_index"])
        oracle_index = ranker.select_candidate(distances, target)
        random_index = ranker.stable_hash_index("phase12-b-new-source", target, len(specs), 12012)
        error = np.abs(distances - target)
        rows.append({
            "target_distance": float(target), "predictor_index": predictor_index,
            "predictor_candidate": specs[predictor_index]["name"], "oracle_index": oracle_index,
            "oracle_candidate": specs[oracle_index]["name"], "random_index": random_index,
            "random_candidate": specs[random_index]["name"], "nominal_error": float(error[0]),
            "predictor_error": float(error[predictor_index]), "random_error": float(error[random_index]),
            "oracle_error": float(error[oracle_index]), "oracle_regret": float(error[predictor_index] - error[oracle_index]),
            "nominal_outcome": actual[0]["outcome"],
            "predictor_outcome": actual[predictor_index]["outcome"],
            "random_outcome": actual[random_index]["outcome"],
            "oracle_outcome": actual[oracle_index]["outcome"],
        })
    mean_nominal = float(np.mean([row["nominal_error"] for row in rows]))
    mean_predictor = float(np.mean([row["predictor_error"] for row in rows]))
    improved = sum(row["predictor_error"] < row["nominal_error"] - 1e-12 for row in rows)
    safe = all(not row["predictor_outcome"]["fall"] for row in rows)
    passed = bool(unseen_source and mean_predictor < mean_nominal and improved >= 2 and safe)
    return {
        "decision": "PASS" if passed else "FAIL",
        "scope": "one independent source smoke test; not statistical evidence and not receding-horizon control",
        "new_source_not_in_phase11": unseen_source,
        "targets": rows, "mean_nominal_error": mean_nominal,
        "mean_predictor_error": mean_predictor,
        "mean_improvement": mean_nominal - mean_predictor,
        "target_improved_count": improved, "target_count": len(rows),
        "selected_candidates_no_fall": safe,
        "mean_oracle_regret": float(np.mean([row["oracle_regret"] for row in rows])),
    }


def main() -> None:
    cfg = parse_args()
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source_dir, probe_rows, source_report = discover_source(cfg, output)
    phase11 = torch.load(cfg.phase11_dataset, map_location="cpu", weights_only=False)
    def anchor_digest(state: torch.Tensor, past: torch.Tensor) -> str:
        digest = hashlib.sha256()
        digest.update(state.detach().cpu().contiguous().numpy().tobytes())
        digest.update(past.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
    current_digest = anchor_digest(
        probe_rows[0]["context_state_history"][-1], probe_rows[0]["context_action_history"]
    )
    prior_digests = {
        anchor_digest(row["context_state_history"][-1], row["context_action_history"])
        for row in phase11["samples"]
    }
    unseen = current_digest not in prior_digests
    if not unseen:
        raise RuntimeError("discovered intervention-anchor context already exists in Phase 11.2")
    specs, futures, baseline, _ = build_candidates(cfg, source_dir, probe_rows)
    frozen = freeze_ranking(cfg, output, probe_rows, specs, futures)
    print("[phase12-b] ranking frozen before evaluation outcome loading", flush=True)
    actual = execute_candidates(cfg, output, source_dir, source_report, specs, futures, baseline)
    report = evaluate(cfg, specs, frozen, actual, unseen)
    report.update({
        "candidate_count": len(specs), "source_seed": int(source_report["seed"]),
        "source_initial_condition_uid": source_report["initial_condition_uid"],
        "source_anchor_context_sha256": current_digest,
        "prefix_action_noise_scale": cfg.prefix_action_noise_scale,
        "all_pre_intervention_exact": True, "all_candidate_sequences_exact": True,
        "ranking_manifest": str((output / "frozen_ranking_manifest.json").resolve()),
    })
    (output / "online_smoke_report.json").write_text(
        json.dumps(json_ready(report), indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(json.dumps(json_ready(report), sort_keys=True, allow_nan=True))


if __name__ == "__main__":
    main()
