"""Orchestrate strict fresh-process counterfactual future-action branches."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import torch


# The orchestrator intentionally does not launch Isaac. Loading the two pure
# tensor files directly avoids booster_train's package-level Isaac/pxr imports;
# only each isolated worker owns an AppLauncher and simulator process.
_MDP_ROOT = Path(__file__).parents[1] / (
    "source/booster_train/booster_train/tasks/manager_based/beyond_mimic/mdp"
)
_PURE_PACKAGE = "phase45bp_pure"
_package = types.ModuleType(_PURE_PACKAGE)
_package.__path__ = [str(_MDP_ROOT)]
sys.modules[_PURE_PACKAGE] = _package
for _name in ("replay_cohorts_core", "process_replay_core"):
    _spec = importlib.util.spec_from_file_location(
        f"{_PURE_PACKAGE}.{_name}", _MDP_ROOT / f"{_name}.py"
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _module
    assert _spec.loader is not None
    _spec.loader.exec_module(_module)
_core = sys.modules[f"{_PURE_PACKAGE}.process_replay_core"]
make_process_pair_record = _core.make_process_pair_record
noop_process_gate = _core.noop_process_gate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--fixed_dataset", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-Play-v0")
parser.add_argument("--source_seeds", type=int, nargs="+", default=(42, 43, 44))
parser.add_argument("--max_valid_sources", type=int, default=1, choices=range(1, 101))
parser.add_argument("--horizon", type=int, default=180)
parser.add_argument("--startup_warmup_max_steps", type=int, default=250)
parser.add_argument("--anchor_relative_to_baseline_takeoff", type=int, default=-5)
parser.add_argument("--joint_group", default="knee_pitch")
parser.add_argument("--alpha", type=float, default=0.1)
parser.add_argument("--sequence_horizon", type=int, default=20)
parser.add_argument("--sequence_profile", choices=("constant", "cosine"), default="cosine")
parser.add_argument("--intervention_kind", choices=("group_scale", "gaussian", "dropout"), default="group_scale")
parser.add_argument("--temporal_window", choices=("full", "early", "mid", "late"), default="full")
parser.add_argument("--prefix_action_noise_scale", type=float, default=0.0)
parser.add_argument("--state_tolerance", type=float, default=0.0)
parser.add_argument("--outcome_tolerance", type=float, default=0.0)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--worker_python", default=sys.executable)
parser.add_argument(
    "--worker_script",
    default=str(Path(__file__).with_name("process_isolated_replay_worker.py")),
)
parser.add_argument("--worker_timeout_seconds", type=int, default=900)
parser.add_argument("--history_length", type=int, default=16)
parser.add_argument("--reuse_existing", action="store_true")
parser.add_argument("--sanitize_runtime_env", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
args = parser.parse_args()


def json_ready(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, dict):
        return {key: json_ready(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(child) for child in value]
    return value


def run_worker(
    output_dir: Path,
    label: str,
    *,
    mode: str,
    seed: int,
    output: Path,
    ic: Path | None = None,
    baseline: Path | None = None,
    intervention_step: int | None = None,
    sign: int | None = None,
) -> dict[str, Any]:
    if args.reuse_existing and output.is_file():
        payload = torch.load(output, map_location="cpu", weights_only=False)
        metadata = payload.get("metadata", {})
        config = metadata.get("intervention_config")
        reusable = (
            metadata.get("mode") == mode
            and metadata.get("seed") == seed
            and metadata.get("checkpoint") == str(Path(args.checkpoint).resolve())
            and (mode == "capture" or metadata.get("prefix_action_noise_scale", 0.0) == args.prefix_action_noise_scale)
        )
        if mode == "intervention":
            reusable = reusable and config is not None and (
                config.get("intervention_step") == intervention_step
                and config.get("anchor_relative_to_baseline_takeoff")
                == args.anchor_relative_to_baseline_takeoff
                and config.get("joint_group") == args.joint_group
                and config.get("alpha") == args.alpha
                and config.get("sign") == sign
                and config.get("sequence_horizon", 1) == args.sequence_horizon
                and config.get("sequence_profile", "constant") == args.sequence_profile
                and config.get("intervention_kind", "group_scale") == args.intervention_kind
                and config.get("temporal_window", "full") == args.temporal_window
            )
        if reusable:
            print(f"[ORCHESTRATOR] reusing verified artifact {output}", flush=True)
            return payload
    command = [
        args.worker_python,
        args.worker_script,
        "--mode", mode,
        "--task", args.task,
        "--checkpoint", args.checkpoint,
        "--output", str(output),
        "--seed", str(seed),
        "--horizon", str(args.horizon),
        "--device", args.device,
        "--startup_warmup_max_steps", str(args.startup_warmup_max_steps),
    ]
    if args.headless:
        command.append("--headless")
    if ic is not None:
        command += ["--ic", str(ic)]
    if baseline is not None:
        command += ["--baseline", str(baseline)]
    if mode in ("baseline", "noop") and args.prefix_action_noise_scale > 0.0:
        command += [
            "--fixed_dataset", args.fixed_dataset,
            "--prefix_action_noise_scale", str(args.prefix_action_noise_scale),
        ]
    if mode == "intervention":
        command += [
            "--fixed_dataset", args.fixed_dataset,
            "--intervention_step", str(intervention_step),
            "--anchor_relative_to_baseline_takeoff", str(args.anchor_relative_to_baseline_takeoff),
            "--joint_group", args.joint_group,
            "--alpha", str(args.alpha),
            "--sign", str(sign),
            "--sequence_horizon", str(args.sequence_horizon),
            "--sequence_profile", args.sequence_profile,
            "--intervention_kind", args.intervention_kind,
            "--temporal_window", args.temporal_window,
            "--prefix_action_noise_scale", str(args.prefix_action_noise_scale),
        ]

    log_path = output_dir / f"{label}.log"
    env = os.environ.copy()
    if args.sanitize_runtime_env:
        env.pop("LD_LIBRARY_PATH", None)
    repo_root = Path(__file__).parents[1]
    python_roots = [repo_root / "source" / "booster_train", repo_root.parent / "booster_assets" / "src"]
    missing_roots = [str(path) for path in python_roots if not path.is_dir()]
    if missing_roots:
        raise RuntimeError(f"Missing runtime package roots: {missing_roots}")
    inherited_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([*(str(path) for path in python_roots), inherited_pythonpath]).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    print(f"[ORCHESTRATOR] starting {label}: {' '.join(command)}", flush=True)
    with log_path.open("w") as log:
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=args.worker_timeout_seconds,
            check=False,
        )
    if result.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(f"worker {label} failed with code {result.returncode}\n{tail}")
    if not output.is_file():
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(
            f"worker {label} exited without creating {output}; likely native simulator failure\n{tail}"
        )
    return torch.load(output, map_location="cpu", weights_only=False)


def validate_scope() -> None:
    if args.sequence_horizon < 1:
        raise ValueError("sequence_horizon must be positive")
    if args.alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if len(args.source_seeds) < args.max_valid_sources:
        raise ValueError("Provide at least max_valid_sources candidate seeds")


def main() -> None:
    validate_scope()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_reports = []
    samples = []
    for candidate_index, seed in enumerate(args.source_seeds):
        if len([row for row in source_reports if row["source_valid"]]) >= args.max_valid_sources:
            break
        source_dir = output_dir / f"source_seed_{seed}"
        source_dir.mkdir(parents=True, exist_ok=True)
        ic_path = source_dir / "initial_condition.pt"
        baseline_path = source_dir / "baseline.pt"
        noop_path = source_dir / "noop.pt"

        capture = run_worker(source_dir, "capture", mode="capture", seed=seed, output=ic_path)
        ic_uid = capture["metadata"]["initial_condition_uid"]
        report: dict[str, Any] = {
            "candidate_index": candidate_index,
            "seed": seed,
            "initial_condition_uid": ic_uid,
            "source_valid": False,
            "invalid_reasons": [],
        }
        report["source_condition_uid"] = f"{ic_uid}:seed={seed}:prefix={args.prefix_action_noise_scale}"

        baseline_payload = run_worker(
            source_dir, "baseline", mode="baseline", seed=seed, output=baseline_path, ic=ic_path
        )
        baseline = baseline_payload["run"]
        report["baseline_process_run_uid"] = baseline_payload["metadata"]["process_run_uid"]
        report["baseline_outcome"] = baseline["outcome"]
        if not baseline["outcome"]["takeoff_detected"]:
            report["invalid_reasons"].append("baseline_takeoff_not_detected")
        if baseline["invalid_resample"]:
            report["invalid_reasons"].append("baseline_crossed_motion_resample")
        if baseline["terminated_before_outcome"]:
            report["invalid_reasons"].append(
                f"baseline_{baseline['first_boundary_kind']}_at_step_{baseline['first_boundary_step']}"
            )
        if report["invalid_reasons"]:
            source_reports.append(report)
            continue

        noop_payload = run_worker(
            source_dir, "noop", mode="noop", seed=seed, output=noop_path, ic=ic_path
        )
        noop = noop_payload["run"]
        noop_gate = noop_process_gate(
            baseline, noop,
            state_tolerance=args.state_tolerance,
            outcome_tolerance=args.outcome_tolerance,
        )
        report["noop_process_run_uid"] = noop_payload["metadata"]["process_run_uid"]
        report["noop_gate"] = noop_gate
        report["noop_outcome"] = noop["outcome"]
        if not noop_gate["passed"]:
            report["invalid_reasons"].append("fresh_process_noop_gate_failed")
            source_reports.append(report)
            continue

        intervention_step = (
            int(baseline["outcome"]["takeoff_step"])
            + args.anchor_relative_to_baseline_takeoff
        )
        report["baseline_takeoff_step"] = baseline["outcome"]["takeoff_step"]
        report["intervention_step"] = intervention_step
        report["available_pre_anchor_steps"] = intervention_step

        branches = {}
        for sign, name in ((1, "plus"), (-1, "minus")):
            branch_path = source_dir / f"{name}.pt"
            payload = run_worker(
                source_dir, name, mode="intervention", seed=seed, output=branch_path,
                ic=ic_path, baseline=baseline_path, intervention_step=intervention_step, sign=sign,
            )
            branch = payload["run"]
            branches[name] = {"payload": payload, "run": branch}
            executed_sequence_steps = min(
                max(int(branch.get("steps", intervention_step)) - intervention_step, 0),
                args.sequence_horizon,
            )
            branch_valid = bool(
                branch["pre_intervention"]["passed"]
                and branch["post_intervention"]["nonzero_trajectory_divergence"]
                and not branch["invalid_resample"]
                and not branch["terminated_before_outcome"]
                and branch.get("future_actions_known_at_anchor", False)
                and executed_sequence_steps == args.sequence_horizon
            )
            report[f"{name}_branch"] = {
                "process_run_uid": payload["metadata"]["process_run_uid"],
                "pre_intervention": branch["pre_intervention"],
                "post_intervention": branch["post_intervention"],
                "outcome": branch["outcome"],
                "candidate_sequence_executed_steps": executed_sequence_steps,
                "candidate_sequence_fully_executed": executed_sequence_steps == args.sequence_horizon,
                "branch_valid": branch_valid,
            }
            if not branch_valid:
                report["invalid_reasons"].append(f"{name}_branch_gate_failed")

        if not report["invalid_reasons"]:
            baseline_uid = baseline_payload["metadata"]["process_run_uid"]
            joint_indices = branches["plus"]["run"]["joint_indices"]
            for sign, name in ((1, "plus"), (-1, "minus")):
                payload = branches[name]["payload"]
                samples.append(make_process_pair_record(
                    baseline, payload["run"],
                    source_ic_uid=ic_uid,
                    baseline_process_run_uid=baseline_uid,
                    counterfactual_process_run_uid=payload["metadata"]["process_run_uid"],
                    anchor_relative_to_baseline_takeoff=args.anchor_relative_to_baseline_takeoff,
                    intervention_step=intervention_step,
                    joint_group=args.joint_group,
                    joint_indices=joint_indices,
                    alpha=args.alpha,
                    sign=sign,
                ))
            report["source_valid"] = True

        noop_distance = float(noop["outcome"]["forward_distance"] - baseline["outcome"]["forward_distance"])
        report["noop_delta_forward_distance"] = noop_distance
        for name in ("plus", "minus"):
            if name in branches:
                delta = float(
                    branches[name]["run"]["outcome"]["forward_distance"]
                    - baseline["outcome"]["forward_distance"]
                )
                report[f"{name}_delta_forward_distance"] = delta
                report[f"{name}_distance_effect_above_noop"] = (
                    abs(delta) > abs(noop_distance) + args.outcome_tolerance
                )
        source_reports.append(report)

    valid_reports = [row for row in source_reports if row["source_valid"]]
    all_noop_exact = bool(valid_reports) and all(row["noop_gate"]["exact"] for row in valid_reports)
    all_prefix_exact = bool(valid_reports) and all(
        row[f"{name}_branch"]["pre_intervention"]["exact"]
        for row in valid_reports for name in ("plus", "minus")
    )
    all_post_diverged = bool(valid_reports) and all(
        row[f"{name}_branch"]["post_intervention"]["nonzero_trajectory_divergence"]
        for row in valid_reports for name in ("plus", "minus")
    )
    nonzero_distance = [
        abs(row[f"{name}_delta_forward_distance"]) > 0.0
        for row in valid_reports for name in ("plus", "minus")
    ]
    above_noop = [
        row[f"{name}_distance_effect_above_noop"]
        for row in valid_reports for name in ("plus", "minus")
    ]
    summary = {
        "phase": "11-counterfactual-future-actions",
        "status": (
            "counterfactual_sequence_gate_passed"
            if len(valid_reports) == args.max_valid_sources and all_noop_exact
            and all_prefix_exact and all_post_diverged
            and bool(nonzero_distance) and all(nonzero_distance)
            and bool(above_noop) and all(above_noop)
            else "counterfactual_sequence_gate_failed"
        ),
        "scope": {
            "requested_valid_sources": args.max_valid_sources,
            "candidate_seeds": args.source_seeds,
            "anchor_relative_to_baseline_takeoff": args.anchor_relative_to_baseline_takeoff,
            "joint_group": args.joint_group,
            "alpha": args.alpha,
            "sequence_horizon": args.sequence_horizon,
            "sequence_profile": args.sequence_profile,
            "intervention_kind": args.intervention_kind,
            "temporal_window": args.temporal_window,
            "prefix_action_noise_scale": args.prefix_action_noise_scale,
            "signs": [1, -1],
            "process_isolation": "one fresh Isaac process with num_envs=1 per run",
        },
        "num_valid_sources": len(valid_reports),
        "num_paired_samples": len(samples),
        "A_all_fresh_process_noop_exact": all_noop_exact,
        "B_all_pre_intervention_histories_exact": all_prefix_exact,
        "C_all_post_intervention_trajectories_diverged": all_post_diverged,
        "D_all_signed_branches_nonzero_delta_distance": bool(nonzero_distance) and all(nonzero_distance),
        "E_all_distance_effects_above_noop_noise": bool(above_noop) and all(above_noop),
        "F_delta_takeoff_steps": [sample["delta_takeoff_step"] for sample in samples],
        "G_stability_and_fall_changes": [
            {
                "source_initial_condition_uid": sample["source_initial_condition_uid"],
                "sign": sample["intervention_sign"],
                "stable_landing_changed": (
                    sample["baseline_outcome"]["stable_landing"]
                    != sample["perturbed_outcome"]["stable_landing"]
                ),
                "fall_changed": sample["baseline_outcome"]["fall"] != sample["perturbed_outcome"]["fall"],
            }
            for sample in samples
        ],
        "source_reports": source_reports,
        "parallel_gate_B_C": {
            "status": "retained_as_nonblocking_engineering_issue",
            "previous_audit": "outputs/phase45br/replay_audit.json",
        },
        "stopped_before": [
            "Predictor to PPO integration",
            "action gradient optimization",
            "Curriculum",
            "expanded anchors/alphas/joint groups beyond this run",
        ],
    }
    payload = {
        "samples": samples,
        "source_reports": source_reports,
        "metadata": summary["scope"],
        "split_rule": "all +/- branches sharing source IC and baseline_process_run_uid use split_group_uid",
    }
    torch.save(payload, output_dir / "paired_process_interventions.pt")
    report_text = json.dumps(json_ready(summary), indent=2, sort_keys=True, allow_nan=True) + "\n"
    # Retain the legacy filename for compatibility with Phase 4.5B tooling while
    # exposing a phase-specific report name for new experiments.
    (output_dir / "phase45bp_report.json").write_text(report_text)
    (output_dir / "phase11_report.json").write_text(report_text)
    print("PROCESS_ISOLATED_REPORT=" + json.dumps(json_ready(summary), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
