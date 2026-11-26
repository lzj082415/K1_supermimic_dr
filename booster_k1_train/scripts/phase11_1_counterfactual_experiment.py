#!/usr/bin/env python3
"""Build, run, resume, and merge the Phase 11.1 counterfactual experiment."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def json_ready(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, dict):
        return {key: json_ready(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(child) for child in value]
    return value


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def save_json(path: str | Path, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_ready(value), indent=2, sort_keys=True, allow_nan=True) + "\n")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_report_passed(report: dict[str, Any]) -> bool:
    return report.get("status") == "counterfactual_sequence_gate_passed" and all(
        report.get(name) is True
        for name in (
            "A_all_fresh_process_noop_exact",
            "B_all_pre_intervention_histories_exact",
            "C_all_post_intervention_trajectories_diverged",
            "D_all_signed_branches_nonzero_delta_distance",
            "E_all_distance_effects_above_noop_noise",
        )
    )


def source_uid(spec: dict[str, Any]) -> str:
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:20]


def build_manifest(cfg: argparse.Namespace) -> None:
    policies = load_json(cfg.policy_catalog)["policies"]
    for policy in policies:
        for key in ("name", "checkpoint", "task", "fixed_dataset"):
            if key not in policy:
                raise ValueError(f"Policy entry missing {key}: {policy}")
            if key in ("checkpoint", "fixed_dataset") and not Path(policy[key]).is_file():
                raise FileNotFoundError(policy[key])
    moderate = [
        ("group_scale", group, alpha)
        for group, alpha in itertools.product(("hip_pitch", "knee_pitch", "ankle_pitch"), (0.1, 0.2, 0.3, 0.5))
    ]
    strong = [
        ("gaussian", group, alpha)
        for group, alpha in itertools.product(("hip_pitch", "knee_pitch", "ankle_pitch", "all"), (1.0, 1.5, 2.0))
    ] + [
        ("dropout", group, alpha)
        for group, alpha in itertools.product(("hip_pitch", "knee_pitch", "ankle_pitch", "all"), (0.5, 1.0))
    ]
    designs = []
    for index in range(cfg.candidate_sources):
        policy = policies[index % len(policies)]
        choose_strong = index % 5 in (3, 4)
        pool = strong if choose_strong else moderate
        kind, group, alpha = pool[(index // len(policies)) % len(pool)]
        window = ("early", "mid", "late", "full")[(index // (len(policies) * 2)) % 4]
        prefix = (0.05, 0.1, 0.2, 0.3)[(index // len(policies)) % 4]
        spec = {
            "policy": policy["name"],
            "checkpoint": str(Path(policy["checkpoint"]).resolve()),
            "task": policy["task"],
            "fixed_dataset": str(Path(policy["fixed_dataset"]).resolve()),
            "seed": cfg.base_seed + index,
            "prefix_action_noise_scale": prefix,
            "joint_group": group,
            "alpha": alpha,
            "intervention_kind": kind,
            "temporal_window": window,
            "anchor_relative_to_baseline_takeoff": cfg.anchor,
            "sequence_horizon": cfg.horizon,
            "sequence_profile": cfg.profile,
        }
        spec["source_uid"] = source_uid(spec)
        spec["output_dir"] = str((Path(cfg.output_root) / "sources" / spec["source_uid"]).resolve())
        designs.append(spec)
    manifest = {
        "phase": "11.1-large-scale-counterfactual-validation",
        "target_valid_sources": cfg.target_valid_sources,
        "candidate_sources": cfg.candidate_sources,
        "trajectories_per_valid_source": 3,
        "strict_noop_gate": True,
        "specs": designs,
    }
    save_json(cfg.output, manifest)
    print(json.dumps({"manifest": str(Path(cfg.output).resolve()), "specs": len(designs)}))


def run_manifest(cfg: argparse.Namespace) -> None:
    manifest = load_json(cfg.manifest)
    specs = [
        spec for index, spec in enumerate(manifest["specs"])
        if index % cfg.shard_count == cfg.shard_index
    ]
    result_path = Path(cfg.results)
    prior = load_json(result_path) if result_path.is_file() else {"results": {}}
    results = prior["results"]
    env = os.environ.copy()
    repo_root = Path(__file__).parents[1]
    package_roots = [repo_root / "source" / "booster_train", repo_root.parent / "booster_assets" / "src"]
    inherited_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([*(str(path.resolve()) for path in package_roots), inherited_pythonpath]).rstrip(os.pathsep)
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONUNBUFFERED"] = "1"
    valid = sum(row.get("status") == "passed" for row in results.values())
    attempts_this_run = 0
    for spec in specs:
        uid = spec["source_uid"]
        if results.get(uid, {}).get("status") == "passed":
            continue
        if cfg.max_valid_sources and valid >= cfg.max_valid_sources:
            break
        if cfg.max_attempts and attempts_this_run >= cfg.max_attempts:
            break
        attempts_this_run += 1
        command = [
            cfg.python, str(Path(__file__).with_name("run_process_isolated_counterfactuals.py")),
            "--checkpoint", spec["checkpoint"],
            "--fixed_dataset", spec["fixed_dataset"],
            "--output_dir", spec["output_dir"],
            "--task", spec["task"],
            "--source_seeds", str(spec["seed"]),
            "--max_valid_sources", "1",
            "--anchor_relative_to_baseline_takeoff", str(spec["anchor_relative_to_baseline_takeoff"]),
            "--joint_group", spec["joint_group"],
            "--alpha", str(spec["alpha"]),
            "--sequence_horizon", str(spec["sequence_horizon"]),
            "--sequence_profile", spec["sequence_profile"],
            "--intervention_kind", spec["intervention_kind"],
            "--temporal_window", spec["temporal_window"],
            "--prefix_action_noise_scale", str(spec["prefix_action_noise_scale"]),
            "--worker_python", cfg.python,
            "--worker_timeout_seconds", str(cfg.worker_timeout_seconds),
            "--headless", "--reuse_existing",
        ]
        print("[phase11.1] " + " ".join(command), flush=True)
        completed = subprocess.run(command, env=env, check=False)
        report_path = Path(spec["output_dir"]) / "phase11_report.json"
        passed = False
        if completed.returncode == 0 and report_path.is_file():
            report = load_json(report_path)
            passed = report.get("status") == "counterfactual_sequence_gate_passed"
        results[uid] = {
            "status": "passed" if passed else "failed",
            "returncode": completed.returncode,
            "report": str(report_path),
            "spec": spec,
        }
        valid += int(passed)
        save_json(result_path, {"manifest": str(Path(cfg.manifest).resolve()), "results": results})
    print(json.dumps({"attempted": len(results), "valid": valid, "result": str(result_path.resolve())}))


def merge_results(cfg: argparse.Namespace) -> None:
    manifest = load_json(cfg.manifest)
    states: dict[str, dict[str, Any]] = {}
    for path in map(Path, cfg.results):
        if path.is_file():
            states.update(load_json(path)["results"])
    samples, accepted = [], []
    coverage = {name: Counter() for name in ("policy", "intervention_kind", "temporal_window", "joint_group", "alpha")}
    for spec in manifest["specs"]:
        uid = spec["source_uid"]
        if states.get(uid, {}).get("status") != "passed":
            continue
        dataset = Path(spec["output_dir"]) / "paired_process_interventions.pt"
        if not dataset.is_file():
            continue
        rows = torch.load(dataset, map_location="cpu", weights_only=False)["samples"]
        if len(rows) != 2 or len({row["split_group_uid"] for row in rows}) != 1:
            continue
        if not all(row.get("candidate_sequence_fully_executed", False) for row in rows):
            continue
        samples.extend(rows)
        accepted.append(spec)
        for key in coverage:
            coverage[key][str(spec[key])] += 1
    groups = {row["split_group_uid"] for row in samples}
    if len(groups) != len(accepted):
        raise RuntimeError("Source-group identity collision detected")
    stable = sum(bool(row["perturbed_outcome"]["stable_landing"]) for row in samples)
    fall = sum(bool(row["perturbed_outcome"]["fall"]) for row in samples)
    unstable = len(samples) - stable - fall
    rates = {
        "stable": stable / max(len(samples), 1),
        "unstable": unstable / max(len(samples), 1),
        "fall": fall / max(len(samples), 1),
    }
    readiness = {
        "source_target_met": len(groups) >= manifest["target_valid_sources"],
        "both_policy_families": len(coverage["policy"]) >= 2,
        "all_temporal_windows": len(coverage["temporal_window"]) == 4,
        "all_intervention_kinds": len(coverage["intervention_kind"]) == 3,
        "classification_supported": stable > 0 and fall > 0 and unstable > 0,
        "target_label_mix_60_20_20": 0.5 <= rates["stable"] <= 0.7 and 0.1 <= rates["unstable"] <= 0.3 and 0.1 <= rates["fall"] <= 0.3,
    }
    output = Path(cfg.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "samples": samples,
        "metadata": {
            "phase": manifest["phase"], "source_groups": len(groups),
            "strict_source_group_split_required": True,
        },
    }, output)
    report = {
        "phase": manifest["phase"], "valid_source_groups": len(groups),
        "samples": len(samples), "trajectories_including_nominal": 3 * len(groups),
        "label_counts": {"stable": stable, "unstable": unstable, "fall": fall},
        "label_rates": rates,
        "coverage": {key: dict(value) for key, value in coverage.items()},
        "readiness": readiness,
        "ready_for_full_validation": all(readiness.values()),
        "dataset": str(output.resolve()),
    }
    save_json(cfg.report, report)
    print(json.dumps(report, sort_keys=True))


def snapshot_results(cfg: argparse.Namespace) -> None:
    """Freeze exactly N strict-PASS source groups without mutating live capture outputs."""
    manifest = load_json(cfg.manifest)
    passed_uids: set[str] = set()
    result_specs: dict[str, dict[str, Any]] = {}
    for path in map(Path, cfg.results):
        if not path.is_file():
            continue
        for uid, row in load_json(path)["results"].items():
            if row.get("status") == "passed":
                passed_uids.add(uid)
                spec = row.get("spec")
                if isinstance(spec, dict) and spec.get("source_uid") == uid:
                    result_specs[uid] = spec

    specs_by_uid = {spec["source_uid"]: spec for spec in manifest["specs"]}
    accepted: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    rejected: dict[str, str] = {}
    for uid in sorted(passed_uids):
        spec = result_specs.get(uid, specs_by_uid.get(uid))
        if spec is None:
            rejected[uid] = "not_in_manifest"
            continue
        source_dir = Path(spec["output_dir"])
        report_path = source_dir / "phase11_report.json"
        dataset_path = source_dir / "paired_process_interventions.pt"
        if not report_path.is_file() or not dataset_path.is_file():
            rejected[uid] = "missing_artifact"
            continue
        report = load_json(report_path)
        if not strict_report_passed(report):
            rejected[uid] = "strict_gate_failed"
            continue
        payload = torch.load(dataset_path, map_location="cpu", weights_only=False)
        rows = payload.get("samples", [])
        groups = {row.get("split_group_uid") for row in rows}
        signs = {int(row.get("intervention_sign", 0)) for row in rows}
        valid = (
            len(rows) == 2
            and len(groups) == 1
            and None not in groups
            and signs == {-1, 1}
            and all(row.get("pre_intervention", {}).get("exact", False) for row in rows)
            and all(row.get("future_actions_known_at_anchor", False) for row in rows)
            and all(row.get("candidate_sequence_fully_executed", False) for row in rows)
        )
        if not valid:
            rejected[uid] = "paired_dataset_invalid"
            continue
        group_uid = next(iter(groups))
        if group_uid in seen_groups:
            rejected[uid] = "source_group_collision"
            continue
        seen_groups.add(group_uid)
        accepted.append({
            "source_uid": uid,
            "split_group_uid": group_uid,
            "spec": spec,
            "report": str(report_path.resolve()),
            "report_sha256": sha256_file(report_path),
            "paired_dataset": str(dataset_path.resolve()),
            "paired_dataset_sha256": sha256_file(dataset_path),
        })
        samples.extend(rows)
        if len(accepted) == cfg.source_count:
            break

    if len(accepted) != cfg.source_count:
        raise RuntimeError(
            f"Requested {cfg.source_count} strict source groups, but only {len(accepted)} were snapshot-ready"
        )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset_output = output_dir / cfg.dataset_name
    torch.save({
        "samples": samples,
        "metadata": {
            "phase": cfg.phase,
            "source_groups": len(accepted),
            "branches": len(samples),
            "strict_source_group_split_required": True,
            "source_uids": [row["source_uid"] for row in accepted],
            "split_group_uids": [row["split_group_uid"] for row in accepted],
        },
    }, dataset_output)
    snapshot = {
        "phase": cfg.phase,
        "intermediate_only": cfg.source_count < 500,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_count": len(accepted),
        "branch_count": len(samples),
        "selection_rule": "lexicographically first strict-PASS source_uid available at snapshot time",
        "strict_gate_fields": ["A", "B", "C", "D", "E"],
        "live_manifest": str(Path(cfg.manifest).resolve()),
        "live_results": [str(Path(path).resolve()) for path in cfg.results],
        "frozen_dataset": str(dataset_output.resolve()),
        "frozen_dataset_sha256": sha256_file(dataset_output),
        "sources": accepted,
        "rejected_before_target": rejected,
    }
    snapshot_path = output_dir / cfg.snapshot_manifest_name
    save_json(snapshot_path, snapshot)
    save_json(output_dir / cfg.source_uid_name, {
        "source_count": len(accepted),
        "source_uids": [row["source_uid"] for row in accepted],
        "split_group_uids": [row["split_group_uid"] for row in accepted],
    })
    coverage = {
        key: dict(Counter(str(row["spec"][key]) for row in accepted))
        for key in ("policy", "intervention_kind", "temporal_window", "joint_group", "alpha")
    }
    stable = sum(bool(row["perturbed_outcome"]["stable_landing"]) for row in samples)
    fall = sum(bool(row["perturbed_outcome"]["fall"]) for row in samples)
    dataset_report = {
        "phase": cfg.phase,
        "valid_source_groups": len(accepted),
        "samples": len(samples),
        "branches_per_group": 2,
        "no_op_in_training_samples": False,
        "label_counts": {"stable": stable, "fall": fall},
        "coverage": coverage,
        "tensor_shapes": {
            "current_state": list(samples[0]["context_state_history"][-1].shape),
            "past_action_history": list(samples[0]["context_action_history"].shape),
            "candidate_future_actions": list(samples[0]["candidate_future_actions"].shape),
        },
        "dataset": str(dataset_output.resolve()),
        "dataset_sha256": snapshot["frozen_dataset_sha256"],
    }
    save_json(output_dir / cfg.dataset_report_name, dataset_report)
    report = {
        "source_groups": len(accepted),
        "branches": len(samples),
        "unique_group_count": len(seen_groups),
        "all_groups_have_two_branches": len(samples) == 2 * len(accepted),
        "dataset_sha256": snapshot["frozen_dataset_sha256"],
        "snapshot_manifest": str(snapshot_path.resolve()),
    }
    validation_path = output_dir / "snapshot_validation.json"
    save_json(validation_path, report)
    for path in (
        dataset_output, snapshot_path, validation_path,
        output_dir / cfg.source_uid_name, output_dir / cfg.dataset_report_name,
    ):
        path.chmod(0o444)
    print(json.dumps(report, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--policy_catalog", required=True)
    build.add_argument("--output_root", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--target_valid_sources", type=int, default=500)
    build.add_argument("--candidate_sources", type=int, default=750)
    build.add_argument("--base_seed", type=int, default=10000)
    build.add_argument("--anchor", type=int, default=-5)
    build.add_argument("--horizon", type=int, default=20)
    build.add_argument("--profile", choices=("constant", "cosine"), default="cosine")
    run = sub.add_parser("run")
    run.add_argument("--manifest", required=True)
    run.add_argument("--results", required=True)
    run.add_argument("--shard_index", type=int, default=0)
    run.add_argument("--shard_count", type=int, default=1)
    run.add_argument("--max_valid_sources", type=int, default=0)
    run.add_argument("--max_attempts", type=int, default=0)
    run.add_argument("--worker_timeout_seconds", type=int, default=900)
    run.add_argument("--python", default=sys.executable)
    merge = sub.add_parser("merge")
    merge.add_argument("--manifest", required=True)
    merge.add_argument("--results", nargs="+", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--report", required=True)
    snapshot = sub.add_parser("snapshot")
    snapshot.add_argument("--manifest", required=True)
    snapshot.add_argument("--results", nargs="+", required=True)
    snapshot.add_argument("--output_dir", required=True)
    snapshot.add_argument("--source_count", type=int, default=315)
    snapshot.add_argument("--phase", default="11.1-intermediate-counterfactual-validation")
    snapshot.add_argument("--dataset_name", default="dataset.pt")
    snapshot.add_argument("--snapshot_manifest_name", default="snapshot_manifest.json")
    snapshot.add_argument("--source_uid_name", default="source_uids.json")
    snapshot.add_argument("--dataset_report_name", default="dataset_report.json")
    return parser.parse_args()


def main() -> None:
    cfg = parse_args()
    if cfg.command == "build":
        build_manifest(cfg)
    elif cfg.command == "run":
        if not 0 <= cfg.shard_index < cfg.shard_count:
            raise ValueError("shard_index must be in [0, shard_count)")
        run_manifest(cfg)
    elif cfg.command == "merge":
        merge_results(cfg)
    else:
        snapshot_results(cfg)


if __name__ == "__main__":
    main()
