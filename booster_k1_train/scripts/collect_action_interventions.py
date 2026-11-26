"""Collect no-op-gated paired single-step action interventions from Isaac Sim."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--fixed_dataset", required=True, help="Frozen Phase-4 dataset used only for action std.")
parser.add_argument("--output", required=True)
parser.add_argument("--report", default=None)
parser.add_argument("--source_jumps", type=int, default=2)
parser.add_argument("--max_source_steps", type=int, default=500)
parser.add_argument("--branch_horizon", type=int, default=180)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--alphas", type=float, nargs="+", default=(0.1, 0.25))
parser.add_argument(
    "--joint_groups", nargs="+", default=("hip_pitch", "knee_pitch", "ankle_pitch", "hip_roll_yaw")
)
parser.add_argument("--noop_state_tolerance", type=float, default=1.0e-4)
parser.add_argument("--noop_outcome_tolerance", type=float, default=1.0e-5)
parser.add_argument("--noop_only", action="store_true", help="Run the mandatory clone gate without interventions.")
parser.add_argument("--progress_interval", type=int, default=25)
parser.add_argument("--anchors", type=int, nargs="+", default=(-10, -5, 0))
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import booster_train.tasks  # noqa: F401, E402
from booster_train.tasks.manager_based.beyond_mimic.mdp.branch_rollouts import K1BranchSnapshotter  # noqa: E402
from booster_train.tasks.manager_based.beyond_mimic.mdp.branch_rollouts_core import (  # noqa: E402
    ANCHORS,
    BranchSnapshotRing,
    RingFrame,
    empirical_action_std,
    make_action_delta,
    paired_targets,
    resolve_joint_groups,
    summarize_records,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def actor_mean(policy: Any, obs: Any) -> torch.Tensor:
    """Evaluate the frozen PPO actor mean without mutating predictor history."""
    actor_obs = policy.actor_obs_normalizer(policy.get_actor_obs(obs))
    output = policy.actor(actor_obs)
    return output[..., 0, :] if policy.state_dependent_std else output


def to_scalar(value: torch.Tensor, dtype: type = float) -> Any:
    return dtype(value.reshape(-1)[0].detach().cpu().item())


def branch_outcome(completed: dict[str, torch.Tensor], tracker: Any, ready: bool) -> dict[str, Any]:
    source = completed if ready else {
        "forward_jump_distance": tracker.state.forward_jump_distance,
        "max_com_height": tracker.state.max_com_height,
        "landing_vertical_velocity": tracker.state.landing_vertical_velocity,
        "takeoff_detected": tracker.state.takeoff_detected,
        "landing_detected": tracker.state.landing_detected,
        "stable_landing": tracker.state.stable_landing,
        "fall": tracker.state.fall,
        "success": tracker.state.success,
        "takeoff_step": tracker.state.takeoff_step,
        "landing_step": tracker.state.landing_step,
    }
    takeoff = to_scalar(source["takeoff_detected"], bool)
    landing = to_scalar(source["landing_detected"], bool)
    return {
        "outcome_ready": ready,
        "forward_distance": to_scalar(source["forward_jump_distance"]),
        "max_height": to_scalar(source["max_com_height"]),
        "landing_vz": to_scalar(source["landing_vertical_velocity"]),
        "takeoff_detected": takeoff,
        "landing_detected": landing,
        "takeoff_step": to_scalar(source["takeoff_step"], int),
        "landing_step": to_scalar(source["landing_step"], int),
        "stable_landing": to_scalar(source["stable_landing"], bool),
        "fall": to_scalar(source["fall"], bool),
        "success": to_scalar(source["success"], bool),
        "valid_forward_distance": ready and landing,
        "valid_max_height": ready and takeoff,
        "valid_landing_vz": ready and landing,
    }


def run_branch(
    env: RslRlVecEnvWrapper,
    snapshotter: K1BranchSnapshotter,
    provider: Any,
    policy: Any,
    frame: RingFrame,
    first_action: torch.Tensor,
    horizon: int,
    label: str,
) -> dict[str, Any]:
    print(f"[BRANCH] {label}: restore-start", flush=True)
    snapshotter.restore(frame.snapshot)
    print(f"[BRANCH] {label}: restore-done", flush=True)
    snapshotter.assert_restored(frame.snapshot)
    print(f"[BRANCH] {label}: verify-done", flush=True)
    obs = frame.observation.clone().to(env.device)
    trajectory = {name: [] for name in ("root_pos", "root_vel", "joint_pos", "joint_vel")}
    executed_actions: list[torch.Tensor] = []
    completed: dict[str, torch.Tensor] = {}
    ready = False
    invalid_resample = False
    with torch.inference_mode():
        for step in range(horizon):
            if step % args_cli.progress_interval == 0:
                print(f"[BRANCH] {label}: step={step}/{horizon}", flush=True)
            action = first_action.clone() if step == 0 else actor_mean(policy, obs)
            executed_actions.append(action.detach().cpu())
            obs, _, dones, _ = env.step(action.to(env.device))
            boundaries = provider.update_predictor_boundaries(dones)
            completed = provider.consume_completed_outcomes()
            robot = snapshotter.robot.data
            trajectory["root_pos"].append(robot.root_pos_w.detach().cpu().clone())
            trajectory["root_vel"].append(robot.root_vel_w.detach().cpu().clone())
            trajectory["joint_pos"].append(robot.joint_pos.detach().cpu().clone())
            trajectory["joint_vel"].append(robot.joint_vel.detach().cpu().clone())
            ready = to_scalar(completed["mask"], bool)
            invalid_resample = to_scalar(boundaries["resample_event"], bool) and not ready
            if ready or invalid_resample:
                break
    print(f"[BRANCH] {label}: finished_steps={len(executed_actions)}, outcome_ready={ready}, resample={invalid_resample}", flush=True)
    return {
        "outcome": branch_outcome(completed, snapshotter.tracker, ready),
        "trajectory": {name: torch.cat(values, dim=0) for name, values in trajectory.items()},
        "actions": torch.cat(executed_actions, dim=0),
        "first_action_was_supplied": True,
        "later_actions_replanned_by_policy": len(executed_actions) > 1,
        "invalid_resample": invalid_resample,
    }


def compare_noop(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name in ("root_pos", "root_vel", "joint_pos", "joint_vel"):
        a, b = left["trajectory"][name], right["trajectory"][name]
        length = min(a.shape[0], b.shape[0])
        report[f"{name}_max_difference"] = float((a[:length] - b[:length]).abs().max()) if length else float("inf")
    lo, ro = left["outcome"], right["outcome"]
    report["trajectory_length_difference"] = abs(left["trajectory"]["root_pos"].shape[0] - right["trajectory"]["root_pos"].shape[0])
    report["takeoff_step_difference"] = abs(lo["takeoff_step"] - ro["takeoff_step"])
    report["landing_step_difference"] = abs(lo["landing_step"] - ro["landing_step"])
    for name in ("forward_distance", "max_height", "landing_vz"):
        report[f"{name}_absolute_delta"] = abs(lo[name] - ro[name])
    for name in ("stable_landing", "fall", "success"):
        report[f"{name}_consistent"] = lo[name] == ro[name]
    report["both_outcomes_ready"] = lo["outcome_ready"] and ro["outcome_ready"]
    return report


def noop_passes(report: dict[str, Any]) -> bool:
    state_ok = all(
        report[f"{name}_max_difference"] <= args_cli.noop_state_tolerance
        for name in ("root_pos", "root_vel", "joint_pos", "joint_vel")
    )
    outcome_ok = all(
        report[f"{name}_absolute_delta"] <= args_cli.noop_outcome_tolerance
        for name in ("forward_distance", "max_height", "landing_vz")
    )
    flags_ok = all(report[f"{name}_consistent"] for name in ("stable_landing", "fall", "success"))
    return bool(state_ok and outcome_ok and flags_ok and report["both_outcomes_ready"])


def main() -> None:
    torch.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.seed = args_cli.seed
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    agent_dict = agent_cfg.to_dict()
    if "predictor_data" in agent_dict:
        agent_dict["predictor_data"]["enabled"] = False
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    runner.eval_mode()
    policy = runner.alg.policy
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    provider = env.unwrapped.predictor_data_provider
    provider.initialize_predictor_data()
    snapshotter = K1BranchSnapshotter(env.unwrapped, verbose=True)
    fixed_dataset = torch.load(args_cli.fixed_dataset, map_location="cpu", weights_only=False)
    action_std = empirical_action_std(fixed_dataset).to(env.device)
    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)
    groups = resolve_joint_groups(joint_names)
    unknown = set(args_cli.joint_groups).difference(groups)
    if unknown:
        raise ValueError(f"Unknown joint groups {sorted(unknown)}; available={sorted(groups)}")

    samples: list[dict[str, Any]] = []
    noop_reports: list[dict[str, Any]] = []
    snapshot_uid = 0
    aborted = False
    for source_uid in range(args_cli.source_jumps):
        observations, _ = env.reset()
        provider.initialize_predictor_data()
        ring = BranchSnapshotRing(16)
        state_history: deque[torch.Tensor] = deque(maxlen=16)
        past_actions: deque[torch.Tensor] = deque(maxlen=16)
        found_takeoff = False
        with torch.inference_mode():
            for global_step in range(args_cli.max_source_steps):
                if global_step % args_cli.progress_interval == 0:
                    print(
                        f"[SOURCE] source={source_uid}: step={global_step}/{args_cli.max_source_steps}, ring={len(ring)}",
                        flush=True,
                    )
                frame_data = provider.get_predictor_frame()
                state_history.append(frame_data["state"][0].detach().clone())
                action = actor_mean(policy, observations)
                if len(state_history) == 16 and len(past_actions) == 16:
                    ring.append(
                        RingFrame(
                            snapshot=snapshotter.capture(),
                            state=torch.stack(tuple(state_history)),
                            past_actions=torch.stack(tuple(past_actions)),
                            observation=observations.clone(),
                            boundary_id=to_scalar(frame_data["boundary_id"], int),
                            global_step=global_step,
                        )
                    )
                observations, _, dones, _ = env.step(action)
                boundaries = provider.update_predictor_boundaries(dones)
                provider.consume_completed_outcomes()
                past_actions.append(action[0].detach().clone())
                takeoff = bool(snapshotter.tracker.state.takeoff_event[0].item())
                if takeoff:
                    found_takeoff = True
                    break
                if bool(dones[0].item()) or bool(boundaries["resample_event"][0].item()):
                    ring.clear()
                    state_history.clear()
                    past_actions.clear()

        if not found_takeoff:
            continue
        anchor_frames = ring.anchors(tuple(args_cli.anchors))
        for anchor, ring_frame in anchor_frames.items():
            snapshot_uid += 1
            baseline_action = actor_mean(policy, ring_frame.observation).detach()
            baseline = run_branch(
                env, snapshotter, provider, policy, ring_frame, baseline_action, args_cli.branch_horizon,
                f"source={source_uid}/anchor={anchor}/baseline",
            )
            noop = run_branch(
                env, snapshotter, provider, policy, ring_frame, baseline_action, args_cli.branch_horizon,
                f"source={source_uid}/anchor={anchor}/noop",
            )
            noop_report = compare_noop(baseline, noop)
            noop_report.update({"snapshot_uid": snapshot_uid, "source_segment_uid": source_uid, "anchor": anchor})
            noop_report["passed"] = noop_passes(noop_report)
            noop_reports.append(noop_report)
            if not noop_report["passed"]:
                aborted = True
                break
            if args_cli.noop_only:
                continue

            for group_name in args_cli.joint_groups:
                indices = groups[group_name]
                for alpha in args_cli.alphas:
                    for sign in (-1, 1):
                        delta = make_action_delta(action_std, indices, alpha=alpha, sign=sign)
                        perturbed_action = baseline_action + delta.unsqueeze(0)
                        perturbed = run_branch(
                            env, snapshotter, provider, policy, ring_frame, perturbed_action, args_cli.branch_horizon,
                            f"source={source_uid}/anchor={anchor}/{group_name}/alpha={alpha}/sign={sign:+d}",
                        )
                        record: dict[str, Any] = {
                            "branch_kind": "intervention",
                            "context_state_history": ring_frame.state.detach().cpu(),
                            "context_past_action_history": ring_frame.past_actions.detach().cpu(),
                            "baseline_action": baseline_action[0].detach().cpu(),
                            "action_delta": delta.detach().cpu(),
                            "perturbed_action": perturbed_action[0].detach().cpu(),
                            "anchor_relative_to_takeoff": anchor,
                            "snapshot_uid": snapshot_uid,
                            "source_segment_uid": source_uid,
                            "joint_group": group_name,
                            "joint_indices": torch.tensor(indices, dtype=torch.long),
                            "intervention_sign": sign,
                            "alpha": float(alpha),
                        }
                        record.update(paired_targets(baseline["outcome"], perturbed["outcome"]))
                        for prefix, outcome in (("baseline", baseline["outcome"]), ("perturbed", perturbed["outcome"])):
                            for flag in ("takeoff_detected", "landing_detected", "stable_landing", "fall", "success"):
                                record[f"{prefix}_{flag}"] = outcome[flag]
                        record["intervention_first_step_only"] = bool(
                            torch.equal(perturbed["actions"][0], perturbed_action[0].cpu())
                        )
                        record["next_action_replanned"] = perturbed["later_actions_replanned_by_policy"]
                        samples.append(record)
        if aborted:
            break

    noop_numeric = {
        metric: [row[metric] for row in noop_reports]
        for metric in ("forward_distance_absolute_delta", "max_height_absolute_delta", "landing_vz_absolute_delta")
    }
    noop_summary = {}
    for name, values in noop_numeric.items():
        tensor = torch.tensor(values, dtype=torch.float64)
        noop_summary[f"{name}_mean"] = float(tensor.mean()) if tensor.numel() else float("nan")
        noop_summary[f"{name}_std"] = float(tensor.std(unbiased=False)) if tensor.numel() else float("nan")
    metadata = {
        "task": args_cli.task,
        "checkpoint": str(Path(args_cli.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(args_cli.checkpoint),
        "fixed_dataset": str(Path(args_cli.fixed_dataset).resolve()),
        "fixed_dataset_sha256": file_sha256(args_cli.fixed_dataset),
        "seed": args_cli.seed,
        "source_jumps_requested": args_cli.source_jumps,
        "joint_names_runtime_order": joint_names,
        "joint_groups": groups,
        "action_std": action_std.detach().cpu(),
        "alphas": list(args_cli.alphas),
        "anchors": list(args_cli.anchors),
        "snapshot_schema": snapshotter.schema(),
        "branching_aborted_after_noop_failure": aborted,
        "finite_difference_normalization": "(Y_plus-Y_minus)/(2*alpha), along group direction sigma_a[group]",
    }
    payload = {"samples": samples, "noop_reports": noop_reports, "metadata": metadata}
    output_path = Path(args_cli.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    report = {
        "metadata": {key: value.tolist() if torch.is_tensor(value) else value for key, value in metadata.items()},
        "num_samples": len(samples),
        "noop_summary": noop_summary,
        "noop_reports": noop_reports,
        "grouped_intervention_analysis": summarize_records(samples),
    }
    report_path = Path(args_cli.report) if args_cli.report else output_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("ACTION_INTERVENTION_REPORT=" + json.dumps(report, sort_keys=True, allow_nan=True), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
