#!/usr/bin/env python3
"""Counterfactual goal-sensitivity audit for a frozen goal-conditioned PPO actor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-GoalMulti005-Eval025-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output_dir", default="outputs/phase10_a_goal_sensitivity")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--min_goal", type=float, default=0.0)
parser.add_argument("--max_goal", type=float, default=0.05)
parser.add_argument("--grid_points", type=int, default=11)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.num_envs < 1 or args_cli.steps < 1:
    parser.error("--num_envs and --steps must be positive")
if args_cli.grid_points < 3:
    parser.error("--grid_points must be at least 3")
if args_cli.min_goal >= args_cli.max_goal:
    parser.error("--min_goal must be smaller than --max_goal")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rsl_rl.runners import OnPolicyRunner

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import booster_train.tasks  # noqa: F401
from booster_train.tasks.manager_based.beyond_mimic.mdp.jump_outcomes import JumpOutcomeTracker


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def observation_term_slice(env: object, group: str, term_name: str) -> slice:
    manager = env.observation_manager
    names = manager.active_terms[group]
    dims = manager.group_obs_term_dim[group]
    if term_name not in names:
        raise KeyError(f"Observation term {group}/{term_name} is not active: {names}")
    if any(len(dim) != 1 for dim in dims):
        raise ValueError(f"Expected flat {group} observation terms, got {dims}")
    index = names.index(term_name)
    start = sum(dim[0] for dim in dims[:index])
    return slice(start, start + dims[index][0])


def actor_action_and_latent(policy: object, observations: object) -> tuple[torch.Tensor, torch.Tensor]:
    policy_groups = policy.obs_groups["policy"]
    if len(policy_groups) == 1:
        actor_obs = observations[policy_groups[0]]
    else:
        actor_obs = torch.cat([observations[group] for group in policy_groups], dim=-1)
    actor_obs = policy.actor_obs_normalizer(actor_obs)
    actor_layers = list(policy.actor)
    latent = actor_obs
    for layer in actor_layers[:-1]:
        latent = layer(latent)
    output = actor_layers[-1](latent)
    action = output[..., 0, :] if policy.state_dependent_std else output
    return action, latent


def counterfactual_observation(
    observations: object,
    target_slice: slice,
    physical_goal: float,
    distance_scale: float,
) -> object:
    counterfactual = observations.clone()
    policy_obs = observations["policy"].clone()
    policy_obs[:, target_slice] = physical_goal / distance_scale
    counterfactual["policy"] = policy_obs
    return counterfactual


def resolve_action_groups(joint_names: list[str]) -> dict[str, list[int]]:
    lowered = [name.lower() for name in joint_names]

    def indices(*needles: str) -> list[int]:
        return [index for index, name in enumerate(lowered) if any(needle in name for needle in needles)]

    groups = {
        "hip": indices("hip_"),
        "hip_pitch": indices("hip_pitch"),
        "knee": indices("knee_"),
        "ankle": indices("ankle_"),
        "ankle_pitch": indices("ankle_pitch"),
        "upper_body": indices("shoulder_", "elbow_", "head"),
    }
    missing = [name for name, ids in groups.items() if not ids]
    if missing:
        raise ValueError(f"Could not resolve action groups {missing} from {joint_names}")
    return groups


def phase_masks(tracker: JumpOutcomeTracker) -> dict[str, torch.Tensor]:
    qualified = tracker.state.qualified_takeoff
    landed = tracker.state.landing_detected
    return {
        "pre_takeoff": ~qualified,
        "airborne": qualified & ~landed,
        "post_landing": landed,
    }


def main() -> None:
    print("[INFO] Starting goal-sensitivity audit setup", flush=True)
    torch.manual_seed(args_cli.seed)
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    output_dir = Path(args_cli.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
    )
    env_cfg.seed = args_cli.seed
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    print("[INFO] Creating Isaac environment", flush=True)
    env = RslRlVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg),
        clip_actions=agent_cfg.clip_actions,
    )
    print("[INFO] Isaac environment ready; loading frozen policy", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    runner.eval_mode()
    policy = runner.alg.policy
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    base_env = env.unwrapped
    target_slice = observation_term_slice(base_env, "policy", "target_distance")
    command = base_env.command_manager.get_term("target_jump_distance")
    distance_scale = float(command.cfg.distance_scale)
    tracker = base_env.termination_manager.get_term_cfg("jump_outcome_metrics").func
    if not isinstance(tracker, JumpOutcomeTracker):
        raise TypeError("jump_outcome_metrics is not JumpOutcomeTracker")
    action_term = base_env.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)
    action_groups = resolve_action_groups(joint_names)
    print("[INFO] Frozen policy and audit interfaces ready", flush=True)

    goals = torch.linspace(
        args_cli.min_goal,
        args_cli.max_goal,
        args_cli.grid_points,
        device=env.device,
    )
    goal_centered = goals - goals.mean()
    per_frame_goal_ss = goal_centered.square().sum()
    goal_values = [float(value) for value in goals.cpu().tolist()]
    nominal_index = min(range(len(goal_values)), key=lambda index: abs(goal_values[index] - 0.025))
    action_dim = env.num_actions
    endpoint_abs_sum = torch.zeros(action_dim, device=env.device)
    endpoint_sq_sum = torch.zeros(action_dim, device=env.device)
    endpoint_max_abs = torch.tensor(0.0, device=env.device)
    endpoint_l2_sum = torch.tensor(0.0, device=env.device)
    baseline_l2_sum = torch.tensor(0.0, device=env.device)
    latent_l2_sum = torch.tensor(0.0, device=env.device)
    covariance_sum = torch.zeros(action_dim, device=env.device)
    centered_action_ss = torch.zeros(action_dim, device=env.device)
    goal_action_sum = torch.zeros(args_cli.grid_points, action_dim, device=env.device)
    phase_stats = {
        name: {
            "count": torch.tensor(0, device=env.device, dtype=torch.long),
            "l2_sum": torch.tensor(0.0, device=env.device),
            "abs_sum": torch.zeros(action_dim, device=env.device),
        }
        for name in ("pre_takeoff", "airborne", "post_landing")
    }

    print("[INFO] Fetching initial observations", flush=True)
    observations = env.get_observations().to(runner.device)
    print("[INFO] Initial observations ready", flush=True)
    sample_frames = 0
    with torch.inference_mode():
        for step in range(args_cli.steps):
            if step == 0:
                print("[INFO] Starting first counterfactual actor forwards", flush=True)
            actions = []
            latents = []
            for physical_goal in goal_values:
                counterfactual = counterfactual_observation(
                    observations,
                    target_slice,
                    physical_goal,
                    distance_scale,
                )
                action, latent = actor_action_and_latent(policy, counterfactual)
                actions.append(action)
                latents.append(latent)
            if step == 0:
                print("[INFO] First counterfactual actor forwards ready", flush=True)
            action_grid = torch.stack(actions)
            latent_grid = torch.stack(latents)
            endpoint_delta = action_grid[-1] - action_grid[0]
            endpoint_abs = endpoint_delta.abs()
            endpoint_abs_sum += endpoint_abs.sum(dim=0)
            endpoint_sq_sum += endpoint_delta.square().sum(dim=0)
            endpoint_max_abs = torch.maximum(endpoint_max_abs, endpoint_abs.max())
            endpoint_l2 = torch.linalg.vector_norm(endpoint_delta, dim=-1)
            endpoint_l2_sum += endpoint_l2.sum()
            baseline_l2_sum += torch.linalg.vector_norm(action_grid[0], dim=-1).sum()
            latent_l2_sum += torch.linalg.vector_norm(latent_grid[-1] - latent_grid[0], dim=-1).sum()

            centered_actions = action_grid - action_grid.mean(dim=0, keepdim=True)
            covariance_sum += (centered_actions * goal_centered[:, None, None]).sum(dim=(0, 1))
            centered_action_ss += centered_actions.square().sum(dim=(0, 1))
            goal_action_sum += action_grid.sum(dim=1)

            for name, mask in phase_masks(tracker).items():
                phase_stats[name]["count"] += mask.sum()
                phase_stats[name]["l2_sum"] += endpoint_l2[mask].sum()
                phase_stats[name]["abs_sum"] += endpoint_abs[mask].sum(dim=0)

            if step == 0:
                print("[INFO] Starting first environment step", flush=True)
            observations, _, _, _ = env.step(action_grid[nominal_index].to(env.device))
            if step == 0:
                print("[INFO] First environment step ready", flush=True)
            observations = observations.to(runner.device)
            sample_frames += env.num_envs
            if (step + 1) % 25 == 0 or step + 1 == args_cli.steps:
                print(
                    f"[INFO] Goal audit step {step + 1}/{args_cli.steps} ({sample_frames} state samples)",
                    flush=True,
                )

    total_goal_ss = float(sample_frames) * per_frame_goal_ss
    correlation = covariance_sum / torch.sqrt(centered_action_ss * total_goal_ss).clamp_min(1.0e-12)
    slope_per_meter = covariance_sum / total_goal_ss.clamp_min(1.0e-12)
    mean_action_by_goal = goal_action_sum / float(sample_frames)
    mean_abs_by_joint = endpoint_abs_sum / float(sample_frames)
    rms_by_joint = torch.sqrt(endpoint_sq_sum / float(sample_frames))

    group_report = {}
    for name, indices in action_groups.items():
        ids = torch.tensor(indices, device=env.device)
        group_report[name] = {
            "joint_names": [joint_names[index] for index in indices],
            "mean_absolute_action_delta": float(mean_abs_by_joint[ids].mean().item()),
            "rms_action_delta": float(rms_by_joint[ids].mean().item()),
            "mean_absolute_goal_action_correlation": float(correlation[ids].abs().mean().item()),
            "mean_absolute_slope_per_meter": float(slope_per_meter[ids].abs().mean().item()),
        }

    phase_report = {}
    for name, values in phase_stats.items():
        count = int(values["count"].item())
        phase_report[name] = {
            "samples": count,
            "mean_action_l2_delta": float((values["l2_sum"] / max(count, 1)).item()),
            "mean_absolute_action_delta": float(
                (values["abs_sum"] / max(count, 1)).mean().item()
            ),
        }

    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "task": args_cli.task,
        "seed": args_cli.seed,
        "num_envs": args_cli.num_envs,
        "steps": args_cli.steps,
        "state_samples": sample_frames,
        "physical_goals_m": goal_values,
        "target_observation_slice": [target_slice.start, target_slice.stop],
        "distance_scale": distance_scale,
        "action_joint_order": joint_names,
        "overall": {
            "endpoint_action_l2_mean": float((endpoint_l2_sum / sample_frames).item()),
            "endpoint_action_l2_relative_to_goal0_action": float(
                (endpoint_l2_sum / baseline_l2_sum.clamp_min(1.0e-12)).item()
            ),
            "endpoint_action_mean_absolute_delta": float(mean_abs_by_joint.mean().item()),
            "endpoint_action_rmse": float(torch.sqrt(endpoint_sq_sum.sum() / (sample_frames * action_dim)).item()),
            "endpoint_action_max_absolute_delta": float(endpoint_max_abs.item()),
            "endpoint_actor_latent_l2_mean": float((latent_l2_sum / sample_frames).item()),
            "mean_absolute_goal_action_correlation": float(correlation.abs().mean().item()),
            "max_absolute_goal_action_correlation": float(correlation.abs().max().item()),
        },
        "joint_groups": group_report,
        "phases": phase_report,
        "per_joint": {
            joint_names[index]: {
                "endpoint_mean_absolute_delta": float(mean_abs_by_joint[index].item()),
                "endpoint_rms_delta": float(rms_by_joint[index].item()),
                "goal_action_correlation": float(correlation[index].item()),
                "action_slope_per_meter": float(slope_per_meter[index].item()),
            }
            for index in range(action_dim)
        },
    }
    report_path = output_dir / "goal_sensitivity.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = output_dir / "joint_action_profiles.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["joint_name", *[f"mean_action_goal_{goal:.3f}m" for goal in goals.tolist()]])
        profiles = mean_action_by_goal.cpu()
        for joint_index, joint_name in enumerate(joint_names):
            writer.writerow([joint_name, *[float(value) for value in profiles[:, joint_index]]])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    group_names = list(group_report)
    axes[0, 0].bar(
        group_names,
        [group_report[name]["mean_absolute_action_delta"] for name in group_names],
    )
    axes[0, 0].set_title("|action(5cm) - action(0cm)| by joint group")
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].set_ylabel("mean absolute policy action delta")

    axes[0, 1].bar(range(action_dim), mean_abs_by_joint.cpu())
    axes[0, 1].set_title("Per-joint endpoint goal sensitivity")
    axes[0, 1].set_xticks(range(action_dim), joint_names, rotation=90, fontsize=7)
    axes[0, 1].set_ylabel("mean absolute policy action delta")

    for index in (0, args_cli.grid_points // 2, args_cli.grid_points - 1):
        axes[1, 0].plot(
            range(action_dim),
            profiles[index],
            marker=".",
            label=f"goal={float(goals[index]):.3f}m",
        )
    axes[1, 0].set_title("Mean deterministic action profile")
    axes[1, 0].set_xticks(range(action_dim), joint_names, rotation=90, fontsize=7)
    axes[1, 0].legend()

    phase_names = list(phase_report)
    axes[1, 1].bar(
        phase_names,
        [phase_report[name]["mean_action_l2_delta"] for name in phase_names],
    )
    axes[1, 1].set_title("Endpoint goal sensitivity by jump phase")
    axes[1, 1].set_ylabel("mean action L2 delta")
    fig.tight_layout()
    figure_path = output_dir / "goal_action_sensitivity.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"[INFO] Saved report: {report_path}")
    print(f"[INFO] Saved profiles: {csv_path}")
    print(f"[INFO] Saved figure: {figure_path}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
