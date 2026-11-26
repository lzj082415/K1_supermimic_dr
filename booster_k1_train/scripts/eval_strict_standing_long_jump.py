#!/usr/bin/env python3
"""Deterministic evaluation for rules-compliant standing-long-jump stages."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--target_distance", type=float, required=True)
parser.add_argument("--max_distance_error", type=float, required=True)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--disable_video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.num_envs = 1
args_cli.enable_cameras = not args_cli.disable_video
sys.argv = [sys.argv[0], *hydra_args]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import booster_train.tasks  # noqa: F401, E402


STRICT_METRICS = {
    "pre_jump_hold_rate": "standing_long_jump/pre_jump_hold_rate",
    "takeoff_rate": "standing_long_jump/takeoff_rate",
    "landing_rate": "standing_long_jump/landing_rate",
    "stable_landing_rate": "standing_long_jump/stable_rate",
    "success_rate": "standing_long_jump/success_rate",
    "rule_violation_rate": "standing_long_jump/rule_violation_rate",
    "distance": "standing_long_jump/distance_mean",
    "lateral": "standing_long_jump/lateral_mean",
    "contact_gap_steps": "standing_long_jump/contact_gap_steps",
    "fore_aft_separation": "standing_long_jump/fore_aft_separation",
    "stance_width_error": "standing_long_jump/stance_width_error",
    "foot_slip": "standing_long_jump/foot_slip",
    "recovery_joint_error": "standing_long_jump/recovery_joint_error",
    "fall_rate": "jump/fall_rate",
    "air_time": "jump/air_time",
    "com_height_gain": "jump/com_height_gain",
    "foot_clearance": "jump/min_foot_clearance",
}


def as_float(value) -> float:
    return float(value.detach().item()) if isinstance(value, torch.Tensor) else float(value)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    output = Path(args_cli.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    actual_target = env_cfg.commands.target_jump_distance.fixed_target_distance
    if actual_target is None or abs(actual_target - args_cli.target_distance) > 1e-8:
        raise ValueError('Evaluation target must match the registered environment target')
    agent_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    checkpoint = retrieve_file_path(args_cli.checkpoint)
    render_mode = None if args_cli.disable_video else "rgb_array"
    base_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    if not args_cli.disable_video:
        base_env = gym.wrappers.RecordVideo(
            base_env,
            video_folder=str(output / "videos"),
            step_trigger=lambda step: step == 0,
            video_length=int(base_env.unwrapped.max_episode_length * min(args_cli.episodes, 3)),
            name_prefix="strict-standing-long-jump",
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs = env.get_observations()

    samples = {name: [] for name in STRICT_METRICS}
    completed = 0
    with torch.inference_mode():
        while simulation_app.is_running() and completed < args_cli.episodes:
            obs, _, dones, extras = env.step(policy(obs))
            if not bool(dones[0].item()):
                continue
            log = extras.get("log", {})
            missing = [source for source in STRICT_METRICS.values() if source not in log]
            if missing:
                raise RuntimeError(f"missing strict metrics: {missing}")
            for name, source in STRICT_METRICS.items():
                samples[name].append(as_float(log[source]))
            completed += 1
            if completed % 10 == 0 or completed == args_cli.episodes:
                print(f"[STRICT EVAL] {completed}/{args_cli.episodes}", flush=True)
    env.close()
    if completed != args_cli.episodes:
        raise RuntimeError(f"simulator stopped at {completed}/{args_cli.episodes}")

    metrics = {name: sum(values) / len(values) for name, values in samples.items()}
    distances = samples["distance"]
    mean_distance = sum(distances) / len(distances)
    distance_std = (sum((value - mean_distance) ** 2 for value in distances) / len(distances)) ** 0.5
    distance_mae = sum(abs(value - args_cli.target_distance) for value in distances) / len(distances)
    criteria = {
        "pre_jump_hold_rate_ge_0.95": metrics["pre_jump_hold_rate"] >= 0.95,
        "strict_takeoff_rate_ge_0.90": metrics["takeoff_rate"] >= 0.90,
        "compliant_landing_rate_ge_0.90": metrics["landing_rate"] >= 0.90,
        "stable_recovery_rate_ge_0.90": metrics["stable_landing_rate"] >= 0.90,
        "rule_violation_rate_le_0.05": metrics["rule_violation_rate"] <= 0.05,
        "physical_fall_rate_le_0.05": metrics["fall_rate"] <= 0.05,
        f"strict_distance_mae_le_{args_cli.max_distance_error:.3f}": (
            distance_mae <= args_cli.max_distance_error
        ),
    }
    report = {
        "checkpoint": os.path.abspath(checkpoint),
        "task": args_cli.task,
        "seed": args_cli.seed,
        "episodes": completed,
        "distance_definition": (
            "nearest landing foot rear-edge mark minus foremost pre-takeoff foot front edge; "
            "K1 collision proxy offsets +0.116/-0.064 m"
        ),
        "target_distance_m": args_cli.target_distance,
        "strict_distance": {
            "mean": mean_distance,
            "std": distance_std,
            "mae": distance_mae,
        },
        "metrics": metrics,
        "criteria": criteria,
        "passed": all(criteria.values()),
        "episode_samples": samples,
        "visual_acceptance": "PENDING_USER_REVIEW",
    }
    path = output / "evaluation.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"[STRICT EVAL] saved {path}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
