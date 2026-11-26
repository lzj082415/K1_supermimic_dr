"""Strict single-environment evaluation for the fixed 0 m goal PPO baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate a strict Goal-conditioned PPO checkpoint.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model_xxx.pt.")
parser.add_argument(
    "--output_dir",
    type=str,
    default="outputs/strict_goal_baseline_v3",
    help="Directory for evaluation.json and videos.",
)
parser.add_argument("--episodes", type=int, default=100, help="Number of completed episodes.")
parser.add_argument("--num_envs", type=int, default=1, help="Parallel deterministic evaluation environments.")
parser.add_argument("--video_episodes", type=int, default=5, help="Approximate number of episodes to record.")
parser.add_argument("--disable_video", action="store_true", help="Skip rendering for metrics-only audits.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--target_distance", type=float, default=0.0, help="Fixed evaluation target in meters.")
parser.add_argument("--max_distance_error", type=float, default=None, help="Optional goal-distance acceptance bound.")
parser.add_argument("--min_qualified_takeoff", type=float, default=0.80)
parser.add_argument("--min_landing", type=float, default=0.70)
parser.add_argument("--min_stable_landing", type=float, default=0.60)
parser.add_argument("--max_fall", type=float, default=0.30)
parser.add_argument(
    "--reset_mode",
    choices=("standing", "bootstrap"),
    default="standing",
    help="Evaluate either a strict standing reset or the landing-bootstrap reset.",
)
parser.add_argument(
    "--task",
    type=str,
    default="Booster-K1-LongJump-GoalCurriculum-Eval-000-v0",
    help="The deterministic standing-reset, fixed 0 m evaluation task.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.episodes < 1:
    parser.error("--episodes must be positive")
if args_cli.num_envs < 1 or args_cli.episodes % args_cli.num_envs != 0:
    parser.error("--num_envs must be positive and divide --episodes exactly")
if args_cli.video_episodes < 1:
    parser.error("--video_episodes must be positive")
args_cli.enable_cameras = not args_cli.disable_video
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import booster_train.tasks  # noqa: F401


METRIC_SOURCES = {
    "contact_loss_rate": "jump/contact_loss_rate",
    "qualified_takeoff_rate": "jump/qualified_takeoff_rate",
    "false_takeoff_rate": "jump/false_takeoff_rate",
    "landing_rate": "jump/landing_rate",
    "stable_landing_rate": "jump/stable_landing_rate",
    "success_rate": "jump/success_rate",
    "fall_rate": "jump/fall_rate",
    "goal_success_rate": "goal/success_rate",
    "actual_distance": "goal/actual_distance",
    "actual_distance_std": "goal/actual_distance_std",
    "distance_error": "goal/distance_error",
    "mean_height": "motion/max_height",
    "mean_air_time": "motion/air_time",
    "mean_com_height_gain": "motion/com_height_gain",
    "mean_foot_clearance": "motion/min_foot_clearance",
    "mean_takeoff_vertical_velocity": "motion/takeoff_vertical_velocity",
    "mean_landing_velocity": "motion/landing_velocity",
    "mean_root_height_after_landing": "motion/root_height_after_landing",
    "bootstrap_landing_detected": "jump/bootstrap_landing_detected",
    "bootstrap_stable_landing": "jump/bootstrap_stable_landing",
}


def _as_float(value: object) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    output_dir = Path(args_cli.output_dir).expanduser().resolve()
    video_dir = output_dir / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    if args_cli.reset_mode == "bootstrap":
        env_cfg.commands.motion.fixed_reset_phase_id = 0

    checkpoint = retrieve_file_path(args_cli.checkpoint)
    render_mode = None if args_cli.disable_video else "rgb_array"
    base_env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    if not args_cli.disable_video:
        video_length = int(base_env.unwrapped.max_episode_length * args_cli.video_episodes)
        base_env = gym.wrappers.RecordVideo(
            base_env,
            video_folder=str(video_dir),
            step_trigger=lambda step: step == 0,
            video_length=video_length,
            name_prefix=f"strict-goal-v3-2-{args_cli.reset_mode}",
            disable_logger=True,
        )
    env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO] Loading checkpoint: {checkpoint}", flush=True)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs = env.get_observations()

    samples: dict[str, list[float]] = {name: [] for name in METRIC_SOURCES}
    failure_samples = {
        name: []
        for name in (
            "nonfoot_contact_fall",
            "trunk_contact_fall",
            "orientation_fall",
            "timeout",
        )
    }
    completed = 0
    landed_count = 0.0
    landed_distance_sum = 0.0
    landed_distance_square_sum = 0.0
    landed_absolute_error_sum = 0.0
    with torch.inference_mode():
        while simulation_app.is_running() and completed < args_cli.episodes:
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            done_count = int(dones.sum().item())
            if done_count == 0:
                continue
            sample_count = min(done_count, args_cli.episodes - completed)
            log = extras.get("log", {})
            missing = [source for source in METRIC_SOURCES.values() if source not in log]
            if missing:
                raise RuntimeError(f"Evaluation episode is missing strict outcome metrics: {missing}")
            for name, source in METRIC_SOURCES.items():
                samples[name].extend([_as_float(log[source])] * sample_count)
            for name in failure_samples:
                source = f"failure/{name}"
                if source not in log:
                    raise RuntimeError(f"Evaluation episode is missing failure metric: {source}")
                failure_samples[name].extend([_as_float(log[source])] * sample_count)
            # Accumulate sufficient statistics for the environments reset on
            # this step. This preserves distance variance under vectorized eval.
            batch_landed = sample_count * _as_float(log[METRIC_SOURCES["landing_rate"]])
            batch_mean = _as_float(log[METRIC_SOURCES["actual_distance"]])
            batch_std = _as_float(log[METRIC_SOURCES["actual_distance_std"]])
            batch_mae = _as_float(log[METRIC_SOURCES["distance_error"]])
            landed_count += batch_landed
            landed_distance_sum += batch_landed * batch_mean
            landed_distance_square_sum += batch_landed * (batch_std**2 + batch_mean**2)
            landed_absolute_error_sum += batch_landed * batch_mae
            completed += sample_count
            if completed % 10 == 0 or completed == args_cli.episodes:
                print(f"[EVAL] completed {completed}/{args_cli.episodes} episodes", flush=True)

    env.close()
    if completed != args_cli.episodes:
        raise RuntimeError(f"Simulator stopped after {completed}/{args_cli.episodes} episodes")

    metrics = {name: sum(values) / len(values) for name, values in samples.items()}
    failures = {name: sum(values) / len(values) for name, values in failure_samples.items()}
    valid_jump_count = int(round(sum(samples["qualified_takeoff_rate"])))
    if landed_count > 0.0:
        actual_distance_mean = landed_distance_sum / landed_count
        variance = landed_distance_square_sum / landed_count - actual_distance_mean**2
        actual_distance_std = max(variance, 0.0) ** 0.5
        distance_error = landed_absolute_error_sum / landed_count
    else:
        actual_distance_mean = actual_distance_std = distance_error = 0.0
    invalid_jump_count = int(round(sum(samples["false_takeoff_rate"])))
    if args_cli.reset_mode == "standing":
        criteria = {
            f"qualified_takeoff_rate_gt_{args_cli.min_qualified_takeoff:.2f}": metrics["qualified_takeoff_rate"] > args_cli.min_qualified_takeoff,
            "false_takeoff_rate_le_0.05": metrics["false_takeoff_rate"] <= 0.05,
            f"landing_rate_gt_{args_cli.min_landing:.2f}": metrics["landing_rate"] > args_cli.min_landing,
            f"stable_landing_rate_gt_{args_cli.min_stable_landing:.2f}": metrics["stable_landing_rate"] > args_cli.min_stable_landing,
            f"fall_rate_lt_{args_cli.max_fall:.2f}": metrics["fall_rate"] < args_cli.max_fall,
            "mean_air_time_ge_0.10": metrics["mean_air_time"] >= 0.10,
            "mean_com_height_gain_ge_0.05": metrics["mean_com_height_gain"] >= 0.05,
            "mean_foot_clearance_ge_0.03": metrics["mean_foot_clearance"] >= 0.03,
        }
    else:
        criteria = {
            "bootstrap_landing_detected_ge_0.70": metrics["bootstrap_landing_detected"] >= 0.70,
            "bootstrap_stable_landing_ge_0.60": metrics["bootstrap_stable_landing"] >= 0.60,
            "fall_rate_le_0.30": metrics["fall_rate"] <= 0.30,
            "qualified_takeoff_rate_eq_0": metrics["qualified_takeoff_rate"] == 0.0,
        }
    if args_cli.max_distance_error is not None:
        criteria[f"distance_error_lt_{args_cli.max_distance_error:.3f}"] = distance_error < args_cli.max_distance_error
    report = {
        "checkpoint": os.path.abspath(checkpoint),
        "task": args_cli.task,
        "seed": args_cli.seed,
        "episodes": completed,
        "target_distance_m": args_cli.target_distance,
        "reset": args_cli.reset_mode,
        "valid_jump_count": valid_jump_count,
        "invalid_jump_count": invalid_jump_count,
        "goal_distance": {
            "success_rate": metrics["goal_success_rate"],
            "actual_distance_mean": actual_distance_mean,
            "actual_distance_std": actual_distance_std,
            "distance_error": distance_error,
        },
        "metrics": metrics,
        "failure_rates": failures,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }
    report_path = output_dir / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"[INFO] Saved evaluation report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
