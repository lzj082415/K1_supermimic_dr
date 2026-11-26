"""Collect a frozen FutureOutcomePredictorV2 dataset with a fixed PPO policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-v0")
parser.add_argument("--checkpoint", required=True, help="Fixed PPO checkpoint used only for inference.")
parser.add_argument("--dataset", required=True, help="Output frozen dataset .pt path.")
parser.add_argument("--report", default=None, help="Optional JSON report path (defaults beside dataset).")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--dynamics_capacity", type=int, default=32768)
parser.add_argument("--outcome_capacity", type=int, default=32768)
parser.add_argument("--collection_run_id", type=int, default=1)
parser.add_argument("--split_seed", type=int, default=42)
parser.add_argument("--seed", type=int, default=42)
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
from rsl_rl.data import FrozenPredictorDataset, PredictorSampleCollector  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def main() -> None:
    torch.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
    )
    env_cfg.seed = args_cli.seed
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_dict = agent_cfg.to_dict()
    if "predictor_data" in agent_dict:
        agent_dict["predictor_data"]["enabled"] = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    provider = env.unwrapped.predictor_data_provider
    provider.initialize_predictor_data()
    initial_frame = provider.get_predictor_frame()
    collector = PredictorSampleCollector(
        num_envs=env.num_envs,
        state_dim=initial_frame["state"].shape[-1],
        action_dim=env.num_actions,
        device=env.device,
        dynamics_capacity=args_cli.dynamics_capacity,
        outcome_capacity=args_cli.outcome_capacity,
        collection_run_id=args_cli.collection_run_id,
    )

    observations = env.get_observations().to(runner.device)
    with torch.inference_mode():
        for _ in range(args_cli.steps):
            actions = policy(observations).to(env.device)
            frame = provider.get_predictor_frame()
            collector.add_step(frame["state"], actions, frame["boundary_id"], frame["takeoff_event"])
            observations, _, dones, _ = env.step(actions)
            boundaries = provider.update_predictor_boundaries(dones)
            collector.record_boundaries(**boundaries)
            collector.complete_outcomes(provider.consume_completed_outcomes())
            observations = observations.to(runner.device)

    metadata = {
        "task": args_cli.task,
        "behavior_policy_checkpoint": str(Path(args_cli.checkpoint).resolve()),
        "collection_run_id": args_cli.collection_run_id,
        "num_envs": args_cli.num_envs,
        "collection_steps": args_cli.steps,
        "control_dt": float(env.unwrapped.step_dt),
        "horizons": tuple(int(value) for value in collector.horizons.tolist()),
        "outcome_anchors": tuple(int(value) for value in collector.outcome_anchors.tolist()),
        "collector_metrics": {name: int(value) for name, value in collector.metrics().items()},
        "collector_memory_bytes": collector.memory_bytes,
    }
    dataset = FrozenPredictorDataset.from_collector(
        collector,
        split_seed=args_cli.split_seed,
        metadata=metadata,
    )
    dataset.save(args_cli.dataset)
    report = dataset.report()
    report["metadata"] = metadata
    report_path = Path(args_cli.report) if args_cli.report else Path(args_cli.dataset).with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("PREDICTOR_DATASET_REPORT=" + json.dumps(report, sort_keys=True, allow_nan=True), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
