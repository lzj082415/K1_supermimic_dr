"""Collect real Phase-2 replay samples and run PredictorV2 without training."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import booster_train.tasks  # noqa: F401
from rsl_rl.data import PredictorSampleCollector
from rsl_rl.networks import FutureOutcomePredictorV2


def scalar_losses(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(value.item()) for name, value in losses.items()}


def main() -> None:
    torch.manual_seed(42)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()

    provider = env.unwrapped.predictor_data_provider
    provider.initialize_predictor_data()
    frame = provider.get_predictor_frame()
    collector = PredictorSampleCollector(
        num_envs=args_cli.num_envs,
        state_dim=frame["state"].shape[-1],
        action_dim=env.action_space.shape[-1],
        device=env.unwrapped.device,
        dynamics_capacity=4096,
        outcome_capacity=4096,
    )

    with torch.inference_mode():
        for _ in range(args_cli.steps):
            actions = 0.25 * torch.randn(env.action_space.shape, device=env.unwrapped.device)
            frame = provider.get_predictor_frame()
            collector.add_step(frame["state"], actions, frame["boundary_id"], frame["takeoff_event"])
            _, _, terminated, truncated, _ = env.step(actions)
            boundaries = provider.update_predictor_boundaries(terminated | truncated)
            collector.record_boundaries(**boundaries)
            collector.complete_outcomes(provider.consume_completed_outcomes())

    dynamics_size = int(collector.dynamics_buffer.size.item())
    outcome_size = int(collector.outcome_buffer.size.item())
    if dynamics_size == 0 or outcome_size == 0:
        raise RuntimeError(
            f"Insufficient real replay samples after {args_cli.steps} steps: "
            f"dynamics={dynamics_size}, outcome={outcome_size}"
        )

    batch_size = min(args_cli.batch_size, dynamics_size, outcome_size)
    dynamics_batch = collector.dynamics_buffer.sample(batch_size)
    outcome_batch = collector.outcome_buffer.sample(batch_size)
    model = FutureOutcomePredictorV2().to(env.unwrapped.device).eval()

    with torch.inference_mode():
        dynamics_outputs = model(dynamics_batch["state_history"], dynamics_batch["action_history"])
        dynamics_losses = model.compute_dynamics_loss(
            dynamics_outputs,
            dynamics_batch["future_states"],
            dynamics_batch["future_valid_mask"],
        )
        outcome_outputs = model(outcome_batch["state_history"], outcome_batch["action_history"])
        outcome_losses = model.compute_outcome_loss(
            outcome_outputs,
            outcome_batch,
            {
                "takeoff_detected": outcome_batch["takeoff_detected"],
                "landing_detected": outcome_batch["landing_detected"],
            },
        )

    report = {
        "dynamics_buffer_size": dynamics_size,
        "outcome_buffer_size": outcome_size,
        "dynamics_input_state_shape": list(dynamics_batch["state_history"].shape),
        "dynamics_input_action_shape": list(dynamics_batch["action_history"].shape),
        "dynamics_output_shapes": {
            name: list(dynamics_outputs[name].shape) for name in model.dynamics_names
        },
        "valid_horizons": dynamics_batch["future_valid_mask"].tolist(),
        "dynamics_losses": scalar_losses(dynamics_losses),
        "outcome_input_state_shape": list(outcome_batch["state_history"].shape),
        "outcome_output_shapes": {
            name: list(outcome_outputs[name].shape)
            for name in (
                "forward_jump_distance",
                "max_com_height",
                "landing_vertical_velocity",
                "stable_landing_logit",
                "fall_logit",
                "success_logit",
            )
        },
        "outcome_validity": {
            "takeoff_detected": outcome_batch["takeoff_detected"].tolist(),
            "landing_detected": outcome_batch["landing_detected"].tolist(),
        },
        "outcome_losses": scalar_losses(outcome_losses),
        "all_finite": all(
            torch.isfinite(value).all().item()
            for value in (*dynamics_losses.values(), *outcome_losses.values())
        ),
    }
    print("PREDICTOR_V2_SANITY=" + json.dumps(report, sort_keys=True), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
