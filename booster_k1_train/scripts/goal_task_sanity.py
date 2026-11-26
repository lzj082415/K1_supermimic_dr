"""Headless runtime smoke check for the Phase-5 goal-conditioned PPO task."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-Goal-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

import booster_train.tasks  # noqa: F401


def _scalar(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()
    unwrapped = env.unwrapped

    target_command = unwrapped.command_manager.get_command("target_jump_distance")
    actions = torch.zeros(env.action_space.shape, device=unwrapped.device)
    done_count = torch.zeros((), dtype=torch.long, device=unwrapped.device)
    last_goal_log: dict = {}
    for _ in range(args_cli.steps):
        obs, _, terminated, truncated, extras = env.step(actions)
        done_count += (terminated | truncated).sum()
        step_log = extras.get("log", {})
        if any(key.startswith("goal/") for key in step_log):
            last_goal_log = step_log

    _, extras = env.reset()
    if any(key.startswith("goal/") for key in extras.get("log", {})):
        last_goal_log = extras["log"]

    disabled_terms = (
        "motion_global_anchor_pos",
        "motion_global_anchor_ori",
        "motion_body_pos",
        "motion_body_lin_vel",
        "motion_body_ang_vel",
        "motion_foot_pos",
        "motion_hand_pos",
        "motion_hand_ori",
        "motion_trunk_pos",
        "motion_trunk_ang_vel",
        "long_jump_distance",
    )
    active_rewards = set(unwrapped.reward_manager.active_terms)
    curriculum = getattr(unwrapped, "goal_curriculum", None)
    motion_command = unwrapped.command_manager.get_term("motion")
    summary = {
        "task": args_cli.task,
        "actor_obs_shape": list(obs["policy"].shape),
        "critic_obs_shape": list(obs["critic"].shape),
        "target_shape": list(target_command.shape),
        "target_mean": float(target_command.mean().item()),
        "algorithm_class": agent_cfg.algorithm.class_name,
        "policy_class": agent_cfg.policy.class_name,
        "predictor_obs_present": "predict_state" in obs,
        "outcome_flags_present": "outcome_flags" in obs,
        "total_done_count": int(done_count.item()),
        "disabled_reward_weights": {
            name: (
                float(unwrapped.reward_manager.get_term_cfg(name).weight)
                if name in active_rewards
                else None
            )
            for name in disabled_terms
        },
        "reset_phase_ids": (
            sorted(torch.unique(motion_command.reset_phase_id).detach().cpu().tolist())
            if hasattr(motion_command, "reset_phase_id")
            else None
        ),
        "reset_frames": (
            sorted(torch.unique(motion_command.reset_frame).detach().cpu().tolist())
            if hasattr(motion_command, "reset_frame")
            else None
        ),
        "curriculum": (
            {
                "stage": curriculum.stage,
                "frontier": curriculum.frontier,
                "distance_enabled": curriculum.distance_enabled,
                "d_max": curriculum.d_max,
                "domain_stage": curriculum.domain_stage,
            }
            if curriculum is not None
            else None
        ),
        "goal_metrics": {
            key: _scalar(value)
            for key, value in last_goal_log.items()
            if key.startswith(("goal/", "reward/"))
        },
    }
    print("GOAL_TASK_SANITY=" + json.dumps(summary, sort_keys=True), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
