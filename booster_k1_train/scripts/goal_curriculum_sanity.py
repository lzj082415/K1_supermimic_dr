"""Runtime smoke checks for each segment of the continuous goal curriculum."""

from __future__ import annotations

import argparse
import json

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("landing", "backward", "standing", "distance"), required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=250)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import booster_train.tasks  # noqa: F401


TASK = "Booster-K1-LongJump-GoalCurriculum-v0"


def configure_mode(cfg) -> None:
    p = cfg.curriculum.goal_progression.params
    if args_cli.mode == "landing":
        p["initial_frontier"] = 0
    elif args_cli.mode == "backward":
        p["initial_frontier"] = 0
        p["evaluation_interval_steps"] = 1
        p["min_skill_episodes"] = 1
        p["promote_stable_rate"] = 0.0
        p["promote_max_fall_rate"] = 1.0
        p["regress_stable_rate"] = -1.0
        p["regress_fall_rate"] = 2.0
        p["standing_thresholds"] = {"takeoff": 2.0, "landing": 2.0, "stable": 2.0, "fall": 0.0}
    elif args_cli.mode == "standing":
        p["initial_frontier"] = 6
        p["standing_thresholds"] = {"takeoff": 2.0, "landing": 2.0, "stable": 2.0, "fall": 0.0}
    else:
        p["initial_frontier"] = 6
        p["enable_distance_curriculum"] = True
        p["start_distance_enabled"] = True
        p["initial_d_max"] = 0.10
        p["distance_thresholds"]["success"] = 2.0


def main() -> None:
    cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    configure_mode(cfg)
    env = gym.make(TASK, cfg=cfg)
    obs, _ = env.reset()
    base = env.unwrapped
    actions = torch.zeros(env.action_space.shape, device=base.device)
    reward_sums = {
        name: torch.zeros((), device=base.device)
        for name in (
            "landing_preposture",
            "landing_first_contact",
            "landing_impact",
            "landing_recovery",
            "task_stable",
            "task_fall",
        )
    }
    term_indices = {
        name: base.reward_manager.active_terms.index(name)
        for name in reward_sums
    }
    done_count = torch.zeros((), dtype=torch.long, device=base.device)
    for _ in range(args_cli.steps):
        obs, _, terminated, truncated, _ = env.step(actions)
        done_count += (terminated | truncated).sum()
        for name, index in term_indices.items():
            reward_sums[name] += base.reward_manager._step_reward[:, index].sum() * base.step_dt

    controller = base.goal_curriculum
    motion = base.command_manager.get_term("motion")
    target = base.command_manager.get_command("target_jump_distance")[:, 0]
    summary = {
        "mode": args_cli.mode,
        "actor_shape": list(obs["policy"].shape),
        "critic_shape": list(obs["critic"].shape),
        "frontier": controller.frontier,
        "stage": controller.stage,
        "distance_enabled": controller.distance_enabled,
        "d_max": controller.d_max,
        "domain_stage": controller.domain_stage,
        "phase_ids": sorted(torch.unique(motion.reset_phase_id).cpu().tolist()),
        "reset_frames": sorted(torch.unique(motion.reset_frame).cpu().tolist()),
        "target_values": sorted(round(float(x), 4) for x in torch.unique(target).cpu()),
        "done_count": int(done_count.item()),
        "reward_sums": {name: float(value.item()) for name, value in reward_sums.items()},
    }
    assert obs["policy"].shape[-1] == 122
    assert obs["critic"].shape[-1] == 254
    assert "predict_state" not in obs and "outcome_flags" not in obs
    assert "long_jump_distance" not in base.reward_manager.active_terms
    if args_cli.mode == "landing":
        assert summary["phase_ids"] == [0] and summary["reset_frames"] == [125]
    if args_cli.mode == "standing":
        assert max(summary["phase_ids"]) <= 6
    if args_cli.mode == "distance":
        assert controller.distance_enabled and target.max() <= 0.15 + 1.0e-6
    print("GOAL_CURRICULUM_SANITY=" + json.dumps(summary, sort_keys=True), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
