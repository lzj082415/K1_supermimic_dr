"""Short, policy-independent runtime check for jump and motion-resample metrics."""

from __future__ import annotations

import argparse
import json
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-Play-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=260)
parser.add_argument(
    "--allow_termination",
    action="store_true",
    help="Keep task failure termination enabled. By default it is disabled to observe motion-end resampling.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import booster_train.tasks  # noqa: F401


def scalar_dict(values: dict) -> dict[str, float]:
    result = {}
    for key, value in values.items():
        if key.startswith(("jump/", "debug/")):
            result[key] = float(value.item() if isinstance(value, torch.Tensor) else value)
    return result


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False

    # Isolate the suspected motion-end state write. This changes only this diagnostic
    # process: source configs and the training task remain untouched.
    if not args_cli.allow_termination:
        env_cfg.terminations.anchor_ori = None
        env_cfg.terminations.anchor_pos = None
        env_cfg.terminations.ee_body_pos = None
        env_cfg.terminations.jump_outcome_metrics.params["fall_termination_terms"] = ()

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    done_count = torch.zeros((), dtype=torch.long, device=env.unwrapped.device)

    for _ in range(args_cli.steps):
        _, _, terminated, truncated, _ = env.step(actions)
        done_count += (terminated | truncated).sum()

    # A normal public reset flushes the current per-episode tensors through the
    # existing extras["log"] path used by RSL-RL.
    _, extras = env.reset()
    summary = scalar_dict(extras.get("log", {}))
    summary["sanity/total_done_count"] = int(done_count.item())
    summary["sanity/num_envs"] = args_cli.num_envs
    summary["sanity/steps"] = args_cli.steps
    print("JUMP_METRICS_SANITY=" + json.dumps(summary, sort_keys=True), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
