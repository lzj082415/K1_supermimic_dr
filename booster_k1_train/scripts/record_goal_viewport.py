"""Record deterministic goal-policy rollouts with Isaac's viewport capture extension."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Record a strict goal-policy rollout from the active Isaac viewport.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--file_name", type=str, required=True)
parser.add_argument("--reset_mode", choices=("standing", "bootstrap"), default="standing")
parser.add_argument("--frames", type=int, default=190)
parser.add_argument("--fps", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--task",
    type=str,
    default="Booster-K1-LongJump-GoalCurriculum-Eval-000-v0",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.frames < 1:
    parser.error("--frames must be positive")
if args_cli.fps < 1:
    parser.error("--fps must be positive")
if args_cli.headless:
    parser.error("Viewport capture requires a non-headless Isaac application")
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


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    if args_cli.reset_mode == "bootstrap":
        env_cfg.commands.motion.fixed_reset_phase_id = 0

    checkpoint = retrieve_file_path(args_cli.checkpoint)
    output_dir = Path(args_cli.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    obs = env.get_observations()

    import omni.kit.app

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    extension_manager.set_extension_enabled_immediate("omni.kit.capture.viewport", True)

    from omni.kit.capture.viewport import CaptureExtension, CaptureOptions, CaptureRenderPreset
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active Isaac viewport is available for capture")

    options = CaptureOptions()
    options.file_type = ".mp4"
    options.start_frame = 1
    options.end_frame = args_cli.frames
    options.fps = args_cli.fps
    options.res_width = 1280
    options.res_height = 720
    options.render_preset = CaptureRenderPreset.RAY_TRACE
    options.capture_every_Nth_frames = 1
    options.output_folder = str(output_dir)
    options.file_name = args_cli.file_name
    options.overwrite_existing_frames = True
    options.hdr_output = False
    options.camera = viewport.camera_path.pathString

    capture = CaptureExtension().get_instance()
    capture.options = options
    capture.show_default_progress_window = False
    if not capture.start():
        raise RuntimeError("Isaac viewport capture failed to start")

    with torch.inference_mode():
        while simulation_app.is_running() and not capture.done:
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

    outputs = [os.path.abspath(path) for path in capture.get_outputs()]
    print(f"[INFO] reset_mode={args_cli.reset_mode}")
    print(f"[INFO] capture_outputs={outputs}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
