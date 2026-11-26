"""Collect Phase 10-B outcome-only NPZ shards from a frozen jump policy.

Run once per checkpoint and collection mode, then merge the Phase 7.1 and
Phase 8.1 shards with merge_future_outcome_datasets.py. This script never
updates PPO and all perturbations are executed in Isaac physics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--mode", choices=("nominal", "perturbation", "failure_enriched"), required=True)
parser.add_argument("--action_std_dataset", default=None, help="Nominal NPZ defining one action sigma.")
parser.add_argument("--source_policy", choices=("phase7_1", "phase8_1"), required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--history_warmup_steps", type=int, default=16)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--capacity", type=int, default=100000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--progress_interval", type=int, default=250)
parser.add_argument(
    "--allow_bootstrap_resets",
    action="store_true",
    help="Keep the task reset mixture. Default forces standing resets for comparable samples.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.data import PredictorSampleCollector  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import booster_train.tasks  # noqa: F401, E402
from booster_train.tasks.manager_based.beyond_mimic.mdp.jump_outcomes import JumpOutcomeTracker  # noqa: E402
from future_outcome_dataset_utils import (  # noqa: E402
    ActionPerturber,
    perturbation_table,
    resolve_joint_masks,
    validate_dataset,
)


SOURCE_IDS = {"phase7_1": 0, "phase8_1": 1}
PERTURBATION_NAMES = {
    0: "none",
    1: "gaussian",
    2: "lower_body_scale",
    3: "targeted_offset",
    4: "targeted_scale",
}
GROUP_NAMES = {-1: "none", 0: "hip", 1: "knee", 2: "ankle", 3: "lower_body"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def actor_mean(policy: object, observations: object) -> torch.Tensor:
    groups = policy.obs_groups["policy"]
    if len(groups) == 1:
        actor_obs = observations[groups[0]]
    else:
        actor_obs = torch.cat([observations[name] for name in groups], dim=-1)
    actor_obs = policy.actor_obs_normalizer(actor_obs)
    output = policy.actor(actor_obs)
    return output[..., 0, :] if policy.state_dependent_std else output


def _buffer_numpy(collector: PredictorSampleCollector) -> dict[str, np.ndarray]:
    buffer = collector.outcome_buffer
    ids = buffer.valid.nonzero(as_tuple=False).flatten()
    return {name: value[ids].detach().cpu().numpy() for name, value in buffer.data.items()}


def extract_npz(
    collector: PredictorSampleCollector,
    fallback_collector: PredictorSampleCollector,
    *,
    target_distance: float,
    source_policy_id: int,
    mode: str,
) -> dict[str, np.ndarray]:
    qualified = _buffer_numpy(collector)
    fallback = _buffer_numpy(fallback_collector)
    qualified_mask = (
        qualified["valid_history"].astype(bool)
        & qualified["takeoff_detected"].astype(bool)
        & (qualified["landing_detected"].astype(bool) | qualified["fall"].astype(bool))
    )
    fallback_mask = fallback["valid_history"].astype(bool) & ~fallback["takeoff_detected"].astype(bool)
    raw = {
        name: np.concatenate((qualified[name][qualified_mask], fallback[name][fallback_mask]), axis=0)
        for name in qualified
    }
    anchor_type = np.concatenate(
        (
            np.ones(int(qualified_mask.sum()), dtype=np.int64),
            np.zeros(int(fallback_mask.sum()), dtype=np.int64),
        )
    )
    count = raw["state_history"].shape[0]

    table = perturbation_table(mode)
    condition = (raw["env_id"] + 17 * raw["boundary_id"]) % len(table)
    kinds = np.asarray([table[index][0] for index in condition], dtype=np.int64)
    groups = np.asarray([table[index][1] for index in condition], dtype=np.int64)
    magnitudes = np.asarray([table[index][2] for index in condition], dtype=np.float32)
    landing_valid = raw["landing_detected"].astype(bool)
    takeoff_valid = raw["takeoff_detected"].astype(bool)
    label_validity = np.stack(
        (
            landing_valid,
            landing_valid,
            np.ones(count, dtype=bool),
            np.ones(count, dtype=bool),
            np.ones(count, dtype=bool),
        ),
        axis=-1,
    )

    return {
        "state_history": raw["state_history"].astype(np.float32),
        "action_history": raw["action_history"].astype(np.float32),
        "target_distance": np.full((count, 1), target_distance, dtype=np.float32),
        "landing_distance": raw["forward_jump_distance"][:, None].astype(np.float32),
        # Existing JumpOutcome provider exposes landing vertical velocity.
        "landing_velocity": raw["landing_vertical_velocity"][:, None].astype(np.float32),
        "max_com_height": raw["max_com_height"][:, None].astype(np.float32),
        "stable_landing": (raw["stable_landing"] & ~raw["fall"])[:, None],
        "fall": raw["fall"][:, None].astype(bool),
        "label_validity": label_validity,
        "takeoff_detected": takeoff_valid[:, None],
        "landing_detected": landing_valid[:, None],
        "valid_history": raw["valid_history"][:, None].astype(bool),
        "anchor_type": anchor_type[:, None],
        "boundary_id": raw["boundary_id"][:, None].astype(np.int64),
        "env_id": raw["env_id"][:, None].astype(np.int64),
        "anchor_global_step": raw["anchor_global_step"][:, None].astype(np.int64),
        "source_policy_id": np.full((count, 1), source_policy_id, dtype=np.int64),
        "perturbation_kind": kinds[:, None],
        "perturbation_group": groups[:, None],
        "perturbation_magnitude": magnitudes[:, None],
    }

def main() -> None:
    print("[collect] entering Phase 10-B collector", flush=True)
    torch.manual_seed(args_cli.seed)
    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()
    output = Path(args_cli.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    if not args_cli.allow_bootstrap_resets:
        env_cfg.commands.motion.fixed_reset_phase_probabilities = None

    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    agent_dict = agent_cfg.to_dict()
    if "predictor_data" in agent_dict:
        agent_dict["predictor_data"]["enabled"] = False

    env = RslRlVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )
    runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    runner.eval_mode()
    policy = runner.alg.policy
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    base_env = env.unwrapped
    provider = base_env.predictor_data_provider
    provider.initialize_predictor_data()
    tracker = base_env.termination_manager.get_term_cfg("jump_outcome_metrics").func
    if not isinstance(tracker, JumpOutcomeTracker):
        raise TypeError("jump_outcome_metrics is not JumpOutcomeTracker")
    action_term = base_env.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)
    joint_masks = resolve_joint_masks(joint_names, env.device)
    action_std = None
    action_std_source = None
    if args_cli.action_std_dataset is not None:
        action_std_source = Path(args_cli.action_std_dataset).expanduser().resolve()
        with np.load(action_std_source, allow_pickle=False) as action_data:
            action_std_np = action_data["action_history"].reshape(-1, env.num_actions).std(axis=0)
        action_std = torch.as_tensor(action_std_np, device=env.device, dtype=torch.float32)
    if args_cli.mode == "failure_enriched" and action_std is None:
        raise ValueError("failure_enriched mode requires --action_std_dataset")
    perturber = ActionPerturber(args_cli.mode, joint_masks, args_cli.seed + 1009, action_std)
    env_ids = torch.arange(env.num_envs, device=env.device)

    initial = provider.get_predictor_frame()
    collector = PredictorSampleCollector(
        num_envs=env.num_envs,
        state_dim=initial["state"].shape[-1],
        action_dim=env.num_actions,
        device=env.device,
        history_len=16,
        outcome_anchors=(0,),
        dynamics_capacity=1,
        outcome_capacity=args_cli.capacity,
        collection_run_id=SOURCE_IDS[args_cli.source_policy],
    )
    fallback_collector = PredictorSampleCollector(
        num_envs=env.num_envs,
        state_dim=initial["state"].shape[-1],
        action_dim=env.num_actions,
        device=env.device,
        history_len=16,
        outcome_anchors=(0,),
        dynamics_capacity=1,
        outcome_capacity=args_cli.capacity,
        collection_run_id=SOURCE_IDS[args_cli.source_policy],
    )
    command = base_env.command_manager.get_term("target_jump_distance")
    target_distance = float(command.cfg.fixed_target_distance)
    observations = env.get_observations().to(runner.device)

    qualified_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    running_max_com = torch.zeros(env.num_envs, device=env.device)
    with torch.inference_mode():
        for step in range(args_cli.steps):
            frame = provider.get_predictor_frame()
            qualified_seen |= tracker.state.qualified_takeoff
            running_max_com = torch.maximum(running_max_com, tracker.state.max_com_height)
            nominal = actor_mean(policy, observations).to(env.device)
            condition = perturber.condition_ids(env_ids, frame["boundary_id"])
            actions = perturber.apply(nominal, condition)
            if agent_cfg.clip_actions is not None:
                actions = actions.clamp(-agent_cfg.clip_actions, agent_cfg.clip_actions)
            # Zero is the default-offset action for this JointPositionAction term.
            # Hold it only long enough to establish a reset-local 16-frame history.
            warmup = base_env.episode_length_buf < args_cli.history_warmup_steps
            actions = torch.where(warmup[:, None], torch.zeros_like(actions), actions)
            collector.add_step(
                frame["state"], actions, frame["boundary_id"], tracker.state.qualified_takeoff_event
            )
            fallback_collector.add_step(
                frame["state"],
                actions,
                frame["boundary_id"],
                (base_env.episode_length_buf == 25) & ~qualified_seen,
            )
            observations, _, dones, _ = env.step(actions)
            completed = provider.consume_completed_outcomes()
            collector.complete_outcomes(completed)
            fallback_completed = dict(completed)
            fallback_completed["takeoff_detected"] = qualified_seen
            fallback_collector.complete_outcomes(fallback_completed)

            timeout_mask = dones.bool() & ~completed["mask"].bool()
            zeros = torch.zeros(env.num_envs, device=env.device)
            false = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            negative_steps = torch.full(
                (env.num_envs,), -1, dtype=torch.long, device=env.device
            )
            fallback_collector.complete_outcomes(
                {
                    "mask": timeout_mask,
                    "boundary_id": frame["boundary_id"],
                    "forward_jump_distance": zeros,
                    "max_com_height": running_max_com,
                    "landing_vertical_velocity": zeros,
                    "takeoff_step": negative_steps,
                    "landing_step": negative_steps,
                    "takeoff_detected": qualified_seen,
                    "landing_detected": false,
                    "stable_landing": false,
                    "fall": false,
                    "success": false,
                }
            )
            boundaries = provider.update_predictor_boundaries(dones)
            collector.record_boundaries(**boundaries)
            fallback_collector.record_boundaries(**boundaries)
            qualified_seen[boundaries["boundary_event"]] = False
            running_max_com[boundaries["boundary_event"]] = 0.0
            observations = observations.to(runner.device)
            if args_cli.progress_interval and (step + 1) % args_cli.progress_interval == 0:
                metrics = {name: int(value) for name, value in collector.metrics().items()}
                fallback_metrics = {
                    name: int(value) for name, value in fallback_collector.metrics().items()
                }
                print(
                    f"[collect] step={step + 1}/{args_cli.steps} "
                    f"qualified={metrics} fallback={fallback_metrics}",
                    flush=True,
                )

    data = extract_npz(
        collector,
        fallback_collector,
        target_distance=target_distance,
        source_policy_id=SOURCE_IDS[args_cli.source_policy],
        mode=args_cli.mode,
    )
    report = validate_dataset(data)
    report["metadata"] = {
        "task": args_cli.task,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "source_policy": args_cli.source_policy,
        "mode": args_cli.mode,
        "seed": args_cli.seed,
        "num_envs": args_cli.num_envs,
        "steps": args_cli.steps,
        "history_warmup_steps": args_cli.history_warmup_steps,
        "control_dt": float(base_env.step_dt),
        "standing_reset_only": not args_cli.allow_bootstrap_resets,
        "state_layout": [
            "root_pos_env_3", "root_quat_wxyz_4", "root_lin_vel_world_3",
            "root_ang_vel_world_3", "joint_pos_22", "joint_vel_22", "foot_contact_lr_2",
        ],
        "landing_velocity_semantics": "vertical velocity at landing (m/s)",
        "perturbation_kind_names": PERTURBATION_NAMES,
        "perturbation_group_names": GROUP_NAMES,
        "perturbation_table": [
            {"kind": kind, "group": group, "magnitude": magnitude}
            for kind, group, magnitude in perturbation_table(args_cli.mode)
        ],
        "gaussian_sigma_semantics": "empirical action std" if action_std_source else "action units",
        "action_std_dataset": str(action_std_source) if action_std_source else None,
        "collector_metrics": {name: int(value) for name, value in collector.metrics().items()},
        "fallback_collector_metrics": {
            name: int(value) for name, value in fallback_collector.metrics().items()
        },
        "incomplete_filter": "qualified: landing/fall; fallback: complete no-takeoff termination",
        "fallback_anchor_step": 25,
    }
    np.savez_compressed(output, **data)
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=True) + "\n")
    print("FUTURE_OUTCOME_DATASET_REPORT=" + json.dumps(report, sort_keys=True), flush=True)
    env.close()


if __name__ == "__main__":
    print("[collect] imports complete", flush=True)
    main()
    simulation_app.close()
