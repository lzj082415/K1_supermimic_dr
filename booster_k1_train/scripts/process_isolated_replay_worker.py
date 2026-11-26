"""Run exactly one num_envs=1 fresh-process replay or intervention branch."""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mode", required=True,
    choices=("capture", "baseline", "noop", "intervention", "receding", "online_plan", "prefix_execute"),
)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--ic", default=None)
parser.add_argument("--baseline", default=None)
parser.add_argument("--fixed_dataset", default=None)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--horizon", type=int, default=180)
parser.add_argument("--intervention_step", type=int, default=None)
parser.add_argument("--anchor_relative_to_baseline_takeoff", type=int, default=None)
parser.add_argument("--joint_group", default=None)
parser.add_argument("--alpha", type=float, default=None)
parser.add_argument("--sign", type=int, choices=(-1, 1), default=None)
parser.add_argument("--sequence_horizon", type=int, default=1)
parser.add_argument("--sequence_profile", choices=("constant", "cosine"), default="constant")
parser.add_argument("--intervention_kind", choices=("group_scale", "gaussian", "dropout"), default="group_scale")
parser.add_argument("--temporal_window", choices=("full", "early", "mid", "late"), default="full")
parser.add_argument("--prefix_action_noise_scale", type=float, default=0.0)
parser.add_argument("--target_distance", type=float, default=None)
parser.add_argument("--selection_method", choices=("nominal", "predictor", "random", "forced"), default="predictor")
parser.add_argument("--replan_interval", type=int, default=5)
parser.add_argument("--correction_blocks", type=int, default=2)
parser.add_argument("--candidate_alphas", nargs="+", type=float, default=(0.1,))
parser.add_argument("--candidate_groups", nargs="+", default=("hip_pitch", "knee_pitch"))
parser.add_argument("--forced_candidate_indices", nargs="+", type=int, default=None)
parser.add_argument("--random_candidate_seed", type=int, default=12012)
parser.add_argument("--predictor_checkpoint_glob", default=None)
parser.add_argument("--action_prefix", default=None)
parser.add_argument("--planning_step", type=int, default=None)
parser.add_argument("--progress_interval", type=int, default=50)
parser.add_argument("--startup_warmup_max_steps", type=int, default=20)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab
import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import booster_train.tasks  # noqa: F401, E402
from booster_train.tasks.manager_based.beyond_mimic.mdp.branch_rollouts_core import (  # noqa: E402
    build_candidate_action_sequence,
    empirical_action_std,
    resolve_joint_groups,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.process_replay_core import (  # noqa: E402
    post_intervention_report,
    prefix_replay_report,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.replay_cohorts import (  # noqa: E402
    EpisodeInitialCondition,
    K1EpisodeInitialConditionAdapter,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
RANKER_PATH = ROOT / "scripts/phase12_candidate_ranking.py"


def load_ranker_module():
    spec = importlib.util.spec_from_file_location("phase12_receding_ranker", RANKER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(*names: str) -> str:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


def actor_mean(policy: Any, obs: Any) -> torch.Tensor:
    actor_obs = policy.actor_obs_normalizer(policy.get_actor_obs(obs))
    output = policy.actor(actor_obs)
    return output[..., 0, :] if policy.state_dependent_std else output


def scalar(value: torch.Tensor, kind: type = float) -> Any:
    return kind(value.reshape(-1)[0].detach().cpu().item())


def empty_completed(provider: Any, device: str) -> dict[str, torch.Tensor]:
    sample = provider.consume_completed_outcomes()
    result = {"mask": torch.zeros(1, dtype=torch.bool, device=device)}
    for name, value in sample.items():
        if name not in ("mask", "boundary_id"):
            result[name] = torch.zeros_like(value)
    result["takeoff_step"].fill_(-1)
    result["landing_step"].fill_(-1)
    return result


def accumulate_completed(target: dict[str, torch.Tensor], event: dict[str, torch.Tensor]) -> None:
    mask = event["mask"] & ~target["mask"]
    for name in target:
        if name != "mask":
            target[name] = torch.where(mask, event[name], target[name])
    target["mask"] |= event["mask"]


def outcome_dict(
    completed: dict[str, torch.Tensor], tracker: Any, evaluation_window_complete: bool
) -> dict[str, Any]:
    tracker_completed = bool(completed["mask"][0].item())
    ready = tracker_completed or evaluation_window_complete
    source = completed if tracker_completed else {
        "forward_jump_distance": tracker.state.forward_jump_distance,
        "max_com_height": tracker.state.max_com_height,
        "landing_vertical_velocity": tracker.state.landing_vertical_velocity,
        "takeoff_step": tracker.state.takeoff_step,
        "landing_step": tracker.state.landing_step,
        "takeoff_detected": tracker.state.takeoff_detected,
        "landing_detected": tracker.state.landing_detected,
        "stable_landing": tracker.state.stable_landing,
        "fall": tracker.state.fall,
        "success": tracker.state.success,
    }
    takeoff = scalar(source["takeoff_detected"], bool)
    landing = scalar(source["landing_detected"], bool)
    return {
        "outcome_ready": ready,
        "forward_distance": scalar(source["forward_jump_distance"]),
        "max_height": scalar(source["max_com_height"]),
        "landing_vz": scalar(source["landing_vertical_velocity"]),
        "takeoff_detected": takeoff,
        "landing_detected": landing,
        "takeoff_step": scalar(source["takeoff_step"], int),
        "landing_step": scalar(source["landing_step"], int),
        "stable_landing": scalar(source["stable_landing"], bool),
        "fall": scalar(source["fall"], bool),
        "success": scalar(source["success"], bool),
        # Recovery diagnostics are read-only tracker outputs. They are sampled
        # at branch completion so controllability audits can verify that added
        # distance authority does not hide a degraded landing posture.
        "root_height_after_landing": scalar(tracker.state.root_height_after_landing),
        "landing_orientation_error": scalar(tracker.state.landing_orientation_error),
        "recovery_steps": scalar(tracker.state.recovery_steps, int),
        "valid_forward_distance": ready and landing,
        "valid_max_height": ready and takeoff,
        "valid_landing_vz": ready and landing,
    }


def runtime_metadata(env_cfg: Any, ic_uid: str | None) -> dict[str, Any]:
    device_index = torch.cuda.current_device() if torch.cuda.is_available() else None
    physx = getattr(env_cfg.sim, "physx", None)
    return {
        "phase": (
            "12-D-true-online-nominal"
            if args_cli.mode in ("online_plan", "prefix_execute")
            else "12-C-receding-horizon-control"
            if args_cli.mode == "receding"
            else "11-counterfactual-future-actions"
        ),
        "process_run_uid": uuid.uuid4().hex,
        "mode": args_cli.mode,
        "initial_condition_uid": ic_uid,
        "task": args_cli.task,
        "seed": args_cli.seed,
        "num_envs": 1,
        "checkpoint": str(Path(args_cli.checkpoint).resolve()),
        "checkpoint_sha256": file_sha256(args_cli.checkpoint),
        "isaac_lab_version": getattr(isaaclab, "__version__", package_version("isaaclab")),
        "isaac_sim_version": package_version("isaacsim", "isaac-sim"),
        "torch_version": torch.__version__,
        "gpu_identity": None if device_index is None else torch.cuda.get_device_name(device_index),
        "cuda_device_index": device_index,
        "physics_backend": "PhysX",
        "physics_config": {
            "device": str(args_cli.device),
            "dt": float(env_cfg.sim.dt),
            "render_interval": int(env_cfg.sim.render_interval),
            "replicate_physics": bool(env_cfg.scene.replicate_physics),
            "physx": repr(physx),
        },
        "observation_corruption": False,
        "random_push": False,
        "prefix_action_noise_scale": args_cli.prefix_action_noise_scale,
        "intervention_kind": args_cli.intervention_kind,
        "temporal_window": args_cli.temporal_window,
        "mid_episode_restore": False,
    }


def validate_args() -> None:
    if args_cli.sequence_horizon < 1:
        parser.error("--sequence_horizon must be positive")
    if args_cli.intervention_kind == "dropout" and args_cli.alpha is not None and args_cli.alpha > 1.0:
        parser.error("dropout alpha must be in (0, 1]")
    if args_cli.mode != "capture" and args_cli.ic is None:
        parser.error("--ic is required for replay modes")
    if args_cli.mode == "intervention":
        required = {
            "--baseline": args_cli.baseline,
            "--fixed_dataset": args_cli.fixed_dataset,
            "--intervention_step": args_cli.intervention_step,
            "--anchor_relative_to_baseline_takeoff": args_cli.anchor_relative_to_baseline_takeoff,
            "--joint_group": args_cli.joint_group,
            "--alpha": args_cli.alpha,
            "--sign": args_cli.sign,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            parser.error("intervention mode requires " + ", ".join(missing))
    if args_cli.mode == "receding":
        required = {
            "--baseline": args_cli.baseline,
            "--fixed_dataset": args_cli.fixed_dataset,
            "--intervention_step": args_cli.intervention_step,
            "--target_distance": args_cli.target_distance,
            "--predictor_checkpoint_glob": args_cli.predictor_checkpoint_glob,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            parser.error("receding mode requires " + ", ".join(missing))
        if args_cli.replan_interval < 1 or args_cli.correction_blocks < 1:
            parser.error("receding interval and correction blocks must be positive")
        if args_cli.selection_method == "forced":
            if args_cli.forced_candidate_indices is None:
                parser.error("forced receding mode requires --forced_candidate_indices")
            if len(args_cli.forced_candidate_indices) != args_cli.correction_blocks:
                parser.error("forced candidate count must equal correction blocks")
    if args_cli.mode == "online_plan":
        if args_cli.planning_step is None or args_cli.planning_step < 0:
            parser.error("online_plan mode requires non-negative --planning_step")
        if args_cli.action_prefix is not None and not Path(args_cli.action_prefix).is_file():
            parser.error("--action_prefix does not exist")
    if args_cli.mode == "prefix_execute":
        if args_cli.action_prefix is None:
            parser.error("prefix_execute mode requires --action_prefix")
        if not Path(args_cli.action_prefix).is_file():
            parser.error("--action_prefix does not exist")


def build_environment() -> tuple[Any, Any, Any, Any, Any]:
    torch.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = 1
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = None
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    agent_dict = agent_cfg.to_dict()
    if "predictor_data" in agent_dict:
        agent_dict["predictor_data"]["enabled"] = False
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_dict, log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    runner.eval_mode()
    policy = runner.alg.policy
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return env_cfg, env, policy, K1EpisodeInitialConditionAdapter(env.unwrapped), agent_cfg


def advance_to_source_reset(env: Any, policy: Any) -> dict[str, Any]:
    """Consume Isaac's deterministic startup episode and stop at a real reset."""
    provider = env.unwrapped.predictor_data_provider
    observations = env.get_observations()
    with torch.inference_mode():
        for step in range(args_cli.startup_warmup_max_steps):
            action = actor_mean(policy, observations).detach()
            observations, _, dones, _ = env.step(action)
            boundaries = provider.update_predictor_boundaries(dones)
            provider.consume_completed_outcomes()
            done = bool(dones[0].item())
            resample = bool(boundaries["resample_event"][0].item())
            if done:
                provider.initialize_predictor_data()
                return {
                    "steps": step + 1,
                    "ended_with_done": True,
                    "ended_with_resample": resample,
                    "source_boundary_is_episode_reset": True,
                }
    raise RuntimeError(
        f"No episode reset within {args_cli.startup_warmup_max_steps} startup warmup steps"
    )


def run_episode(env: Any, adapter: Any, policy: Any, ic: EpisodeInitialCondition) -> dict[str, Any]:
    baseline_payload = (
        torch.load(args_cli.baseline, map_location="cpu", weights_only=False)
        if args_cli.mode in ("intervention", "receding") else None
    )
    baseline_run = None if baseline_payload is None else baseline_payload["run"]
    intervention_delta = None
    action_std = None
    prefix_generator = torch.Generator(device=env.device)
    prefix_generator.manual_seed(args_cli.seed + 1777)
    intervention_generator = torch.Generator(device="cpu")
    intervention_generator.manual_seed(args_cli.seed + 99173)
    nominal_future_actions = None
    candidate_future_actions = None
    group_indices = None
    receding_records = []
    receding_active_actions = None
    receding_active_start = -1
    receding_specs = []
    receding_ranker = None
    receding_models = None
    action_prefix = None
    if args_cli.action_prefix is not None:
        prefix_payload = torch.load(args_cli.action_prefix, map_location="cpu", weights_only=False)
        action_prefix = prefix_payload.get("actions", prefix_payload)
        if not torch.is_tensor(action_prefix) or action_prefix.ndim != 2:
            raise ValueError("action prefix must be a [T, action_dim] tensor")
        action_prefix = action_prefix.float().contiguous()
    if args_cli.mode == "online_plan":
        prefix_length = 0 if action_prefix is None else int(action_prefix.shape[0])
        if prefix_length not in (0, args_cli.planning_step):
            raise ValueError(
                f"online_plan prefix length must be zero or planning_step: {prefix_length} vs {args_cli.planning_step}"
            )

    print("[WORKER] adopting exact IC at first fresh reset boundary", flush=True)
    adoption_report = adapter.adopt_matching_fresh_reset(ic)
    print("[WORKER] exact IC adoption complete", flush=True)
    robot_state = ic.scene_state_relative["articulation"]["robot"]
    reset_match = {name: 0.0 for name in robot_state}
    reset_match["motion_time_step"] = 0.0
    reset_match["static_properties_preexisting_exact"] = True
    print("[WORKER] reset match report derived from exact adoption", flush=True)
    observations = env.get_observations()
    print("[WORKER] observations acquired", flush=True)
    provider = env.unwrapped.predictor_data_provider
    tracker = env.unwrapped.termination_manager.get_term_cfg("jump_outcome_metrics").func
    completed = empty_completed(provider, env.device)
    print("[WORKER] outcome buffers initialized", flush=True)
    invalid_resample = torch.zeros(1, dtype=torch.bool, device=env.device)
    trajectory = {name: [] for name in ("root_pos", "root_vel", "joint_pos", "joint_vel")}
    nominal_actions = []
    executed_actions = []
    state_history: deque[torch.Tensor] = deque(maxlen=16)
    action_history: deque[torch.Tensor] = deque(maxlen=16)
    context_state_history = None
    context_action_history = None
    context_action_valid_length = 0
    baseline_action_at_intervention = None
    executed_action_at_intervention = None
    online_prefix_exact = True
    intervention_applied = False
    landing_observed_control_step = None
    evaluation_window_complete = False
    terminated_before_outcome = False
    first_boundary_step = -1
    first_boundary_kind = None
    planning_state = None
    planning_past_actions = None
    planning_future_actions: list[torch.Tensor] = []

    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)
    groups = resolve_joint_groups(joint_names)
    groups["all"] = list(range(len(joint_names)))
    if args_cli.mode in ("intervention", "receding") or args_cli.prefix_action_noise_scale > 0.0:
        if args_cli.fixed_dataset is None:
            raise ValueError("action perturbations require --fixed_dataset")
        if Path(args_cli.fixed_dataset).suffix == ".npz":
            import numpy as np
            with np.load(args_cli.fixed_dataset, allow_pickle=False) as archive:
                values = torch.from_numpy(archive["action_history"]).float().reshape(-1, len(joint_names))
            action_std = values.std(dim=0).to(env.device)
        else:
            dataset = torch.load(args_cli.fixed_dataset, map_location="cpu", weights_only=False)
            action_std = empirical_action_std(dataset).to(env.device)
    if args_cli.mode == "intervention":
        if args_cli.joint_group not in groups:
            raise ValueError(f"Unknown joint group {args_cli.joint_group}; available={sorted(groups)}")
        group_indices = groups[args_cli.joint_group]
    if args_cli.mode == "receding":
        unknown = sorted(set(args_cli.candidate_groups) - set(groups))
        if unknown:
            raise ValueError(f"Unknown receding candidate groups: {unknown}")
        receding_specs = [{"name": "nominal", "nominal": True}]
        for group in args_cli.candidate_groups:
            for alpha in args_cli.candidate_alphas:
                for sign in (-1, 1):
                    receding_specs.append({
                        "name": f"{group}_full_a{alpha:g}_{'plus' if sign > 0 else 'minus'}",
                        "nominal": False,
                        "joint_group": group,
                        "alpha": float(alpha),
                        "sign": int(sign),
                    })
        if args_cli.forced_candidate_indices is not None:
            invalid = [index for index in args_cli.forced_candidate_indices if not 0 <= index < len(receding_specs)]
            if invalid:
                raise ValueError(f"Forced candidate indices out of range: {invalid}")
        receding_ranker = load_ranker_module()
        paths = [Path(path) for path in sorted(glob.glob(args_cli.predictor_checkpoint_glob))]
        receding_models = receding_ranker.load_models(paths, torch.device(args_cli.device))

    def current_cpu() -> dict[str, torch.Tensor]:
        return {name: value[0].detach().cpu().clone() for name, value in adapter.current_state().items()}

    def append_state() -> None:
        for name, value in current_cpu().items():
            trajectory[name].append(value)

    append_state()
    print("[WORKER] initial trajectory state captured", flush=True)
    with torch.inference_mode():
        for step in range(args_cli.horizon):
            if step % args_cli.progress_interval == 0:
                print(f"[WORKER] mode={args_cli.mode} step={step}/{args_cli.horizon}", flush=True)
            state_history.append(provider.get_predictor_frame()["state"][0].detach().cpu().clone())
            nominal = actor_mean(policy, observations).detach()
            executed = nominal.clone()
            if args_cli.prefix_action_noise_scale > 0.0:
                noise = torch.randn(nominal.shape, device=env.device, generator=prefix_generator)
                executed += args_cli.prefix_action_noise_scale * action_std[None] * noise
                clip = getattr(env, "clip_actions", None)
                if clip is not None:
                    executed.clamp_(-float(clip), float(clip))

            if (
                args_cli.mode in ("online_plan", "prefix_execute")
                and action_prefix is not None
                and step < action_prefix.shape[0]
            ):
                executed[0] = action_prefix[step].to(env.device)

            if args_cli.mode == "online_plan" and step == args_cli.planning_step:
                planning_state = state_history[-1].clone()
                planning_context = list(action_history) + [nominal[0].detach().cpu().clone()]
                planning_context = planning_context[-16:]
                if len(planning_context) < 16:
                    padding = [torch.zeros_like(nominal[0].detach().cpu())] * (16 - len(planning_context))
                    planning_context = padding + planning_context
                planning_past_actions = torch.stack(planning_context)

            if (
                args_cli.mode == "online_plan"
                and args_cli.planning_step <= step < args_cli.planning_step + args_cli.sequence_horizon
            ):
                planning_future_actions.append(nominal[0].detach().cpu().clone())

            if args_cli.mode in ("intervention", "receding") and step <= args_cli.intervention_step:
                state_now = current_cpu()
                baseline_state_available = all(
                    step < baseline_run["trajectory"][name].shape[0] for name in state_now
                )
                baseline_action_available = step < baseline_run["nominal_actions"].shape[0]
                if not baseline_state_available or not baseline_action_available:
                    online_prefix_exact = False
                else:
                    online_prefix_exact &= all(
                        torch.equal(state_now[name], baseline_run["trajectory"][name][step])
                        for name in state_now
                    )
                    online_prefix_exact &= torch.equal(
                        nominal[0].detach().cpu(), baseline_run["nominal_actions"][step]
                    )
                    if step < args_cli.intervention_step:
                        online_prefix_exact &= torch.equal(
                            executed[0].detach().cpu(), baseline_run["executed_actions"][step]
                        )

            if args_cli.mode == "intervention" and step == args_cli.intervention_step:
                baseline_action_at_intervention = nominal[0].detach().cpu().clone()
                context_state_history = torch.stack(tuple(state_history))
                context_actions = list(action_history) + [executed[0].detach().cpu().clone()]
                context_action_valid_length = min(len(context_actions), 16)
                context_actions = context_actions[-16:]
                if len(context_actions) < 16:
                    padding = [torch.zeros_like(nominal[0].detach().cpu())] * (16 - len(context_actions))
                    context_actions = padding + context_actions
                context_action_history = torch.stack(context_actions)
                end = step + args_cli.sequence_horizon
                if end > baseline_run["nominal_actions"].shape[0]:
                    raise RuntimeError(f"baseline has no complete future action window: {end}")
                nominal_future_actions = baseline_run["executed_actions"][step:end].clone()
                candidate_future_actions, action_delta_sequence, temporal_mask = build_candidate_action_sequence(
                    nominal_future_actions, action_std.detach().cpu(), group_indices,
                    alpha=args_cli.alpha, sign=args_cli.sign,
                    intervention_kind=args_cli.intervention_kind,
                    temporal_window=args_cli.temporal_window,
                    sequence_profile=args_cli.sequence_profile,
                    generator=intervention_generator,
                )
                intervention_delta = action_delta_sequence[0].clone()
                clip = getattr(env, "clip_actions", None)
                if clip is not None:
                    candidate_future_actions.clamp_(-float(clip), float(clip))
                intervention_applied = online_prefix_exact

            if (args_cli.mode == "intervention" and intervention_applied
                    and args_cli.intervention_step <= step < args_cli.intervention_step + args_cli.sequence_horizon):
                offset = step - args_cli.intervention_step
                executed[0] = candidate_future_actions[offset].to(env.device)
                if offset == 0:
                    executed_action_at_intervention = executed[0].detach().cpu().clone()

            if args_cli.mode == "receding":
                relative = step - args_cli.intervention_step
                block_index = relative // args_cli.replan_interval if relative >= 0 else -1
                should_replan = (
                    relative >= 0
                    and relative % args_cli.replan_interval == 0
                    and block_index < args_cli.correction_blocks
                )
                if should_replan:
                    end = step + args_cli.sequence_horizon
                    if end > baseline_run["executed_actions"].shape[0]:
                        raise RuntimeError(f"baseline has no complete receding action window: {end}")
                    base_future = baseline_run["executed_actions"][step:end].clone()
                    context_actions = list(action_history) + [base_future[0].clone()]
                    context_actions = context_actions[-16:]
                    if len(context_actions) < 16:
                        padding = [torch.zeros_like(base_future[0])] * (16 - len(context_actions))
                        context_actions = padding + context_actions
                    past = torch.stack(context_actions)
                    candidate_list = [base_future]
                    for spec in receding_specs[1:]:
                        candidate, _, _ = build_candidate_action_sequence(
                            base_future, action_std.detach().cpu(), groups[spec["joint_group"]],
                            alpha=spec["alpha"], sign=spec["sign"], intervention_kind="group_scale",
                            temporal_window="full", sequence_profile="cosine",
                        )
                        candidate_list.append(candidate)
                    candidate_tensor = torch.stack(candidate_list)
                    clip = getattr(env, "clip_actions", None)
                    if clip is not None:
                        candidate_tensor.clamp_(-float(clip), float(clip))
                    predicted, per_seed = receding_ranker.predict_candidates(
                        receding_models, state_history[-1], past, candidate_tensor,
                        torch.device(args_cli.device),
                    )
                    if args_cli.selection_method == "nominal":
                        selected = 0
                    elif args_cli.selection_method == "forced":
                        selected = int(args_cli.forced_candidate_indices[block_index])
                    elif args_cli.selection_method == "random":
                        selected = receding_ranker.stable_hash_index(
                            f"{ic.uid}:{block_index}", args_cli.target_distance,
                            len(receding_specs), args_cli.random_candidate_seed,
                        )
                    else:
                        selected = receding_ranker.select_candidate(predicted[:, 0], args_cli.target_distance)
                    receding_active_actions = candidate_tensor[selected]
                    receding_active_start = step
                    receding_records.append({
                        "block_index": block_index,
                        "step": step,
                        "selected_index": selected,
                        "selected_candidate": receding_specs[selected]["name"],
                        "candidate_specs": receding_specs,
                        "predicted_outcomes": torch.from_numpy(predicted),
                        "predicted_outcomes_per_seed": torch.from_numpy(per_seed),
                        "state": state_history[-1].clone(),
                        "past_actions": past,
                        "candidate_future_actions": candidate_tensor,
                    })
                if (
                    receding_active_actions is not None
                    and receding_active_start <= step < receding_active_start + args_cli.replan_interval
                ):
                    executed[0] = receding_active_actions[step - receding_active_start].to(env.device)

            nominal_actions.append(nominal[0].detach().cpu().clone())
            executed_actions.append(executed[0].detach().cpu().clone())
            observations, _, dones, _ = env.step(executed)
            boundaries = provider.update_predictor_boundaries(dones)
            resample_now = bool(boundaries["resample_event"][0].item())
            done_now = bool(dones[0].item())
            invalid_resample |= boundaries["resample_event"]
            accumulate_completed(completed, provider.consume_completed_outcomes())
            action_history.append(executed[0].detach().cpu().clone())
            outcome_event = bool(completed["mask"][0].item())
            if (done_now or resample_now) and not outcome_event:
                terminated_before_outcome = True
                first_boundary_step = step + 1
                first_boundary_kind = (
                    "done+motion_resample" if done_now and resample_now
                    else "done" if done_now else "motion_resample"
                )
                break
            append_state()
            if landing_observed_control_step is None and bool(tracker.state.landing_detected[0].item()):
                landing_observed_control_step = step + 1
            if landing_observed_control_step is not None:
                evaluated_steps = (step + 1) - landing_observed_control_step + 1
                evaluation_window_complete = evaluated_steps >= tracker.state.stability_window_steps
            if (
                args_cli.mode == "online_plan"
                and step + 1 >= args_cli.planning_step + args_cli.sequence_horizon
            ):
                break
            if outcome_event or (
                evaluation_window_complete
                and args_cli.mode not in ("receding", "prefix_execute")
            ):
                break

    run = {
        "trajectory": {name: torch.stack(values) for name, values in trajectory.items()},
        "nominal_actions": torch.stack(nominal_actions),
        "executed_actions": torch.stack(executed_actions),
        "outcome": outcome_dict(completed, tracker, evaluation_window_complete),
        "outcome_completion_reason": (
            "tracker_stable_or_fall"
            if bool(completed["mask"][0].item())
            else "landing_stability_window_complete"
            if evaluation_window_complete
            else "horizon_exhausted"
        ),
        "landing_stability_evaluation_steps": tracker.state.stability_window_steps,
        "reset_match": reset_match,
        "fresh_reset_adoption": adoption_report,
        "invalid_resample": bool(invalid_resample[0].item()),
        "terminated_before_outcome": terminated_before_outcome,
        "first_boundary_step": first_boundary_step,
        "first_boundary_kind": first_boundary_kind,
        "steps": len(nominal_actions),
        "joint_names_runtime_order": joint_names,
        "intervention_applied": (bool(receding_records) if args_cli.mode == "receding" else intervention_applied),
    }
    if args_cli.mode == "online_plan":
        if planning_state is None or planning_past_actions is None:
            raise RuntimeError("online planning context was not reached")
        if len(planning_future_actions) != args_cli.sequence_horizon:
            raise RuntimeError(
                f"online nominal rollout incomplete: {len(planning_future_actions)}/{args_cli.sequence_horizon}"
            )
        prefix_length = 0 if action_prefix is None else int(action_prefix.shape[0])
        prefix_exact = bool(
            action_prefix is None
            or torch.equal(torch.stack(executed_actions[:prefix_length]), action_prefix)
        )
        run.update({
            "controller": "true_online_ppo_nominal_planner",
            "planning_step": args_cli.planning_step,
            "action_prefix_length": prefix_length,
            "action_prefix_exact": prefix_exact,
            "planning_state": planning_state,
            "planning_past_actions": planning_past_actions,
            "online_nominal_future_actions": torch.stack(planning_future_actions),
            "online_nominal_generated_from_current_branch_state": True,
            "mid_episode_state_restore_used": False,
        })
    if args_cli.mode == "prefix_execute":
        prefix_length = int(action_prefix.shape[0])
        run.update({
            "controller": "committed_prefix_then_nominal_ppo_recovery",
            "action_prefix_length": prefix_length,
            "action_prefix_exact": bool(
                len(executed_actions) >= prefix_length
                and torch.equal(torch.stack(executed_actions[:prefix_length]), action_prefix)
            ),
            "late_landing_handoff_to_nominal_ppo": True,
            "recovery_evaluated_until_stable_fall_or_episode_boundary": True,
            "mid_episode_state_restore_used": False,
        })
    if args_cli.mode == "receding":
        run.update({
            "controller": "predictor_guided_receding_horizon",
            "selection_method": args_cli.selection_method,
            "target_distance": args_cli.target_distance,
            "replan_interval": args_cli.replan_interval,
            "correction_blocks": args_cli.correction_blocks,
            "correction_start_step": args_cli.intervention_step,
            "correction_stop_step": args_cli.intervention_step + args_cli.replan_interval * args_cli.correction_blocks,
            "late_landing_handoff_to_nominal_ppo": True,
            "replans": receding_records,
            "online_prefix_exact": online_prefix_exact,
            "recovery_evaluated_until_stable_fall_or_episode_boundary": True,
        })
        run["pre_intervention"] = prefix_replay_report(
            baseline_run["trajectory"], baseline_run["nominal_actions"],
            run["trajectory"], run["nominal_actions"], args_cli.intervention_step,
        )
        run["pre_intervention"]["online_exact"] = online_prefix_exact
        run["pre_intervention"]["passed"] = bool(run["pre_intervention"]["exact"] and online_prefix_exact)
    if args_cli.mode == "intervention":
        run.update({
            "anchor_relative_to_baseline_takeoff": args_cli.anchor_relative_to_baseline_takeoff,
            "intervention_step": args_cli.intervention_step,
            "joint_group": args_cli.joint_group,
            "joint_indices": group_indices,
            "alpha": args_cli.alpha,
            "sign": args_cli.sign,
            "action_delta": intervention_delta.detach().cpu(),
            "baseline_action_at_intervention": baseline_action_at_intervention,
            "executed_action_at_intervention": executed_action_at_intervention,
            "nominal_future_actions": nominal_future_actions,
            "candidate_future_actions": candidate_future_actions,
            "candidate_sequence_horizon": args_cli.sequence_horizon,
            "candidate_sequence_profile": args_cli.sequence_profile,
            "intervention_kind": args_cli.intervention_kind,
            "temporal_window": args_cli.temporal_window,
            "temporal_mask": temporal_mask,
            "action_delta_sequence": action_delta_sequence,
            "future_actions_known_at_anchor": True,
            "context_state_history": context_state_history,
            "context_action_history": context_action_history,
            "context_action_valid_length": context_action_valid_length,
            "online_prefix_exact": online_prefix_exact,
        })
        run["pre_intervention"] = prefix_replay_report(
            baseline_run["trajectory"], baseline_run["nominal_actions"],
            run["trajectory"], run["nominal_actions"], args_cli.intervention_step,
        )
        run["pre_intervention"]["online_exact"] = online_prefix_exact
        run["pre_intervention"]["passed"] = bool(
            run["pre_intervention"]["exact"] and online_prefix_exact and intervention_applied
        )
        run["post_intervention"] = post_intervention_report(
            baseline_run["trajectory"], run["trajectory"], args_cli.intervention_step
        )
    return run



def main() -> None:
    validate_args()
    env_cfg, env, policy, adapter, _ = build_environment()
    try:
        print("[WORKER] initial fresh-process reset", flush=True)
        env.reset()
        env.unwrapped.predictor_data_provider.initialize_predictor_data()
        warmup_report = advance_to_source_reset(env, policy)
        print(f"[WORKER] source reset reached: {warmup_report}", flush=True)
        if args_cli.mode == "capture":
            ic = adapter.capture(0)
            metadata = runtime_metadata(env_cfg, ic.uid)
            metadata["startup_warmup"] = warmup_report
            payload = {
                "initial_condition": ic.as_cpu_dict(),
                "metadata": metadata,
            }
        else:
            ic_payload = torch.load(args_cli.ic, map_location="cpu", weights_only=False)
            raw_ic = ic_payload.get("initial_condition", ic_payload)
            ic = EpisodeInitialCondition.from_dict(raw_ic)
            run = run_episode(env, adapter, policy, ic)
            metadata = runtime_metadata(env_cfg, ic.uid)
            metadata["startup_warmup"] = warmup_report
            metadata["ic_file"] = str(Path(args_cli.ic).resolve())
            metadata["ic_file_sha256"] = file_sha256(args_cli.ic)
            metadata["intervention_config"] = None if args_cli.mode != "intervention" else {
                "anchor_relative_to_baseline_takeoff": args_cli.anchor_relative_to_baseline_takeoff,
                "intervention_step": args_cli.intervention_step,
                "joint_group": args_cli.joint_group,
                "joint_indices": run["joint_indices"],
                "alpha": args_cli.alpha,
                "sign": args_cli.sign,
                "single_control_step": args_cli.sequence_horizon == 1,
                "sequence_horizon": args_cli.sequence_horizon,
                "sequence_profile": args_cli.sequence_profile,
                "intervention_kind": args_cli.intervention_kind,
                "temporal_window": args_cli.temporal_window,
                "open_loop_candidate_window": True,
                "closed_loop_after_intervention": True,
            }
            metadata["online_control_config"] = None if args_cli.mode not in ("online_plan", "prefix_execute") else {
                "planning_step": args_cli.planning_step,
                "sequence_horizon": args_cli.sequence_horizon,
                "action_prefix_file": None if args_cli.action_prefix is None else str(Path(args_cli.action_prefix).resolve()),
                "action_prefix_sha256": None if args_cli.action_prefix is None else file_sha256(args_cli.action_prefix),
                "true_online_ppo_rollout": args_cli.mode == "online_plan",
                "mid_episode_state_restore_used": False,
            }
            metadata["receding_control_config"] = None if args_cli.mode != "receding" else {
                "target_distance": args_cli.target_distance,
                "selection_method": args_cli.selection_method,
                "replan_interval": args_cli.replan_interval,
                "correction_blocks": args_cli.correction_blocks,
                "correction_stop_step": run["correction_stop_step"],
                "late_landing_handoff_to_nominal_ppo": True,
                "candidate_groups": list(args_cli.candidate_groups),
                "candidate_alphas": list(args_cli.candidate_alphas),
                "predictor_checkpoints": [
                    {"path": str(Path(path).resolve()), "sha256": file_sha256(path)}
                    for path in sorted(glob.glob(args_cli.predictor_checkpoint_glob))
                ],
            }
            if args_cli.baseline is not None:
                metadata["baseline_file"] = str(Path(args_cli.baseline).resolve())
                metadata["baseline_file_sha256"] = file_sha256(args_cli.baseline)
            payload = {"run": run, "metadata": metadata}

        output = Path(args_cli.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, output)
        summary = {
            "output": str(output.resolve()),
            "mode": args_cli.mode,
            "process_run_uid": payload["metadata"]["process_run_uid"],
            "initial_condition_uid": payload["metadata"]["initial_condition_uid"],
        }
        if "run" in payload:
            summary["outcome"] = payload["run"]["outcome"]
            summary["intervention_applied"] = payload["run"]["intervention_applied"]
            if args_cli.mode in ("intervention", "receding"):
                summary["pre_intervention"] = payload["run"]["pre_intervention"]
            if args_cli.mode in ("online_plan", "prefix_execute"):
                summary["action_prefix_exact"] = payload["run"]["action_prefix_exact"]
            if args_cli.mode == "receding":
                summary["replans"] = [
                    {key: row[key] for key in ("block_index", "step", "selected_index", "selected_candidate")}
                    for row in payload["run"]["replans"]
                ]
            if args_cli.mode == "intervention":
                summary["post_intervention"] = payload["run"]["post_intervention"]
        print("PROCESS_REPLAY_WORKER=" + json.dumps(summary, sort_keys=True), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
