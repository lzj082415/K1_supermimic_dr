"""Gate reset-replay consistency, then collect one minimal counterfactual cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Booster-K1-LongJump-FuturePredict-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--fixed_dataset", required=True, help="Frozen Phase-4 dataset used only for action std.")
parser.add_argument("--output", required=True)
parser.add_argument("--report", required=True)
parser.add_argument("--cohort_size", type=int, default=4, choices=range(4, 9), metavar="[4-8]")
parser.add_argument("--horizon", type=int, default=180)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--state_tolerance", type=float, default=1.0e-4)
parser.add_argument("--outcome_tolerance", type=float, default=1.0e-5)
parser.add_argument("--pre_intervention_tolerance", type=float, default=1.0e-4)
parser.add_argument("--anchor", type=int, default=-5)
parser.add_argument("--joint_group", default="knee_pitch")
parser.add_argument("--alpha", type=float, default=0.1)
parser.add_argument("--reference_pass", default=None, help="Prior fresh-process baseline pass for Gate A.")
parser.add_argument("--intervention", action="store_true", help="Run minimal +/- cohort after a passed gate report.")
parser.add_argument("--gates_only", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--progress_interval", type=int, default=25)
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
from booster_train.tasks.manager_based.beyond_mimic.mdp.branch_rollouts_core import (  # noqa: E402
    empirical_action_std,
    make_action_delta,
    resolve_joint_groups,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.replay_cohorts import (  # noqa: E402
    EpisodeInitialCondition,
    K1EpisodeInitialConditionAdapter,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.replay_cohorts_core import (  # noqa: E402
    paired_outcome_targets,
    pre_intervention_divergence,
    pre_intervention_passes,
    replay_gate_report,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def actor_mean(policy: Any, obs: Any) -> torch.Tensor:
    """Frozen deterministic actor mean without predictor-history side effects."""
    actor_obs = policy.actor_obs_normalizer(policy.get_actor_obs(obs))
    output = policy.actor(actor_obs)
    return output[..., 0, :] if policy.state_dependent_std else output


def _empty_completed(provider: Any, num_envs: int, device: str) -> dict[str, torch.Tensor]:
    sample = provider.consume_completed_outcomes()
    result: dict[str, torch.Tensor] = {"mask": torch.zeros(num_envs, dtype=torch.bool, device=device)}
    for name, value in sample.items():
        if name not in ("mask", "boundary_id"):
            result[name] = torch.zeros_like(value)
    result["takeoff_step"].fill_(-1)
    result["landing_step"].fill_(-1)
    return result


def _accumulate_completed(target: dict[str, torch.Tensor], event: dict[str, torch.Tensor]) -> None:
    mask = event["mask"] & ~target["mask"]
    for name in target:
        if name != "mask":
            target[name] = torch.where(mask, event[name], target[name])
    target["mask"] |= event["mask"]


def _lane_outcome(completed: dict[str, torch.Tensor], tracker: Any, lane: int) -> dict[str, Any]:
    ready = bool(completed["mask"][lane].item())
    source = completed if ready else {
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
    takeoff = bool(source["takeoff_detected"][lane].item())
    landing = bool(source["landing_detected"][lane].item())
    return {
        "outcome_ready": ready,
        "forward_distance": float(source["forward_jump_distance"][lane].item()),
        "max_height": float(source["max_com_height"][lane].item()),
        "landing_vz": float(source["landing_vertical_velocity"][lane].item()),
        "takeoff_detected": takeoff,
        "landing_detected": landing,
        "takeoff_step": int(source["takeoff_step"][lane].item()),
        "landing_step": int(source["landing_step"][lane].item()),
        "stable_landing": bool(source["stable_landing"][lane].item()),
        "fall": bool(source["fall"][lane].item()),
        "success": bool(source["success"][lane].item()),
        "valid_forward_distance": ready and landing,
        "valid_max_height": ready and takeoff,
        "valid_landing_vz": ready and landing,
    }


def _lane_trajectory(trajectory: dict[str, torch.Tensor], lane: int) -> dict[str, torch.Tensor]:
    return {name: value[:, lane] for name, value in trajectory.items()}


def run_replay(
    env: RslRlVecEnvWrapper,
    adapter: K1EpisodeInitialConditionAdapter,
    ic: EpisodeInitialCondition,
    policy: Any,
    *,
    label: str,
    intervention_step: int | None = None,
    action_delta: torch.Tensor | None = None,
) -> dict[str, Any]:
    print(f"[REPLAY] {label}: reset-boundary injection", flush=True)
    adapter.inject_at_reset(ic)
    reset_match = adapter.reset_match_report(ic)
    observations = env.get_observations()
    provider = env.unwrapped.predictor_data_provider
    tracker = env.unwrapped.termination_manager.get_term_cfg("jump_outcome_metrics").func
    completed = _empty_completed(provider, env.num_envs, env.device)
    invalid_resample = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    takeoff_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    state_history: deque[torch.Tensor] = deque(maxlen=16)
    action_history: deque[torch.Tensor] = deque(maxlen=16)
    context_state = None
    context_action = None
    pre_report = None
    trajectories: dict[str, list[torch.Tensor]] = {name: [] for name in ("root_pos", "root_vel", "joint_pos", "joint_vel")}
    actions: list[torch.Tensor] = []

    def append_state() -> None:
        for name, value in adapter.current_state().items():
            trajectories[name].append(value.detach().cpu().clone())

    append_state()
    with torch.inference_mode():
        for step in range(args_cli.horizon):
            if step % args_cli.progress_interval == 0:
                print(f"[REPLAY] {label}: step={step}/{args_cli.horizon}", flush=True)
            frame = provider.get_predictor_frame()["state"].detach().clone()
            state_history.append(frame)
            nominal_action = actor_mean(policy, observations).detach()
            executed_action = nominal_action.clone()
            if intervention_step is not None and step == intervention_step:
                pre_report = pre_intervention_divergence(adapter.current_state(), nominal_action)
                context_state = torch.stack(tuple(state_history), dim=1)[0].detach().cpu()
                if action_history:
                    context_action = torch.stack(tuple(action_history), dim=1)[0].detach().cpu()
                if action_delta is None:
                    raise ValueError("action_delta is required at an intervention step")
                executed_action[2] += action_delta
                executed_action[3] -= action_delta
            actions.append(executed_action.detach().cpu().clone())
            observations, _, dones, _ = env.step(executed_action)
            boundaries = provider.update_predictor_boundaries(dones)
            invalid_resample |= boundaries["resample_event"] & ~completed["mask"]
            _accumulate_completed(completed, provider.consume_completed_outcomes())
            takeoff_seen |= tracker.state.takeoff_event
            action_history.append(nominal_action)
            append_state()
            if bool(completed["mask"].all().item()):
                break
    trajectory = {name: torch.stack(values) for name, values in trajectories.items()}
    outcome = [_lane_outcome(completed, tracker, lane) for lane in range(env.num_envs)]
    return {
        "trajectory": trajectory,
        "actions": torch.stack(actions),
        "outcome": outcome,
        "reset_match": reset_match,
        "invalid_resample": invalid_resample.detach().cpu(),
        "takeoff_seen": takeoff_seen.detach().cpu(),
        "pre_intervention": pre_report,
        "context_state_history": context_state,
        "context_action_history": context_action,
        "steps": len(actions),
    }


def compare_lanes(
    left: dict[str, Any], left_lane: int, right: dict[str, Any], right_lane: int
) -> dict[str, Any]:
    return replay_gate_report(
        _lane_trajectory(left["trajectory"], left_lane),
        _lane_trajectory(right["trajectory"], right_lane),
        left["outcome"][left_lane],
        right["outcome"][right_lane],
        state_tolerance=args_cli.state_tolerance,
        outcome_tolerance=args_cli.outcome_tolerance,
    )


def main() -> None:
    print("[INIT] main entered", flush=True)
    if args_cli.anchor != -5 or args_cli.alpha != 0.1:
        raise ValueError("Phase 4.5B-R first scope is hard-limited to anchor=-5 and alpha=0.1")
    if args_cli.intervention and args_cli.reference_pass is None:
        raise ValueError("--intervention requires a passed --reference_pass")
    torch.manual_seed(args_cli.seed)
    print("[INIT] torch seed set; parsing environment config", flush=True)
    try:
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.cohort_size)
    except BaseException as exc:
        print(f"[ERROR] parse_env_cfg raised {type(exc).__name__}: {exc!r}", flush=True)
        raise
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.cohort_size
    env_cfg.commands.motion.debug_vis = False
    env_cfg.scene.contact_forces.debug_vis = False
    env_cfg.observations.policy.enable_corruption = False
    # System-identification config: preserve actuator/contact physics, disable
    # stochastic disturbances. The training task configuration is untouched.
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

    adapter = K1EpisodeInitialConditionAdapter(env.unwrapped)
    env.reset()
    env.unwrapped.predictor_data_provider.initialize_predictor_data()
    ic = adapter.capture(source_env_id=0)
    print(f"[IC] uid={ic.uid} schema={EpisodeInitialCondition.schema()}", flush=True)
    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    joint_names = list(action_term._joint_names)
    groups = resolve_joint_groups(joint_names)
    if args_cli.joint_group not in groups:
        raise ValueError(f"Unknown joint group {args_cli.joint_group}; available={sorted(groups)}")
    reference = (
        torch.load(args_cli.reference_pass, map_location="cpu", weights_only=False)
        if args_cli.reference_pass is not None else None
    )
    if reference is not None and reference["metadata"]["initial_condition_uid"] != ic.uid:
        raise RuntimeError(
            f"Fresh-process IC mismatch: {reference['metadata']['initial_condition_uid']} != {ic.uid}"
        )

    action_std = None
    intervention_step = None
    action_delta = None
    if args_cli.intervention:
        if not reference["metadata"].get("gates_passed", False):
            raise RuntimeError("Reference pass has not passed Gate A/B/C")
        baseline_reference = reference["pass"]["outcome"][0]
        intervention_step = int(baseline_reference["takeoff_step"]) + args_cli.anchor
        fixed_dataset = torch.load(args_cli.fixed_dataset, map_location="cpu", weights_only=False)
        action_std = empirical_action_std(fixed_dataset).to(env.device)
        action_delta = make_action_delta(
            action_std, groups[args_cli.joint_group], alpha=args_cli.alpha, sign=1
        )

    current_pass = run_replay(
        env,
        adapter,
        ic,
        policy,
        label="fresh-process-intervention" if args_cli.intervention else "fresh-process-baseline",
        intervention_step=intervention_step,
        action_delta=action_delta,
    )
    baseline = current_pass["outcome"][0]
    gates: dict[str, Any] = {
        "gate_B_parallel_env_replay": compare_lanes(current_pass, 0, current_pass, 1),
        "gate_C_baseline_independent_noop": compare_lanes(current_pass, 2, current_pass, 3),
    }
    if reference is not None and not args_cli.intervention:
        gates["gate_A_same_logical_env_fresh_process_replay"] = compare_lanes(
            reference["pass"], 0, current_pass, 0
        )
    gates_passed = (
        not args_cli.intervention
        and reference is not None
        and all(gate["passed"] for gate in gates.values())
    )

    report: dict[str, Any] = {
        "phase": "4.5B-R",
        "status": "fresh_baseline_pass_saved",
        "episode_initial_condition_schema": EpisodeInitialCondition.schema(),
        "initial_condition_uid": ic.uid,
        "reset_boundary_injection": {
            "api": "fresh-process MotionCommand.reset + ManagerBasedEnv.reset before first physics step",
            "mid_episode_restore_called": False,
            "completed_without_write_hang": True,
            "resets_after_physics_steps": 0,
            "reset_match_maxima": current_pass["reset_match"],
        },
        "gates": gates,
        "gates_passed": gates_passed,
        "baseline_outcome": baseline,
        "baseline_takeoff_step": baseline["takeoff_step"],
        "baseline_landing_step": baseline["landing_step"],
        "intervention_step": intervention_step,
        "randomization_policy": {
            "task": args_cli.task,
            "random_push": "disabled",
            "observation_corruption": "disabled",
            "startup_randomization": ic.metadata["active_event_terms"],
            "actuator_dynamics_and_delay": "preserved",
            "contact_physics": "preserved",
            "training_task_modified": False,
        },
        "unresolved_replay_sources": [],
    }
    if reference is None:
        report["unresolved_replay_sources"].append(
            "Gate A requires a second fresh-process pass with --reference_pass"
        )
    for gate_name, gate in gates.items():
        if not gate["passed"]:
            report["unresolved_replay_sources"].append(
                f"{gate_name} failed; inspect first-step PhysX/contact lane divergence"
            )
    samples: list[dict[str, Any]] = []
    if args_cli.intervention:
        pre = current_pass["pre_intervention"]
        pre_passed = pre is not None and pre_intervention_passes(pre, args_cli.pre_intervention_tolerance)
        noop_report = compare_lanes(current_pass, 0, current_pass, 1)
        report["minimal_intervention"] = {
            "ran": True,
            "anchor_relative_to_baseline_takeoff": args_cli.anchor,
            "joint_group": args_cli.joint_group,
            "joint_indices": groups[args_cli.joint_group],
            "alpha": args_cli.alpha,
            "pre_intervention_divergence": pre,
            "pre_intervention_gate_passed": pre_passed,
            "noop_noise_floor": noop_report,
            "outcomes": current_pass["outcome"],
        }
        if pre_passed:
            cohort_uid = f"{ic.uid}-a{args_cli.anchor}-{args_cli.joint_group}-{args_cli.alpha}"
            for lane, sign in ((2, 1), (3, -1)):
                record = {
                    "initial_condition_uid": ic.uid,
                    "source_episode_uid": f"seed-{args_cli.seed}-source-0",
                    "cohort_uid": cohort_uid,
                    "baseline_takeoff_step": baseline["takeoff_step"],
                    "anchor_relative_to_baseline_takeoff": args_cli.anchor,
                    "intervention_step": intervention_step,
                    "joint_group": args_cli.joint_group,
                    "joint_indices": torch.tensor(groups[args_cli.joint_group], dtype=torch.long),
                    "sign": sign,
                    "alpha": args_cli.alpha,
                    "pre_intervention_state_divergence": {
                        key: value for key, value in pre.items() if key != "action_max_difference"
                    },
                    "pre_intervention_action_divergence": pre["action_max_difference"],
                    "state_history": current_pass["context_state_history"],
                    "action_history": current_pass["context_action_history"],
                    "baseline_outcome": current_pass["outcome"][0],
                    "perturbed_outcome": current_pass["outcome"][lane],
                    "single_step_intervention": True,
                    "future_actions_replanned": True,
                }
                record.update(paired_outcome_targets(record["baseline_outcome"], record["perturbed_outcome"]))
                samples.append(record)
            report["status"] = "minimal_intervention_complete"
        else:
            report["status"] = "stopped_at_pre_intervention_gate"
    else:
        report["minimal_intervention"] = {
            "ran": False,
            "reason": "baseline replay pass",
        }
        if reference is not None:
            report["status"] = "gates_passed" if gates_passed else "stopped_at_replay_gate"

    payload = {
        "samples": samples,
        "pass": current_pass,
        "gate_report": gates,
        "initial_conditions": [ic.as_cpu_dict()],
        "metadata": {
            "phase": "4.5B-R",
            "task": args_cli.task,
            "checkpoint": str(Path(args_cli.checkpoint).resolve()),
            "checkpoint_sha256": file_sha256(args_cli.checkpoint),
            "fixed_dataset": str(Path(args_cli.fixed_dataset).resolve()),
            "fixed_dataset_sha256": file_sha256(args_cli.fixed_dataset),
            "seed": args_cli.seed,
            "cohort_size": args_cli.cohort_size,
            "roles": (
                ["baseline", "independent_noop", "positive", "negative"]
                if args_cli.intervention else ["baseline", "independent_noop", "independent_noop", "independent_noop"]
            ),
            "action_std": None if action_std is None else action_std.detach().cpu(),
            "joint_names_runtime_order": joint_names,
            "gates_passed": gates_passed,
            "initial_condition_uid": ic.uid,
            "reference_pass": args_cli.reference_pass,
            "intervention": args_cli.intervention,
        },
    }
    output_path, report_path = Path(args_cli.output), Path(args_cli.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RESULT] status={report['status']} samples={len(samples)}", flush=True)
    print(f"[RESULT] dataset={output_path} report={report_path}", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
