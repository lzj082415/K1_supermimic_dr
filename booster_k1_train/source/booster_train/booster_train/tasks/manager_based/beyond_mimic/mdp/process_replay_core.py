"""Pure-torch bookkeeping for process-isolated counterfactual replay."""

from __future__ import annotations

from typing import Any

import torch

from .replay_cohorts_core import STATE_KEYS, paired_outcome_targets, replay_gate_report


def _max_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    length = min(left.shape[0], right.shape[0])
    if tuple(left.shape[1:]) != tuple(right.shape[1:]) or length == 0:
        return float("inf")
    return float((left[:length] - right[:length]).abs().amax().item())


def prefix_replay_report(
    baseline_trajectory: dict[str, torch.Tensor],
    baseline_actions: torch.Tensor,
    branch_trajectory: dict[str, torch.Tensor],
    branch_nominal_actions: torch.Tensor,
    intervention_step: int,
) -> dict[str, Any]:
    """Compare state/action history through the pre-action intervention point."""
    if intervention_step < 0:
        raise ValueError("intervention_step must be non-negative")
    count = intervention_step + 1
    report: dict[str, Any] = {}
    for name in STATE_KEYS:
        left, right = baseline_trajectory[name][:count], branch_trajectory[name][:count]
        report[f"{name}_max_difference"] = _max_difference(left, right)
        report[f"{name}_shape_equal"] = tuple(left.shape) == tuple(right.shape)
    left_action, right_action = baseline_actions[:count], branch_nominal_actions[:count]
    report["action_max_difference"] = _max_difference(left_action, right_action)
    report["action_shape_equal"] = tuple(left_action.shape) == tuple(right_action.shape)
    report["compared_state_frames"] = count
    report["compared_action_frames"] = count
    report["exact"] = bool(
        all(report[f"{name}_shape_equal"] and report[f"{name}_max_difference"] == 0.0 for name in STATE_KEYS)
        and report["action_shape_equal"] and report["action_max_difference"] == 0.0
    )
    return report


def post_intervention_report(
    baseline_trajectory: dict[str, torch.Tensor],
    branch_trajectory: dict[str, torch.Tensor],
    intervention_step: int,
) -> dict[str, Any]:
    """Measure physical divergence after the perturbed action is simulated."""
    start = intervention_step + 1
    report = {
        f"{name}_max_difference": _max_difference(
            baseline_trajectory[name][start:], branch_trajectory[name][start:]
        )
        for name in STATE_KEYS
    }
    report["nonzero_trajectory_divergence"] = any(
        report[f"{name}_max_difference"] > 0.0 for name in STATE_KEYS
    )
    return report


def noop_process_gate(
    baseline: dict[str, Any],
    noop: dict[str, Any],
    *,
    state_tolerance: float = 0.0,
    outcome_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Apply the mandatory fresh-process no-op reproducibility gate."""
    report = replay_gate_report(
        baseline["trajectory"], noop["trajectory"], baseline["outcome"], noop["outcome"],
        state_tolerance=state_tolerance, outcome_tolerance=outcome_tolerance,
    )
    baseline_actions = baseline["nominal_actions"]
    noop_actions = noop["nominal_actions"]
    action_delta = _max_difference(baseline_actions, noop_actions)
    action_length_delta = abs(baseline_actions.shape[0] - noop_actions.shape[0])
    report["policy_action_max_difference"] = action_delta
    report["policy_action_length_difference"] = action_length_delta
    report["policy_action_exact"] = action_delta == 0.0 and action_length_delta == 0
    report["passed"] = bool(
        report["passed"] and action_delta <= state_tolerance and action_length_delta == 0
    )
    report["exact"] = bool(report["passed"] and state_tolerance == 0.0 and outcome_tolerance == 0.0)
    return report


def make_process_pair_record(
    baseline: dict[str, Any], branch: dict[str, Any], *, source_ic_uid: str,
    baseline_process_run_uid: str, counterfactual_process_run_uid: str,
    anchor_relative_to_baseline_takeoff: int, intervention_step: int,
    joint_group: str, joint_indices: list[int], alpha: float, sign: int,
) -> dict[str, Any]:
    """Build one grouped paired sample with two-sided outcome validity."""
    sequence_horizon = int(branch.get("candidate_sequence_horizon", 1))
    executed_sequence_steps = min(
        max(int(branch.get("steps", intervention_step)) - int(intervention_step), 0),
        sequence_horizon,
    )
    record = {
        "source_initial_condition_uid": source_ic_uid,
        "baseline_process_run_uid": baseline_process_run_uid,
        "counterfactual_process_run_uid": counterfactual_process_run_uid,
        "split_group_uid": f"{source_ic_uid}:{baseline_process_run_uid}",
        "anchor_relative_to_baseline_takeoff": int(anchor_relative_to_baseline_takeoff),
        "baseline_takeoff_step": int(baseline["outcome"]["takeoff_step"]),
        "intervention_step": int(intervention_step),
        "joint_group": joint_group,
        "joint_indices": torch.tensor(joint_indices, dtype=torch.long),
        "alpha": float(alpha),
        "intervention_sign": int(sign),
        "baseline_outcome": baseline["outcome"],
        "perturbed_outcome": branch["outcome"],
        "pre_intervention": branch["pre_intervention"],
        "post_intervention": branch["post_intervention"],
        "context_state_history": branch.get("context_state_history"),
        "context_action_history": branch.get("context_action_history"),
        "context_action_valid_length": branch.get("context_action_valid_length", 0),
        "baseline_action": branch.get("baseline_action_at_intervention"),
        "action_delta": branch.get("action_delta"),
        "perturbed_action": branch.get("executed_action_at_intervention"),
        "nominal_future_actions": branch.get("nominal_future_actions"),
        "candidate_future_actions": branch.get("candidate_future_actions"),
        "candidate_sequence_horizon": sequence_horizon,
        "candidate_sequence_profile": branch.get("candidate_sequence_profile", "single_step"),
        "intervention_kind": branch.get("intervention_kind", "group_scale"),
        "temporal_window": branch.get("temporal_window", "full"),
        "temporal_mask": branch.get("temporal_mask"),
        "action_delta_sequence": branch.get("action_delta_sequence"),
        "future_actions_known_at_anchor": branch.get("future_actions_known_at_anchor", False),
        "candidate_sequence_executed_steps": executed_sequence_steps,
        "candidate_sequence_fully_executed": executed_sequence_steps == sequence_horizon,
        "single_step_intervention": sequence_horizon == 1,
        "future_actions_replanned": sequence_horizon == 1,
    }
    record.update(paired_outcome_targets(baseline["outcome"], branch["outcome"]))
    return record
