"""Pure tensor utilities for replay-based counterfactual cohort gates."""

from __future__ import annotations

from typing import Any

import torch


STATE_KEYS = ("root_pos", "root_vel", "joint_pos", "joint_vel")
OUTCOME_FLOAT_KEYS = ("forward_distance", "max_height", "landing_vz")
OUTCOME_STEP_KEYS = ("takeoff_step", "landing_step")
OUTCOME_FLAG_KEYS = ("stable_landing", "fall", "success")


def trajectory_divergence(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
) -> dict[str, float | int]:
    """Return maximum absolute state divergence for two ``[T,D]`` trajectories."""
    report: dict[str, float | int] = {}
    lengths = []
    for name in STATE_KEYS:
        a, b = left[name], right[name]
        lengths.extend((a.shape[0], b.shape[0]))
        length = min(a.shape[0], b.shape[0])
        report[f"{name}_max_difference"] = (
            float((a[:length] - b[:length]).abs().amax().item()) if length else float("inf")
        )
    report["trajectory_length_difference"] = int(max(lengths) - min(lengths)) if lengths else 0
    return report


def outcome_divergence(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare physical outcome scalars, steps, validity, and terminal flags."""
    report: dict[str, Any] = {}
    for name in OUTCOME_FLOAT_KEYS:
        report[f"{name}_absolute_delta"] = abs(float(left[name]) - float(right[name]))
    for name in OUTCOME_STEP_KEYS:
        report[f"{name}_difference"] = abs(int(left[name]) - int(right[name]))
    for name in OUTCOME_FLAG_KEYS:
        report[f"{name}_consistent"] = bool(left[name]) == bool(right[name])
    report["takeoff_detected_consistent"] = bool(left["takeoff_detected"]) == bool(right["takeoff_detected"])
    report["landing_detected_consistent"] = bool(left["landing_detected"]) == bool(right["landing_detected"])
    report["both_outcomes_ready"] = bool(left["outcome_ready"] and right["outcome_ready"])
    return report


def replay_gate_report(
    left_trajectory: dict[str, torch.Tensor],
    right_trajectory: dict[str, torch.Tensor],
    left_outcome: dict[str, Any],
    right_outcome: dict[str, Any],
    *,
    state_tolerance: float,
    outcome_tolerance: float,
) -> dict[str, Any]:
    """Build and evaluate a complete replay consistency gate."""
    report: dict[str, Any] = {}
    report.update(trajectory_divergence(left_trajectory, right_trajectory))
    report.update(outcome_divergence(left_outcome, right_outcome))
    state_ok = report["trajectory_length_difference"] == 0 and all(
        report[f"{name}_max_difference"] <= state_tolerance for name in STATE_KEYS
    )
    float_outcome_ok = all(
        report[f"{name}_absolute_delta"] <= outcome_tolerance for name in OUTCOME_FLOAT_KEYS
    )
    step_ok = all(report[f"{name}_difference"] == 0 for name in OUTCOME_STEP_KEYS)
    flags_ok = all(report[f"{name}_consistent"] for name in OUTCOME_FLAG_KEYS)
    detection_ok = report["takeoff_detected_consistent"] and report["landing_detected_consistent"]
    report["passed"] = bool(
        state_ok and float_outcome_ok and step_ok and flags_ok and detection_ok and report["both_outcomes_ready"]
    )
    return report


def pre_intervention_divergence(
    state: dict[str, torch.Tensor], action: torch.Tensor, baseline_index: int = 0
) -> dict[str, float]:
    """Compare every cohort member with baseline immediately before intervention."""
    result = {
        f"{name}_max_difference": float((value - value[baseline_index : baseline_index + 1]).abs().amax().item())
        for name, value in state.items()
        if name in STATE_KEYS
    }
    result["action_max_difference"] = float(
        (action - action[baseline_index : baseline_index + 1]).abs().amax().item()
    )
    return result


def pre_intervention_passes(report: dict[str, float], tolerance: float) -> bool:
    return all(value <= tolerance for value in report.values())


def paired_outcome_targets(baseline: dict[str, Any], perturbed: dict[str, Any]) -> dict[str, Any]:
    """Create paired deltas while preserving two-sided regression validity."""
    valid_distance = bool(baseline["valid_forward_distance"] and perturbed["valid_forward_distance"])
    valid_height = bool(baseline["valid_max_height"] and perturbed["valid_max_height"])
    valid_landing_vz = bool(baseline["valid_landing_vz"] and perturbed["valid_landing_vz"])
    return {
        "delta_takeoff_step": int(perturbed["takeoff_step"]) - int(baseline["takeoff_step"]),
        "delta_landing_step": int(perturbed["landing_step"]) - int(baseline["landing_step"]),
        "delta_forward_distance": float(perturbed["forward_distance"] - baseline["forward_distance"]),
        "delta_max_height": float(perturbed["max_height"] - baseline["max_height"]),
        "delta_landing_vz": float(perturbed["landing_vz"] - baseline["landing_vz"]),
        "valid_delta_forward_distance": valid_distance,
        "valid_delta_max_height": valid_height,
        "valid_delta_landing_vz": valid_landing_vz,
    }
