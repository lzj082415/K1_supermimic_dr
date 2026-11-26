"""Pure-torch helpers for Phase-6 takeoff failure diagnostics."""

from __future__ import annotations

import torch


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def fixed_histogram_probabilities(
    value: torch.Tensor,
    mask: torch.Tensor,
    edges: torch.Tensor,
) -> torch.Tensor:
    """Return vectorized fixed-bin probabilities, including edge overflow in end bins."""
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("edges must be a 1-D tensor with at least two entries")
    selected = value[mask]
    counts = torch.zeros(len(edges) - 1, device=value.device, dtype=value.dtype)
    if selected.numel() == 0:
        return counts
    bins = torch.bucketize(selected, edges[1:-1]).clamp_(0, len(counts) - 1)
    counts.scatter_add_(0, bins, torch.ones_like(selected, dtype=value.dtype))
    return counts / selected.numel()


def failure_mode_masks(
    attempted: torch.Tensor,
    qualified: torch.Tensor,
    had_contact_loss: torch.Tensor,
    peak_root_velocity: torch.Tensor,
    peak_com_gain: torch.Tensor,
    peak_foot_clearance: torch.Tensor,
    peak_knee_extension_velocity: torch.Tensor,
    peak_hip_extension_velocity: torch.Tensor,
    peak_ankle_extension_velocity: torch.Tensor,
    vertical_ground_reaction_impulse: torch.Tensor,
    minimum_contact_force_after_push: torch.Tensor,
    *,
    min_root_velocity: float,
    min_com_gain: float,
    min_foot_clearance: float,
    min_knee_extension_velocity: float,
    min_hip_extension_velocity: float,
    min_ankle_extension_velocity: float,
    min_vertical_ground_reaction_impulse: float,
    max_unloaded_contact_force: float,
) -> dict[str, torch.Tensor]:
    """Classify failed attempts without changing the strict takeoff detector."""
    failed = attempted & ~qualified
    detector_kinematics_pass = (
        (peak_root_velocity > min_root_velocity)
        & (peak_com_gain > min_com_gain)
        & (peak_foot_clearance > min_foot_clearance)
    )
    velocity_without_com_rise = failed & (peak_root_velocity > min_root_velocity) & (peak_com_gain <= min_com_gain)
    insufficient_impulse = failed & (vertical_ground_reaction_impulse <= min_vertical_ground_reaction_impulse)
    feet_never_unload = failed & (
        ~had_contact_loss | (minimum_contact_force_after_push > max_unloaded_contact_force)
    )
    insufficient_leg_extension = failed & (
            (peak_knee_extension_velocity <= min_knee_extension_velocity)
            | (peak_hip_extension_velocity <= min_hip_extension_velocity)
            | (peak_ankle_extension_velocity <= min_ankle_extension_velocity)
    )
    return {
        "velocity_without_com_rise": velocity_without_com_rise,
        "insufficient_impulse": insufficient_impulse,
        "feet_never_unload": feet_never_unload,
        "insufficient_leg_extension": insufficient_leg_extension,
        # Backward-compatible names retained for existing dashboards.
        "insufficient_extension": insufficient_leg_extension,
        "contact_never_breaks": feet_never_unload,
        "detector_threshold_issue": failed & had_contact_loss & detector_kinematics_pass,
    }
